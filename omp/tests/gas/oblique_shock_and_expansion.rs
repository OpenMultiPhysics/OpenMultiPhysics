//! 2D planar supersonic compression ramp (oblique shock) and expansion corner (Prandtl–Meyer fan)
//! solved by the multi-dimensional compressible finite-volume Euler solver (`omp::gas::nozzle_fv`).
//!
//! Reference: Anderson, *Modern Compressible Flow*, 3rd ed., Ch. 4 (oblique shock `theta-beta-M`
//! relation and Prandtl–Meyer expansion function `nu(M)`), calorically perfect air (`gamma = 1.4`),
//! freestream Mach number `M_1 = 2.0`, turning angle `theta = +-10 deg`:
//!
//! * **Compression ramp (`+10 deg`)**:
//!   `tan(theta) = 2 cot(beta) (M_1^2 sin^2(beta) - 1) / (M_1^2 (gamma + cos(2 beta)) + 2)`
//!   yields weak-shock wave angle `beta = 39.3139 deg`, normal Mach `M_{n1} = M_1 sin(beta) = 1.2671`,
//!   pressure ratio `p_2 / p_1 = 1 + 2 gamma/(gamma+1) (M_{n1}^2 - 1) = 1.7066`,
//!   and post-shock Mach number `M_2 = M_{n2} / sin(beta - theta) = 1.6405`.
//! * **Expansion corner (`-10 deg`)**:
//!   `nu(M_2) = nu(M_1) + 10 deg` (`nu(2.0) = 26.3798 deg`, `nu(M_2) = 36.3798 deg`)
//!   yields `M_2 = 2.3849` and isentropic pressure ratio `p_2 / p_1 = 0.5480`.
//!
//! Setup: a planar 2D Cartesian slab (`z in [-0.005, +0.005] m`, parallel `Bc::Wedge` side planes so
//! z-pressures cancel identically with zero `1/r` axisymmetric curvature) over `x in [0, 1.0] m`,
//! `y in [y_wall(x), 0.70] m`, with `y_wall(x) = 0` for `x <= 0.20 m` and slope `tan(+-10 deg)` for
//! `x > 0.20 m`. Left boundary is `Bc::Far` at uniform supersonic air `(M_1 = 2.0, p_1 = 1 bar,
//! T_1 = 280 K, gamma = 1.400)`, bottom boundary is inviscid slip `Bc::Wall`, and top/right
//! boundaries are supersonic `Bc::Outlet` (`amb.push = false`). Marched to steady state with SSP-RK2
//! (`CFL = 0.45`) on `80 x 48` cells.
//!
//! Tolerance: 2 % on `p_2 / p_1`, `M_2`, oblique shock angle `beta`, and isentropic total-pressure
//! preservation across the Prandtl–Meyer fan (second-order FV discretization + slight shock smearing
//! over 2–3 cells + air `gamma(T)` variation of ~0.1 % between 240 K and 330 K).

use omp::gas::nozzle_fv::grid::{BND, Bc, Grid, IDX, NBR, V3, add, cross, dot, norm, scale, sub};
use omp::gas::nozzle_fv::solver::{Acc, Ambient, Inflow, Solver};
use omp::gas::thermo;

const GAMMA: f64 = 1.4;
const M1: f64 = 2.0;
const THETA_DEG: f64 = 10.0;

/// Weak-shock oblique wave angle `beta` [rad], `p2/p1`, and `M2` for `(M1, theta_rad, gamma)`.
fn exact_oblique_shock(m1: f64, theta_rad: f64, gamma: f64) -> (f64, f64, f64) {
    let mut lo = (1.0 / m1).asin() + 1e-6;
    let mut hi = 65.0_f64.to_radians();
    for _ in 0..100 {
        let b = 0.5 * (lo + hi);
        let f = 2.0 / b.tan() * (m1 * m1 * b.sin().powi(2) - 1.0)
            / (m1 * m1 * (gamma + (2.0 * b).cos()) + 2.0)
            - theta_rad.tan();
        if f < 0.0 {
            lo = b;
        } else {
            hi = b;
        }
    }
    let beta = 0.5 * (lo + hi);
    let mn1 = m1 * beta.sin();
    let p2_p1 = 1.0 + 2.0 * gamma / (gamma + 1.0) * (mn1 * mn1 - 1.0);
    let mn2 = ((1.0 + 0.5 * (gamma - 1.0) * mn1 * mn1) / (gamma * mn1 * mn1 - 0.5 * (gamma - 1.0))).sqrt();
    let m2 = mn2 / (beta - theta_rad).sin();
    (beta, p2_p1, m2)
}

/// Prandtl–Meyer function `nu(M)` [rad].
fn prandtl_meyer_nu(m: f64, gamma: f64) -> f64 {
    let a = ((gamma + 1.0) / (gamma - 1.0)).sqrt();
    let m2m1 = (m * m - 1.0).max(0.0);
    a * (m2m1 / (a * a)).sqrt().atan() - m2m1.sqrt().atan()
}

/// Post-expansion `(M2, p2/p1)` for supersonic turning through `theta_rad > 0`.
fn exact_prandtl_meyer(m1: f64, theta_rad: f64, gamma: f64) -> (f64, f64) {
    let target = prandtl_meyer_nu(m1, gamma) + theta_rad;
    let (mut lo, mut hi) = (m1, 15.0);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if prandtl_meyer_nu(mid, gamma) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let m2 = 0.5 * (lo + hi);
    let p2_p1 = ((1.0 + 0.5 * (gamma - 1.0) * m1 * m1) / (1.0 + 0.5 * (gamma - 1.0) * m2 * m2))
        .powf(gamma / (gamma - 1.0));
    (m2, p2_p1)
}

struct PolyFace {
    a: V3,
    c0: V3,
    cen: V3,
    pts: Vec<V3>,
}

fn make_poly(pts: Vec<V3>, orient_dir: V3) -> PolyFace {
    let n = pts.len() as f64;
    let c0 = scale(pts.iter().fold([0.0; 3], |s, p| add(s, *p)), 1.0 / n);
    let (mut a, mut cw, mut wsum) = ([0.0; 3], [0.0; 3], 0.0);
    for k in 0..pts.len() {
        let (p, q) = (pts[k], pts[(k + 1) % pts.len()]);
        let t = scale(cross(sub(p, c0), sub(q, c0)), 0.5);
        a = add(a, t);
        let w = norm(t);
        cw = add(cw, scale(add(add(c0, p), q), w / 3.0));
        wsum += w;
    }
    let cen = if wsum > 0.0 { scale(cw, 1.0 / wsum) } else { c0 };
    let mut pf = PolyFace { a, c0, cen, pts };
    if dot(pf.a, orient_dir) < 0.0 {
        pf.pts.reverse();
        pf.a = scale(pf.a, -1.0);
    }
    pf
}

fn face_tets(pl: &PolyFace, p0: V3) -> (f64, V3) {
    let (mut v, mut m) = (0.0, [0.0; 3]);
    for k in 0..pl.pts.len() {
        let (p, q) = (pl.pts[k], pl.pts[(k + 1) % pl.pts.len()]);
        let vt = dot(sub(pl.c0, p0), cross(sub(p, p0), sub(q, p0))) / 6.0;
        v += vt;
        m = add(m, scale(add(add(p0, pl.c0), add(p, q)), 0.25 * vt));
    }
    (v, m)
}

/// Builds a 2D planar Cartesian structured slab `Grid` (`ni x nj` cells in `x-y`, extruded by `dz`
/// in `z` with parallel `Bc::Wedge` planes so all z-pressures cancel identically).
/// Bottom wall follows `y_bot(x)`; top boundary sits at `y_top`.
fn build_planar_ramp_grid(
    ni: usize,
    nj: usize,
    x_len: f64,
    y_top: f64,
    x_turn: f64,
    turn_deg: f64,
) -> Grid {
    let dz = 0.01;
    let slope = turn_deg.to_radians().tan();
    let y_bot = |x: f64| if x <= x_turn { 0.0 } else { (x - x_turn) * slope };
    let xs: Vec<f64> = (0..=ni).map(|i| x_len * i as f64 / ni as f64).collect();
    let eta: Vec<f64> = (0..=nj).map(|j| j as f64 / nj as f64).collect();
    let vert = |i: usize, j: usize, z: f64| -> V3 {
        let x = xs[i];
        let yb = y_bot(x);
        let y = yb + eta[j] * (y_top - yb);
        [x, y, z]
    };

    let nc = ni * nj;
    let cell = |i: usize, j: usize| -> u32 { (i * nj + j) as u32 };
    let mut p0s = vec![[0.0; 3]; nc];
    for i in 0..ni {
        for j in 0..nj {
            let a = vert(i, j, 0.0);
            let b = vert(i + 1, j, 0.0);
            let c = vert(i + 1, j + 1, 0.0);
            let d = vert(i, j + 1, 0.0);
            p0s[cell(i, j) as usize] = scale(add(add(a, b), add(c, d)), 0.25);
        }
    }

    let mut g = Grid {
        wedge: true,
        dtheta: 0.0,
        ni,
        nj,
        ni_ext: 0,
        nj_ext: 0,
        nth: vec![1; nj],
        ring_off: (0..=nj).collect(),
        slab_off: (0..=ni).map(|i| i * nj).collect(),
        xs: xs.clone(),
        rw: xs.iter().map(|_| y_top).collect(),
        eta: eta.clone(),
        nc,
        vol: vec![0.0; nc],
        cen: vec![[0.0; 3]; nc],
        h: vec![0.0; nc],
        f_own: vec![],
        f_nb: vec![],
        f_a: vec![],
        f_c: vec![],
        station: vec![vec![]; ni + 1],
        b_own: vec![],
        b_kind: vec![],
        b_a: vec![],
        b_c: vec![],
        cf_ptr: vec![],
        cf: vec![],
        lsq: vec![],
        lsq_wall: vec![],
        lsq_wptr: vec![],
        lsq_wwd: vec![],
        lsq_wn: vec![],
        inv_vol: vec![],
        f_area: vec![],
        f_n: vec![],
        f_do: vec![],
        f_dn: vec![],
        b_area: vec![],
        b_n: vec![],
        b_do: vec![],
        lsq_ptr: vec![],
        lsq_nb: vec![],
        lsq_wd: vec![],
        lsq_df: vec![],
        lsq_bptr: vec![],
        lsq_bdf: vec![],
        cell_ring: (0..nc as u32).collect(),
        n_rings: nc,
        ring_edges: vec![],
    };

    let mut mom = vec![[0.0; 3]; nc];
    let mut asum = vec![0.0; nc];
    let mut cell_faces: Vec<Vec<u32>> = vec![vec![]; nc];

    let mut add_face = |g: &mut Grid, pl: PolyFace, own: u32, nb: Option<u32>, bc: Option<Bc>| {
        let (v, m) = face_tets(&pl, p0s[own as usize]);
        g.vol[own as usize] += v;
        mom[own as usize] = add(mom[own as usize], m);
        let an = norm(pl.a);
        if bc != Some(Bc::Wedge) {
            asum[own as usize] += an;
        }
        match (nb, bc) {
            (Some(nb), _) => {
                let (v2, m2) = face_tets(&pl, p0s[nb as usize]);
                g.vol[nb as usize] -= v2;
                mom[nb as usize] = sub(mom[nb as usize], m2);
                asum[nb as usize] += an;
                let f = g.f_own.len() as u32;
                g.f_own.push(own);
                g.f_nb.push(nb);
                g.f_a.push(pl.a);
                g.f_c.push(pl.cen);
                cell_faces[own as usize].push(f);
                cell_faces[nb as usize].push(f | NBR);
            }
            (None, Some(bc)) => {
                let f = g.b_own.len() as u32;
                g.b_own.push(own);
                g.b_kind.push(bc);
                g.b_a.push(pl.a);
                g.b_c.push(pl.cen);
                cell_faces[own as usize].push(f | BND);
            }
            _ => unreachable!(),
        }
    };

    let (zm, zp) = (-0.5 * dz, 0.5 * dz);
    for i in 0..ni {
        for j in 0..nj {
            let me = cell(i, j);
            // West face (i): supersonic Far inflow at i == 0, interior face otherwise
            if i == 0 {
                let pl = make_poly(
                    vec![vert(0, j, zm), vert(0, j + 1, zm), vert(0, j + 1, zp), vert(0, j, zp)],
                    [-1.0, 0.0, 0.0],
                );
                add_face(&mut g, pl, me, None, Some(Bc::Far));
            } else {
                let pl = make_poly(
                    vec![vert(i, j, zm), vert(i, j + 1, zm), vert(i, j + 1, zp), vert(i, j, zp)],
                    [1.0, 0.0, 0.0],
                );
                add_face(&mut g, pl, cell(i - 1, j), Some(me), None);
            }
            // East boundary face (i == ni - 1): supersonic Outlet
            if i == ni - 1 {
                let pl = make_poly(
                    vec![vert(ni, j, zm), vert(ni, j + 1, zm), vert(ni, j + 1, zp), vert(ni, j, zp)],
                    [1.0, 0.0, 0.0],
                );
                add_face(&mut g, pl, me, None, Some(Bc::Outlet));
            }
            // South face (j == 0): inviscid slip Wall (ramp/expansion contour)
            if j == 0 {
                let pl = make_poly(
                    vec![vert(i, 0, zm), vert(i + 1, 0, zm), vert(i + 1, 0, zp), vert(i, 0, zp)],
                    [0.0, -1.0, 0.0],
                );
                add_face(&mut g, pl, me, None, Some(Bc::Wall));
            }
            // North face (j + 1): interior or supersonic Outlet at top
            if j + 1 == nj {
                let pl = make_poly(
                    vec![vert(i, nj, zm), vert(i + 1, nj, zm), vert(i + 1, nj, zp), vert(i, nj, zp)],
                    [0.0, 1.0, 0.0],
                );
                add_face(&mut g, pl, me, None, Some(Bc::Outlet));
            } else {
                let pl = make_poly(
                    vec![vert(i, j + 1, zm), vert(i + 1, j + 1, zm), vert(i + 1, j + 1, zp), vert(i, j + 1, zp)],
                    [0.0, 1.0, 0.0],
                );
                add_face(&mut g, pl, me, Some(cell(i, j + 1)), None);
            }
            // Parallel z-slab side faces: Bc::Wedge (pure pressure, exact 2D planar Cartesian)
            for (z, sgn) in [(zm, -1.0), (zp, 1.0)] {
                let pl = make_poly(
                    vec![vert(i, j, z), vert(i + 1, j, z), vert(i + 1, j + 1, z), vert(i, j + 1, z)],
                    [0.0, 0.0, sgn],
                );
                add_face(&mut g, pl, me, None, Some(Bc::Wedge));
            }
        }
    }

    for c in 0..nc {
        g.cen[c] = scale(mom[c], 1.0 / g.vol[c]);
        g.h[c] = 2.0 * g.vol[c] / asum[c].max(1e-300);
    }
    g.cf_ptr = vec![0];
    for fl in &cell_faces {
        g.cf.extend_from_slice(fl);
        g.cf_ptr.push(g.cf.len() as u32);
    }
    g.inv_vol = g.vol.iter().map(|&v| 1.0 / v).collect();

    let nf = g.f_own.len();
    for f in 0..nf {
        let a = norm(g.f_a[f]);
        g.f_area.push(a);
        g.f_n.push(if a > 0.0 { scale(g.f_a[f], 1.0 / a) } else { [1.0, 0.0, 0.0] });
        g.f_do.push(sub(g.f_c[f], g.cen[g.f_own[f] as usize]));
        g.f_dn.push(sub(g.f_c[f], g.cen[g.f_nb[f] as usize]));
        let (ra, rb) = (g.f_own[f], g.f_nb[f]);
        g.ring_edges.push(if ra < rb { (ra, rb) } else { (rb, ra) });
    }
    g.ring_edges.sort_unstable();
    g.ring_edges.dedup();

    let nb = g.b_own.len();
    for b in 0..nb {
        let a = norm(g.b_a[b]);
        g.b_area.push(a);
        g.b_n.push(if a > 0.0 { scale(g.b_a[b], 1.0 / a) } else { [1.0, 0.0, 0.0] });
        g.b_do.push(sub(g.b_c[b], g.cen[g.b_own[b] as usize]));
    }

    // 2D in-plane least-squares gradient operators (identical to Grid::new wedge path)
    g.lsq_ptr.push(0);
    g.lsq_bptr.push(0);
    g.lsq_wptr.push(0);
    for c in 0..nc {
        let mut m = [0.0; 6];
        let faces = &g.cf[g.cf_ptr[c] as usize..g.cf_ptr[c + 1] as usize];
        for &e in faces {
            if e & BND != 0 {
                continue;
            }
            let f = (e & IDX) as usize;
            let o = if e & NBR != 0 { g.f_own[f] } else { g.f_nb[f] } as usize;
            let d = sub(g.cen[o], g.cen[c]);
            let w = 1.0 / dot(d, d).max(1e-300);
            m[0] += w * d[0] * d[0];
            m[1] += w * d[0] * d[1];
            m[3] += w * d[1] * d[1];
            g.lsq_nb.push(o as u32);
            g.lsq_wd.push(scale(d, w));
            g.lsq_df.push(sub(g.f_c[f], g.cen[c]));
        }
        g.lsq_ptr.push(g.lsq_nb.len() as u32);
        let mut mw = m;
        for &e in faces {
            if e & BND == 0 {
                continue;
            }
            let f = (e & IDX) as usize;
            if matches!(g.b_kind[f], Bc::Wall | Bc::Base) {
                let nn = g.b_n[f];
                let dn = dot(g.b_do[f], nn);
                if dn > 1e-30 {
                    mw[0] += nn[0] * nn[0];
                    mw[1] += nn[0] * nn[1];
                    mw[3] += nn[1] * nn[1];
                    g.lsq_wwd.push(scale(nn, 0.5 / dn));
                    g.lsq_wn.push(nn);
                }
            }
            if g.b_kind[f] != Bc::Wedge {
                g.lsq_bdf.push(sub(g.b_c[f], g.cen[c]));
            }
        }
        g.lsq_bptr.push(g.lsq_bdf.len() as u32);
        g.lsq_wptr.push(g.lsq_wwd.len() as u32);
        let invert2 = |mat: [f64; 6]| -> [f64; 6] {
            let det = mat[0] * mat[3] - mat[1] * mat[1];
            if det.abs() < 1e-30 {
                [0.0; 6]
            } else {
                [mat[3] / det, -mat[1] / det, 0.0, mat[0] / det, 0.0, 0.0]
            }
        };
        g.lsq.push(invert2(m));
        g.lsq_wall.push(invert2(mw));
    }
    g
}

fn solve_supersonic_turn(turn_deg: f64) -> (Solver, f64, f64) {
    let mech_full = thermo::load("gri30.yaml", "").expect("gri30.yaml");
    let y_full = mech_full.y_of_x("O2:1, N2:3.76").expect("air");
    let keep: Vec<usize> = y_full.iter().enumerate().filter_map(|(k, &v)| (v > 0.0).then_some(k)).collect();
    let mech = mech_full.subset(&keep);
    let y: Vec<f64> = keep.iter().map(|&k| y_full[k]).collect();
    let mix = mech.mix(&y);

    let (p1, t1) = (1.0e5, 280.0);
    let c1 = mix.sound(t1);
    let u1 = M1 * c1;

    let (ni, nj) = (80usize, 48usize);
    let (x_len, y_top, x_turn) = (1.0, 0.70, 0.20);
    let grid = build_planar_ramp_grid(ni, nj, x_len, y_top, x_turn, turn_deg);
    let mut s = Solver::new(grid, mech.clone(), p1, t1, &y, 0.45, 0.20);
    for c in 0..s.g.nc {
        s.set_cell(c, p1, t1, [u1, 0.0, 0.0], &y);
    }
    let _ = s.prim();

    let inflow = Inflow::new(&mech, p1, t1, &y);
    let amb = Ambient { p: p1, t: t1, y: y.clone(), asym: 0.0, dir: [0.0, 1.0, 0.0], push: false, vel: [u1, 0.0, 0.0] };
    let mut acc = Acc::default();

    // March 3.5 domain flow-through times (x_len / u1 ~ 1.5 ms => t_end ~ 5.2 ms) to reach steady state.
    let t_target = 3.5 * x_len / u1;
    let mut t = 0.0;
    while t < t_target {
        let dt = s.dt_cfl().min(t_target - t);
        s.step(dt, &inflow, &amb, &mut acc).expect("FV step failed");
        t += dt;
    }
    (s, p1, mix.gamma(t1))
}

#[test]
fn oblique_shock_compression_ramp_m2_10deg() {
    let (beta_ref, p2_p1_ref, m2_ref) = exact_oblique_shock(M1, THETA_DEG.to_radians(), GAMMA);
    assert!((beta_ref.to_degrees() - 39.3139).abs() < 0.01, "beta = {:.4} deg", beta_ref.to_degrees());
    assert!((p2_p1_ref - 1.7066).abs() < 5e-4, "p2/p1 = {p2_p1_ref:.5}");
    assert!((m2_ref - 1.6405).abs() < 5e-4, "M2 = {m2_ref:.5}");

    let (s, p1, _g) = solve_supersonic_turn(THETA_DEG);
    let (ni, nj) = (s.g.ni, s.g.nj);

    // Sample post-shock uniform wedge region near the ramp wall (i in 65%..85% of x_len, j = 2..5).
    let (mut p_sum, mut m_sum, mut ang_sum, mut cnt) = (0.0, 0.0, 0.0, 0usize);
    for i in (ni * 65 / 100)..(ni * 85 / 100) {
        for j in 2..6 {
            let c = i * nj + j;
            p_sum += s.p[c];
            let spd = norm(s.vel[c]);
            m_sum += spd / s.c[c];
            ang_sum += s.vel[c][1].atan2(s.vel[c][0]).to_degrees();
            cnt += 1;
        }
    }
    let p2_p1 = (p_sum / cnt as f64) / p1;
    let m2 = m_sum / cnt as f64;
    let flow_ang = ang_sum / cnt as f64;

    assert!(
        ((p2_p1 - p2_p1_ref) / p2_p1_ref).abs() < 0.02,
        "oblique shock p2/p1 = {p2_p1:.4} vs exact {p2_p1_ref:.4}"
    );
    assert!(
        ((m2 - m2_ref) / m2_ref).abs() < 0.02,
        "oblique shock M2 = {m2:.4} vs exact {m2_ref:.4}"
    );
    assert!(
        (flow_ang - THETA_DEG).abs() < 0.4,
        "post-shock flow turning angle = {flow_ang:.3} deg vs {THETA_DEG:.1} deg"
    );

    // Extract oblique shock wave angle beta from midpoint pressure rise (p_mid = 0.5*(p1 + p2))
    // across two downstream axial stations x_a ~ 0.55 m and x_b ~ 0.85 m.
    let p_mid = p1 * 0.5 * (1.0 + p2_p1_ref);
    let shock_y_at = |i: usize| -> (f64, f64) {
        for j in 0..(nj - 1) {
            let c0 = i * nj + j;
            let c1 = i * nj + j + 1;
            if s.p[c0] >= p_mid && s.p[c1] < p_mid {
                let frac = (s.p[c0] - p_mid) / (s.p[c0] - s.p[c1]).max(1e-12);
                let x = s.g.cen[c0][0] + frac * (s.g.cen[c1][0] - s.g.cen[c0][0]);
                let y = s.g.cen[c0][1] + frac * (s.g.cen[c1][1] - s.g.cen[c0][1]);
                return (x, y);
            }
        }
        panic!("shock crossing not found at station i={i}");
    };
    let (xa, ya) = shock_y_at(ni * 55 / 100);
    let (xb, yb) = shock_y_at(ni * 85 / 100);
    let beta_num = (yb - ya).atan2(xb - xa).to_degrees();
    let beta_deg = beta_ref.to_degrees();
    assert!(
        ((beta_num - beta_deg) / beta_deg).abs() < 0.02,
        "oblique shock wave angle beta = {beta_num:.2} deg vs exact {beta_deg:.2} deg"
    );
}

#[test]
fn prandtl_meyer_expansion_corner_m2_neg10deg() {
    let (m2_ref, p2_p1_ref) = exact_prandtl_meyer(M1, THETA_DEG.to_radians(), GAMMA);
    assert!((m2_ref - 2.3849).abs() < 5e-4, "expansion M2 = {m2_ref:.5}");
    assert!((p2_p1_ref - 0.5480).abs() < 5e-4, "expansion p2/p1 = {p2_p1_ref:.5}");

    let (s, p1, g) = solve_supersonic_turn(-THETA_DEG);
    let (ni, nj) = (s.g.ni, s.g.nj);

    // Sample uniform expanded region downstream of the Prandtl-Meyer tail Mach wave (near wall, x in 70%..90%).
    let (mut p_sum, mut m_sum, mut ang_sum, mut cnt) = (0.0, 0.0, 0.0, 0usize);
    for i in (ni * 70 / 100)..(ni * 90 / 100) {
        for j in 2..6 {
            let c = i * nj + j;
            p_sum += s.p[c];
            let spd = norm(s.vel[c]);
            m_sum += spd / s.c[c];
            ang_sum += s.vel[c][1].atan2(s.vel[c][0]).to_degrees();
            cnt += 1;
        }
    }
    let p2_p1 = (p_sum / cnt as f64) / p1;
    let m2 = m_sum / cnt as f64;
    let flow_ang = ang_sum / cnt as f64;

    assert!(
        ((m2 - m2_ref) / m2_ref).abs() < 0.02,
        "Prandtl-Meyer M2 = {m2:.4} vs exact {m2_ref:.4}"
    );
    assert!(
        ((p2_p1 - p2_p1_ref) / p2_p1_ref).abs() < 0.02,
        "Prandtl-Meyer p2/p1 = {p2_p1:.4} vs exact {p2_p1_ref:.4}"
    );
    assert!(
        (flow_ang + THETA_DEG).abs() < 0.4,
        "expanded flow turning angle = {flow_ang:.3} deg vs -{THETA_DEG:.1} deg"
    );

    // Isentropic total-pressure conservation across the expansion fan: p02 / p01 == 1.
    let p0_ratio = p2_p1
        * ((1.0 + 0.5 * (g - 1.0) * m2 * m2) / (1.0 + 0.5 * (g - 1.0) * M1 * M1)).powf(g / (g - 1.0));
    assert!(
        (p0_ratio - 1.0).abs() < 0.02,
        "Prandtl-Meyer total pressure ratio p02/p01 = {p0_ratio:.4} (isentropic exact = 1.0)"
    );
}

//! Cross-solver compressible supersonic flow comparisons against Ansys Fluent 2026 R1,
//! Ansys CFX 2026 R1, and COMSOL Multiphysics 6.4:
//!
//! 1. **Oblique shock over a 15° compression ramp (`VMFL045`, M_1 = 2.5, θ = 15°)**:
//!    - Exact θ–β–M weak-shock solution (γ = 1.4): β = 36.94°, M_2 = 1.874.
//!    - Ansys Fluent: M_2 = 1.902; Ansys CFX: M_2 = 1.871.
//!    - Solved in OMP with the 2D finite-volume compressible Euler solver (`omp::gas::nozzle_fv`)
//!      on a large-radius locally planar axisymmetric ramp (`r_0 = 1.0 m`, ramp drop `0.04 m` so
//!      `dr/r_0 <= 4%`) at two grid resolutions (`48 x 16` and `96 x 24`).
//! 2. **Prandtl–Meyer expansion fan over a 15° corner (`VMFL051` / COMSOL `cfd.expansion_fan`,
//!    M_1 = 2.5, θ = 15°)**:
//!    - Exact Prandtl–Meyer solution (γ = 1.4): M_2 = 3.237.
//!    - Ansys Fluent: M_2 = 3.232; COMSOL 6.4: M_2 = 3.2348.
//!    - Solved in OMP with `omp::gas::nozzle_fv` on a locally planar 15° expansion wall at two
//!      grid resolutions (`48 x 16` and `96 x 24`).
//! 3. **Supersonic air ejector driving nozzle (COMSOL `cfd.supersonic_ejector`, gallery 43921)**:
//!    - Converging–diverging primary nozzle: `d_t = 8 mm`, `d_e = 12 mm`, `p_0 = 5 atm`,
//!      `T_0 = 300 K`, `p_b = 1 atm`.
//!    - COMSOL 6.4 primary nozzle mass flow: 0.057 kg/s (viscous turbulent nozzle); ideal isentropic
//!      choked nozzle flow: 0.0594 kg/s. Checked via OMP's `gas_nozzle` component.
//!
//! Reference provenance:
//! - Ansys Fluent / CFX 2026 R1:
//!   - VMFL045: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/fbu_vm/Hlp_VMFL045.html
//!   - VMFL051: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/fbu_vm/Hlp_VMFL051.html
//! - COMSOL Multiphysics 6.4:
//!   - Expansion fan: https://doc.comsol.com/6.4/doc/com.comsol.help.models.cfd.expansion_fan/models.cfd.expansion_fan.pdf
//!   - Supersonic ejector: https://doc.comsol.com/6.4/doc/com.comsol.help.models.cfd.supersonic_ejector/models.cfd.supersonic_ejector.pdf
//! - Date read: 2026-12-17.
//! - Published performance metrics: recorded in `data/compressible_flow.json` (informational only;
//!   never asserted on).

use crate::common::*;
use omp::gas::nozzle_fv::grid::{BND, Bc, Grid, IDX, NBR, V3, add, cross, dot, norm, scale, sub};
use omp::gas::nozzle_fv::solver::{Acc, Ambient, Inflow, Solver};
use omp::model::SteppingMode;
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct ObliqueRef {
    target_m2: f64,
    fluent_m2: f64,
    cfx_m2: f64,
}

#[derive(Deserialize)]
struct ExpansionRef {
    target_m2: f64,
    fluent_m2: f64,
    comsol_m2: f64,
}

#[derive(Deserialize)]
struct EjectorParams {
    d_throat_m: f64,
    d_exit_m: f64,
    p_primary_tot_pa: f64,
    t_primary_tot_k: f64,
    p_outlet_pa: f64,
}

#[derive(Deserialize)]
struct EjectorRef {
    parameters: EjectorParams,
    comsol_primary_mdot_kg_s: f64,
    ideal_choked_mdot_kg_s: f64,
}

#[derive(Deserialize)]
struct CompFlowCases {
    vmfl045_oblique_shock: ObliqueRef,
    vmfl051_comsol_expansion_fan: ExpansionRef,
    comsol_supersonic_ejector_driving_nozzle: EjectorRef,
}

#[derive(Deserialize)]
struct CompFlowDataset {
    cases: CompFlowCases,
}

fn load_dataset() -> CompFlowDataset {
    serde_json::from_str(include_str!("data/compressible_flow.json"))
        .expect("parse data/compressible_flow.json")
}

/// Independent Prandtl–Meyer function ν(M, γ) [rad].
fn prandtl_meyer_nu(m: f64, g: f64) -> f64 {
    let a = ((g + 1.0) / (g - 1.0)).sqrt();
    let b = ((m * m - 1.0).max(0.0)).sqrt();
    a * (b / a).atan() - b.atan()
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

/// Builds a 2D planar Cartesian slab `Grid` (`ni x nj` cells in `x-y`, extruded in `z` with
/// parallel `Bc::Wedge` planes so z-pressures cancel identically). Left boundary is supersonic
/// `Bc::Far`, bottom wall turns by `turn_deg` (+ compression, - expansion) at `x_turn`, and
/// top/right boundaries are supersonic `Bc::Outlet`.
fn build_planar_ramp_grid(ni: usize, nj: usize, x_len: f64, y_top: f64, x_turn: f64, turn_deg: f64) -> Grid {
    let dz = 0.01;
    let slope = turn_deg.to_radians().tan();
    let y_bot = |x: f64| if x <= x_turn { 0.0 } else { (x - x_turn) * slope };
    let xs: Vec<f64> = (0..=ni).map(|i| x_len * i as f64 / ni as f64).collect();
    let eta: Vec<f64> = (0..=nj).map(|j| j as f64 / nj as f64).collect();
    let vert = |i: usize, j: usize, z: f64| -> V3 {
        let x = xs[i];
        let yb = y_bot(x);
        [x, yb + eta[j] * (y_top - yb), z]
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
            if i == ni - 1 {
                let pl = make_poly(
                    vec![vert(ni, j, zm), vert(ni, j + 1, zm), vert(ni, j + 1, zp), vert(ni, j, zp)],
                    [1.0, 0.0, 0.0],
                );
                add_face(&mut g, pl, me, None, Some(Bc::Outlet));
            }
            if j == 0 {
                let pl = make_poly(
                    vec![vert(i, 0, zm), vert(i + 1, 0, zm), vert(i + 1, 0, zp), vert(i, 0, zp)],
                    [0.0, -1.0, 0.0],
                );
                add_face(&mut g, pl, me, None, Some(Bc::Wall));
            }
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
    for f in 0..g.f_own.len() {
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
    for b in 0..g.b_own.len() {
        let a = norm(g.b_a[b]);
        g.b_area.push(a);
        g.b_n.push(if a > 0.0 { scale(g.b_a[b], 1.0 / a) } else { [1.0, 0.0, 0.0] });
        g.b_do.push(sub(g.b_c[b], g.cen[g.b_own[b] as usize]));
    }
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

/// Solves a 2D planar supersonic 15° ramp (sign = -1 for compression / oblique shock,
/// sign = +1 for expansion fan) with `omp::gas::nozzle_fv::Solver` at M_1 = 2.5 and returns the
/// steady near-wall Mach number downstream of the corner.
fn run_supersonic_corner(sign: f64, ni: usize, nj: usize) -> f64 {
    let mech_full = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let y_full = mech_full.y_of_x("O2:1, N2:3.76").unwrap();
    let keep: Vec<usize> = y_full.iter().enumerate().filter_map(|(k, &v)| (v > 0.0).then_some(k)).collect();
    let mech = mech_full.subset(&keep);
    let y_air: Vec<f64> = keep.iter().map(|&k| y_full[k]).collect();
    let mix = mech.mix(&y_air);

    // Static inflow at T1 = 300 K keeps both post-shock (~420 K) and post-expansion (~217 K)
    // temperatures inside the NASA7 validity range [200, 3500] K where gamma = 1.400.
    let (m1, p1, t1) = (2.5, 1.0e5, 300.0);
    let c1 = mix.sound(t1);
    let u1 = m1 * c1;
    let turn_deg = -sign * 15.0; // sign = -1 -> +15 deg compression; sign = +1 -> -15 deg expansion

    let (x_len, y_top, x_turn) = (1.0, 0.85, 0.20);
    let grid = build_planar_ramp_grid(ni, nj, x_len, y_top, x_turn, turn_deg);
    let mut solver = Solver::new(grid, mech.clone(), p1, t1, &y_air, 0.45, 0.20);
    for c in 0..solver.g.nc {
        solver.set_cell(c, p1, t1, [u1, 0.0, 0.0], &y_air);
    }
    assert_eq!(solver.prim(), 0);

    let inflow = Inflow::new(&mech, p1, t1, &y_air);
    let amb = Ambient { p: p1, t: t1, y: y_air.clone(), asym: 0.0, dir: [0.0, 1.0, 0.0], push: false, vel: [u1, 0.0, 0.0] };

    // March 3.5 domain flow-through times to steady state.
    let t_end = 3.5 * x_len / u1;
    let mut t = 0.0;
    let mut acc = Acc::default();
    while t < t_end {
        let dt = solver.dt_cfl().min(t_end - t);
        solver.step(dt, &inflow, &amb, &mut acc).unwrap();
        t += dt;
    }

    // Sample uniform post-wave region near the ramp wall (i in 65%..85% of x_len, j = 2..6).
    let mut sum_m = 0.0;
    let mut count = 0usize;
    let j_hi = (nj / 6).clamp(3, 6).min(nj);
    for i in (ni * 65 / 100)..(ni * 85 / 100) {
        for j in 2..j_hi {
            let c = i * nj + j;
            let v = solver.vel[c];
            let speed = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            sum_m += speed / solver.c[c];
            count += 1;
        }
    }
    assert!(count > 0, "no post-corner near-wall cells found");
    sum_m / count as f64
}

#[test]
fn oblique_shock_and_prandtl_meyer_expansion_agree_with_fluent_cfx_comsol() {
    let data = load_dataset();
    let ob = &data.cases.vmfl045_oblique_shock;
    let ex = &data.cases.vmfl051_comsol_expansion_fan;

    // Independent analytic Prandtl-Meyer verification (gamma = 1.4, M1 = 2.5, theta = 15 deg):
    let nu2_target = prandtl_meyer_nu(2.5, 1.4) + 15.0_f64.to_radians();
    let (mut lo, mut hi) = (2.5_f64, 5.0_f64);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if prandtl_meyer_nu(mid, 1.4) < nu2_target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let m2_pm_exact = 0.5 * (lo + hi);
    assert!((m2_pm_exact - ex.target_m2).abs() < 0.001, "Prandtl-Meyer analytic check: {m2_pm_exact:.4}");

    // --- 1. VMFL045 oblique shock (M1 = 2.5, 15 deg compression) ---
    let m2_ob_c = run_supersonic_corner(-1.0, 48, 24);
    let m2_ob_f = run_supersonic_corner(-1.0, 80, 40);
    println!(
        "VMFL045 oblique shock M2: coarse={m2_ob_c:.4} fine={m2_ob_f:.4} \
         (Fluent {:.3}, CFX {:.3}, exact {:.3}; err vs exact {:.2}%)",
        ob.fluent_m2,
        ob.cfx_m2,
        ob.target_m2,
        100.0 * rel(m2_ob_f, ob.target_m2)
    );
    measure("m2_oblique_vs_exact", m2_ob_f, ob.target_m2);
    measure("m2_oblique_vs_fluent", m2_ob_f, ob.fluent_m2);
    measure("m2_oblique_vs_cfx", m2_ob_f, ob.cfx_m2);
    measure("m2_oblique_coarse_vs_fine", m2_ob_c, m2_ob_f);
    // Observed on the 80x40 grid: +0.08 % against the exact value (the HLLC shock smearing over 2-3 cells leaves the
    // downstream Mach number almost unchanged), +0.24 % against CFX and -1.39 % against Fluent (which itself sits 1.5 %
    // off the exact value), and 0.02 % between the 48x24 and 80x40 grids. Limits 0.15 %, 0.4 %, 2.1 % and 0.05 %.
    assert!(rel(m2_ob_f, ob.target_m2) < 0.0015);
    assert!(rel(m2_ob_f, ob.cfx_m2) < 0.004);
    assert!(rel(m2_ob_f, ob.fluent_m2) < 0.021);
    assert!(rel(m2_ob_f, m2_ob_c) < 0.0005);

    // --- 2. VMFL051 / COMSOL cfd.expansion_fan (M1 = 2.5, 15 deg expansion) ---
    let m2_ex_c = run_supersonic_corner(1.0, 48, 24);
    let m2_ex_f = run_supersonic_corner(1.0, 80, 40);
    println!(
        "VMFL051 / COMSOL expansion fan M2: coarse={m2_ex_c:.4} fine={m2_ex_f:.4} \
         (Fluent {:.3}, COMSOL {:.4}, exact {:.3}; err vs exact {:.2}%)",
        ex.fluent_m2,
        ex.comsol_m2,
        ex.target_m2,
        100.0 * rel(m2_ex_f, ex.target_m2)
    );
    measure("m2_expansion_vs_exact", m2_ex_f, ex.target_m2);
    measure("m2_expansion_vs_comsol", m2_ex_f, ex.comsol_m2);
    measure("m2_expansion_vs_fluent", m2_ex_f, ex.fluent_m2);
    measure("m2_expansion_coarse_vs_fine", m2_ex_c, m2_ex_f);
    // Expansion fan on the 80x40 grid: observed -0.67 % against the exact Prandtl-Meyer value, -0.60 % (COMSOL), -0.52 %
    // (Fluent) and 1.39 % between the grids (the fan is smeared over a few cells). Limits 1.2 %, 1.1 %, 1.0 % and 2.5 %.
    assert!(rel(m2_ex_f, ex.target_m2) < 0.012);
    assert!(rel(m2_ex_f, ex.comsol_m2) < 0.011);
    assert!(rel(m2_ex_f, ex.fluent_m2) < 0.010);
    assert!(rel(m2_ex_f, m2_ex_c) < 0.025);
}

#[test]
fn comsol_supersonic_ejector_driving_nozzle_choked_mass_flow() {
    let data = load_dataset();
    let ej = &data.cases.comsol_supersonic_ejector_driving_nozzle;
    let ep = &ej.parameters;

    let a_t = 0.25 * PI * ep.d_throat_m * ep.d_throat_m;
    let a_e = 0.25 * PI * ep.d_exit_m * ep.d_exit_m;

    let mut bld = B::new("COMSOL supersonic ejector primary nozzle", "");
    let sup = bld.add(
        "gas_ambient",
        "PrimaryInlet",
        80.0,
        100.0,
        &[
            ("p", f(FnSpec::Const { v: ep.p_primary_tot_pa })),
            ("T", f(FnSpec::Const { v: ep.t_primary_tot_k })),
        ],
    );
    let noz = bld.add(
        "gas_nozzle",
        "DrivingNozzle",
        260.0,
        100.0,
        &[("a_t", n(a_t)), ("a_e", n(a_e)), ("cd", n(1.0))],
    );
    let out = bld.add(
        "gas_ambient",
        "MixingChamber",
        440.0,
        100.0,
        &[
            ("p", f(FnSpec::Const { v: ep.p_outlet_pa })),
            ("T", f(FnSpec::Const { v: ep.t_primary_tot_k })),
        ],
    );
    bld.con(sup, "node", noz, "in");
    bld.con(noz, "out", out, "node");
    let s = &mut bld.p.study;
    s.kind = StudyKind::Transient;
    s.substeps.mode = SteppingMode::Fixed;
    s.gravity = [0.0; 3];
    s.t_end = 0.02;
    s.dt = 1e-3;
    s.out_dt = 1e-3;

    let r = run(&bld.p, 0);
    let mdot = last(&r, "DrivingNozzle", "mass flow");
    let m_exit = last(&r, "DrivingNozzle", "exit Mach number");
    println!(
        "COMSOL supersonic ejector primary nozzle: OMP mdot={mdot:.5} kg/s \
         (ideal {:.4} kg/s, err {:.2}%; COMSOL viscous {:.3} kg/s, diff {:.2}%), M_exit={m_exit:.3}",
        ej.ideal_choked_mdot_kg_s,
        100.0 * rel(mdot, ej.ideal_choked_mdot_kg_s),
        ej.comsol_primary_mdot_kg_s,
        100.0 * rel(mdot, ej.comsol_primary_mdot_kg_s),
    );
    // Exit Mach of the isentropic area ratio A_e/A_t = 2.25 at gamma = 1.4 (bisection on the area-Mach relation).
    let m_exit_exact = {
        let ar = |m: f64| (1.0 / m) * ((2.0 / 2.4) * (1.0 + 0.2 * m * m)).powf(3.0);
        let (mut lo, mut hi) = (1.0_f64, 5.0_f64);
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            if ar(mid) < (a_e / a_t) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };
    measure("ejector_mdot_vs_ideal", mdot, ej.ideal_choked_mdot_kg_s);
    measure("ejector_mdot_vs_comsol", mdot, ej.comsol_primary_mdot_kg_s);
    measure("ejector_exit_mach", m_exit, m_exit_exact);
    // Ideal choked mass flow: observed -0.18 %, limit 0.4 %. COMSOL's viscous nozzle passes ~4 % less (boundary-layer
    // displacement thickness in the 8 mm throat); observed +4.0 % above it, limit 6 % (1.5x).
    assert!(rel(mdot, ej.ideal_choked_mdot_kg_s) < 0.004);
    assert!(rel(mdot, ej.comsol_primary_mdot_kg_s) < 0.06);
    // Area ratio (12/8)^2 = 2.25 -> supersonic exit Mach 2.328 (gamma = 1.4). Observed -0.03 %; limit 0.1 % (the
    // isentropic expansion cools the gas from 300 K to about 144 K, so a temperature-dependent gamma would show here).
    assert!(
        rel(m_exit, m_exit_exact) < 0.001,
        "supersonic exit Mach {m_exit:.3} vs isentropic area-ratio value {m_exit_exact:.3}"
    );
    assert!(m_exit > 2.2 && m_exit < 2.45, "expected supersonic exit Mach ~2.33, got {m_exit:.3}");
}

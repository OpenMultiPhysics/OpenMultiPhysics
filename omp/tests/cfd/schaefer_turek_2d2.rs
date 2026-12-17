//! Schäfer–Turek DFG Benchmark 2D-2: unsteady laminar vortex shedding past a circular cylinder in
//! a 2D channel at Re = U_mean D / ν = 100 (Schäfer & Turek 1996, *Benchmark computations of
//! laminar flow around a cylinder*, Notes on Numerical Fluid Mechanics 52:547–566, Table 2;
//! high-order reference: John 2004, *Int. J. Numer. Methods Fluids* 44:777–797).
//!
//! Geometry & fluid:
//! * Channel height H = 0.41 m, cylinder D = 0.10 m (R = 0.05 m) centered 0.005 m below the
//!   channel midline (0.20 m from bottom wall, 0.21 m from top wall).
//! * ρ = 1.0 kg/m³, ν = 1e-3 m²/s, parabolic inflow with U_m = 1.5 m/s, U_mean = 1.0 m/s
//!   (Re = U_mean D / ν = 100).
//!
//! Reference benchmark intervals (Schäfer & Turek 1996):
//! * Maximum drag coefficient C_{D,max} ∈ [3.22, 3.24] (center 3.23)
//! * Maximum lift coefficient C_{L,max} ∈ [0.99, 1.01] (center 1.00)
//! * Strouhal number St = f D / U_mean ∈ [0.295, 0.305] (center 0.300)
//!
//! Discretization:
//! 1. `schaefer_turek_2d2_lbm`: `cfd_domain` (D2Q9, FP32, 164 fluid cells across H -> 40 cells/D,
//!    smooth IBM cylinder, 6 m upstream development length to reach parabolic Poiseuille profile
//!    before the cylinder, 2 m downstream wake, u_lat = 0.06, t_end = 10 s; gated by `require_lbm()`).
//!    Tolerance: 5 % around benchmark centers (3.23, 1.00, 0.300) for 40-cell/D LBM.
//! 2. `schaefer_turek_2d2_fvm`: unstructured finite-volume solver (`omp::pde::fvm::FlowSolver`,
//!    exact [0, 2.2] × [0, 0.41] channel with exact parabolic inlet and p = 0 pressure outlet,
//!    BDF2 PIMPLE, gated by `skip_if_slow`).

use crate::common::*;
use omp::model::SteppingMode;
use omp::pde::fvm::mesh::{CellShape, MeshBuilder, V3, graded};
use omp::pde::fvm::ops::{ConvScheme, GradScheme, TimeScheme};
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal};

const H: f64 = 0.41;
const L_BENCH: f64 = 2.2;
const D: f64 = 0.10;
const R: f64 = 0.05;
const CX: f64 = 0.20;
const CY: f64 = 0.20;
const RHO: f64 = 1.0;
const NU: f64 = 1e-3;
const U_MEAN: f64 = 1.0;

const CD_MAX_REF: f64 = 3.23;
const CL_MAX_REF: f64 = 1.00;
const ST_REF: f64 = 0.300;

#[test]
fn schaefer_turek_2d2_lbm() {
    if !crate::common::require_lbm() {
        return;
    }

    let cells_per_h = 164usize; // 40 cells/D (dx = 2.5 mm)
    let dx = H / cells_per_h as f64;
    let l_up = CX; // exact benchmark 0.20 m upstream of cylinder center
    let l_down = L_BENCH - CX; // 2.00 m downstream wake -> exact L = 2.20 m channel
    let lx = l_up + l_down;
    let nx = (lx / dx).round() as i64;
    let ly = (cells_per_h + 2) as f64 * dx; // 2 boundary wall rows -> exact H fluid interior
    let cx_dom = 0.5 * (l_down - l_up);

    let mut bld = B::new("Schaefer-Turek 2D-2 LBM", "");
    let dom = bld.add(
        "cfd_domain",
        "Channel",
        300.0,
        240.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(nx)),
            ("fluid", ch("Custom")),
            ("rho", n(RHO)),
            ("nu", n(NU)),
            ("gravity", b(false)),
            ("u_inf", f(FnSpec::Const { v: U_MEAN })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("init_flow", b(true)),
            ("bc_x", ch("Parabolic inlet / pressure outlet")),
            ("bc_y", ch("No-slip walls")),
            ("u_ref", n(1.5)),
            ("u_lat", n(0.06)),
            ("t_ramp", n(0.5)),
            ("frame_px", i(32)),
        ],
    );
    bld.set_geom(dom, rect_asset("Channel", [cx_dom, 0.0], [lx, ly], 0.0));

    let cyl = bld.add(
        "cfd_body",
        "Cylinder",
        120.0,
        100.0,
        &[
            ("source", ch("Geometry asset")),
            ("coupling", ch(omp::cfd::defs::COUPLINGS[0])),
            ("gravity", b(false)),
            ("loads", b(false)),
            ("a_ref", n(D)),
        ],
    );
    bld.set_geom(cyl, circle_asset("Cylinder", [0.0, -0.005], R));

    let p_up = bld.add("cfd_probe", "UpCenter", 480.0, 140.0, &[("pos", v3(-0.10, 0.0, 0.0))]);

    bld.con(cyl, "domain", dom, "objects");
    bld.con(p_up, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 10.0;
    p.study.dt = 0.01;
    p.study.out_dt = 0.01;
    p.study.substeps.mode = SteppingMode::Fixed;

    let r = run(&p, 0);
    let drag = channel(&r, "Cylinder", "drag");
    let lift = channel(&r, "Cylinder", "lift");

    // Measure over periodic limit cycle once vortex shedding settles (t >= 6.0 s)
    let k0 = r.time.iter().position(|t| *t >= 6.0).unwrap();
    let q_ref = 0.5 * RHO * U_MEAN * U_MEAN * D;

    let cd_max = drag[k0..].iter().cloned().fold(f64::NEG_INFINITY, f64::max) / q_ref;
    let cl_max = lift[k0..].iter().cloned().fold(f64::NEG_INFINITY, f64::max) / q_ref;
    let per = period(&r.time[k0..], &lift[k0..], r.time[k0]);
    let st = D / (per * U_MEAN);

    assert_rel_close(cd_max, CD_MAX_REF, 0.05, "Schaefer-Turek 2D-2 LBM C_{D,max}");
    assert_rel_close(cl_max, CL_MAX_REF, 0.05, "Schaefer-Turek 2D-2 LBM C_{L,max}");
    assert_rel_close(st, ST_REF, 0.05, "Schaefer-Turek 2D-2 LBM Strouhal number St");
}

/// Builds a conforming 2D O-grid + channel quadrilateral mesh (~6,100 cells) for the exact
/// Schäfer–Turek 2D-2 channel `[0, 2.2] × [0, 0.41]` minus cylinder `(0.20, 0.20), R = 0.05`.
fn build_schaefer_turek_quad_mesh() -> omp::pde::fvm::mesh::Mesh {
    use std::collections::HashMap;
    use std::f64::consts::FRAC_PI_4;

    let s = 0.12; // half-width of the O-grid box around the cylinder
    let (xl, xr) = (CX - s, CX + s); // [0.08, 0.32]
    let (yb, yt) = (CY - s, CY + s); // [0.08, 0.32]
    let ns = 24usize; // cells per side of the O-grid square -> 96 faces around cylinder
    let nr = 14usize; // radial rings in the O-grid (first cell ~3.0 mm -> smooth AR & low CFL)

    // Build 1D channel grid coordinates matching the O-grid box boundaries [xl, xr] x [yb, yt].
    let mut xs = Vec::new();
    let x_up = graded(10, xl, 1.0 / 1.06);
    xs.extend_from_slice(&x_up[..x_up.len() - 1]);
    for i in 0..ns {
        xs.push(xl + (xr - xl) * (i as f64 / ns as f64));
    }
    let x_dn = graded(96, L_BENCH - xr, 1.012);
    for &dx in &x_dn {
        xs.push(xr + dx);
    }

    let mut ys = Vec::new();
    let y_bot = graded(10, yb, 1.06);
    ys.extend_from_slice(&y_bot[..y_bot.len() - 1]);
    for j in 0..ns {
        ys.push(yb + (yt - yb) * (j as f64 / ns as f64));
    }
    let y_top = graded(11, H - yt, 1.0 / 1.06);
    for &dy in &y_top {
        ys.push(yt + dy);
    }

    let i_xl = 10usize;
    let i_xr = i_xl + ns;
    let j_yb = 10usize;
    let j_yt = j_yb + ns;

    let mut mb = MeshBuilder::new(2, 1.0);
    let mut vmap: HashMap<(i64, i64), usize> = HashMap::new();
    let mut add_pt = |x: f64, y: f64| -> usize {
        let key = ((x * 1e9).round() as i64, (y * 1e9).round() as i64);
        *vmap.entry(key).or_insert_with(|| {
            let idx = mb.points.len();
            mb.points.push([x, y, 0.0]);
            idx
        })
    };

    // 1. Outer channel blocks (skip the interior O-grid square [i_xl..i_xr) x [j_yb..j_yt)).
    let nx_g = xs.len();
    let ny_g = ys.len();
    let mut grid_vid = vec![0usize; nx_g * ny_g];
    for j in 0..ny_g {
        for i in 0..nx_g {
            if i > i_xl && i < i_xr && j > j_yb && j < j_yt {
                continue;
            }
            grid_vid[j * nx_g + i] = add_pt(xs[i], ys[j]);
        }
    }
    for j in 0..ny_g - 1 {
        for i in 0..nx_g - 1 {
            if i >= i_xl && i < i_xr && j >= j_yb && j < j_yt {
                continue;
            }
            mb.cells.push(CellShape::Polygon(vec![
                grid_vid[j * nx_g + i],
                grid_vid[j * nx_g + (i + 1)],
                grid_vid[(j + 1) * nx_g + (i + 1)],
                grid_vid[(j + 1) * nx_g + i],
            ]));
        }
    }

    // 2. Conforming O-grid around cylinder: 4*ns azimuthal stations CCW starting at (xr, yb) (-pi/4).
    let n_th = 4 * ns;
    let mut outer_xy = Vec::with_capacity(n_th);
    let mut inner_xy = Vec::with_capacity(n_th);
    for k in 0..n_th {
        let side = k / ns;
        let m = k % ns;
        let t = m as f64 / ns as f64;
        let (ox, oy) = match side {
            0 => (xr, yb + (yt - yb) * t),       // right edge: bottom -> top
            1 => (xr - (xr - xl) * t, yt),       // top edge: right -> left
            2 => (xl, yt - (yt - yb) * t),       // left edge: top -> bottom
            _ => (xl + (xr - xl) * t, yb),       // bottom edge: left -> right
        };
        let th = -FRAC_PI_4 + 2.0 * std::f64::consts::PI * (k as f64 / n_th as f64);
        outer_xy.push((ox, oy));
        inner_xy.push((CX + R * th.cos(), CY + R * th.sin()));
    }
    let rad_s = graded(nr, 1.0, 1.08);
    let mut ring_vid = vec![vec![0usize; n_th]; nr + 1];
    for r in 0..=nr {
        let u = rad_s[r];
        for k in 0..n_th {
            let x = (1.0 - u) * inner_xy[k].0 + u * outer_xy[k].0;
            let y = (1.0 - u) * inner_xy[k].1 + u * outer_xy[k].1;
            ring_vid[r][k] = add_pt(x, y);
        }
    }
    for r in 0..nr {
        for k in 0..n_th {
            let kn = (k + 1) % n_th;
            mb.cells.push(CellShape::Polygon(vec![
                ring_vid[r][k],
                ring_vid[r + 1][k],
                ring_vid[r + 1][kn],
                ring_vid[r][kn],
            ]));
        }
    }

    let tol_x = 1e-5;
    mb.build(
        &move |c: V3, _n: V3| {
            if c[0] < tol_x {
                "inlet".into()
            } else if c[0] > L_BENCH - tol_x {
                "outlet".into()
            } else if c[1] < tol_x || c[1] > H - tol_x {
                "wall".into()
            } else {
                "cylinder".into()
            }
        },
        &[],
    )
    .expect("FVM quad O-grid mesh build")
}

#[test]
fn schaefer_turek_2d2_fvm() {
    if crate::common::skip_if_slow("Schaefer-Turek 2D-2 transient FVM") {
        return;
    }

    let mesh = build_schaefer_turek_quad_mesh();

    let bcs: Vec<PatchBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "inlet" => PatchBc::Inlet {
                u: p.faces()
                    .map(|f| {
                        let y = mesh.face_center[f][1] / H;
                        [6.0 * U_MEAN * y * (1.0 - y), 0.0, 0.0]
                    })
                    .collect(),
                k: 0.0,
                omega: 1.0,
                t: 300.0,
            },
            "outlet" => PatchBc::Outlet { p: 0.0 },
            _ => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic },
        })
        .collect();

    let set = Settings {
        rho: RHO,
        mu: RHO * NU,
        scheme: ConvScheme::Central,
        time_scheme: TimeScheme::Bdf2,
        grad_p: GradScheme::LeastSquares,
        alpha_u: 0.95,
        n_nonorth: 2,
        n_outer: 4,
        ..Settings::default()
    };
    let mut solver =
        FlowSolver::new(mesh, set, bcs, Init { u: [U_MEAN, 0.0, 0.0], p: 0.0, k: 0.0, omega: 1.0, t: 300.0 }).unwrap();

    let dt = 0.004;
    let nsteps = 1500usize; // 6.0 s (~18 shedding cycles; measure limit cycle for t >= 4.5 s)
    let cyl_patch = solver.mesh.patch("cylinder").expect("cylinder patch");
    let ni = solver.mesh.n_internal;
    let q_ref = 0.5 * RHO * U_MEAN * U_MEAN * D;

    let mut ts = Vec::new();
    let mut cds = Vec::new();
    let mut cls = Vec::new();
    for step in 1..=nsteps {
        solver.step(dt);
        let t = step as f64 * dt;
        if t >= 4.5 {
            let bv_p = solver.boundary_values(3);
            let (mut fx, mut fy) = (0.0, 0.0);
            for f in solver.mesh.patches[cyl_patch].faces() {
                let p_face = RHO * bv_p[f - ni];
                let sf = solver.mesh.sf[f];
                let tau = solver.wall_shear(f);
                let area = solver.mesh.mag_sf[f];
                fx += p_face * sf[0] + tau[0] * area;
                fy += p_face * sf[1] + tau[1] * area;
            }
            ts.push(t);
            cds.push(fx / q_ref);
            cls.push(fy / q_ref);
        }
    }

    let cd_max = cds.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let cl_max = cls.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let per = period(&ts, &cls, ts[0]);
    let st = D / (per * U_MEAN);

    assert_rel_close(cd_max, CD_MAX_REF, 0.05, "Schaefer-Turek 2D-2 FVM C_{D,max}");
    assert_rel_close(cl_max, CL_MAX_REF, 0.05, "Schaefer-Turek 2D-2 FVM C_{L,max}");
    assert_rel_close(st, ST_REF, 0.05, "Schaefer-Turek 2D-2 FVM Strouhal number St");
}

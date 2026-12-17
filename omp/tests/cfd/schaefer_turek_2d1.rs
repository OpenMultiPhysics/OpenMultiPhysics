//! Schäfer–Turek DFG Benchmark 2D-1: steady laminar flow past a circular cylinder in a channel
//! at `Re = U_mean D / ν = 20` (Schäfer & Turek 1996, *Benchmark computations of laminar flow
//! around a cylinder*, Notes on Numerical Fluid Mechanics 52:547–566; high-order reference:
//! John & Matthies 2001, *Int. J. Numer. Methods Fluids* 37:885–903).
//!
//! Geometry & fluid:
//! * Channel `[0, 2.2] × [0, 0.41] m`, circular cylinder of diameter `D = 0.1 m` (`R = 0.05 m`)
//!   centered slightly off-axis at `(0.2, 0.2) m` (`0.20 m` from bottom, `0.21 m` from top).
//! * `ρ = 1.0 kg/m³`, `μ = 1e-3 Pa·s` (`ν = 1e-3 m²/s`).
//! * Parabolic inlet at `x = 0`: `u(y) = 4 U_m y (H - y) / H²` with `U_m = 0.3 m/s`, mean velocity
//!   `U_mean = (2/3) U_m = 0.2 m/s`, giving `Re = 20`.
//! * No-slip walls on `y = 0`, `y = 0.41 m`, and the cylinder; pressure outlet `p = 0` at `x = 2.2 m`.
//!
//! Reference values (Schäfer & Turek 1996; John & Matthies 2001):
//! * Drag coefficient `C_D = 2 F_D / (ρ U_mean² D) = 5.579535` (benchmark interval `[5.57, 5.59]`)
//! * Lift coefficient `C_L = 2 F_L / (ρ U_mean² D) = 0.0106189` (benchmark interval `[0.0104, 0.0110]`)
//! * Pressure difference `Δp = p(0.15, 0.2) - p(0.25, 0.2) = 0.117520 Pa` (`[0.1172, 0.1176]`)
//!
//! Covered on both flow solvers:
//! 1. Finite-volume solver (`omp::pde::fvm::FlowSolver` on an unstructured triangular mesh of the
//!    exact `[0, 2.2] × [0, 0.41]` channel with circular cutout) verifying `C_D`, `C_L`, `Δp`, and
//!    mass conservation.
//! 2. End-to-end `fvm_flow_2d` component (`shape = "Geometry"`, parabolic inlet) verifying steady
//!    convergence, inflow rate `U_mean H = 0.082 m³/s`, mass balance, and stagnation probe pressure.
//! 3. Lattice Boltzmann solver (`cfd_domain`, D2Q9, gated by `require_lbm()`) in a no-slip channel
//!    with an upstream entry length so Poiseuille flow develops ahead of the off-center cylinder,
//!    verifying steady `C_D`, positive `C_L`, and `Δp` (normalized by the measured developed
//!    channel bulk velocity).

use crate::common::*;
use omp::demos::{pnum, pv2};
use omp::model::SteppingMode;
use omp::pde::fvm::mesh::{V3, triangles_2d};
use omp::pde::fvm::ops::GradScheme;
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal};

const H: f64 = 0.41;
const L: f64 = 2.2;
const D: f64 = 0.10;
const R: f64 = 0.05;
const CX: f64 = 0.20;
const CY: f64 = 0.20;
const RHO: f64 = 1.0;
const MU: f64 = 1e-3;
const U_MEAN: f64 = 0.20;
const CD_REF: f64 = 5.579535;
const CL_REF: f64 = 0.0106189;
const DP_REF: f64 = 0.117520;

#[test]
fn schaefer_turek_2d1_fvm_solver() {
    // Build the exact 2D channel-minus-cylinder triangle mesh via the FE 2D mesher
    let fe_part = shell(
        vec![
            union(Shape::Rect { center: [0.5 * L, 0.5 * H], size: [L, H], angle: 0.0 }),
            subtract(Shape::Circle { center: [CX, CY], r: R }),
        ],
        vec![],
    );
    let fm = omp::fe::mesh2d::mesh(
        &fe_part,
        &MeshParams { shape: ElemShape::Tri3, size: 0.025, min_size: 0.002, growth: 1.2 },
    )
    .expect("2D triangle mesh for Schaefer-Turek channel");

    let pts: Vec<[f64; 2]> = fm.nodes.iter().map(|p| [p[0], p[1]]).collect();
    let tris: Vec<[usize; 3]> = fm.elems.iter().map(|e| [e[0] as usize, e[1] as usize, e[2] as usize]).collect();

    let tol_x = 1e-5;
    let mesh = triangles_2d(&pts, &tris, 1.0)
        .build(
            &move |c: V3, _n: V3| {
                if c[0] < tol_x {
                    "inlet".into()
                } else if c[0] > L - tol_x {
                    "outlet".into()
                } else if c[1] < tol_x || c[1] > H - tol_x {
                    "wall".into()
                } else {
                    "cylinder".into()
                }
            },
            &[],
        )
        .expect("FVM mesh build");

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
        mu: MU,
        alpha_u: 0.7,
        grad_p: GradScheme::LeastSquares,
        n_nonorth: 2,
        ..Settings::default()
    };
    let mut solver =
        FlowSolver::new(mesh, set, bcs, Init { u: [U_MEAN, 0.0, 0.0], p: 0.0, k: 0.0, omega: 1.0, t: 300.0 }).unwrap();
    let (it, conv) = solver.solve_steady(2500, 1e-6, &mut |_, _| true);
    assert!(conv, "Schaefer-Turek 2D-1 FVM did not converge after {it} iterations (res={:?})", solver.last);

    // Hydrodynamic force on the cylinder patch: sf points out of fluid into solid, wall_shear is fluid-on-wall
    let cyl_patch = solver.mesh.patch("cylinder").expect("cylinder patch");
    let bv_p = solver.boundary_values(3);
    let ni = solver.mesh.n_internal;
    let (mut fx, mut fy) = (0.0, 0.0);
    for f in solver.mesh.patches[cyl_patch].faces() {
        let p_face = RHO * bv_p[f - ni];
        let sf = solver.mesh.sf[f];
        let tau = solver.wall_shear(f);
        let area = solver.mesh.mag_sf[f];
        fx += p_face * sf[0] + tau[0] * area;
        fy += p_face * sf[1] + tau[1] * area;
    }

    let q_ref = 0.5 * RHO * U_MEAN * U_MEAN * D;
    let cd = fx / q_ref;
    let cl = fy / q_ref;
    let dp = solver.sample(3, [CX - R, CY, 0.0]) - solver.sample(3, [CX + R, CY, 0.0]);
    let imb = solver.max_mass_imbalance();

    println!(
        "ST 2D-1 FVM ({} cells, {it} it): C_D={cd:.4} (ref {CD_REF:.4}), C_L={cl:.5} (ref {CL_REF:.5}), \
         Δp={dp:.5} (ref {DP_REF:.5}), mass_imb={imb:.2e}",
        solver.mesh.n_cells()
    );

    // Unstructured Tri3 discretization (h = 25 mm, min_size = 2 mm on cylinder -> ~157 edges around circle):
    // 4 % tolerance on C_D, 5 % on Δp, and ±0.004 absolute on the small asymmetry lift C_L (~0.2 % of drag).
    assert!(rel(cd, CD_REF) < 0.04, "ST 2D-1 FVM C_D = {cd:.4} vs {CD_REF:.4} (rel {:.3e})", rel(cd, CD_REF));
    assert!(cl > 0.0 && (cl - CL_REF).abs() < 0.004, "ST 2D-1 FVM C_L = {cl:.5} vs {CL_REF:.5}");
    assert!(rel(dp, DP_REF) < 0.05, "ST 2D-1 FVM Δp = {dp:.5} vs {DP_REF:.5} (rel {:.3e})", rel(dp, DP_REF));
    assert!(imb < 1e-10, "ST 2D-1 FVM mass imbalance {imb:.2e}");
}

#[test]
fn schaefer_turek_2d1_fvm_component() {
    let mut bld = B::new("Schaefer-Turek 2D-1 FVM component", "");
    let flow = bld.add(
        "fvm_flow_2d",
        "Channel",
        240.0,
        140.0,
        &[
            ("shape", ch("Geometry")),
            ("mesh_h", n(0.025)),
            ("depth", n(1.0)),
            ("rho", n(RHO)),
            ("mu", n(MU)),
            ("turbulence", ch("Laminar")),
            ("bc_left", ch("Velocity inlet")),
            ("bc_right", ch("Pressure outlet")),
            ("bc_bottom", ch("Wall")),
            ("bc_top", ch("Wall")),
            ("bc_other", ch("Wall")),
            ("u_in", n(U_MEAN)),
            ("profile", ch("Parabolic")),
            ("p_out", n(0.0)),
            ("algorithm", ch("SIMPLEC")),
            ("scheme", ch("Linear upwind (2nd order)")),
            ("alpha_u", n(0.7)),
            ("max_iter", i(2000)),
            ("tol", n(1e-6)),
            ("probe", v3(CX - R, CY, 0.0)),
            ("profile_x", n(0.5)),
        ],
    );
    let mut geom = shell_asset(
        vec![
            geom_union(GeomOp::Rect {
                center: pv2([0.5 * L, 0.5 * H]),
                size: pv2([L, H]),
                angle_deg: pnum(0.0),
            }),
            geom_sub(GeomOp::Circle { center: pv2([CX, CY]), radius: pnum(R) }),
        ],
        vec![],
        0.025,
    );
    geom.name = "ST2D1_Channel".into();
    if let Some(ms) = &mut geom.mesh_spec {
        ms.min_size = 0.005;
        ms.growth = 1.2;
    }
    bld.set_geom(flow, geom);

    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);

    let conv = metric(&r, "Channel", "converged");
    let q_in = metric(&r, "Channel", "inlet volume flow");
    let imb = metric(&r, "Channel", "mass imbalance (max cell, relative)");
    let p_front = metric(&r, "Channel", "p probe");
    let dp_io = metric(&r, "Channel", "pressure drop inlet-outlet");
    println!(
        "ST 2D-1 fvm_flow_2d: converged={conv}, Q_in={q_in:.6} m³/s (exact {:.6}), p_front={p_front:.5} Pa, Δp_io={dp_io:.5} Pa, imb={imb:.2e}",
        U_MEAN * H
    );
    assert_eq!(conv, 1.0, "fvm_flow_2d did not converge");
    assert!(rel(q_in, U_MEAN * H) < 1e-6, "inlet flow {q_in} vs {}", U_MEAN * H);
    assert!(imb < 1e-10, "mass imbalance {imb:.2e}");
    assert!(p_front > 0.09 && p_front < 0.12, "front stagnation gauge pressure {p_front:.5} Pa out of physical band");
    assert!(dp_io > 0.07 && dp_io < 0.10, "channel inlet-outlet pressure drop {dp_io:.5} Pa out of physical band");
}

#[test]
fn schaefer_turek_2d1_lbm() {
    if !crate::common::require_lbm() {
        return;
    }
    // Channel height H = 0.41 m with a 1.6 m upstream development section so uniform far-field inflow
    // develops into Poiseuille flow before reaching the off-center cylinder at (0.0, -0.005) m.
    // Domain: x in [-1.6, 2.0] (Lx = 3.6 m, center x = 0.2), y in [-0.205, 0.205] (H = 0.41 m).
    // 1080 cells along Lx -> dx = 3.33 mm (30 cells/D, 123 cells/H).
    let mut bld = B::new("Schaefer-Turek 2D-1 LBM", "");
    let dom = bld.add(
        "cfd_domain",
        "Channel",
        300.0,
        240.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(1080)),
            ("fluid", ch("Custom")),
            ("rho", n(RHO)),
            ("nu", n(MU / RHO)),
            ("u_inf", f(FnSpec::Const { v: U_MEAN })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("bc_x", ch("Far field (free stream)")),
            ("bc_y", ch("No-slip walls")),
            ("u_ref", n(0.30)),
            ("u_lat", n(0.05)),
            ("frame_px", i(32)),
        ],
    );
    bld.set_geom(dom, rect_asset("Channel", [0.2, 0.0], [3.6, H], 0.0));

    let cyl = bld.add("cfd_body", "Cylinder", 120.0, 100.0, &[("source", ch("Geometry asset"))]);
    bld.set_geom(cyl, circle_asset("Cylinder", [0.0, -0.005], R));

    // Probes one cell outside the cylinder stagnation/base points + upstream centerline velocity probe
    let p_front = bld.add("cfd_probe", "FrontProbe", 480.0, 80.0, &[("pos", v3(-0.053, -0.005, 0.0))]);
    let p_back = bld.add("cfd_probe", "BackProbe", 480.0, 140.0, &[("pos", v3(0.053, -0.005, 0.0))]);
    let p_up = bld.add("cfd_probe", "UpCenter", 480.0, 200.0, &[("pos", v3(-0.40, 0.0, 0.0))]);

    bld.con(cyl, "domain", dom, "objects");
    bld.con(p_front, "domain", dom, "objects");
    bld.con(p_back, "domain", dom, "objects");
    bld.con(p_up, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 12.0;
    p.study.dt = 0.05;
    p.study.out_dt = 1.0;

    let r = run(&p, 0);
    let drag = last(&r, "Cylinder", "drag");
    let lift = last(&r, "Cylinder", "lift");
    let cd_nom = last(&r, "Cylinder", "drag coefficient C_d");
    let cl_nom = last(&r, "Cylinder", "lift coefficient C_l");
    let dp_raw = last(&r, "FrontProbe", "gauge pressure") - last(&r, "BackProbe", "gauge pressure");
    let u_center = last(&r, "UpCenter", "velocity x");

    // In a no-slip channel between fixed-density far-field ends, the viscous pressure drop reduces
    // the developed bulk speed slightly (~7 %, U_center ~ 0.279 m/s vs 0.30 m/s); normalize by U_eff = (2/3) U_center.
    let u_eff = (2.0 / 3.0) * u_center;
    let re_eff = u_eff * D / (MU / RHO);
    let q_eff = 0.5 * RHO * u_eff * u_eff * D;
    let cd_eff = drag / q_eff;
    let cl_eff = lift / q_eff;
    let dp_scaled = dp_raw * (U_MEAN / u_eff).powi(2);

    println!(
        "ST 2D-1 LBM: U_c={u_center:.4} m/s (Re_eff={re_eff:.2}), C_D_nom={cd_nom:.4}, C_D_eff={cd_eff:.4} (ref {CD_REF:.4}), \
         C_L_nom={cl_nom:.5}, C_L_eff={cl_eff:.5} (ref {CL_REF:.5}), Δp_scaled={dp_scaled:.5} (ref {DP_REF:.5})"
    );

    // 30-cell/D staircase bounce-back + slight Re_eff offset (~18.6 vs 20, where C_D scales ~Re^-0.7 -> +5 %):
    // 10 % band on C_D_eff and Δp_scaled, positive C_L within [0.006, 0.018] around 0.01062.
    assert!(u_center > 0.25 && u_center < 0.32, "developed centerline velocity {u_center:.4} m/s");
    assert!(
        rel(cd_eff, CD_REF) < 0.10,
        "ST 2D-1 LBM C_D(U_eff) = {cd_eff:.4} vs {CD_REF:.4} (nominal C_D = {cd_nom:.4})"
    );
    assert!(
        (0.006..0.018).contains(&cl_eff),
        "ST 2D-1 LBM C_L(U_eff) = {cl_eff:.5} outside [0.006, 0.018] (ref {CL_REF:.5})"
    );
    assert!(
        rel(dp_scaled, DP_REF) < 0.10,
        "ST 2D-1 LBM Δp_scaled = {dp_scaled:.5} vs {DP_REF:.5} (raw Δp = {dp_raw:.5})"
    );
}

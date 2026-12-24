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
//! 2. End-to-end `fvm_flow_2d` component (`shape = "Geometry"`, parabolic inlet, 13 000-cell mesh) verifying steady
//!    convergence, inflow rate `U_mean H = 0.082 m³/s`, mass balance, the pressure difference between the front and
//!    the rear surface point of the cylinder against the benchmark value (two runs, probe at either point; 6 %,
//!    observed -3.3 %) and the momentum balance of the channel: the inlet-outlet pressure drop times the height equals
//!    the wall shear of the two channel walls (integrated from the wall-shear curve, 0.0183 N/m, 42 % above the plane
//!    Poiseuille value 0.0129 N/m because of the blockage) plus the benchmark drag of the cylinder (0.0112 N/m); 15 %,
//!    observed -9.2 %.
//! 3. Lattice Boltzmann solver (`cfd_domain`, D2Q9, gated by `require_lbm()`) in the exact benchmark channel with the
//!    parabolic inlet / pressure outlet faces of the domain (the inlet profile is `4 U_m y (H - y) / H^2`, checked at
//!    three points 10 mm inside the inlet), no-slip walls and the cylinder as a precise-wall body, at 20 and 40 cells
//!    across the cylinder, verifying steady `C_D`, `C_L` and `Δp` with the benchmark's own normalisation. Observed at 40
//!    cells/D with the lattice velocity 0.03: C_D 5.610 (+0.5 %), C_L 0.01061 (-0.1 %), Δp 0.1174 Pa (-0.1 %).
//!
//!    Lattice velocity and start-up ramp. The drag error of this weakly compressible lattice has a part that goes with
//!    the square of the lattice velocity `u_lat` of the peak inflow speed (the lattice Mach number is 1.73 `u_lat`):
//!      u_lat                  0.12      0.06      0.03      0.015
//!      C_D error, 40 cells/D  +5.5 %    +1.5 %    +0.5 %    +0.3 %
//!      C_D error, 60 cells/D                      +0.4 %    +0.2 %
//!    so the +1.6 % that an earlier form of this test (u_lat 0.06) left at 40 and at 60 cells/D was the Mach number,
//!    not the grid; extrapolated to u_lat = 0 the 60-cell result is +0.1 %. The test runs at 0.03 and checks the
//!    difference to 0.06. A velocity inlet and a pressure outlet reflect sound, and the lowest acoustic mode of the
//!    channel (a quarter wave, four transits of the length: 3 s at u_lat 0.06, 1.5 s at 0.03) is excited by a ramp
//!    shorter than its period: with a 0.5 s ramp the drag still oscillated by 0.6 % (u_lat 0.06) after 30 s. With the
//!    3 s ramp used here the last eight outputs agree to 0.01 %, and the values are their mean.
//!
//!    Where the former -10.5 % came from. The test used to drive the channel with a uniform inflow of 0.2 m/s through
//!    far-field faces and a 1.6 m entry section. That inflow carries the right mean velocity but is not the benchmark's
//!    profile: it had not developed into the parabola over the 1.6 m entry section, and the centerline velocity 0.4 m
//!    upstream of the cylinder was 0.2794 m/s, 6.9 % below the parabola's 0.30 m/s, so the cylinder approached a flatter,
//!    slower stream than the benchmark's. With that model (30 cells/D, precise walls) C_D = 4.9906 (-10.55 %),
//!    C_L = 0.00896 (-15.6 %), Δp = 0.0978 Pa (-16.8 %); the drag normalised with the measured approach speed (2/3 of the
//!    centerline velocity, 0.1863 m/s, instead of 0.2 m/s) is 5.754 (+3.1 %): the approach-speed deficit accounts for the
//!    whole of the former -10.5 % (and slightly more: the lower effective Reynolds number, 18.6, raises C_D). The
//!    `cfd_domain` choice "Parabolic inlet / pressure outlet" for
//!    `bc_x` supplies the benchmark inflow, so the deficit does not need a tolerance any more.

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

    measure("fvm_cd", cd, CD_REF);
    measure("fvm_cl", cl, CL_REF);
    measure("fvm_dp", dp, DP_REF);
    // Unstructured Tri3 discretization (h = 25 mm, min_size = 2 mm on cylinder -> ~157 edges around circle):
    // Observed C_D -0.88 %, Δp -0.82 %, C_L -0.00084 (-7.96 % of the small asymmetry lift, 0.2 % of the drag); the
    // tolerances are 1.5 % on C_D and Δp and ±0.002 absolute on C_L, about twice the observed deviations.
    assert_rel_below(cd, CD_REF, 0.015, "ST 2D-1 FVM C_D");
    assert!(cl > 0.0 && (cl - CL_REF).abs() < 0.002, "ST 2D-1 FVM C_L = {cl:.5} vs {CL_REF:.5}");
    assert_rel_below(dp, DP_REF, 0.015, "ST 2D-1 FVM Δp");
    assert!(imb < 1e-10, "ST 2D-1 FVM mass imbalance {imb:.2e}");
}

/// The `fvm_flow_2d` component of the 2D-1 channel with the pressure probe at `probe_x` on the axis of the cylinder
/// (the probe reads the cell at that point: x = 0.15 m is the front, x = 0.25 m the rear surface point of the cylinder).
fn st_component_run(probe_x: f64) -> CaseResult {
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
            ("profile", ch("Parabolic (laminar, fully developed)")),
            ("p_out", n(0.0)),
            ("algorithm", ch("SIMPLEC")),
            ("scheme", ch("Linear upwind (2nd order)")),
            ("alpha_u", n(0.7)),
            ("max_iter", i(2000)),
            ("tol", n(1e-6)),
            ("probe", v3(probe_x, CY, 0.0)),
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
    run(&p, 0)
}

#[test]
fn schaefer_turek_2d1_fvm_component() {
    let r = st_component_run(CX - R);
    let r_back = st_component_run(CX + R);

    let conv = metric(&r, "Channel", "converged");
    let q_in = metric(&r, "Channel", "inlet volume flow");
    let imb = metric(&r, "Channel", "mass imbalance (max cell, relative)");
    let p_front = metric(&r, "Channel", "p probe");
    let p_back = metric(&r_back, "Channel", "p probe");
    let dp_io = metric(&r, "Channel", "pressure drop inlet-outlet");
    let dp_cyl = p_front - p_back;
    println!(
        "ST 2D-1 fvm_flow_2d: converged={conv}, Q_in={q_in:.6} m³/s (exact {:.6}), p_front={p_front:.5} Pa, \
         p_back={p_back:.5} Pa, Δp_io={dp_io:.5} Pa, imb={imb:.2e}",
        U_MEAN * H
    );
    assert_eq!(conv, 1.0, "fvm_flow_2d did not converge");
    assert_rel_below(q_in, U_MEAN * H, 1e-6, "inlet flow");
    assert!(imb < 1e-10, "mass imbalance {imb:.2e}");

    // (1) Pressure difference between the front and the rear surface points of the cylinder, the benchmark quantity
    // (0.1175 Pa). This 13 000-cell component mesh (h = 25 mm, 5 mm on the cylinder, 63 elements around it) gives
    // 0.1136 Pa, -3.3 %; 6 % is about twice that.
    measure("component_dp_front_back_vs_benchmark", dp_cyl, DP_REF);
    assert_rel_below(
        dp_cyl,
        DP_REF,
        0.06,
        &format!("front-rear pressure difference vs benchmark (p_front {p_front:.5}, p_back {p_back:.5})"),
    );

    // (2) Momentum balance of the channel between the inlet and the outlet plane for the steady flow with equal
    // (parabolic) profiles at both: the pressure drop times the height carries the shear on the two channel walls and
    // the drag of the cylinder, dp H = W_walls + F_D with F_D = C_D rho U_mean^2 D / 2 per unit depth (C_D = 5.5795:
    // 0.01116 N/m). The wall shear is not that of the plane Poiseuille flow alone (0.01288 N/m = 12 mu U L / H): the
    // blockage speeds the flow in the two gaps beside the cylinder and raises the wall shear there to 2.4 times its
    // developed value, 0.01827 N/m in all. W_walls is therefore integrated from the wall-shear curve of the bottom wall,
    // taken twice (the cylinder is 5 mm off the axis, so the top wall carries a little less; at most 1 % of F_D). The
    // pressure drop of the plain parabolic channel of the same length reproduces 12 mu U L / H^2 to 0.3 % in the
    // same component, so the definition of the channel is not an issue. Observed: dp H - W_walls = 0.01013 N/m,
    // -9.2 % of the benchmark drag; 15 % covers the drag of this coarse mesh (the benchmark pressure difference above
    // is 3.3 % low) and the 5 mm eccentricity.
    let shear = r
        .curves
        .iter()
        .find(|c| c.comp == "Channel" && c.name == "wall shear stress τ_x along the bottom wall")
        .expect("bottom wall shear curve");
    let mut pts: Vec<(f64, f64)> = shear.x.iter().copied().zip(shear.y.iter().copied()).collect();
    pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let w_bottom: f64 = pts.windows(2).map(|w| 0.5 * (w[0].1 + w[1].1) * (w[1].0 - w[0].0)).sum();
    let f_balance = dp_io * H - 2.0 * w_bottom;
    let f_d = CD_REF * RHO * U_MEAN * U_MEAN * D / 2.0;
    measure("component_momentum_balance_drag", f_balance, f_d);
    assert_rel_below(
        f_balance,
        f_d,
        0.15,
        &format!("channel dp H - wall shear vs benchmark drag (dp_io {dp_io:.5} Pa, wall shear {w_bottom:.5} N/m)"),
    );
    // The wall shear exceeds the plane Poiseuille value 12 mu U L / H (blockage can only raise it).
    let w_plain = 12.0 * MU * U_MEAN * L / H;
    assert!(2.0 * w_bottom > w_plain, "wall shear {:.5} N/m below the plane Poiseuille value {w_plain:.5} N/m", 2.0 * w_bottom);
}

/// Results of the lattice Boltzmann model of the benchmark channel at `cells_per_h` cells across the height.
struct StLbm {
    cd: f64,
    cl: f64,
    dp: f64,
    /// velocity x at x = 0.01 m from the inlet on the centerline and 0.1 m above and below it, with the parabolic inlet
    /// profile at the same points
    inlet: [(f64, f64); 3],
}

/// Benchmark 2D-1 on the lattice: the exact channel (2.2 m × 0.41 m, cylinder 0.2 m from the inlet and 5 mm below the
/// centerline), the parabolic inlet / pressure outlet faces of the domain (`u_inf` is the mean velocity 0.2 m/s, the
/// profile peaks at 1.5 times that) and no-slip walls, 30 s of flow with a 3 s ramp; the results are the means of
/// the last eight outputs (23 to 30 s). `u_lat` is the lattice velocity of the peak inflow speed; `refine` is the
/// domain's grid refinement (a box of half the cell size around the cylinder).
fn st_lbm_run(cells_per_h: usize, u_lat: f64, refine: bool) -> StLbm {
    let dx = H / cells_per_h as f64;
    let (l_up, l_down) = (CX, L - CX);
    let lx = l_up + l_down;
    let nx = (lx / dx).round() as i64;
    let ly = (cells_per_h + 2) as f64 * dx; // two boundary wall rows -> exactly H of fluid
    let cx_dom = 0.5 * (l_down - l_up); // the cylinder is the origin of the lattice frame
    let mut bld = B::new("Schaefer-Turek 2D-1 LBM", "");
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
            ("nu", n(MU / RHO)),
            ("gravity", b(false)),
            ("u_inf", f(FnSpec::Const { v: U_MEAN })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("init_flow", b(true)),
            ("bc_x", ch("Parabolic inlet / pressure outlet")),
            ("bc_y", ch("No-slip walls")),
            ("u_ref", n(1.5 * U_MEAN)),
            ("u_lat", n(u_lat)),
            ("refine", b(refine)),
            ("t_ramp", n(3.0)),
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
    bld.con(cyl, "domain", dom, "objects");
    // pressure probes 1.5 and 3 cells outside the front and rear surface points (extrapolated to the surface below);
    // velocity probes 10 mm inside the inlet
    let probes = [
        ("FrontProbe", -(R + 1.5 * dx), -0.005),
        ("BackProbe", R + 1.5 * dx, -0.005),
        ("FrontProbe2", -(R + 3.0 * dx), -0.005),
        ("BackProbe2", R + 3.0 * dx, -0.005),
        ("InCenter", -CX + 0.01, 0.0),
        ("InUpper", -CX + 0.01, 0.1),
        ("InLower", -CX + 0.01, -0.1),
    ];
    for (k, &(name, x, y)) in probes.iter().enumerate() {
        let pr = bld.add("cfd_probe", name, 480.0, 80.0 + 60.0 * k as f32, &[("pos", v3(x, y, 0.0))]);
        bld.con(pr, "domain", dom, "objects");
    }
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 30.0;
    p.study.dt = 0.05;
    p.study.out_dt = 1.0;
    let r = run(&p, 0);
    let q_ref = 0.5 * RHO * U_MEAN * U_MEAN * D;
    let parabola = |y: f64| {
        let s = (0.5 * H + y) / H;
        6.0 * U_MEAN * s * (1.0 - s)
    };
    let tail = |comp: &str, name: &str| {
        let v = channel(&r, comp, name);
        let n0 = v.len() - 8;
        v[n0..].iter().sum::<f64>() / 8.0
    };
    StLbm {
        cd: tail("Cylinder", "drag") / q_ref,
        cl: tail("Cylinder", "lift") / q_ref,
        // The benchmark's pressure difference is between the surface points. Along the stagnation lines the pressure
        // changes by about 2 % of the difference per cell (40 cells/D), so the two probe pairs are extrapolated
        // linearly to the surface: 2 dp(1.5 cells) - dp(3 cells). Both pairs have only fluid cells in their stencil.
        dp: 2.0 * (tail("FrontProbe", "gauge pressure") - tail("BackProbe", "gauge pressure"))
            - (tail("FrontProbe2", "gauge pressure") - tail("BackProbe2", "gauge pressure")),
        inlet: [
            (tail("InCenter", "velocity x"), parabola(0.0)),
            (tail("InUpper", "velocity x"), parabola(0.1)),
            (tail("InLower", "velocity x"), parabola(-0.1)),
        ],
    }
}

#[test]
fn schaefer_turek_2d1_lbm() {
    if !crate::common::require_lbm() {
        return;
    }
    // 20 and 40 cells across the cylinder (5 mm and 2.5 mm cells) at the lattice velocity 0.03, and 40 cells at 0.06
    // (the resolution and Mach number study is on the base lattice: grid refinement off)
    let coarse = st_lbm_run(82, 0.03, false);
    let fine = st_lbm_run(164, 0.03, false);
    let fast = st_lbm_run(164, 0.06, false);
    for (label, s) in [("20_cells_per_d", &coarse), ("40_cells_per_d", &fine), ("40_cells_per_d_u_lat_0p06", &fast)] {
        println!(
            "ST 2D-1 LBM {label}: C_D={:.4} (ref {CD_REF:.4}), C_L={:.5} (ref {CL_REF:.5}), Δp={:.5} (ref {DP_REF:.5})",
            s.cd, s.cl, s.dp
        );
        measure(&format!("lbm_cd_{label}"), s.cd, CD_REF);
        measure(&format!("lbm_cl_{label}"), s.cl, CL_REF);
        measure(&format!("lbm_dp_{label}"), s.dp, DP_REF);
    }

    // The inlet profile is the benchmark's, to within the discretization of the face (observed 0.2 %, 0.7 % and 0.8 %
    // at the centerline and 0.1 m above and below at 40 cells/D, where the cylinder, 0.19 m downstream, has not yet
    // slowed the stream: 2 %).
    for (k, (u, u_par)) in fine.inlet.iter().enumerate() {
        assert_rel_below(*u, *u_par, 0.02, &format!("inlet profile probe {k} (u {u:.4} m/s, parabola {u_par:.4} m/s)"));
    }

    // Benchmark values with the benchmark's inflow and normalisation (the prescribed U_mean = 0.2 m/s, per unit span).
    // Observed at 20 / 40 cells/D: C_D 5.641 / 5.610 (+1.1 / +0.5 %), C_L 0.01095 / 0.01061 (+3.1 / -0.1 %), Δp 0.1156 /
    // 0.1174 Pa (-1.6 / -0.1 %); 60 cells/D, made once: C_D +0.4 %. Tolerances at 40 cells/D: 1.2 % on C_D, 2 % on C_L
    // (the lift is 0.2 % of the drag; 2e-4 absolute) and 1.5 % on Δp; at 20 cells/D: 2 %, 6 % and 3.5 %. C_D and C_L
    // have about twice the observed deviation as margin. Δp is extrapolated to the surface from probes 1.5 and 3 cells
    // away (single pairs read -2.6 and -5.2 % at 40 cells/D, -5.2 and -8.8 % at 20), which leaves the curvature of the
    // pressure along the stagnation lines: small at 40 cells/D, -1.6 % at 20.
    assert_rel_below(fine.cd, CD_REF, 0.012, "ST 2D-1 LBM C_D at 40 cells/D");
    assert_rel_below(fine.cl, CL_REF, 0.02, "ST 2D-1 LBM C_L at 40 cells/D");
    assert_rel_below(fine.dp, DP_REF, 0.015, "ST 2D-1 LBM Δp at 40 cells/D");
    assert_rel_below(coarse.cd, CD_REF, 0.02, "ST 2D-1 LBM C_D at 20 cells/D");
    assert_rel_below(coarse.cl, CL_REF, 0.06, "ST 2D-1 LBM C_L at 20 cells/D");
    assert_rel_below(coarse.dp, DP_REF, 0.035, "ST 2D-1 LBM Δp at 20 cells/D");
    // The lattice velocity: 0.06 instead of 0.03 adds 0.9 % of C_D (observed 5.661 against 5.610); from 0.03 to 0.015
    // (made once) the change is 0.2 %, a ratio of 4, as for an error in the square of the Mach number. The band is
    // 0.4 % to 1.6 % of the reference.
    let mach_part = (fast.cd - fine.cd) / CD_REF;
    assert!(
        mach_part > 0.004 && mach_part < 0.016,
        "C_D at u_lat 0.06 minus C_D at 0.03 is {mach_part:.4} of the reference, expected about 0.009"
    );
    // Grid refinement, the default of a domain: the 20-cell lattice with a box of half the cell size around the
    // cylinder. Observed C_D +0.6 %, C_L -1.3 %, Δp -0.7 % (without the box +1.1 %, +3.1 %, -1.6 %; 40 cells/D
    // everywhere +0.5 %, -0.1 %, -0.1 %). It has to meet the limits of the fine lattice in C_D and Δp, 3 % in C_L, and
    // be closer to the benchmark than the same lattice without the box.
    let boxed = st_lbm_run(82, 0.03, true);
    measure("lbm_cd_20_cells_per_d_refined", boxed.cd, CD_REF);
    measure("lbm_cl_20_cells_per_d_refined", boxed.cl, CL_REF);
    measure("lbm_dp_20_cells_per_d_refined", boxed.dp, DP_REF);
    assert_rel_below(boxed.cd, CD_REF, 0.012, "ST 2D-1 LBM C_D at 20 cells/D with a refinement box");
    assert_rel_below(boxed.cl, CL_REF, 0.03, "ST 2D-1 LBM C_L at 20 cells/D with a refinement box");
    assert_rel_below(boxed.dp, DP_REF, 0.015, "ST 2D-1 LBM Δp at 20 cells/D with a refinement box");
    assert!(
        (boxed.cd - CD_REF).abs() < (coarse.cd - CD_REF).abs() && (boxed.dp - DP_REF).abs() < (coarse.dp - DP_REF).abs(),
        "the refinement box does not improve C_D ({} vs {}) and Δp ({} vs {}) at 20 cells/D",
        boxed.cd, coarse.cd, boxed.dp, coarse.dp
    );
    // the resolution pair: C_D changes by less than 1.2 % (observed 0.6 %) and does not move away from the benchmark
    assert_rel_below(coarse.cd, fine.cd, 0.012, "ST 2D-1 LBM C_D at 20 vs 40 cells/D");
    assert!(
        (fine.cd - CD_REF).abs() <= (coarse.cd - CD_REF).abs(),
        "C_D error grew with resolution: {} -> {}",
        coarse.cd,
        fine.cd
    );
}

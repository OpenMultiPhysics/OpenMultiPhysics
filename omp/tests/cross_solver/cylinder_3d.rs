//! Cross-solver comparison of 3D laminar flow around a circular cylinder in a square channel
//! (DFG 3D-1Z benchmark at Re = 20) against FeatFlow, Ansys CFX, and OpenFOAM.
//!
//! Geometry & conditions (DFG 3D-1Z):
//! - Square channel `[0, 2.5] × [0, 0.41] × [0, 0.41] m`, no-slip walls on y and z faces.
//! - Circular cylinder of diameter `D = 0.10 m` spanning the full height `H = 0.41 m`, placed
//!   slightly off-center at `(x, y) = (0.50, 0.20) m` (0.20 m from bottom, 0.21 m from top).
//! - Fluid `ρ = 1.0 kg/m³`, `ν = 10⁻³ m²/s`; mean velocity `U_mean = 0.20 m/s` (`Re = 20`).
//! - Published benchmark values (FeatFlow / Ansys CFX / OpenFOAM):
//!   - Steady 3D-1Z (Re = 20): `C_D = 6.1853`, `C_L = 0.009401`, `Δp = 0.1708 Pa`.
//!   - Pulsed 3D-3Z (peak Re = 100, 8 s): `C_D,max = 3.2978` (FeatFlow) / `3.3084` (CFX),
//!     `C_L,min = -0.0110` (FeatFlow) / `-0.0113` (CFX).
//!
//! Solved in OMP with `cfd_domain` (`3D (D3Q19)`, `omp-lbm`) in a no-slip square duct with the published inlet
//! profile (`Parabolic inlet / pressure outlet`: the product of the two parabolas across the walled axes, unit mean,
//! peak 2.25 U_mean = 0.45 m/s) and a pressure outlet, run for 25 s (2 flow-through times of the mean velocity) so
//! that the last quarter is steady.
//! The lattice has K cells across the channel height plus one wall row on each side, so that the fluid is H wide
//! exactly, and the cylinder has interpolated walls (the default). Two resolutions are run, K = 41 and K = 82 (10 and
//! 20 cells per diameter), for which the cylinder is symmetric on the lattice. Observed (precise walls / staircase):
//!   K      C_D error          C_L (published 0.009401)   dp error
//!   41     +4.3 % / +8.1 %    0.01290 / 0.01673          -0.6 % / -3.8 %
//!   82     +2.4 % / +4.3 %    0.00985 / 0.01087          -1.1 % / +2.2 %
//! and with precise walls at K = 49, 57, 66 (run once): C_D +3.6, +3.2, +2.8 %. The staircase column and the three
//! single runs were made with the subgrid model on and probes that read the nearest cell; with those the precise-wall
//! rows were C_D +4.8 and +2.5 %, C_L 0.01351 and 0.01007, dp -0.2 and +2.1 %. The cell Reynolds number is 2 and 1
//! here, so the automatic setting now runs without the model, and the probes interpolate between cell centres. The lift is 0.15 % of the drag; at
//! K = 57 and 66, where the cylinder axis is not on a symmetry point of the lattice, the discrete shape is not
//! symmetric and the lift is -0.027 and +0.057 (up to 0.8 % of the drag) while the drag stays on the trend, so the lift
//! is only compared at the two symmetric resolutions. The former model (200 x 33 x 33 cells for the 0.41 m section, so
//! that the wall positions were off by a fraction of a cell, 8 cells per diameter) gave C_D +9.7 % with staircase walls.
//! Gated on `require_lbm()` and `skip_if_slow`.
//!
//! Reference provenance:
//! - Solvers: FeatFlow, Ansys CFX, OpenFOAM.
//! - Configuration: https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_flow3d/dfg_flow3d_configuration.html
//! - Results & run times: https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_flow3d/dfg_flow3d_results.html
//! - Date read: 2026-12-17.
//! - Published node-hours (CFX, OpenFOAM, FeatFlow): recorded in `data/cylinder_3d.json`
//!   (informational only; never asserted on).

use crate::common::*;
use serde::Deserialize;

#[derive(Deserialize)]
struct Steady3dRef {
    u_mean_m_s: f64,
    ref_cd: f64,
    ref_cl: f64,
    ref_dp_pa: f64,
}

#[derive(Deserialize)]
struct Cyl3dDataset {
    steady_re20_3d1z: Steady3dRef,
}

fn load_dataset() -> Cyl3dDataset {
    cross_solver::parse_typed("cylinder_3d", include_str!("data/cylinder_3d.json"))
}

/// (C_D, C_L, dp [Pa]) of the 3D-1Z case with `k` cells across the channel height.
fn run_3d1z(s3d: &Steady3dRef, k: i64) -> (f64, f64, f64) {
    let (h, d) = (0.41, 0.10);
    // K cells across the channel height, so that the fluid between the two wall rows is H wide exactly; the length is
    // the whole number of cells nearest to 2.5 m (the cylinder keeps its 0.50 m from the inlet).
    let dx = h / k as f64;
    let nx = (2.5 / dx).round() as i64;
    let l = nx as f64 * dx;
    let hd = h + 2.0 * dx;
    let (rho, nu, u_mean) = (1.0, 1e-3, s3d.u_mean_m_s);

    // Build 3D square channel with 0.41 x 0.41 m cross-section, length 2.5 m, no-slip y/z walls,
    // cylinder 0.50 m from the inlet, y = -0.005 m (0.20 m from the bottom wall at y = -0.205 m).
    let mut bld = B::new("DFG 3D-1Z cylinder Re=20", "");
    let dom = bld.add(
        "cfd_domain",
        "Channel3D",
        0.0,
        0.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(nx)), // dx = 0.0125 m -> 8 cells/D, 33 x 33 cross-section
            ("fluid", ch("Custom")),
            ("rho", n(rho)),
            ("nu", n(nu)),
            ("u_inf", f(FnSpec::Const { v: u_mean })),
            ("u_ref", n(u_mean)),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("u_lat", n(0.04)),
            ("bc_x", ch("Parabolic inlet / pressure outlet")),
            ("bc_y", ch("No-slip walls")),
            ("bc_z", ch("No-slip walls")),
            ("frame_px", i(32)),
            ("vol_cells", i(0)),
        ],
    );
    bld.set_geom(dom, box_asset("Channel3D", [0.0; 3], [l, hd, hd], [0.0; 3]));
    let cyl = bld.add("cfd_body", "Cylinder", 100.0, 0.0, &[("source", ch("Geometry asset"))]);
    bld.set_geom(
        cyl,
        cyl_asset("Cylinder", [-0.5 * l + 0.50, -0.005, -0.5 * h], [-0.5 * l + 0.50, -0.005, 0.5 * h], 0.5 * d),
    );
    bld.con(cyl, "domain", dom, "objects");
    // Pressure drop probes on the centre line z = 0 (mid height) and y = -0.005 (cylinder axis), at the front and rear
    // stagnation points of the benchmark (x = 0.45 and 0.55 m from the inlet, domain centre at x = 1.25 m). The probes sit
    // 0.005 m outside the cylinder surface (half a cell at K = 41, one cell at K = 82) so that they are in fluid cells.
    let p_front = bld.add("cfd_probe", "FrontProbe", 100.0, 60.0, &[("pos", v3(-0.5 * l + 0.45 - 0.005, -0.005, 0.0))]);
    let p_back = bld.add("cfd_probe", "BackProbe", 100.0, 120.0, &[("pos", v3(-0.5 * l + 0.55 + 0.005, -0.005, 0.0))]);
    bld.con(p_front, "domain", dom, "objects");
    bld.con(p_back, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 25.0;
    p.study.dt = 0.05;
    p.study.out_dt = 0.05;

    let r = run(&p, 0);
    assert_run_finite("dfg_3d1z", &r);

    let drag = channel(&r, "Cylinder", "drag");
    let lift = channel(&r, "Cylinder", "force y");
    let n0 = drag.len() * 3 / 4;
    let fx_mean = drag[n0..].iter().sum::<f64>() / (drag.len() - n0) as f64;
    let fy_mean = lift[n0..].iter().sum::<f64>() / (lift.len() - n0) as f64;
    let q_ref = 0.5 * rho * u_mean * u_mean * d * h;
    let cd = fx_mean / q_ref;
    let cl = fy_mean / q_ref;

    // Pressure drop between the stagnation probes (time average of the last quarter, like the forces).
    let pf = channel(&r, "FrontProbe", "gauge pressure");
    let pb = channel(&r, "BackProbe", "gauge pressure");
    let m0 = pf.len() * 3 / 4;
    let dp = (pf[m0..].iter().sum::<f64>() - pb[m0..].iter().sum::<f64>()) / (pf.len() - m0) as f64;
    println!(
        "DFG 3D-1Z (Re=20, D3Q19, {k} cells across H): OMP C_D={cd:.4} (FeatFlow/CFX/OpenFOAM {:.4}, err {:.1}%), \
         C_L={cl:.5} (ref {:.6}), dp={dp:.4} Pa (ref {:.4})",
        s3d.ref_cd,
        100.0 * rel(cd, s3d.ref_cd),
        s3d.ref_cl,
        s3d.ref_dp_pa,
    );
    (cd, cl, dp)
}

#[test]
fn dfg_3d1z_cylinder_in_square_channel_re20_lbm() {
    if skip_if_slow("cylinder_3d (DFG 3D-1Z 3D LBM)") || !require_lbm() {
        return;
    }
    let data = load_dataset();
    let s3d = &data.steady_re20_3d1z;
    // (cells across H, C_D limit, absolute C_L band, dp limit). Observed: C_D +4.3 % and +2.4 %, C_L 0.0035 and 0.0004
    // above the published value, dp -0.6 % and -1.1 %; the C_D limits are 1.6 times the observed deviations, the C_L
    // bands 2 and 7 times (dp: 4 % at both, the probes sit 5 mm outside the surface).
    let mut cd_err = vec![];
    for (k, cd_tol, cl_band, dp_tol) in [(41_i64, 0.07, 0.008, 0.04), (82, 0.04, 0.003, 0.04)] {
        let (cd, cl, dp) = run_3d1z(s3d, k);
        measure(&format!("cd_{k}_cells"), cd, s3d.ref_cd);
        measure(&format!("cl_{k}_cells"), cl, s3d.ref_cl);
        measure(&format!("dp_pa_{k}_cells"), dp, s3d.ref_dp_pa);
        assert!(
            rel(cd, s3d.ref_cd) < cd_tol,
            "DFG 3D-1Z C_D = {cd:.4} vs FeatFlow/CFX/OpenFOAM {:.4} at {k} cells across H",
            s3d.ref_cd
        );
        // C_L is the small asymmetry of the off-centre cylinder (0.15 % of C_D): an absolute band.
        assert!(
            (cl - s3d.ref_cl).abs() < cl_band,
            "DFG 3D-1Z C_L = {cl:.5} vs published {:.6} at {k} cells across H",
            s3d.ref_cl
        );
        assert!(
            rel(dp, s3d.ref_dp_pa) < dp_tol,
            "DFG 3D-1Z dp = {dp:.4} Pa vs published {:.4} Pa at {k} cells across H",
            s3d.ref_dp_pa
        );
        cd_err.push(rel(cd, s3d.ref_cd));
    }
    assert!(cd_err[1] < cd_err[0], "the C_D deviation must fall with the resolution: {cd_err:?}");
}

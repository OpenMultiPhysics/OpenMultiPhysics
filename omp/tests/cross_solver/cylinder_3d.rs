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
    serde_json::from_str(include_str!("data/cylinder_3d.json"))
        .expect("parse data/cylinder_3d.json")
}

#[test]
fn dfg_3d1z_cylinder_in_square_channel_re20_lbm() {
    if skip_if_slow("cylinder_3d (DFG 3D-1Z 3D LBM)") || !require_lbm() {
        return;
    }
    let data = load_dataset();
    let s3d = &data.steady_re20_3d1z;

    let (l, h, d) = (2.5, 0.41, 0.10);
    let (rho, nu, u_mean) = (1.0, 1e-3, s3d.u_mean_m_s);

    // Build 3D square channel with 0.41 x 0.41 m cross-section, length 2.5 m, no-slip y/z walls,
    // cylinder at x = -0.75 (0.50 m from inlet x = -1.25 m), y = -0.005 m (0.20 m from bottom y = -0.205 m).
    let mut bld = B::new("DFG 3D-1Z cylinder Re=20", "");
    let dom = bld.add(
        "cfd_domain",
        "Channel3D",
        0.0,
        0.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(200)), // dx = 0.0125 m -> 8 cells/D, 33 x 33 cross-section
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
    bld.set_geom(dom, box_asset("Channel3D", [0.0; 3], [l, h, h], [0.0; 3]));
    let cyl = bld.add("cfd_body", "Cylinder", 100.0, 0.0, &[("source", ch("Geometry asset"))]);
    bld.set_geom(
        cyl,
        cyl_asset("Cylinder", [-0.5 * l + 0.50, -0.005, -0.5 * h], [-0.5 * l + 0.50, -0.005, 0.5 * h], 0.5 * d),
    );
    bld.con(cyl, "domain", dom, "objects");
    // Pressure drop probes on the centre line z = 0 (mid height) and y = -0.005 (cylinder axis), at the front and rear
    // stagnation points of the benchmark (x = 0.45 and 0.55 m from the inlet, domain centre at x = 1.25 m). The probes sit
    // 0.005 m outside the cylinder surface (0.4 cell) so that they are in fluid cells of the staircase voxelisation.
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

    println!(
        "DFG 3D-1Z (Re=20, 200x33x33 D3Q19): OMP C_D={cd:.4} (FeatFlow/CFX/OpenFOAM {:.4}, err {:.1}%), \
         C_L={cl:.5} (ref {:.6})",
        s3d.ref_cd,
        100.0 * rel(cd, s3d.ref_cd),
        s3d.ref_cl,
    );

    // Pressure drop between the stagnation probes (time average of the last quarter, like the forces).
    let pf = channel(&r, "FrontProbe", "gauge pressure");
    let pb = channel(&r, "BackProbe", "gauge pressure");
    let m0 = pf.len() * 3 / 4;
    let dp = (pf[m0..].iter().sum::<f64>() - pb[m0..].iter().sum::<f64>()) / (pf.len() - m0) as f64;
    measure("cd", cd, s3d.ref_cd);
    measure("cl", cl, s3d.ref_cl);
    measure("dp_pa", dp, s3d.ref_dp_pa);

    // Observed with the published inlet profile: C_D +9.7 % (6.786 vs 6.185), C_L 0.0222 (0.0128 above the published
    // 0.0094), dp +6.7 % (0.182 vs 0.171 Pa). The uniform inlet of the earlier run gave -13.6 %, +0.034 and -33 %; the
    // entry-length mismatch is gone. Limits are about 1.5x the observed deviation.
    // C_D: 15 %. The remainder is the 8 cells per diameter staircase voxelisation and the finite lattice Mach number.
    assert!(
        rel(cd, s3d.ref_cd) < 0.15,
        "DFG 3D-1Z C_D = {cd:.4} vs FeatFlow/CFX/OpenFOAM {:.4}",
        s3d.ref_cd
    );
    // C_L is the small asymmetry of the off-centre cylinder (published 0.009401, 0.15 % of C_D). Its sensitivity to the
    // offset is about 0.0094 / 0.005 m = 1.9 per metre; the 8-cell staircase puts the axis within half a cell (6 mm)
    // of the intended position, which is up to 0.012, and the bounce-back wall position adds a similar amount.
    // The band is absolute, 0.02 (1.6x the 0.0128 observed, 0.3 % of C_D).
    assert!((cl - s3d.ref_cl).abs() < 0.02, "DFG 3D-1Z C_L = {cl:.5} vs published {:.6}", s3d.ref_cl);
    // Pressure drop between the stagnation points: 10 % (probe offset 0.4 cell from the surface, staircase body, lattice
    // pressure noise).
    assert!(rel(dp, s3d.ref_dp_pa) < 0.10, "DFG 3D-1Z dp = {dp:.4} Pa vs published {:.4} Pa", s3d.ref_dp_pa);
}

//! Passive RK2 Lagrangian tracers in a body-force-driven 2D periodic plane Poiseuille channel
//! (`96 × 26` cells, `L = 0.096 m`, `H = 0.024 m` between bounce-back walls `y = ±0.012 m`,
//! `ρ = 1000 kg/m³`, `ν = 3.2e-4 m²/s`, `μ = 0.32 Pa·s`, target `U_mean = 0.05 m/s`,
//! `Re_H = 3.75`, `u_ref = 0.2 m/s`, `u_lat = 0.05` -> `τ = 0.74`).
//!
//! A uniform streamwise body force `f_x = Δp_0 / L = 12·μ·U_mean / H²` (`Δp_0 = 32 Pa` over `L`)
//! drives an exact periodic fully developed Poiseuille profile without open-boundary impedance loss:
//! `u(y) = U_cl · 4 · (y'/H) · (1 − y'/H)` with independent analytical centerline velocity
//! `U_cl = 1.5 · U_mean = 0.075 m/s`. The centerline probe matches `1.5 · U_mean` within 5 %,
//! three passive tracers at `y = [0, 0.006, -0.008] m` match the independent analytical parabolic
//! profile within 3 % with negligible vertical drift, and exert zero perturbation on the fluid.

use crate::common::*;

const RHO: f64 = 1000.0;
const NU: f64 = 3.2e-4;
const U_MEAN: f64 = 0.05;
const LX: f64 = 0.096;
const LY: f64 = 0.026;
const H_EFF: f64 = 0.024; // 24 fluid rows at dx = 0.001 m

fn build_poiseuille(seeded: bool) -> Project {
    let mut bld = B::new("Poiseuille passive tracers", "");
    let dom = bld.add(
        "cfd_domain",
        "Channel",
        0.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(96)),
            ("fluid", ch("Custom")),
            ("rho", n(RHO)),
            ("nu", n(NU)),
            ("gravity", b(false)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("init_flow", b(false)),
            ("bc_x", ch("Periodic")),
            ("bc_y", ch("No-slip walls")),
            ("u_ref", n(0.2)),
            ("u_lat", n(0.05)),
            ("t_ramp", n(0.0)),
            ("frame_px", i(96)),
        ],
    );
    bld.set_geom(dom, rect_asset("Channel", [0.0, 0.0], [LX, LY], 0.0));

    // Uniform body force across the full periodic channel: Δp_0 / L = 12·μ·U_mean / H²
    let dp_drive = 12.0 * RHO * NU * U_MEAN * LX / (H_EFF * H_EFF);
    let drive = bld.add(
        "cfd_body",
        "BodyForce",
        -120.0,
        120.0,
        &[
            ("source", ch("Porous / fan blockage")),
            ("porous_center", v3(0.0, 0.0, 0.0)),
            ("porous_size", v3(LX, LY, 1.0)),
            ("porous_k", n(0.0)),
            ("forchheimer_c2", n(0.0)),
            ("fan_dp0", n(dp_drive)),
            ("fan_dir", v3(1.0, 0.0, 0.0)),
            ("fan_slope", n(0.0)),
        ],
    );
    bld.con(drive, "domain", dom, "objects");

    let probe = bld.add("cfd_probe", "CenterProbe", 200.0, 0.0, &[("pos", v3(0.0, 0.0, 0.0))]);
    bld.con(probe, "domain", dom, "objects");

    if seeded {
        for (idx, (name, y)) in [
            ("P_center", 0.0),
            ("P_mid", 0.006),
            ("P_near", -0.008),
        ]
        .iter()
        .enumerate()
        {
            let ps = bld.add(
                "cfd_particles",
                name,
                100.0 + 120.0 * (idx as f32),
                120.0,
                &[
                    ("mode", ch("Passive tracers (one-way)")),
                    ("count", i(1)),
                    ("rho_p", n(RHO)),
                    ("diameter", n(1e-4)),
                    ("region", ch("Point / single particle")),
                    ("center", v3(-0.02, *y, 0.0)),
                ],
            );
            bld.con(ps, "domain", dom, "objects");
        }
    }

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    // Viscous diffusion time t_diff = H² / (π²·ν) = 0.182 s -> t_end = 1.2 s (> 6.5 t_diff, < 0.2 % transient)
    p.study.t_end = 1.2;
    p.study.dt = 0.04;
    p.study.out_dt = 0.04;
    p
}

#[test]
fn particles_passive_follow_poiseuille() {
    if omp::cfd::helper::locate_lbm().is_none()
        || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true)
    {
        eprintln!("skipped: no omp-lbm helper or no compute device");
        return;
    }

    let r_ctrl = run(&build_poiseuille(false), 0);
    let r_part = run(&build_poiseuille(true), 0);

    let u_center_exact = 1.5 * U_MEAN;
    let u_center = last(&r_ctrl, "CenterProbe", "velocity x");
    assert!(
        rel(u_center, u_center_exact) < 0.05,
        "centerline velocity vx = {u_center:.6} m/s vs analytical 1.5·U_mean = {u_center_exact:.6} m/s"
    );

    let y_bot = -0.5 * H_EFF;
    for (name, y) in [("P_center", 0.0), ("P_mid", 0.006), ("P_near", -0.008)] {
        let yp = y - y_bot;
        let u_exact = u_center_exact * 4.0 * (yp / H_EFF) * (1.0 - yp / H_EFF);
        let vx = last(&r_part, name, "mean vx");
        let y_end = last(&r_part, name, "mean y");
        assert!(
            (y_end - y).abs() < 1.0e-5,
            "{name} drifted vertically: {y_end} vs {y}"
        );
        assert!(
            rel(vx, u_exact) < 0.03,
            "{name} at y={y}: vx={vx:.6} m/s vs analytical parabolic={u_exact:.6} m/s"
        );
    }

    let u_part = last(&r_part, "CenterProbe", "velocity x");
    assert!(
        rel(u_part, u_center) < 1.0e-6,
        "passive tracers perturbed fluid velocity: {u_part:.8} vs {u_center:.8}"
    );
}

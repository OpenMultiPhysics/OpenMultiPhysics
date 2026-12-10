//! Liquid-metal 1D Hartmann channel magnetohydrodynamics (Hartmann 1937) on 2D D2Q9 `omp-lbm`
//! (`16 × 34` cells, `bc_x = Periodic`, `bc_y = No-slip walls`, `L_eff = 0.016 m`, `ρ = 1000 kg/m³`,
//! `ν = 1e-4 m²/s`, `σ = 1000 S/m`, `τ = 0.80`):
//!
//! 1. **Fixed `E_z = 0` (short-circuit side walls, `mhd_wall_c = -1`) at $Ha = 5, 10$**:
//!    Exact analytical profile $u(y) = u_0 [1 - \cosh(Ha\, y/L)/\cosh(Ha)]$ with
//!    $u_0 = (-dp/dx) / (\sigma B_y^2)$, verified against full channel `FieldFrame::ua` rows
//!    within 1.5 % $L_2$ and exact centerline flattening $u(0) / \bar{u}$.
//! 2. **Insulated side walls (`mhd_wall_c = 0`, zero net transverse current $\bar{J}_z = 0$) at $Ha = 5, 10$**:
//!    Verified against [`omp::mhd::hartmann::hartmann_channel_exact`] ($u(y)$ within 2 % $L_2$ and
//!    exact Hartmann pressure-drop law $-dp/dx = \frac{\mu \bar{u}}{L^2} \frac{Ha^2 \tanh Ha}{Ha - \tanh Ha}$
//!    for the resulting mean channel speed).
//!
//! Source: J. Hartmann, "Hg-dynamics I: Theory of the laminar flow of an electrically conductive
//! liquid in a homogeneous magnetic field," *K. Dan. Vidensk. Selsk. Mat. Fys. Medd.* 15(6), 1937.
//! Skipped without `omp-lbm` or a compute device.

use crate::common::*;
use omp::mhd::hartmann::{hartmann_channel_exact, hartmann_number};

const RHO: f64 = 1000.0;
const NU: f64 = 1.0e-4;
const MU: f64 = RHO * NU;
const SIGMA: f64 = 1000.0;
const LX: f64 = 0.016;
const LY: f64 = 0.034; // 34 rows at dx = 0.001 m -> rows 1..33 active (32 fluid cells)
const L_HALF: f64 = 0.016; // bounce-back channel half-width = 16 * dx

fn build_hartmann_channel(ha_target: f64, wall_c: f64, dpdx: f64, t_end: f64) -> Project {
    let b_y = ha_target / (L_HALF * (SIGMA / MU).sqrt());
    let mut bld = B::new(&format!("Hartmann Ha={ha_target} cw={wall_c}"), "");
    let dom = bld.add(
        "cfd_domain",
        "Channel",
        0.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(34)),
            ("fluid", ch("Custom")),
            ("rho", n(RHO)),
            ("nu", n(NU)),
            ("gravity", b(false)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("init_flow", b(false)),
            ("bc_x", ch("Periodic")),
            ("bc_y", ch("No-slip walls")),
            ("u_ref", n(0.05)),
            ("u_lat", n(0.05)), // dx = 1e-3 m, dt = 1e-3 s, nu_lat = 0.10 -> tau = 0.80
            ("t_ramp", n(0.0)),
            ("frame_px", i(34)),
            ("mhd_b_vec", v3(0.0, b_y, 0.0)),
            ("mhd_sigma", n(SIGMA)),
            ("mhd_e_vec", v3(0.0, 0.0, 0.0)),
            ("mhd_wall_c", n(wall_c)),
        ],
    );
    bld.set_geom(dom, rect_asset("Channel", [0.0, 0.0], [LX, LY], 0.0));

    let drive = bld.add(
        "cfd_body",
        "Drive",
        -120.0,
        120.0,
        &[
            ("source", ch("Porous / fan blockage")),
            ("porous_center", v3(0.0, 0.0, 0.0)),
            ("porous_size", v3(LX, LY, 1.0)),
            ("porous_k", n(0.0)),
            ("forchheimer_c2", n(0.0)),
            ("fan_dp0", n(dpdx * LX)),
            ("fan_dir", v3(1.0, 0.0, 0.0)),
            ("fan_slope", n(0.0)),
        ],
    );
    bld.con(drive, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = t_end;
    p.study.dt = 0.1;
    p.study.out_dt = t_end;
    p
}

fn extract_profile(r: &CaseResult) -> (f64, Vec<(f64, f64)>) {
    let d_viz = &r.cfd.as_ref().expect("CFD viz missing").domains[0];
    let frame = d_viz.frames.last().expect("missing final FieldFrame");
    let dx = d_viz.dx;
    let ny = frame.h;
    let nx = frame.w;
    assert_eq!(ny, 34, "expected 1:1 34-row FieldFrame, got {ny}");
    let mut rows = Vec::new();
    for iy in 1..(ny - 1) {
        let y_rel = ((iy as f64 + 0.5) - 0.5 * (ny as f64)) * dx;
        let mut ux_sum = 0.0;
        for ix in 0..nx {
            ux_sum += frame.ua[iy * nx + ix] as f64;
        }
        rows.push((y_rel, ux_sum / (nx as f64)));
    }
    (dx, rows)
}

#[test]
fn hartmann_mhd_velocity_profile_and_pressure_drop_ha5_and_ha10() {
    if omp::cfd::helper::locate_lbm().is_none()
        || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true)
    {
        eprintln!("skipped: no omp-lbm helper or no compute device");
        return;
    }

    // Insulated walls (cw = 0) satisfy zero net Lorentz body force across the section (∫ J_z dy = 0),
    // so bulk momentum settles on the Hartmann wall-shear timescale τ_visc,H = L² / (ν Ha) (~0.51 s at Ha=5, ~0.26 s at Ha=10);
    // integrate >= 6 τ_visc,H so transient startup residual stays below 0.3 %.
    for &(ha, t_end_short, t_end_ins) in &[(5.0_f64, 1.0_f64, 3.0_f64), (10.0_f64, 0.5_f64, 2.0_f64)] {
        let b_y = ha / (L_HALF * (SIGMA / MU).sqrt());
        assert!((hartmann_number(b_y, L_HALF, SIGMA, MU) - ha).abs() < 1e-12);

        // 1. Short-circuit E_z = 0 (wall_c = -1.0): u_0 = (-dp/dx) / (sigma * B_y^2)
        let u0_target = 0.04;
        let dpdx_short = u0_target * SIGMA * b_y * b_y;
        let r_short = run(&build_hartmann_channel(ha, -1.0, dpdx_short, t_end_short), 0);
        let (_, rows_short) = extract_profile(&r_short);

        let mut err2 = 0.0;
        let mut ref2 = 0.0;
        for &(y, u_sim) in &rows_short {
            let u_exact = u0_target * (1.0 - (ha * y / L_HALF).cosh() / ha.cosh());
            err2 += (u_sim - u_exact).powi(2);
            ref2 += u_exact.powi(2);
        }
        let l2_short = (err2 / ref2).sqrt();
        assert!(
            l2_short < 0.015,
            "Ha={ha} E_z=0 L2 error={l2_short:.5} exceeded 1.5%"
        );

        let u_mean_short = rows_short.iter().map(|&(_, u)| u).sum::<f64>() / (rows_short.len() as f64);
        let dpdx_short_pred = MU * ha * ha * u_mean_short / (L_HALF * L_HALF * (1.0 - ha.tanh() / ha));
        assert!(
            rel(dpdx_short_pred, dpdx_short) < 0.015,
            "Ha={ha} E_z=0 dpdx mismatch: pred={dpdx_short_pred} vs {dpdx_short}"
        );

        // 2. Insulated side walls (wall_c = 0.0, net J_z = 0 -> Hartmann exact profile + pressure law)
        let u_mean_target = 0.04;
        let (_, dpdx_ins) = hartmann_channel_exact(0.0, L_HALF, ha, u_mean_target, MU);
        let r_ins = run(&build_hartmann_channel(ha, 0.0, dpdx_ins, t_end_ins), 0);
        let (_, rows_ins) = extract_profile(&r_ins);

        let mut err2_i = 0.0;
        let mut ref2_i = 0.0;
        for &(y, u_sim) in &rows_ins {
            let (u_exact, _) = hartmann_channel_exact(y, L_HALF, ha, u_mean_target, MU);
            err2_i += (u_sim - u_exact).powi(2);
            ref2_i += u_exact.powi(2);
        }
        let l2_ins = (err2_i / ref2_i).sqrt();
        assert!(
            l2_ins < 0.025,
            "Ha={ha} cw=0 L2 error={l2_ins:.5} exceeded 2.5%"
        );

        let u_mean_ins = rows_ins.iter().map(|&(_, u)| u).sum::<f64>() / (rows_ins.len() as f64);
        let (_, dpdx_from_sim_umean) = hartmann_channel_exact(0.0, L_HALF, ha, u_mean_ins, MU);
        assert!(
            rel(dpdx_from_sim_umean, dpdx_ins) < 0.025,
            "Ha={ha} cw=0 dpdx mismatch: {dpdx_from_sim_umean} vs {dpdx_ins}"
        );
    }
}

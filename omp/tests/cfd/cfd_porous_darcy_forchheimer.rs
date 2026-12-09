//! 2D plug channel with a porous / axial-fan blockage zone (`cfd_body` in
//! `"Porous / fan blockage"` mode, `64 × 16` D2Q9 lattice, `dx = 0.01 m`, `bc_x = Far field`,
//! `bc_y = Periodic`, `ρ = 1.2 kg/m³`, `ν = 0.02 m²/s`, `τ = 0.80`):
//!
//! 1. **Darcy–Forchheimer drag**: steady uniform plug flow across a 20-cell porous slab
//!    (`L = 0.20 m`, `K = 4.0e-3 m²`, `C₂ = 5.0 1/m`) satisfies the 1D steady momentum balance
//!    `Δp = p_up − p_down = (ρ·ν/K)·U·L + ρ·C₂·U²·L` (Darcy & Forchheimer terms each contribute
//!    roughly half of `Δp ≈ 2.1 Pa` at `U ≈ 0.92 m/s`, `Ma ≈ 0.08`). Tolerance: 5 % on `Δp`
//!    (covers ~1 % LBM weak-compressibility `Δρ/ρ ≈ Δp/(ρ·c_s²)` and finite-box transient),
//!    plus `Δp > 1.3 · Δp_Darcy` to prove both linear and quadratic drag terms are active.
//! 2. **Axial fan curve**: pure fan blockage (`K = 0`, `C₂ = 0`, `L_fan = 0.10 m`, `Δp₀ = 4.0 Pa`,
//!    `k_fan = 40.0 Pa·s²/m²`, `fan_dir = +x`) in initially quiescent fluid (`U∞ = 0`) drives
//!    positive flow (`U > 0.05 m/s`, analytic operating point `2·ρ·c_s·U = Δp₀ − k_fan·U² =>
//!    U ≈ 0.123 m/s`) and matches the fan-curve pressure rise `p_down − p_up = Δp₀ − k_fan·U²`
//!    within 5 %.
//!
//! Source: Darcy (1856) / Forchheimer (1901) momentum balance; Guo et al. (2002) LBM forcing.
//! Skipped without `omp-lbm` or a compute device.

use crate::common::*;

const RHO: f64 = 1.2;
const NU: f64 = 0.02;

fn porous_channel(
    title: &str,
    u_inf: f64,
    init_flow: bool,
    box_len: f64,
    k_perm: f64,
    c2: f64,
    fan_dp0: f64,
    fan_slope: f64,
) -> Project {
    let mut bld = B::new(title, "");
    let dom = bld.add(
        "cfd_domain",
        "Channel",
        0.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(64)),
            ("fluid", ch("Custom")),
            ("rho", n(RHO)),
            ("nu", n(NU)),
            ("gravity", b(false)),
            ("u_inf", f(FnSpec::Const { v: u_inf })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("init_flow", b(init_flow)),
            ("bc_x", ch("Far field (free stream)")),
            ("bc_y", ch("Periodic")),
            ("u_ref", n(1.0)),
            ("u_lat", n(0.05)), // dt = 5e-4 s, dx = 0.01 m, ν_lat = 0.10, τ = 0.80
            ("frame_px", i(32)),
        ],
    );
    // 64 x 16 cells, x in [-0.32, 0.32], y in [-0.08, 0.08]
    bld.set_geom(dom, rect_asset("Channel", [0.0, 0.0], [0.64, 0.16], 0.0));

    let zone = bld.add(
        "cfd_body",
        "Zone",
        0.0,
        120.0,
        &[
            ("source", ch("Porous / fan blockage")),
            ("porous_center", v3(0.0, 0.0, 0.0)),
            ("porous_size", v3(box_len, 0.20, 1.0)),
            ("porous_k", n(k_perm)),
            ("forchheimer_c2", n(c2)),
            ("fan_dp0", n(fan_dp0)),
            ("fan_dir", v3(1.0, 0.0, 0.0)),
            ("fan_slope", n(fan_slope)),
        ],
    );
    let up = bld.add(
        "cfd_probe",
        "Up",
        -150.0,
        120.0,
        &[
            ("pos", v3(-0.22, 0.0, 0.0)),
            ("ref_probe", Value::Text("Down".into())),
        ],
    );
    let down = bld.add(
        "cfd_probe",
        "Down",
        150.0,
        120.0,
        &[("pos", v3(0.22, 0.0, 0.0))],
    );
    bld.con(zone, "domain", dom, "objects");
    bld.con(up, "domain", dom, "objects");
    bld.con(down, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.80; // 1600 LBM steps (~14 acoustic transits)
    p.study.dt = 0.04;
    p.study.out_dt = 0.04;
    p
}

#[test]
fn porous_darcy_forchheimer_and_fan_curve() {
    if omp::cfd::helper::locate_lbm().is_none()
        || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true)
    {
        eprintln!("skipped: no omp-lbm helper or no compute device");
        return;
    }

    // 1. Darcy-Forchheimer pressure drop across a 20-cell porous slab (L = 0.20 m)
    let l_porous = 0.20;
    let k_perm = 4.0e-3;
    let c2 = 5.0;
    let p_df = porous_channel(
        "Darcy-Forchheimer channel",
        1.0,
        true,
        l_porous,
        k_perm,
        c2,
        0.0,
        0.0,
    );
    let r_df = run(&p_df, 0);

    let u_up = last(&r_df, "Up", "velocity x");
    let u_down = last(&r_df, "Down", "velocity x");
    let u_mean = 0.5 * (u_up + u_down);
    assert!(
        u_mean > 0.5,
        "porous channel flow stalled: u_up = {u_up:.4}, u_down = {u_down:.4} m/s"
    );
    // Weakly compressible continuity across Δρ/ρ ≈ 1.3 %
    assert!(
        rel(u_up, u_down) < 0.03,
        "plug channel continuity mismatch: u_up = {u_up:.4} vs u_down = {u_down:.4} m/s"
    );

    let dp_meas = last(&r_df, "Up", "pressure difference");
    let dp_darcy = (RHO * NU / k_perm) * u_mean * l_porous;
    let dp_forch = RHO * c2 * u_mean * u_mean * l_porous;
    let dp_exact = dp_darcy + dp_forch;
    // 5 % tolerance covers ~1 % weak compressibility (Δρ/ρ ≈ Δp/(ρ·c_s²)) and finite-time settling
    assert!(
        rel(dp_meas, dp_exact) < 0.05,
        "Darcy-Forchheimer Δp = {dp_meas:.4} Pa vs analytic {dp_exact:.4} Pa \
         (Darcy {dp_darcy:.4} + Forchheimer {dp_forch:.4} Pa at U = {u_mean:.4} m/s)"
    );
    assert!(
        dp_meas > 1.3 * dp_darcy,
        "Forchheimer quadratic drag missing: Δp = {dp_meas:.4} Pa vs Darcy-only {dp_darcy:.4} Pa"
    );

    // 2. Pure axial fan blockage drives positive flow and pressure rise Δp = Δp₀ − k_fan·U²
    let l_fan = 0.10;
    let fan_dp0 = 4.0;
    let fan_slope = 40.0;
    let p_fan = porous_channel(
        "Axial fan channel",
        0.0,
        false,
        l_fan,
        0.0,
        0.0,
        fan_dp0,
        fan_slope,
    );
    let r_fan = run(&p_fan, 0);

    let u_fan_up = last(&r_fan, "Up", "velocity x");
    let u_fan_down = last(&r_fan, "Down", "velocity x");
    let u_fan = 0.5 * (u_fan_up + u_fan_down);
    assert!(
        u_fan > 0.05,
        "axial fan failed to drive positive flow: u_up = {u_fan_up:.4}, u_down = {u_fan_down:.4} m/s"
    );

    let dp_rise_meas = last(&r_fan, "Down", "gauge pressure") - last(&r_fan, "Up", "gauge pressure");
    let dp_rise_exact = fan_dp0 - fan_slope * u_fan * u_fan;
    assert!(
        dp_rise_meas > 0.0,
        "axial fan pressure rise must be positive: got {dp_rise_meas:.4} Pa"
    );
    // 5 % tolerance covers ~2 % weak compressibility and 3-pass semi-implicit fan-slope solver
    assert!(
        rel(dp_rise_meas, dp_rise_exact) < 0.05,
        "fan pressure rise Δp = {dp_rise_meas:.4} Pa vs curve Δp₀ − k_fan·U² = {dp_rise_exact:.4} Pa \
         (U = {u_fan:.4} m/s)"
    );
}

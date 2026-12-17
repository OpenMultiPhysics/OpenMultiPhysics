//! Laminar circular-pipe thermal development (Graetz problem) and fully developed Nusselt numbers
//! in the hydraulic network (`hyd_pipe`).
//!
//! Analytic reference (Graetz 1883/1885; Shah & London 1978, *Laminar Flow Forced Convection in
//! Ducts*, Tables 6 & 7; Incropera et al., *Fundamentals of Heat and Mass Transfer*, §8.4):
//! * Fully developed laminar flow (Re < 2300) in a smooth circular pipe:
//!   - Uniform wall temperature (T-BC): Nu_T = 3.657 (exact eigenvalue 3.6568), independent of Re and Pr.
//!   - Uniform wall heat flux (H-BC): Nu_H = 48/11 = 4.364 (4.3636...), independent of Re and Pr.
//!   - Hydrodynamic Darcy friction factor (Hagen–Poiseuille): f = 64 / Re, Δp = 128 μ L Q / (π D⁴).
//! * Thermal entry region (Graetz number Gz = (D/x) Re Pr): local and mean Nusselt numbers exceed
//!   the developed asymptotes for x / (D Re Pr) ≲ 0.05 (e.g. Hausen correlation).
//!
//! Current `hyd_pipe` model behavior (`omp::hyd::friction::nusselt`):
//! * Returns constant `NU_LAM = 3.66` for all laminar flows (Re ≤ 2300), which matches the
//!   developed uniform-wall-temperature asymptote Nu_T = 3.657 within 0.09 % (< 1 % criterion).
//! * Documented model limits (absent in the current 1D `hyd_pipe` correlation):
//!   1. No thermal entry-length (Graetz) enhancement for short pipes / high Gz (Nu is independent
//!      of L/D and Re throughout the laminar regime).
//!   2. No separate uniform-heat-flux branch (Nu_H = 4.364): a pipe heated by a constant heat
//!      source still uses Nu = 3.66 (16 % below Nu_H = 4.364).
//!
//! Verified in `StudyKind::Static` for water at T_in = 300 K in a 20 mm × 2 m pipe (12 upwind
//! subvolumes) at Re ≈ 500 and Re ≈ 1500: implied Nu from the exact 12-cell upwind energy balance
//! matches Nu_T = 3.657 within 1 %, Hagen–Poiseuille pressure drop matches within 1 %, and energy
//! conservation holds for both constant-temperature and constant-heat-flux walls.

use crate::common::*;
use omp::hyd::fluid::{P_ATM, fluid};
use omp::hyd::friction;
use std::f64::consts::PI;

const NU_T_EXACT: f64 = 3.657;
#[allow(dead_code)]
const NU_H_EXACT: f64 = 48.0 / 11.0; // 4.3636... (documented limit: hyd_pipe uses NU_LAM = 3.66)

/// Runs a laminar heated water pipe (`len` m, `d_mm` mm, `nsub` upwind subvolumes, flow `q_lpm` L/min)
/// with a constant wall temperature `T_w = 310 K` and returns `(Re, Nu_implied, dp_ratio, q_balance_rel)`.
fn run_const_wall_temp(q_lpm: f64, len: f64, d_mm: f64, nsub: i64) -> (f64, f64, f64, f64) {
    let t_in = 300.0;
    let t_wall = 310.0;
    let d = d_mm * 1e-3;

    let mut bld = B::new("Graetz laminar pipe (constant Tw)", "");
    let src = bld.add(
        "hyd_ambient",
        "Source",
        0.0,
        0.0,
        &[("mode", ch("Flow source")), ("q", f(FnSpec::Const { v: q_lpm })), ("T", f(FnSpec::Const { v: t_in }))],
    );
    let pipe = bld.add("hyd_pipe", "Pipe", 200.0, 0.0, &[("len", n(len)), ("d", n(d_mm)), ("nsub", i(nsub))]);
    let out = bld.add("hyd_ambient", "Outlet", 400.0, 0.0, &[("T", f(FnSpec::Const { v: t_in }))]);
    let wall = bld.add("th_temperature", "Wall", 200.0, 150.0, &[("T", f(FnSpec::Const { v: t_wall }))]);
    bld.con(src, "node", pipe, "in");
    bld.con(pipe, "out", out, "node");
    bld.con(wall, "node", pipe, "heat");

    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);

    let re = last(&r, "Pipe", "Reynolds number");
    let q_wall = last(&r, "Pipe", "heat from wall");
    let t_pipe_in = last(&r, "Pipe", "inlet temperature");
    let t_pipe_out = last(&r, "Pipe", "outlet temperature");
    let t_mean = last(&r, "Pipe", "temperature");
    let dp = last(&r, "Pipe", "pressure drop");
    let flow_lpm = last(&r, "Pipe", "flow");

    let water = fluid("Water").unwrap();
    let pr = water.props(t_mean, P_ATM);
    let q_vol = flow_lpm / 60_000.0;
    let mdot = pr.rho * q_vol;

    // Exact N-cell upwind relaxation: (T_w - T_out)/(T_w - T_in) = (1 + a/N)^(-N), a = h pi D L / (mdot cp)
    let ratio = (t_wall - t_pipe_out) / (t_wall - t_pipe_in);
    let n_f = nsub as f64;
    let a = n_f * (ratio.powf(-1.0 / n_f) - 1.0);
    let h_implied = a * mdot * pr.cp / (PI * d * len);
    let nu_implied = h_implied * d / pr.k;

    // Hagen-Poiseuille pressure drop
    let dp_exact = 128.0 * pr.mu * len * q_vol / (PI * d.powi(4));
    let q_adv = mdot * pr.cp * (t_pipe_out - t_pipe_in);
    let q_bal = (q_wall - q_adv).abs() / q_wall.abs().max(1e-12);

    (re, nu_implied, dp / dp_exact, q_bal)
}

#[test]
fn graetz_laminar_developed_nusselt_and_limits() {
    // Direct correlation check across laminar Reynolds numbers (Re < 2300)
    for &re in &[10.0, 200.0, 1000.0, 2200.0] {
        let nu = friction::nusselt(re, 5.5);
        assert_rel_close(nu, NU_T_EXACT, 0.01, &format!("friction::nusselt(Re={re}) vs Graetz Nu_T"));
    }

    // Network runs at two laminar Reynolds numbers (Re ≈ 500 and Re ≈ 1500)
    let (re1, nu1, dp_r1, qbal1) = run_const_wall_temp(0.4, 2.0, 20.0, 12);
    let (re2, nu2, dp_r2, qbal2) = run_const_wall_temp(1.2, 2.0, 20.0, 12);
    assert!(re1 > 300.0 && re1 < 800.0, "expected laminar Re ~ 500, got {re1}");
    assert!(re2 > 1000.0 && re2 < 2000.0, "expected laminar Re ~ 1500, got {re2}");

    assert_rel_close(nu1, NU_T_EXACT, 0.01, "laminar pipe Re ~ 500 implied Nu vs Graetz Nu_T = 3.657");
    assert_rel_close(nu2, NU_T_EXACT, 0.01, "laminar pipe Re ~ 1500 implied Nu vs Graetz Nu_T = 3.657");
    assert_rel_close(dp_r1, 1.0, 0.01, "laminar pipe Re ~ 500 Hagen-Poiseuille pressure drop");
    assert_rel_close(dp_r2, 1.0, 0.01, "laminar pipe Re ~ 1500 Hagen-Poiseuille pressure drop");
    assert!(qbal1 < 0.01 && qbal2 < 0.01, "energy balance mismatch: {qbal1:.3e}, {qbal2:.3e}");

    // Constant-heat-flux wall check: verifies energy conservation and documents that hyd_pipe
    // currently applies NU_LAM = 3.66 rather than the uniform-flux asymptote Nu_H = 4.364.
    let mut bld = B::new("Graetz laminar pipe (constant heat flux)", "");
    let src = bld.add(
        "hyd_ambient",
        "Source",
        0.0,
        0.0,
        &[("mode", ch("Flow source")), ("q", f(FnSpec::Const { v: 0.4 })), ("T", f(FnSpec::Const { v: 300.0 }))],
    );
    let pipe = bld.add("hyd_pipe", "Pipe", 200.0, 0.0, &[("len", n(2.0)), ("d", n(20.0)), ("nsub", i(12))]);
    let out = bld.add("hyd_ambient", "Outlet", 400.0, 0.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    let wnode = bld.add("th_mass", "WallNode", 200.0, 150.0, &[("c", n(1.0)), ("T0", n(300.0))]);
    let htr = bld.add("th_heat_source", "Heater", 200.0, 260.0, &[("P", f(FnSpec::Const { v: 50.0 }))]);
    bld.con(src, "node", pipe, "in");
    bld.con(pipe, "out", out, "node");
    bld.con(wnode, "node", pipe, "heat");
    bld.con(htr, "node", wnode, "node");
    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    p.study.gravity = [0.0; 3];
    let r_q = run(&p, 0);

    let q_in = last(&r_q, "Pipe", "heat from wall");
    let tw = last(&r_q, "WallNode", "temperature");
    let t_mean = last(&r_q, "Pipe", "temperature");
    assert_rel_close(q_in, 50.0, 0.005, "constant-flux pipe heat conservation");
    let pr = fluid("Water").unwrap().props(t_mean, P_ATM);
    let h_q = q_in / (PI * 0.02 * 2.0 * (tw - t_mean));
    let nu_q = h_q * 0.02 / pr.k;
    // Current built-in correlation uses NU_LAM = 3.66 even under uniform wall heat flux
    assert_rel_close(nu_q, NU_T_EXACT, 0.01, "constant-flux pipe uses built-in laminar Nu = 3.66 (Nu_H = 4.364 not yet separated)");
}

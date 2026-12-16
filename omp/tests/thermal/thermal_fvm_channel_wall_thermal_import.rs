//! The `thermal` interface of `fvm_flow_2d` imports the wall condition from the wired heat boundary at assembly (one way).
//!
//! Example `th_fvm_channel_wall_thermal_import_cases`: laminar channel (rho = 1, mu = 1e-3, c_p = 1000 J/(kg K), k = 1 W/(m K),
//! 2 m x 0.1 m, 1 m deep, parabolic inlet 1 m/s at 300 K, so m_dot c_p = 100 W/K and Re_Dh = 200). 'Fixed wall' has the wall condition
//! 'Fixed temperature' with t_wall not set: the wired Fixed Temperature gives 350 K (case 0) or 250 K (case 1). 'Heated wall' has
//! 'Heat flux' with q_wall not set: the wired Heat Flow Source (value 500, read as W/m^2) gives the flux density.
//! * The flow does not depend on temperature and the energy equation is linear, so the wall heat flow into the fluid is odd in
//!   T_w - T_in: Q(350 K) = -Q(250 K) (the cases differ by the sign of the 50 K difference only), 1e-4 relative (solver tolerance).
//!   Were the wired value ignored, the default wall temperature 323.15 K would give the same Q in both cases.
//! * Magnitude: the fully developed estimate Q = m_dot c_p (T_w - T_in) (1 - exp(-Nu k 2 L / (D_h m_dot c_p))), Nu = 7.5407
//!   (Shah and London, parallel plates at constant wall temperature), D_h = 0.2 m, is 3.89 kW; the thermal entrance region of a
//!   developed profile raises the heat flow, so Q lies between 1.0 and 1.08 times the estimate (the finite-volume run gives +3.5 %).
//! * Heat-flux wall: Q = q 2 L depth = 500 x 4 = 2000 W exactly (the flux is the boundary condition, 1e-4), the same in both
//!   cases, and the heat the stream gains equals it: the bulk temperature rises by Q / (m_dot c_p) = 20 K (checked as the energy
//!   balance of the heat flow with the inlet mass flow, m_dot = 0.1 kg/s).
//! A comparison with the energy balance at the outlet needs the bulk temperature, which the component does not report, so the
//! bulk rise is not asserted separately.

use crate::common::*;

#[test]
fn thermal_fvm_channel_wall_thermal_import() {
    let p = demo_id("th_fvm_channel_wall_thermal_import_cases");
    assert!(validation_errors(&p).is_empty(), "{:?}", validation_errors(&p));
    let (hot, cold) = (run(&p, 0), run(&p, 1));
    let q = |r: &CaseResult, c: &str| last(r, c, "wall heat flow into the fluid");
    let (qh, qc) = (q(&hot, "Fixed wall"), q(&cold, "Fixed wall"));
    // direction and oddness
    assert!(qh > 0.0 && qc < 0.0, "hot wall heats the fluid ({qh} W), cold wall cools it ({qc} W)");
    assert!((qh + qc).abs() < 1e-4 * qh.abs(), "Q(350 K) = {qh} W vs Q(250 K) = {qc} W");
    // magnitude against the fully developed estimate
    let (mcp, nu, k, l, dh): (f64, f64, f64, f64, f64) = (0.1 * 1000.0, 7.5407, 1.0, 2.0, 0.2);
    let estimate = mcp * 50.0 * (1.0 - (-nu * k * 2.0 * l / (dh * mcp)).exp());
    assert!(qh > estimate && qh < 1.08 * estimate, "Q = {qh} W vs fully developed estimate {estimate} W");
    // heat-flux wall
    for (label, r) in [("hot case", &hot), ("cold case", &cold)] {
        let qf = q(r, "Heated wall");
        assert!(
            rel(qf, 500.0 * 2.0 * l) < 1e-4,
            "{label}: heat-flux wall delivers {qf} W vs q 2 L = {} W",
            500.0 * 2.0 * l
        );
        assert!(
            rel(last(r, "Heated wall", "inlet mass flow"), 0.1) < 1e-6,
            "{label}: mass flow {}",
            last(r, "Heated wall", "inlet mass flow")
        );
    }
    assert!(
        (q(&hot, "Heated wall") - q(&cold, "Heated wall")).abs() < 1e-6 * 2000.0,
        "the heat-flux wall must not depend on the wall temperature case"
    );
}

#[test]
fn thermal_fvm_wired_overrides_hardcoded_and_supports_total_power_mode() {
    // 1. Even when t_wall / q_wall are explicitly present with conflicting hardcoded values,
    //    the wired thermal boundaries MUST take precedence.
    let mut p = demo_id("th_fvm_channel_wall_thermal_import_cases");
    for c in &mut p.components {
        if c.name == "Fixed wall" {
            c.params.insert("t_wall".into(), n(999.0));
        } else if c.name == "Heated wall" {
            c.params.insert("q_wall".into(), n(12345.0));
            c.params.insert("q_wall_mode".into(), ch("Total power (W)"));
        } else if c.name == "WallFlux" {
            // Total wall area = 2 * L * depth = 4 m^2; 2000 W total power -> 500 W/m^2 flux density.
            c.params.insert("P".into(), f(FnSpec::Const { v: 2000.0 }));
        }
    }
    assert!(validation_errors(&p).is_empty(), "{:?}", validation_errors(&p));
    let (hot, cold) = (run(&p, 0), run(&p, 1));
    let q = |r: &CaseResult, c: &str| last(r, c, "wall heat flow into the fluid");
    let (qh, qc) = (q(&hot, "Fixed wall"), q(&cold, "Fixed wall"));
    // Wired Fixed Temperature (350 K / 250 K) overrides hardcoded t_wall = 999 K: odd in T_w - T_in
    assert!(qh > 0.0 && qc < 0.0, "wired temperature must override hardcoded t_wall=999 K: {qh} W, {qc} W");
    assert!((qh + qc).abs() < 1e-4 * qh.abs(), "oddness with wired override: {qh} W vs {qc} W");
    // Wired Heat Flow Source (2000 W total power over 4 m^2 wall area) overrides hardcoded q_wall=12345
    let q_power = q(&hot, "Heated wall");
    assert!(rel(q_power, 2000.0) < 1e-4, "total-power mode expected 2000 W, got {q_power} W");
}

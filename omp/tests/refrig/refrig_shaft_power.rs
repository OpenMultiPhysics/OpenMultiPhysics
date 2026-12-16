//! Electrically driven A/C compressor on a Chrono shaft (DC motor → shaft → R-134a cycle):
//! 1. Dynamic startup (`ref_ecompressor_ac` with native Tillner-Roth EOS): the load torque the
//!    compressor puts on the shaft times the shaft speed is its shaft power `ṁ·(h2s − h1)/η_is`,
//!    at steady speed the motor's electromagnetic power `k·i·ω` supplies it, and the cabin thermal
//!    node closes its dynamic energy balance `C·ΔT = ∫(G·(T_amb − T) + Q_solar − Q_evap) dt`.
//! 2. Steady-state shaft-driven loop (same DC motor + Chrono shaft + quasi-steady R-134a cycle,
//!    zero shell loss): exact first-law loop closure `Q_cond = Q_evap + P_shaft` within 1e-3,
//!    shaft `torque·ω = P_shaft` within 1e-3, and motor `k·i·ω = P_shaft` within 1 %.

use crate::common::*;

#[test]
fn compressor_torque_times_speed_is_its_shaft_power() {
    // ---- 1. Dynamic startup check (motor → Chrono shaft → dynamic R-134a loop → cabin node) ----
    let mut p = demo_id("ref_ecompressor_ac");
    crate::set_comp_fluid(&mut p, "R-134a (Tillner-Roth EOS)");
    p.study.t_end = 60.0;
    let r = run(&p, 0);
    let (pw, tq, rpm) = (
        channel(&r, "Compressor", "shaft power"),
        channel(&r, "Compressor", "torque"),
        channel(&r, "Compressor", "speed"),
    );
    let mut n = 0;
    for k in 0..r.time.len() {
        if r.time[k] < 20.0 || pw[k] < 100.0 {
            continue;
        }
        let w = rpm[k] * std::f64::consts::PI / 30.0;
        assert!(rel(tq[k] * w, pw[k]) < 0.01, "t = {}: torque·ω {} W vs shaft power {} W", r.time[k], tq[k] * w, pw[k]);
        n += 1;
    }
    assert!(n > 10, "the compressor does not run");
    // steady speed at the end: electromagnetic power of the DC motor (k = 0.115 N·m/A) = compressor shaft power
    let i = last(&r, "MotorCurrent", "current");
    let w = last(&r, "CompressorShaft", "speed");
    let pm = 0.115 * i * w;
    assert!(rel(pm, *pw.last().unwrap()) < 0.03, "motor k·i·ω {pm} W vs compressor {} W", pw.last().unwrap());
    // Dynamic cabin thermal-node energy balance:
    // BodyShell is wired a = Cabin, b = Ambient, so its "heat flow" is G·(T_cabin − T_amb) leaving the cabin.
    // Hence C_cabin·(T − T0) = ∫(Q_solar − Q_body − Q_evap) dt.
    let (t_cab, q_ev, q_body) = (
        channel(&r, "Cabin", "temperature"),
        channel(&r, "Evaporator", "heat absorbed"),
        channel(&r, "BodyShell", "heat flow"),
    );
    let c_cabin = 60.0e3;
    let mut e_ev = 0.0;
    let mut e_net = 0.0;
    for k in 1..r.time.len() {
        let dt = r.time[k] - r.time[k - 1];
        let q_e = 0.5 * (q_ev[k] + q_ev[k - 1]);
        let q_b = 0.5 * (q_body[k] + q_body[k - 1]);
        e_ev += q_e * dt;
        e_net += (500.0 - q_b - q_e) * dt;
    }
    let du_cab = c_cabin * (*t_cab.last().unwrap() - t_cab[0]);
    assert!(e_ev > 1.0e5, "evaporator energy too small: {e_ev} J");
    assert!(
        (du_cab - e_net).abs() < 0.02 * e_ev,
        "cabin energy change {du_cab:.1} J vs ∫(Q_solar − Q_body − Q_evap) dt = {e_net:.1} J"
    );

    // ---- 2. Steady-state shaft-driven loop check: exact first-law closure Q_cond = Q_evap + P_shaft ----
    let mut ps = demo_id("ref_ecompressor_ac");
    crate::set_comp_fluid(&mut ps, "R-134a (Tillner-Roth EOS)");
    let comp_id = ps.components.iter().find(|c| c.kind == "ref_compressor").unwrap().id;
    ps.set(comp_id, "model", ch("Quasi-steady cycle"));
    ps.study.t_end = 10.0;
    let rs = run(&ps, 0);
    let pw_s = last(&rs, "Compressor", "shaft power");
    let tq_s = last(&rs, "Compressor", "torque");
    let rpm_s = last(&rs, "Compressor", "speed");
    let w_s = rpm_s * std::f64::consts::PI / 30.0;
    assert!(pw_s > 500.0, "quasi-steady shaft power too small: {pw_s} W");
    assert!(rel(tq_s * w_s, pw_s) < 1e-3, "steady torque·ω {} W vs shaft power {pw_s} W", tq_s * w_s);
    let pm_s = 0.115 * last(&rs, "MotorCurrent", "current") * last(&rs, "CompressorShaft", "speed");
    assert!(rel(pm_s, pw_s) < 0.01, "steady motor k·i·ω {pm_s} W vs compressor {pw_s} W");
    let (qc_s, qh_s) = (last(&rs, "Compressor", "cooling capacity"), last(&rs, "Compressor", "heating capacity"));
    assert!(
        rel(qh_s, qc_s + pw_s) < 1e-3,
        "steady-state first law: Q_cond = {qh_s} W vs Q_evap + P_shaft = {} W",
        qc_s + pw_s
    );
}

//! Coolant streams in both directions of heat exchange, with the pump turning forward and backward.
//!
//! Example `th_coolant_cooling_and_reversed_pump`: inlet at 300 K, a shaft-driven pump (6 L/min and 60 W at 3000 rpm,
//! rho = 1000 kg/m^3, c_p = 4000 J/(kg K), no pump heat), a coolant volume C = 500 J/K and a Coolant Flow of the same
//! flow into a 300 K drain. The loop 'Cool' turns forward (+3000 rpm, flow +6 L/min from 'in' to 'out') and its volume
//! starts at 400 K (the stream removes heat); the loop 'Warm' turns backwards (-3000 rpm, flow -6 L/min from 'out' to
//! 'in') and its volume starts at 200 K (the reversed stream draws 300 K fluid from the drain through 'WarmReturn' into
//! the volume and pushes volume fluid back through 'WarmPump' to the inlet). The stream conducts
//! G = |m_dot| c_p = 6/60000 * 1000 * 4000 = 400 W/K and each volume follows
//! T(t) = 300 K +/- 100 K exp(-t / tau), tau = C / G = 1.25 s. The load torque -sign(omega) P / |omega| opposes the
//! rotation: -0.191 N m forward and +0.191 N m backward.
//!
//! A second test (`reversed_pump_and_negative_th_flow_reverse_upwind_donor`) sets distinct temperatures on the two
//! ends (inlet 300 K, drain 400 K) so forward flow settles at 300 K while a backwards-turning `th_pump` and a negative
//! `th_flow` both reverse the upwind donor and settle at 400 K while conserving energy across the stream.

use crate::common::*;

const G: f64 = 6.0 / 60000.0 * 1000.0 * 4000.0; // m_dot c_p [W/K]
const C: f64 = 500.0;
const T_IN: f64 = 300.0;

#[test]
fn thermal_coolant_cooling_and_reversed_pump() {
    let p = demo_id("th_coolant_cooling_and_reversed_pump");
    assert!(validation_errors(&p).is_empty(), "{:?}", validation_errors(&p));
    let r = run(&p, 0);
    let tau = C / G;
    let n = r.time.len();
    let tc = channel(&r, "CoolM", "temperature");
    let tw = channel(&r, "WarmM", "temperature");
    assert!(
        (tc[0] - 400.0).abs() < 1e-9 && (tw[0] - 200.0).abs() < 1e-9,
        "initial temperatures {} K and {} K",
        tc[0],
        tw[0]
    );
    // first-order law, both directions
    for i in 0..n {
        let decay = 100.0 * (-r.time[i] / tau).exp();
        assert!((tc[i] - (T_IN + decay)).abs() < 1.0, "Cool at t = {} s: {} K vs {} K", r.time[i], tc[i], T_IN + decay);
        assert!((tw[i] - (T_IN - decay)).abs() < 1.0, "Warm at t = {} s: {} K vs {} K", r.time[i], tw[i], T_IN - decay);
        // mirror images
        assert!(
            ((tc[i] - T_IN) + (tw[i] - T_IN)).abs() < 1e-6,
            "mirror at t = {} s: {} K and {} K",
            r.time[i],
            tc[i],
            tw[i]
        );
    }
    let end = 100.0 * (-r.time[n - 1] / tau).exp();
    assert!(
        (tc[n - 1] - T_IN - end).abs() < 0.01 && (T_IN - tw[n - 1] - end).abs() < 0.01,
        "end state {} K / {} K vs +/- {end} K",
        tc[n - 1],
        tw[n - 1]
    );
    // enthalpy flows: net heat into the volume = G (T_in - T), on both sides of the sign change of the exchange
    for (tag, t) in [("Cool", &tc), ("Warm", &tw)] {
        let h_in = channel(&r, &format!("{tag}Pump"), "enthalpy flow (rel. 0 °C)");
        let h_out = channel(&r, &format!("{tag}Return"), "enthalpy flow (rel. 0 °C)");
        for i in 1..n {
            let net = h_in[i] - h_out[i];
            let exact = G * (T_IN - t[i]);
            // the stream carries the volume temperature of the step it was solved in: allow the one internal step
            // (dt / tau = 0.8 %) by which an output sample can differ from it, which is far from a sign error
            assert!(
                (net - exact).abs() < 0.011 * exact.abs() + 1e-3,
                "{tag} at t = {} s: net enthalpy flow {net} W vs G (T_in - T) = {exact} W",
                r.time[i]
            );
        }
        // energy: heat given up by the volume = integral of G (T - T_in) dt
        let mut integral = 0.0;
        for i in 1..n {
            integral += 0.5 * (t[i] + t[i - 1] - 2.0 * T_IN) * (r.time[i] - r.time[i - 1]);
        }
        let lost = C * (t[0] - t[n - 1]);
        assert!(
            (lost - G * integral).abs() < 0.01 * C * 100.0,
            "{tag}: volume lost {lost} J, stream carried {} J",
            G * integral
        );
    }
    // sense of rotation: speed, torque and flow rate change sign; shaft power stays positive
    let (sc, sw) = (last(&r, "CoolPump", "speed"), last(&r, "WarmPump", "speed"));
    assert!(sc > 2990.0 && sw < -2990.0 && (sc + sw).abs() < 1e-4, "speeds {sc} rpm and {sw} rpm");
    let (tqc, tqw) = (last(&r, "CoolPump", "load torque"), last(&r, "WarmPump", "load torque"));
    assert!(
        tqc < 0.0 && tqw > 0.0 && (tqc + tqw).abs() < 1e-9,
        "load torques {tqc} N m and {tqw} N m oppose the rotation"
    );
    assert_rel_below(
        tqw.abs(),
        60.0 / (3000.0 * std::f64::consts::PI / 30.0),
        1e-4,
        "torque magnitude vs P_rated / omega_rated",
    );
    let (qc, qw) = (last(&r, "CoolPump", "flow rate"), last(&r, "WarmPump", "flow rate"));
    assert!(
        rel(qc, 6.0) < 1e-3 && rel(qw, -6.0) < 1e-3 && (qc + qw).abs() < 1e-9,
        "signed flow rates {qc} and {qw} L/min"
    );
    let q_ret = last(&r, "WarmReturn", "flow rate");
    assert_rel_below(q_ret, -6.0, 1e-3, "follower WarmReturn must reverse flow with WarmPump [L/min]");
    // |torque| x |omega| = shaft power; shaft energy = integral of the pump power
    for (tag, shaft) in [("Cool", "CoolSpindle"), ("Warm", "WarmSpindle")] {
        let w = channel(&r, shaft, "speed");
        let pw = channel(&r, &format!("{tag}Pump"), "shaft power");
        let tq = last(&r, &format!("{tag}Pump"), "load torque");
        let om = last(&r, &format!("{tag}Pump"), "speed") * std::f64::consts::PI / 30.0;
        assert_rel_below(
            tq.abs() * om.abs(),
            *pw.last().unwrap(),
            1e-9,
            &format!("{tag}: torque {tq} N m, speed {om} rad/s, power"),
        );
        let ke = 0.5 * 1000.0 * (w[0] * w[0] - w[n - 1] * w[n - 1]);
        let e_pump: f64 = (1..n).map(|i| pw[i] * (r.time[i] - r.time[i - 1])).sum();
        assert_rel_below(ke, e_pump, 3e-3, &format!("{tag}: shaft energy lost vs pump energy"));
    }
}

#[test]
fn reversed_pump_and_negative_th_flow_reverse_upwind_donor() {
    // Distinct end temperatures (inlet 300 K, drain 400 K) verify that negative flow genuinely reverses
    // the upwind donor from 'in' to 'out' and conserves energy across both boundaries.
    let w_r = 3000.0 * std::f64::consts::PI / 30.0;
    let mut b = B::new("reversed flow upwind donor", "");
    // Loop 1: shaft-driven pump turning backwards (-3000 rpm), with 20 W of pump heat entering its downstream ('in') node
    let shaft = b.add("shaft", "Shaft", 120.0, 200.0, &[("inertia", n(1000.0)), ("speed0", n(-w_r))]);
    let in1 = b.add("th_temperature", "Inlet1", 0.0, 100.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    let pump = b.add(
        "th_pump",
        "RevPump",
        120.0,
        100.0,
        &[
            ("q", n(6.0)),
            ("n_rated", n(3000.0)),
            ("p_rated", n(60.0)),
            ("heat_frac", n(0.0)),
            ("rho", n(1000.0)),
            ("cp", n(4000.0)),
        ],
    );
    let m1 = b.add("th_mass", "Vol1", 260.0, 100.0, &[("c", n(500.0)), ("T0", n(320.0))]);
    let ret1 = b.add("th_flow", "Ret1", 400.0, 100.0, &[("same_as", Value::Text("RevPump".into()))]);
    let dr1 = b.add("th_temperature", "Drain1", 540.0, 100.0, &[("T", f(FnSpec::Const { v: 400.0 }))]);
    b.con(pump, "shaft", shaft, "shaft");
    b.con(pump, "in", in1, "node");
    b.con(pump, "out", m1, "node");
    b.con(ret1, "in", m1, "node");
    b.con(ret1, "out", dr1, "node");

    // Loop 2: th_flow with negative flow rate (-6 L/min) and matching follower
    let in2 = b.add("th_temperature", "Inlet2", 0.0, 340.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    let f_a = b.add(
        "th_flow",
        "NegFlowA",
        120.0,
        340.0,
        &[("q", n(-6.0)), ("speed", f(FnSpec::Const { v: 1.0 })), ("rho", n(1000.0)), ("cp", n(4000.0))],
    );
    let m2 = b.add("th_mass", "Vol2", 260.0, 340.0, &[("c", n(500.0)), ("T0", n(320.0))]);
    let f_b = b.add("th_flow", "NegFlowB", 400.0, 340.0, &[("same_as", Value::Text("NegFlowA".into()))]);
    let dr2 = b.add("th_temperature", "Drain2", 540.0, 340.0, &[("T", f(FnSpec::Const { v: 400.0 }))]);
    b.con(f_a, "in", in2, "node");
    b.con(f_a, "out", m2, "node");
    b.con(f_b, "in", m2, "node");
    b.con(f_b, "out", dr2, "node");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 10.0;
    s.dt = 0.01;
    s.out_dt = 0.05;
    s.gravity = [0.0; 3];
    assert!(validation_errors(&b.p).is_empty(), "{:?}", validation_errors(&b.p));
    let r = run(&b.p, 0);

    // Both loops draw 400 K fluid from Drain -> Vol -> Inlet, so Vol warms from 320 K to 400 K (not 300 K!)
    for (vol, link_in, link_out, inlet, drain) in
        [("Vol1", "RevPump", "Ret1", "Inlet1", "Drain1"), ("Vol2", "NegFlowA", "NegFlowB", "Inlet2", "Drain2")]
    {
        let tv = last(&r, vol, "temperature");
        let end_exact = 400.0 - 80.0 * (-10.0 / (C / G)).exp();
        assert!((tv - end_exact).abs() < 0.05, "{vol}: settled at {tv} K vs reversed-donor exact {end_exact} K");
        let q_flow = last(&r, link_in, "flow rate");
        assert_rel_below(q_flow, -6.0, 1e-3, &format!("{link_in}: flow [L/min] vs -6"));
        // Steady-state energy balance across the stream: Drain supplies G*(400 - 273.15), Inlet absorbs G*(T_vol - 273.15)
        let q_drain_in = last(&r, drain, "heat flow in");
        let q_inlet_out = last(&r, inlet, "heat flow out");
        let h_in = last(&r, link_in, "enthalpy flow (rel. 0 °C)");
        let h_out = last(&r, link_out, "enthalpy flow (rel. 0 °C)");
        assert!(
            h_in < 0.0 && h_out < 0.0,
            "{link_in}/{link_out}: reversed enthalpy flows must be negative ({h_in}, {h_out} W)"
        );
        assert_rel_below(q_drain_in, G * (400.0 - 273.15), 2e-3, &format!("{drain}: heat flow in"));
        assert_rel_below(q_inlet_out, G * (tv - 273.15), 2e-3, &format!("{inlet}: heat flow out"));
    }
}

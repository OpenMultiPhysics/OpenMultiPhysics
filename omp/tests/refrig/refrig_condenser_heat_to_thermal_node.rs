//! Heat pump warming a water tank: the heat the condenser rejects is the heat the thermal node receives.
//!
//! R-134a quasi-steady loop (4 cm³ compressor at 3000 rpm, η_is = 0.65; condenser UA = 120 W/K with 0.2 kg/s of
//! stream wired through its heat interface to a Thermal Mass tank of C = 50 kJ/K; evaporator stream fixed at 283.15 K)
//! and a 10 W/K loss from the tank to a 293.15 K ambient. The node follows C·dT/dt = Q_cond − G·(T − T_a) (first law of
//! the node, the loop's condenser duty channel 'heat rejected' as the input), step by step and in the integral
//! C·(T(t) − T_0) = ∫(Q_cond − G·(T − T_a)) dt. The stream enters the condenser at the node temperature (the heat
//! interface passes the node temperature to the loop). A run of the model warms the tank from 20 °C to 42.9 °C in 3000 s
//! with the condenser duty falling from 529 to 491 W.
//! Tolerances: with the 2 s co-simulation step the exchange of the node and the loop is staggered by one step, the
//! duty changes by about 0.1 W over a step (0.03 %), so each step closes within 1 % of Q_cond and the integral within
//! 0.5 % of the heat delivered; the inlet temperature of the stream follows the node within 0.05 K (one step of the
//! warming, 0.011 K/s·2 s).

use crate::common::*;

const C: f64 = 50e3;
const G: f64 = 10.0;
const TA: f64 = 293.15;

#[test]
fn condenser_duty_heats_the_node() {
    let mut b = B::new("heat pump tank", "");
    let comp = b.add(
        "ref_compressor",
        "Compressor",
        0.0,
        0.0,
        &[
            ("fluid", ch("R-134a (Tillner-Roth EOS)")),
            ("model", ch("Quasi-steady cycle")),
            ("disp", n(4.0)),
            ("eta_is", n(0.65)),
            ("eta_motor", n(0.85)),
            ("rpm", f(FnSpec::Const { v: 3000.0 })),
        ],
    );
    let cond =
        b.add("ref_condenser", "Condenser", 200.0, 0.0, &[("ua", n(120.0)), ("flow", n(0.2)), ("cp", n(1006.0))]);
    let valve = b.add(
        "ref_valve",
        "Valve",
        400.0,
        0.0,
        &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(5.0))],
    );
    let evap = b.add(
        "ref_evaporator",
        "Evaporator",
        200.0,
        200.0,
        &[("ua", n(80.0)), ("flow", n(0.1)), ("cp", n(1006.0)), ("T_in", f(FnSpec::Const { v: 283.15 }))],
    );
    b.con(comp, "out", cond, "in");
    b.con(cond, "out", valve, "in");
    b.con(valve, "out", evap, "in");
    b.con(evap, "out", comp, "in");
    let tank = b.add("th_mass", "Tank", 200.0, 400.0, &[("c", n(C)), ("T0", n(TA))]);
    let amb = b.add("th_temperature", "Ambient", 400.0, 400.0, &[("T", f(FnSpec::Const { v: TA }))]);
    let loss = b.add("th_conduction", "Loss", 300.0, 500.0, &[("mode", ch("Thermal conductance")), ("g", n(G))]);
    b.con(cond, "heat", tank, "node");
    b.con(loss, "a", amb, "node");
    b.con(loss, "b", tank, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 3000.0;
    s.dt = 2.0;
    s.out_dt = 2.0;
    let r = run(&b.p, 0);
    let t = channel(&r, "Tank", "temperature");
    let q = channel(&r, "Condenser", "heat rejected");
    let t_in = channel(&r, "Condenser", "secondary inlet temperature");
    assert!(t[t.len() - 1] > TA + 10.0, "the tank warms to {} K", t[t.len() - 1]);
    let (mut net, mut delivered, mut n_checked) = (0.0, 0.0, 0);
    for k in 5..t.len() - 1 {
        let dt = r.time[k + 1] - r.time[k];
        let lhs = C * (t[k + 1] - t[k]) / dt;
        let rhs = q[k + 1] - G * (t[k + 1] - TA);
        assert!((lhs - rhs).abs() < 0.01 * q[k + 1], "t = {}: C·dT/dt = {lhs} W vs Q_cond − G·ΔT = {rhs} W", r.time[k]);
        net += rhs * dt;
        delivered += q[k + 1] * dt;
        assert!(
            (t_in[k] - t[k]).abs() < 0.05,
            "t = {}: condenser stream inlet {} K vs tank {} K",
            r.time[k],
            t_in[k],
            t[k]
        );
        n_checked += 1;
    }
    assert!(n_checked > 1000);
    let dt_tank = C * (t[t.len() - 1] - t[5]);
    assert!((net - dt_tank).abs() < 0.005 * delivered, "∫(Q − G·ΔT)dt = {net} J vs C·ΔT = {dt_tank} J");
    // the condenser duty is the compressor's heating capacity, which exceeds the cooling capacity
    assert!(last(&r, "Compressor", "heating capacity") > last(&r, "Compressor", "cooling capacity"));
}

//! R-134a cycle with a liquid receiver and a thermostatic expansion valve (Static study, 20 % shell loss): the receiver
//! delivers saturated liquid at the discharge pressure, the valve is isenthalpic, and the refrigerant-side enthalpy
//! change of every component equals the heat it passes to the secondary stream or the shaft power it receives.
//!
//! Source: first law for steady-flow devices, Q = ṁ·Δh (Çengel & Boles, Thermodynamics, ch. 11 vapor-compression
//! cycle: q_L = h1 − h4, q_H = h2 − h3, h4 = h3 throttling); enthalpies from the property table of the solver (Cantera
//! R-134a, Tillner-Roth & Baehr). A run of the model gives p_h = 13.71 bar, p_l = 4.52 bar, ṁ = 9.47 g/s, 5 K superheat,
//! Q_evap = 1.29 kW, Q_cond = 1.55 kW, P_shaft = 320 W (Q_cond − Q_evap = 0.8·P_shaft).
//! * receiver: pressure = discharge pressure, temperature = T_sat(p_h), no subcooling at the valve inlet;
//! * valve: h_l(p_h) = h_l(p_l) + x·(h_v − h_l)(p_l);
//! * evaporator: Q_evap = ṁ·(h1 − h4) with h1 at the suction temperature; also the secondary air, ṁ_a·c_p·ΔT;
//! * compressor: ṁ·(h2 − h1) = (1 − f_loss)·P_shaft with h2 at the discharge temperature, P_shaft = ṁ·(h2s − h1)/η_is;
//! * condenser: Q_cond = ṁ·(h2 − h3), h3 = h_l(p_h); also the secondary air, ṁ_a·c_p·ΔT.
//! Tolerance 5e-3 of each duty (table lookups, 1e-4 convergence of the cycle solve).

use crate::common::*;
use omp::refrig::fluid::fluid;

const R134A: &str = "R-134a (Tillner-Roth EOS)";

#[test]
fn receiver_valve_and_exchangers_balance_on_the_refrigerant_side() {
    let (eta_is, f_loss) = (0.7, 0.2);
    let mut b = B::new("receiver cycle", "");
    let comp = b.add(
        "ref_compressor",
        "Compressor",
        0.0,
        0.0,
        &[
            ("fluid", ch(R134A)),
            ("disp", n(10.0)),
            ("eta_is", n(eta_is)),
            ("f_loss", n(f_loss)),
            ("eta_motor", n(1.0)),
            ("rpm", f(FnSpec::Const { v: 3000.0 })),
        ],
    );
    let cond = b.add(
        "ref_condenser",
        "Condenser",
        200.0,
        0.0,
        &[("ua", n(120.0)), ("flow", n(0.25)), ("cp", n(1006.0)), ("T_in", f(FnSpec::Const { v: 308.15 }))],
    );
    let rec = b.add("ref_receiver", "Receiver", 400.0, 0.0, &[]);
    let valve = b.add(
        "ref_valve",
        "Valve",
        600.0,
        0.0,
        &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(5.0))],
    );
    let evap = b.add(
        "ref_evaporator",
        "Evaporator",
        200.0,
        200.0,
        &[("ua", n(150.0)), ("flow", n(0.15)), ("cp", n(1006.0)), ("T_in", f(FnSpec::Const { v: 300.0 }))],
    );
    b.con(comp, "out", cond, "in");
    b.con(cond, "out", rec, "in");
    b.con(rec, "out", valve, "in");
    b.con(valve, "out", evap, "in");
    b.con(evap, "out", comp, "in");
    b.p.study.kind = StudyKind::Static;
    b.p.study.gravity = [0.0; 3];
    let r = run(&b.p, 0);
    let fl = fluid(R134A).unwrap();
    let c = |n: &str| last(&r, "Compressor", n);
    let (md, ph, pl) = (c("mass flow"), c("discharge pressure"), c("suction pressure"));
    assert!(md > 1e-3 && c("cooling capacity") > 500.0, "the cycle runs: ṁ {md} kg/s");

    // receiver: saturated liquid at the discharge pressure
    let sat_h = fl.sat(ph);
    assert!(rel(last(&r, "Receiver", "pressure"), ph) < 1e-6);
    assert!(
        rel(last(&r, "Receiver", "temperature"), sat_h.t) < 1e-4,
        "receiver {} K vs T_sat {} K",
        last(&r, "Receiver", "temperature"),
        sat_h.t
    );
    assert!(
        last(&r, "Valve", "inlet subcooling").abs() < 0.05,
        "valve inlet subcooling {} K",
        last(&r, "Valve", "inlet subcooling")
    );
    let h3 = sat_h.hl;

    // valve: isenthalpic
    let sat_l = fl.sat(pl);
    let x = last(&r, "Valve", "outlet quality");
    assert!(x > 0.05 && x < 0.95, "valve outlet quality {x}");
    let h4 = sat_l.hl + x * (sat_l.hv - sat_l.hl);
    assert!((h3 - h4).abs() < 1e-3 * (sat_l.hv - sat_l.hl), "valve h_in {h3} vs h_out {h4} J/kg");

    // evaporator
    let h1 = fl.h_pt(pl, c("suction temperature"));
    let q_ev = last(&r, "Evaporator", "heat absorbed");
    assert!(rel(md * (h1 - h4), q_ev) < 5e-3, "evaporator ṁ(h1 − h4) {} W vs {q_ev} W", md * (h1 - h4));
    let dt_ev =
        last(&r, "Evaporator", "secondary inlet temperature") - last(&r, "Evaporator", "secondary outlet temperature");
    assert!(rel(0.15 * 1006.0 * dt_ev, q_ev) < 5e-3, "evaporator air {} W vs {q_ev} W", 0.15 * 1006.0 * dt_ev);

    // compressor with shell loss
    let s1 = fl.state(pl, h1);
    let h2s = fl.h_ps(ph, s1.s);
    let pw = c("shaft power");
    assert!(
        rel(pw, md * (h2s - h1) / eta_is) < 5e-3,
        "shaft power {pw} W vs ṁ(h2s − h1)/η_is {} W",
        md * (h2s - h1) / eta_is
    );
    let h2 = fl.h_pt(ph, c("discharge temperature"));
    assert!(
        rel(md * (h2 - h1), (1.0 - f_loss) * pw) < 5e-3,
        "ṁ(h2 − h1) {} W vs (1 − f_loss)·P {} W",
        md * (h2 - h1),
        (1.0 - f_loss) * pw
    );

    // condenser
    let q_cd = last(&r, "Condenser", "heat rejected");
    assert!(rel(md * (h2 - h3), q_cd) < 5e-3, "condenser ṁ(h2 − h3) {} W vs {q_cd} W", md * (h2 - h3));
    let dt_cd =
        last(&r, "Condenser", "secondary outlet temperature") - last(&r, "Condenser", "secondary inlet temperature");
    assert!(rel(0.25 * 1006.0 * dt_cd, q_cd) < 5e-3, "condenser air {} W vs {q_cd} W", 0.25 * 1006.0 * dt_cd);
}

//! Refrigerant loop (quasi-steady R-134a cycle) cooling a Thermal Mass C that leaks heat UA·(T_a − T) from a fixed
//! ambient: the node follows C·dT/dt = UA·(T_a − T) − Q_evap step by step, the COP channel times the power input is
//! the cooling capacity, and the pull-down ends at the fixed point of the Static study (the same model solved with
//! the thermal network at steady state).

use crate::common::*;

const C: f64 = 50e3;
const UA: f64 = 10.0;
const TA: f64 = 300.0;

fn model(kind: StudyKind) -> Project {
    let mut b = B::new("pull-down", "");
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
    let cond = b.add(
        "ref_condenser",
        "Condenser",
        200.0,
        0.0,
        &[("ua", n(80.0)), ("flow", n(0.2)), ("cp", n(1006.0)), ("T_in", f(FnSpec::Const { v: TA }))],
    );
    let valve = b.add(
        "ref_valve",
        "Valve",
        400.0,
        0.0,
        &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(5.0))],
    );
    let evap =
        b.add("ref_evaporator", "Evaporator", 200.0, 200.0, &[("ua", n(40.0)), ("flow", n(0.1)), ("cp", n(1006.0))]);
    b.con(comp, "out", cond, "in");
    b.con(cond, "out", valve, "in");
    b.con(valve, "out", evap, "in");
    b.con(evap, "out", comp, "in");
    let room = b.add("th_mass", "Room", 200.0, 400.0, &[("c", n(C)), ("T0", n(TA))]);
    let amb = b.add("th_temperature", "Ambient", 400.0, 400.0, &[("T", f(FnSpec::Const { v: TA }))]);
    let leak = b.add("th_conduction", "Leak", 300.0, 500.0, &[("mode", ch("Thermal conductance")), ("g", n(UA))]);
    b.con(evap, "heat", room, "node");
    b.con(leak, "a", amb, "node");
    b.con(leak, "b", room, "node");
    let s = &mut b.p.study;
    s.kind = kind;
    s.gravity = [0.0; 3];
    s.t_end = 20000.0;
    s.dt = 2.0;
    s.out_dt = 2.0;
    b.p
}

#[test]
fn pulldown_follows_the_node_energy_balance() {
    let r = run(&model(StudyKind::Transient), 0);
    let t = channel(&r, "Room", "temperature");
    let qe = channel(&r, "Compressor", "cooling capacity");
    let (cop, pin) = (channel(&r, "Compressor", "COP cooling"), channel(&r, "Compressor", "electrical power"));
    let mut n_checked = 0;
    for k in 5..t.len() - 1 {
        let dt = r.time[k + 1] - r.time[k];
        let lhs = C * (t[k + 1] - t[k]) / dt;
        let rhs = UA * (TA - t[k + 1]) - qe[k + 1];
        assert!(
            (lhs - rhs).abs() < 0.01 * qe[k + 1].abs().max(1.0),
            "t = {}: C·dT/dt = {lhs} W vs UA·ΔT − Q = {rhs} W",
            r.time[k]
        );
        assert!(
            (cop[k] * pin[k] - qe[k]).abs() < 1e-6 * qe[k].abs().max(1.0),
            "COP·P = {} vs Q = {}",
            cop[k] * pin[k],
            qe[k]
        );
        n_checked += 1;
    }
    assert!(n_checked > 1000 && t[t.len() - 1] < TA - 5.0, "pull-down to {} K", t[t.len() - 1]);
    // the end of the pull-down is the steady state of the Static study
    let rs = run(&model(StudyKind::Static), 0);
    let ts = last(&rs, "Room", "temperature");
    let tf = *t.last().unwrap();
    assert!((tf - ts).abs() < 0.5, "transient end {tf} K vs static {ts} K");
    // at steady state the leak balances the cooling
    let qs = last(&rs, "Compressor", "cooling capacity");
    assert!(rel(qs, UA * (TA - ts)) < 0.01, "static cooling {qs} W vs leak {} W", UA * (TA - ts));
}

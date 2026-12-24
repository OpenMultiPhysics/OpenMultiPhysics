//! Coolant flow carries heat downstream: inlet at T_in → Coolant Flow → mass M (C = 500 J/K, heated by P = 600 W) →
//! Coolant Flow (same flow) → drain at T_in = 300 K. The stream (6 L/min, ρ = 850 kg/m³, c_p = 1900 J/(kg·K)) removes
//! G·(T − T_in) with G = ṁ·c_p = 161.5 W/K, so T_ss = T_in + P/G = 303.7 K and τ = C/G = 3.09 s. Transient run for
//! 10 τ at dt = τ/200 and a Static study. Tolerances: 1 % of P/G at t = τ (time step τ/200), 0.01 K at the end,
//! 1e-9 on the flow rate channel, 1e-6 K for the static solve (exact).

use crate::common::*;

#[test]
fn thermal_coolant_flow_downstream() {
    // inlet at T_in → Coolant Flow → mass M (heated by P) → Coolant Flow (same flow) → drain:
    // the stream removes G·(T − T_in) with G = ṁ·c_p, so T_ss = T_in + P/G and τ = C/G
    let (pw, c, tin, lpm, rho, cp) = (600.0, 500.0, 300.0, 6.0, 850.0, 1900.0);
    let g = lpm / 60000.0 * rho * cp;
    let build = |kind: StudyKind| {
        let mut b = B::new("flow", "");
        let inlet = b.add("th_temperature", "Inlet", 0.0, 0.0, &[("T", f(FnSpec::Const { v: tin }))]);
        let fin = b.add("th_flow", "In", 150.0, 0.0, &[("q", n(lpm)), ("rho", n(rho)), ("cp", n(cp))]);
        let m = b.add("th_mass", "M", 300.0, 0.0, &[("c", n(c)), ("T0", n(tin))]);
        let q = b.add("th_heat_source", "Q", 300.0, 100.0, &[("P", f(FnSpec::Const { v: pw }))]);
        let fout = b.add("th_flow", "Out", 450.0, 0.0, &[("same_as", Value::Text("In".into()))]);
        let drain = b.add("th_temperature", "Drain", 600.0, 0.0, &[("T", f(FnSpec::Const { v: tin }))]);
        b.con(fin, "in", inlet, "node");
        b.con(fin, "out", m, "node");
        b.con(q, "node", m, "node");
        b.con(fout, "in", m, "node");
        b.con(fout, "out", drain, "node");
        let mut p = b.p;
        p.study.kind = kind;
        p.study.t_end = 10.0 * c / g;
        p.study.dt = c / g / 200.0;
        p.study.out_dt = c / g / 20.0;
        p
    };
    let p = build(StudyKind::Transient);
    assert!(validation_errors(&p).is_empty(), "{:?}", validation_errors(&p));
    let res = run(&p, 0);
    let t = channel(&res, "M", "temperature");
    let tau = c / g;
    let k = res.time.iter().position(|x| *x >= tau - 1e-9).unwrap();
    let exact = tin + pw / g * (1.0 - (-res.time[k] / tau).exp());
    assert_abs_below(t[k], exact, 0.01 * pw / g, "T(τ)");
    assert_abs_below(*t.last().unwrap(), tin + pw / g, 0.01, "t.last().unwrap() vs tin + pw / g");
    assert_rel_below(last(&res, "Out", "flow rate"), lpm, 1e-9, "outlet flow rate vs lpm");
    let s = run(&build(StudyKind::Static), 0);
    assert_abs_below(last(&s, "M", "temperature"), tin + pw / g, 1e-6, "M temperature vs tin + pw / g");
}

//! Thermoelectric module against its closed-form steady states (α, R, K of the module):
//! * cooler at the optimum current I = α·T_c/R without load: ΔT_max = Z·T_c²/2, Z = α²/(R·K);
//! * cooler with a heat load Q_L: T_c = (Q_L + ½I²R + K·T_h)/(α·I + K), Q_c = Q_L, and Q_h = Q_c + V·I;
//! * generator between fixed temperatures on a matched load: V = α·ΔT/2, P = (α·ΔT)²/(4R).

use crate::common::*;

const ALPHA: f64 = 0.05;
const R: f64 = 2.0;
const K: f64 = 0.5;
const TH: f64 = 300.0;

fn cooler(i: f64, q_load: f64) -> Project {
    let mut b = B::new("Peltier cooler", "");
    let src = b.add("el_isource", "Drive", 0.0, 0.0, &[("dc", n(i))]);
    let spec_row = ("el_peltier", "spec", "Module parameters (α, R, K)"); // the model receives exactly this row
    let tec = b.add(
        spec_row.0,
        "TEC",
        150.0,
        0.0,
        &[(spec_row.1, ch(spec_row.2)), ("alpha", n(ALPHA)), ("r", n(R)), ("k", n(K))],
    );
    let gnd = b.add("el_ground", "GND", 75.0, 120.0, &[]);
    let hot = b.add("th_temperature", "Sink", 300.0, 120.0, &[("T", f(FnSpec::Const { v: TH }))]);
    let cold = b.add("th_mass", "ColdPlate", 300.0, -120.0, &[("c", n(10.0)), ("T0", n(TH))]);
    b.con(src, "p", tec, "p");
    b.con(src, "n", gnd, "p");
    b.con(tec, "n", gnd, "p");
    b.con(tec, "hot", hot, "node");
    b.con(tec, "cold", cold, "node");
    if q_load > 0.0 {
        let q = b.add("th_heat_source", "Load", 450.0, -120.0, &[("P", f(FnSpec::Const { v: q_load }))]);
        b.con(q, "node", cold, "node");
    }
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 400.0;
    p.study.dt = 0.02;
    p.study.out_dt = 1.0;
    p
}

#[test]
fn peltier_cooler_and_generator() {
    // maximum temperature difference at the optimum current
    let z = ALPHA * ALPHA / (R * K);
    let tc_min = (-1.0 + (1.0 + 2.0 * z * TH).sqrt()) / z;
    let i_opt = ALPHA * tc_min / R;
    let res = run(&cooler(i_opt, 0.0), 0);
    let tc = last(&res, "TEC", "cold side temperature");
    let dt_max = TH - tc_min;
    assert_rel_below(TH - tc, dt_max, 0.01, "ΔT_max vs Z·Tc²/2");
    assert_abs_below(last(&res, "TEC", "cooling power Q_c"), 0.0, 0.01 * K * dt_max, "Q_c at ΔT_max");

    // heat load
    let (i, ql) = (3.0, 10.0);
    let res = run(&cooler(i, ql), 0);
    let tcx = (ql + 0.5 * i * i * R + K * TH) / (ALPHA * i + K);
    let tc = last(&res, "TEC", "cold side temperature");
    assert_rel_below(TH - tc, TH - tcx, 0.01, &format!("T_c {tc} vs {tcx}"));
    let qc = last(&res, "TEC", "cooling power Q_c");
    assert_rel_below(qc, ql, 0.01, "Q_c vs load");
    let (qh, v) = (last(&res, "TEC", "heat rejected Q_h"), last(&res, "TEC", "voltage"));
    assert_rel_below(qh, qc + v * i, 1e-4, "Q_h vs Q_c + V·I");
    assert_rel_below(v, ALPHA * (TH - tc) + i * R, 1e-4, "V");

    // generator on a matched load between 400 K and 300 K
    let mut b = B::new("TEG", "");
    let spec_row = ("el_peltier", "spec", "Module parameters (α, R, K)"); // the model receives exactly this row
    let tec = b.add(
        spec_row.0,
        "TEG",
        150.0,
        0.0,
        &[(spec_row.1, ch(spec_row.2)), ("alpha", n(ALPHA)), ("r", n(R)), ("k", n(K))],
    );
    let rl = b.add("el_resistor", "Load", 300.0, 0.0, &[("r", n(R))]);
    let gnd = b.add("el_ground", "GND", 150.0, 120.0, &[]);
    let hot = b.add("th_temperature", "Exhaust", 0.0, 120.0, &[("T", f(FnSpec::Const { v: 400.0 }))]);
    let cold = b.add("th_temperature", "Coolant", 0.0, -120.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    b.con(tec, "p", rl, "p");
    b.con(rl, "n", gnd, "p");
    b.con(tec, "n", gnd, "p");
    b.con(tec, "hot", hot, "node");
    b.con(tec, "cold", cold, "node");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 1.0;
    p.study.dt = 0.01;
    p.study.out_dt = 0.1;
    let res = run(&p, 0);
    let v = last(&res, "TEG", "voltage");
    assert_rel_below(v, ALPHA * 100.0 / 2.0, 1e-6, "matched-load voltage");
    let pl = last(&res, "Load", "power");
    assert_rel_below(pl, (ALPHA * 100.0).powi(2) / (4.0 * R), 1e-6, "load power");
    assert_rel_below(last(&res, "TEG", "Seebeck voltage"), ALPHA * 100.0, 1e-9, "Seebeck voltage vs ALPHA x 100");
}

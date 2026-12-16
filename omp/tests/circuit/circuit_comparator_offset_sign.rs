//! Sign of the comparator input offset voltage.
//!
//! The attribute is documented as "input offset voltage V_os subtracted from (v_inp - v_inm) before comparison":
//! the comparison variable is v_d = v_inp - v_inm - V_os, which switches high above +hyst/2 and low below -hyst/2.
//! With a 1 V / 1 kHz sine on inp, inm grounded, hysteresis 0.2 V and V_os = +20 mV, the switching thresholds of
//! the INPUT are therefore +0.1 V + 0.02 V = +0.12 V (rising) and -0.1 V + 0.02 V = -0.08 V (falling), and the output
//! crosses its 50 % level t_pd = 5 us later (first-order lag with tau = t_pd / ln 2):
//!   rising at asin(0.12)/w + t_pd = 24.14 us, falling at (pi + asin(0.08))/w + t_pd = 517.73 us, w = 2 pi 1 kHz.
//! Tolerance 0.25 us (linear interpolation on the 1 us grid), see the hysteresis test.

use crate::common::*;

#[test]
fn comparator_offset_sign() {
    let mut b = B::new("cmp_vos", "");
    let g = b.add("el_ground", "GND", 0.0, 0.0, &[]);
    let vdd = b.add("el_vsource", "Vdd", 0.0, 100.0, &[("dc", n(3.3))]);
    let sig = b.add("el_vsource", "Vsig", 0.0, 200.0, &[("wave", ch("Sine")), ("amp", n(1.0)), ("freq", n(1000.0))]);
    let cmp = b.add(
        "el_comparator",
        "Cmp",
        300.0,
        150.0,
        &[("hyst", n(0.2)), ("vos", n(0.02)), ("tpd", n(5e-6)), ("rout", n(20.0))],
    );
    let rl = b.add("el_resistor", "Rl", 500.0, 150.0, &[("r", n(100e3))]);
    b.con(vdd, "n", g, "p");
    b.con(sig, "p", cmp, "inp");
    b.con(sig, "n", g, "p");
    b.con(cmp, "inm", g, "p");
    b.con(vdd, "p", cmp, "vdd");
    b.con(cmp, "vss", g, "p");
    b.con(cmp, "out", rl, "p");
    b.con(rl, "n", g, "p");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 1.2e-3;
    p.study.dt = 1e-6;
    p.study.out_dt = 1e-6;
    let r = run(&p, 0);
    let (t, v) = (r.time.clone(), channel(&r, "Cmp", "vout"));
    let level = 0.5 * 3.3 * 100e3 / (100e3 + 20.0);
    let cr: Vec<(f64, bool)> = (1..t.len())
        .filter(|&k| (v[k - 1] - level) * (v[k] - level) < 0.0)
        .map(|k| (t[k - 1] + (t[k] - t[k - 1]) * (level - v[k - 1]) / (v[k] - v[k - 1]), v[k] > v[k - 1]))
        .collect();
    assert!(cr.len() >= 2 && cr[0].1 && !cr[1].1, "edges: {cr:?}");
    let w = 2.0 * std::f64::consts::PI * 1000.0;
    close(cr[0].0, 0.12_f64.asin() / w + 5e-6, 0.25e-6, "rising edge with V_os = +20 mV");
    close(cr[1].0, (std::f64::consts::PI + 0.08_f64.asin()) / w + 5e-6, 0.25e-6, "falling edge with V_os = +20 mV");
}

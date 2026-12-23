//! Six-pulse three-phase diode bridge on a star-connected sine source (phase amplitude V_m) with a resistive
//! load: two diodes always conduct and the output is the line-voltage envelope minus their drops,
//! V_avg = R/(R + 2·r_d)·(3·√3·V_m/π − 2·V_f).

use crate::common::*;

#[test]
fn three_phase_rectifier_average_voltage() {
    let (vm, vf, rd, rl) = (325.3f64, 0.9, 0.02, 100.0);
    let mut b = B::new("6-pulse", "");
    let g = b.add("el_ground", "GND", 0.0, 0.0, &[]);
    let r = b.add("el_resistor", "Rload", 0.0, 0.0, &[("r", n(rl))]);
    let vo = b.add("el_voltmeter", "Vout", 0.0, 0.0, &[]);
    let spec = [("preset", ch("Custom")), ("vf", n(vf)), ("rd", n(rd)), ("thermal", Value::Bool(false))];
    for (k, deg) in [0.0, -120.0, 120.0].into_iter().enumerate() {
        let v = b.add(
            "el_vsource",
            &format!("V{k}"),
            0.0,
            0.0,
            &[("wave", ch("Sine")), ("amp", n(vm)), ("freq", n(50.0)), ("phase", n(deg))],
        );
        let hi = b.add("el_diode", &format!("Dh{k}"), 0.0, 0.0, &spec);
        let lo = b.add("el_diode", &format!("Dl{k}"), 0.0, 0.0, &spec);
        b.con(v, "n", g, "p");
        b.con(v, "p", hi, "p");
        b.con(v, "p", lo, "n");
        b.con(hi, "n", r, "p");
        b.con(lo, "p", r, "n");
    }
    b.con(vo, "p", r, "p");
    b.con(vo, "n", r, "n");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 0.1;
    p.study.dt = 5e-5;
    p.study.out_dt = 1e-3;
    let res = run(&p, 0);
    let m = channel(&res, "Vout", "mean (running)");
    let k = res.time.iter().position(|t| *t >= 0.04 - 1e-9).unwrap();
    let (ta, tb) = (res.time[k], *res.time.last().unwrap());
    let avg = (m.last().unwrap() * tb - m[k] * ta) / (tb - ta);
    let exact = rl / (rl + 2.0 * rd) * (3.0 * 3f64.sqrt() * vm / std::f64::consts::PI - 2.0 * vf);
    println!("{avg} V vs {exact} V");
    assert_rel_below(avg, exact, 3e-3, "average output voltage");
}

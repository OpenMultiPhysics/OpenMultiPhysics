//! Transformers at 50 Hz with a resistive load R_L on the secondary:
//! * ideal transformer (n = N1/N2 = 4): v2 = v1/n, i1 = i2/n, P1 = P2;
//! * coupled windings (L1 = 1 H, L2 = L1/n², k = 0.995, R1 = 1 Ω, R2 = 0.1 Ω): the AC sweep gives
//!   V2/V1 = jωM·R_L / ((R1 + jωL1)(R2 + jωL2 + R_L) + ω²M²), M = k·√(L1·L2).

use crate::common::*;
use num_complex::Complex64;

#[test]
fn ideal_and_coupled_transformers() {
    // ideal transformer, transient
    let mut b = B::new("xf", "");
    let g = b.add("el_ground", "GND", 0.0, 0.0, &[]);
    let v = b.add("el_vsource", "V1", 0.0, 0.0, &[("wave", ch("Sine")), ("amp", n(325.0)), ("freq", n(50.0))]);
    let am = b.add("el_ammeter", "I1", 0.0, 0.0, &[]);
    let xf = b.add("el_ideal_transformer", "T", 0.0, 0.0, &[("ratio", n(4.0))]);
    let rl = b.add("el_resistor", "RL", 0.0, 0.0, &[("r", n(10.0))]);
    b.con(v, "p", am, "p");
    b.con(am, "n", xf, "p1");
    b.con(v, "n", g, "p");
    b.con(xf, "n1", g, "p");
    b.con(xf, "p2", rl, "p");
    b.con(rl, "n", g, "p");
    b.con(xf, "n2", g, "p");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 0.02;
    p.study.dt = 1e-4;
    p.study.out_dt = 1e-4;
    let r = run(&p, 0);
    let (v1, v2, i1, i2) = (
        channel(&r, "T", "primary voltage"),
        channel(&r, "T", "secondary voltage"),
        channel(&r, "I1", "current"),
        channel(&r, "RL", "current"),
    );
    for q in 1..r.time.len() {
        assert!((v2[q] - v1[q] / 4.0).abs() < 1e-6 * 325.0, "v2 {} vs {}", v2[q], v1[q] / 4.0);
        assert!((i1[q] - i2[q] / 4.0).abs() < 1e-6 * 8.2, "i1 {} vs {}", i1[q], i2[q] / 4.0);
        assert!((v1[q] * i1[q] - v2[q] * i2[q]).abs() < 1e-6 * 2700.0);
    }
    // coupled windings, AC sweep
    let (l1, nr, k, r1, r2, rload) = (1.0, 4.0, 0.995, 1.0, 0.1, 10.0);
    let mut b = B::new("xf ac", "");
    let g = b.add("el_ground", "GND", 0.0, 0.0, &[]);
    let v = b.add("el_vsource", "V1", 0.0, 0.0, &[("ac_mag", n(1.0))]);
    let xf = b.add(
        "el_transformer",
        "T",
        0.0,
        0.0,
        &[("l1", n(l1)), ("ratio", n(nr)), ("k", n(k)), ("r1", n(r1)), ("r2", n(r2))],
    );
    let rl = b.add("el_resistor", "RL", 0.0, 0.0, &[("r", n(rload))]);
    let vm = b.add("el_voltmeter", "V2", 0.0, 0.0, &[]);
    b.con(v, "p", xf, "p1");
    b.con(v, "n", g, "p");
    b.con(xf, "n1", g, "p");
    b.con(xf, "p2", rl, "p");
    b.con(rl, "n", g, "p");
    b.con(xf, "n2", g, "p");
    b.con(vm, "p", rl, "p");
    b.con(vm, "n", g, "p");
    let mut p = b.p;
    p.study.kind = StudyKind::Frequency;
    p.study.f_min = 50.0;
    p.study.f_max = 60.0;
    p.study.n_freq = 2;
    p.study.freq_log = false;
    let r = run(&p, 0);
    let s = r.spectra.iter().find(|s| s.comp == "V2" && s.name == "voltage amplitude").expect("V2 spectrum");
    let w = 2.0 * std::f64::consts::PI * 50.0;
    let l2 = l1 / (nr * nr);
    let mm = k * (l1 * l2).sqrt();
    let j = Complex64::i();
    let h = j * w * mm * rload / ((r1 + j * w * l1) * (r2 + j * w * l2 + rload) + w * w * mm * mm);
    println!("|V2/V1| {} vs {}", s.data[0], h.norm());
    assert!(rel(s.data[0], h.norm()) < 1e-3, "{} vs {}", s.data[0], h.norm());
}

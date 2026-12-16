//! `el_transformer` with a negative turns ratio reverses the polarity of the secondary: the mutual inductance changes sign
//! (M = −k·sqrt(L1·L2) with L2 = L1/n²), so V2/V1 = −H(+|n|) with
//! H = jωM·R_L / ((R1 + jωL1)(R2 + jωL2 + R_L) + ω²M²), the same amplitude and a phase 180° away.
//! Parameters: L1 = 1 H, |n| = 4, k = 0.995, R1 = 1 Ω, R2 = 0.1 Ω, R_L = 10 Ω at 50 Hz: |H| = 0.24474, arg H = −0.923°.
//! Tolerance 1e-3 on the complex ratio (the AC solution is exact; the margin covers the printed reference only).

use crate::common::*;
use num_complex::Complex64;

fn v2(ratio: f64) -> Complex64 {
    let mut m = B::new("xf", "");
    let g = m.add("el_ground", "GND", 0.0, 0.0, &[]);
    let v = m.add("el_vsource", "V1", 0.0, 0.0, &[("ac_mag", n(1.0))]);
    let xf = m.add(
        "el_transformer",
        "T",
        0.0,
        0.0,
        &[("l1", n(1.0)), ("ratio", n(ratio)), ("k", n(0.995)), ("r1", n(1.0)), ("r2", n(0.1))],
    );
    let rl = m.add("el_resistor", "RL", 0.0, 0.0, &[("r", n(10.0))]);
    let vm = m.add("el_voltmeter", "V2", 0.0, 0.0, &[]);
    m.con(v, "p", xf, "p1");
    m.con(v, "n", g, "p");
    m.con(xf, "n1", g, "p");
    m.con(xf, "p2", rl, "p");
    m.con(rl, "n", g, "p");
    m.con(xf, "n2", g, "p");
    m.con(vm, "p", rl, "p");
    m.con(vm, "n", g, "p");
    let mut p = m.p;
    p.study.kind = StudyKind::Frequency;
    p.study.f_min = 50.0;
    p.study.f_max = 60.0;
    p.study.n_freq = 2;
    p.study.freq_log = false;
    let r = run(&p, 0);
    let find = |name: &str| {
        r.spectra.iter().find(|s| s.comp == "V2" && s.name == name).unwrap_or_else(|| panic!("spectrum V2:{name}")).data
            [0]
    };
    Complex64::from_polar(find("voltage amplitude"), find("voltage phase").to_radians())
}

#[test]
fn negative_turns_ratio_inverts_the_secondary() {
    let (l1, nr, k, r1, r2, rload): (f64, f64, f64, f64, f64, f64) = (1.0, 4.0, 0.995, 1.0, 0.1, 10.0);
    let w = 2.0 * std::f64::consts::PI * 50.0;
    let l2 = l1 / (nr * nr);
    let mm = k * (l1 * l2).sqrt();
    let j = Complex64::i();
    let h = j * w * mm * rload / ((r1 + j * w * l1) * (r2 + j * w * l2 + rload) + w * w * mm * mm);
    let (pos, neg) = (v2(nr), v2(-nr));
    assert!((pos - h).norm() < 1e-3 * h.norm(), "ratio +4: {pos} vs {h}");
    assert!((neg + h).norm() < 1e-3 * h.norm(), "ratio −4: {neg} vs {}", -h);
}

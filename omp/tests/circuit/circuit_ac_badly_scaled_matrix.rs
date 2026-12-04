//! AC sweep of an RC low-pass whose complex matrix spans 21 orders of magnitude: the source is connected through a
//! closed switch of R_on = 1 nΩ (conductance 10⁹ S, the smallest the engine allows) while a floating node hangs between
//! two open switches of G_off = 1 pS (the size of the engine's GMIN). With one global pivot threshold (1e-18 × the largest
//! entry) the small column was rejected as singular; per-column scaling solves it. Reference: R = 1 kΩ, C = 1 µF,
//! |V_C/V_in| = 1/sqrt(1 + (ω·R·C)²) at 100, 400, 700 and 1000 Hz (the 1 nΩ switch changes R by 1e-12 relative).
//! Tolerance 1e-6 relative (observed ≈ 1e-9; the elimination loses digits to the 1e9 S entry, not to the pivoting).

use crate::common::*;

#[test]
fn ac_sweep_solves_a_badly_scaled_matrix() {
    let (r_, c_) = (1000.0, 1e-6);
    let mut m = B::new("AC scaling", "");
    let v1 = m.add("el_vsource", "V1", 0.0, 0.0, &[("dc", n(0.0)), ("ac_mag", n(1.0))]);
    let vg = m.add("el_vsource", "Vg", 0.0, 100.0, &[("dc", n(5.0))]);
    let sc = m.add("el_switch", "Sclosed", 100.0, 0.0, &[("r_on", n(1e-9)), ("g_off", n(1e-12))]);
    let r = m.add("el_resistor", "R1", 200.0, 0.0, &[("r", n(r_))]);
    let c = m.add("el_capacitor", "C1", 300.0, 0.0, &[("c", n(c_))]);
    let s1 = m.add("el_switch", "Sopen1", 200.0, 100.0, &[("g_off", n(1e-12))]);
    let s2 = m.add("el_switch", "Sopen2", 300.0, 100.0, &[("g_off", n(1e-12))]);
    let vb = m.add("el_voltmeter", "Vb", 400.0, 0.0, &[]);
    let g = m.add("el_ground", "GND", 200.0, 200.0, &[]);
    m.con(v1, "p", sc, "d");
    m.con(v1, "n", g, "p");
    m.con(sc, "s", r, "p");
    m.con(r, "n", c, "p");
    m.con(c, "n", g, "p");
    m.con(vg, "p", sc, "g");
    m.con(vg, "n", g, "p");
    // floating node between the two open switches, off by their gates at 0 V
    m.con(s1, "d", r, "n");
    m.con(s1, "s", s2, "d");
    m.con(s2, "s", g, "p");
    m.con(s1, "g", g, "p");
    m.con(s2, "g", g, "p");
    m.con(vb, "p", r, "n");
    m.con(vb, "n", g, "p");
    let mut p = m.p;
    p.study.kind = StudyKind::Frequency;
    p.study.f_min = 100.0;
    p.study.f_max = 1000.0;
    p.study.n_freq = 4;
    p.study.freq_log = false;
    let res = run(&p, 0);
    let s = res.spectra.iter().find(|s| s.comp == "Vb" && s.name == "voltage amplitude").expect("Vb spectrum");
    assert_eq!(s.data.len(), 4);
    for (fq, a) in s.freq.iter().zip(&s.data) {
        let w = 2.0 * std::f64::consts::PI * fq;
        let ex = 1.0 / (1.0 + (w * r_ * c_).powi(2)).sqrt();
        assert!(rel(*a, ex) < 1e-6, "{fq} Hz: |V_C| = {a} vs {ex}");
    }
}

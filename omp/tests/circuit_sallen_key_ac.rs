//! Unity-gain Sallen–Key low-pass: |H| = 1/|1 − ω²R²C1C2 + jω·2R·C2| (R = 10 kΩ, C1 = 22 nF, C2 = 10 nF).

mod common;
use common::*;

#[test]
fn sallen_key_transfer_function() {
    let p = demo_id("el_sallen_key_ac");
    let r = run(&p, 0);
    assert!(r.error.is_none(), "{:?}", r.error);
    let s = r.spectra.iter().find(|s| s.comp == "Vout" && s.name == "voltage amplitude").expect("amplitude spectrum");
    for (f, a) in s.freq.iter().zip(&s.data) {
        let w = 2.0 * std::f64::consts::PI * f;
        let (re, im) = (1.0 - w * w * 1e8 * 22e-9 * 10e-9, w * 2e4 * 10e-9);
        let exact = 1.0 / (re * re + im * im).sqrt();
        assert!(rel(*a, exact) < 1e-3, "{f} Hz: {a} vs {exact}");
    }
}

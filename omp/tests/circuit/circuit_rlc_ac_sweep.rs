//! AC sweep of a series RLC low-pass: transfer function and input impedance against the analytic expressions.

use crate::common::*;
use omp::circuit::calc;

#[test]
fn rlc_ac_sweep() {
    let (r_, l, c) = (10.0, 1e-3, 1e-5);
    let p = demo_id("el_rlc_ac");
    let res = run(&p, 0);
    let find = |comp: &str, name: &str| {
        res.spectra
            .iter()
            .find(|s| s.comp == comp && s.name == name)
            .unwrap_or_else(|| panic!("spectrum {comp}:{name}"))
    };
    let amp = find("Vout", "voltage amplitude");
    let ph = find("Vout", "voltage phase");
    let z = find("Zin", "|Z|");
    assert!(amp.freq.len() >= 100);
    for (k, f) in amp.freq.iter().enumerate() {
        let h = calc::rlc_lowpass(*f, r_, l, c);
        assert!(rel(amp.data[k], h.norm()) < 1e-6, "|H| at {f} Hz: {} vs {}", amp.data[k], h.norm());
        assert!((ph.data[k] - h.arg().to_degrees()).abs() < 1e-3, "phase at {f} Hz");
        let zx = calc::z_series_rlc(*f, r_, l, c).norm();
        assert!(rel(z.data[k], zx) < 1e-6, "|Z| at {f} Hz: {} vs {zx}", z.data[k]);
    }
    // resonance peak of Q = 1: |H| = Q at f0 (exact for the series circuit: Q at w0), minimum |Z| = R
    let f0 = calc::lc_resonance(l, c);
    let k0 = amp.freq.iter().position(|f| *f >= f0).unwrap();
    assert!(amp.data[k0] > 0.95 && amp.data[k0] < 1.15, "{}", amp.data[k0]);
    let zmin = z.data.iter().cloned().fold(f64::INFINITY, f64::min);
    assert!(rel(zmin, r_) < 0.02, "Zmin {zmin}");
}

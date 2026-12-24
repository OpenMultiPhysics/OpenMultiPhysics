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
        assert_rel_below(amp.data[k], h.norm(), 1e-6, &format!("|H| at {f} Hz"));
        assert_abs_below(ph.data[k], h.arg().to_degrees(), 1e-3, &format!("phase at {f} Hz"));
        let zx = calc::z_series_rlc(*f, r_, l, c).norm();
        assert_rel_below(z.data[k], zx, 1e-6, &format!("|Z| at {f} Hz"));
    }
    // resonance peak of Q = 1: |H| = Q at f0 (exact for the series circuit: Q at w0), minimum |Z| = R
    let f0 = calc::lc_resonance(l, c);
    let k0 = amp.freq.iter().position(|f| *f >= f0).unwrap();
    assert!(amp.data[k0] > 0.95 && amp.data[k0] < 1.15, "{}", amp.data[k0]);
    let zmin = z.data.iter().cloned().fold(f64::INFINITY, f64::min);
    assert_rel_below(zmin, r_, 0.02, "Zmin");
}

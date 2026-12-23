//! Steady-state frequency-domain study of a mass on a spring-damper driven by a harmonic force:
//! the response is the exact single-DOF receptance X = F / (k(1 + iη) − mω² + icω), in
//! amplitude and phase.

use crate::common::*;

#[test]
fn frequency_response_sdof() {
    let (m, k, c, f0, eta) = (2.0f64, 8000.0f64, 6.0f64, 5.0f64, 0.02f64);
    let mut bld = B::new("sdof", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let mass = bld.add(
        "body",
        "Mass",
        200.0,
        0.0,
        &[("mass", n(m)), ("inertia", v3(0.01, 0.01, 0.01)), ("pos", v3(0.0, 0.0, -0.5))],
    );
    let sp = bld.add(
        "tsda",
        "Spring",
        100.0,
        0.0,
        &[("pa", v3(0.0, 0.0, -0.5)), ("pb", v3(0.0, 0.0, 0.0)), ("k", n(k)), ("c", n(c)), ("l0", n(0.5))],
    );
    bld.con(sp, "A", mass, "frame");
    bld.con(sp, "B", gnd, "frame");
    let pr = bld.add("prismatic", "Guide", 100.0, 100.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    bld.con(pr, "A", mass, "frame");
    bld.con(pr, "B", gnd, "frame");
    let fz = bld.add("force", "Shaker", 300.0, 0.0, &[("dir", v3(0.0, 0.0, f0)), ("phase", n(30.0))]);
    bld.con(fz, "to", mass, "frame");
    let mut p = bld.p;
    p.study.kind = StudyKind::Frequency;
    p.study.gravity = [0.0; 3];
    p.study.f_min = 1.0;
    p.study.f_max = 30.0;
    p.study.n_freq = 59;
    p.study.loss_factor = eta;
    let r = run(&p, 0);
    let spec = |name: &str| {
        r.spectra
            .iter()
            .find(|s| s.comp == "Mass" && s.name == name)
            .unwrap_or_else(|| panic!("{name}: {:?}", r.spectra.iter().map(|s| &s.name).collect::<Vec<_>>()))
    };
    let amp = spec("position z amplitude");
    let ph = spec("position z phase");
    let acc = spec("acceleration z amplitude");
    for (i, f) in amp.freq.iter().enumerate() {
        let w = 2.0 * std::f64::consts::PI * f;
        let den = num_complex::Complex64::new(k - m * w * w, k * eta + c * w);
        let x = num_complex::Complex64::from_polar(f0, 30f64.to_radians()) / den;
        assert_rel_below(amp.data[i], x.norm(), 1e-3, &format!("{f} Hz: |X|"));
        let dph = (ph.data[i] - x.arg().to_degrees() + 540.0) % 360.0 - 180.0;
        assert!(dph.abs() < 0.2, "{f} Hz: phase {} vs {}", ph.data[i], x.arg().to_degrees());
        assert_rel_below(acc.data[i], w * w * x.norm(), 1e-3, &format!("{f} Hz: acceleration amplitude vs ω²·|X|"));
    }
    // one operating deflection shape at the resonance f_n = √(k/m)/(2π) ≈ 10.07 Hz
    let fn_exact = (k / m).sqrt() / (2.0 * std::f64::consts::PI);
    assert!(
        !r.modes.is_empty() && (r.modes[0].freq - fn_exact).abs() < 0.6,
        "{:?} vs f_n = {fn_exact:.3} Hz",
        r.modes.iter().map(|m| m.freq).collect::<Vec<_>>()
    );
}

//! Sound radiated by a rigid sphere oscillating along z (Acoustics (WBM), body radiation in the
//! frequency-domain study) against the exact dipole solution
//! |p(r, θ)| = ρc·U·|h₁(kr)| / |h₁′(ka)|·|cos θ|, h₁ the spherical Hankel function of order 1.

use crate::common::*;
use num_complex::Complex64 as C;

/// Spherical Hankel function h₁(x) = −e^{ix}(x + i)/x² and its derivative.
fn h1(x: f64) -> (C, C) {
    let e = C::from_polar(1.0, x);
    let h = -e * C::new(x, 1.0) / (x * x);
    // d/dx: −e^{ix}[i(x + i)/x² + 1/x² − 2(x + i)/x³]
    let dh = -e * (C::new(0.0, 1.0) * C::new(x, 1.0) / (x * x) + 1.0 / (x * x) - 2.0 * C::new(x, 1.0) / (x * x * x));
    (h, dh)
}

#[test]
fn oscillating_sphere_radiation() {
    let (a, rho_s, f0) = (0.1f64, 1000.0f64, 10.0f64);
    let (c0, rho0) = (343.0f64, 1.21f64);
    let mut bld = B::new("sphere", "");
    let s = bld.add("body", "Ball", 200.0, 100.0, &[("density", n(rho_s))]);
    bld.set_geom(s, sphere_asset("Ball", [0.0; 3], a));
    let f = bld.add("force", "Shaker", 50.0, 100.0, &[("dir", v3(0.0, 0.0, f0))]);
    bld.con(f, "to", s, "frame");
    // patches = 8 (18 x 10 lat-lon grid) keeps the inscribed polyhedron volume within 4.4 % of the smooth sphere
    // (dipole radiation scales with a^3, so patches = 6 had an inherent -0.63 dB geometric bias)
    let ac = bld.add(
        "wbm_acoustics",
        "Acoustics",
        400.0,
        100.0,
        &[
            ("mode", ch("Radiation of the connected body (rigid or FE solid)")),
            ("mics", Value::Text("0 0 1; 0.6 0 0.8".into())),
            ("h", n(0.015)),
            ("patches", i(8)),
            ("c", n(c0)),
            ("rho", n(rho0)),
            ("store_fields", Value::Bool(false)),
        ],
    );
    bld.con(ac, "body", s, "frame");
    let mut p = bld.p;
    p.study.kind = StudyKind::Frequency;
    p.study.gravity = [0.0; 3];
    p.study.f_min = 200.0;
    p.study.f_max = 400.0;
    p.study.n_freq = 2;
    let r = run(&p, 0);
    let m = rho_s * 4.0 / 3.0 * std::f64::consts::PI * a.powi(3);
    for (mic, cos_t) in [("0, 0, 1", 1.0f64), ("0.6, 0, 0.8", 0.8)] {
        let spl = r.spectra.iter().find(|s| s.name == format!("SPL at ({mic})")).unwrap();
        for (fr, got) in spl.freq.iter().zip(&spl.data) {
            let w = 2.0 * std::f64::consts::PI * fr;
            let k = w / c0;
            let u = f0 / (m * w);
            let (hr, _) = h1(k * 1.0);
            let (_, dha) = h1(k * a);
            let pex = rho0 * c0 * u * hr.norm() / dha.norm() * cos_t;
            let spl_ex = 20.0 * (pex / 2f64.sqrt() / 2e-5).log10();
            assert!((got - spl_ex).abs() <= 0.5, "{fr} Hz at ({mic}): {got} dB vs exact {spl_ex} dB");
        }
    }
}

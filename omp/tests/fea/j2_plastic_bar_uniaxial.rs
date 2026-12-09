//! J2 elastoplastic multiphysics solid (ChMaterial3DStressPlasticJ2) under uniaxial tension, against the closed form
//! of the implemented law (J2 with linear isotropic hardening on the 2nd Piola-Kirchhoff stress, Green-Lagrange strain).
//!
//! A steel bar (L = 0.2 m, 0.02 × 0.02 m, Hexa 8, E = 200 GPa, ν = 0.3, σ_y = 250 MPa, H = 20 GPa) is clamped at its root
//! and pulled by a tip pressure P (nominal, on the reference area) in a nonlinear static study. In the free part of the
//! bar the state is uniaxial with S = P / λ (λ = 1 + u/L the axial stretch), the Green-Lagrange strain
//! E = (λ² − 1)/2 = S/E + ε_p and, for S > σ_y, the plastic strain ε_p = (S − σ_y)/H (= equivalent plastic strain, since
//! the law is written for the 2nd Piola-Kirchhoff stress). The small-strain bilinear value of P = 1.2 σ_y
//! (σ_y/E + (P − σ_y)/E_t, tip 0.80 mm) is 1.9 % above it, because S is 0.4 % below P at E = 3.9e-3.
//!
//! * P = 0.8 σ_y (elastic): tip displacement P L / E = 0.16 mm (tolerance 2 %);
//! * P = 1.2 σ_y (plastic): the equivalent plastic strain max (free part) equals ε_p of the closed form within 1 %; the
//!   tip displacement is the closed form u = L (λ − 1) = 0.785 mm up to the clamped root, which restrains the
//!   lateral contraction and, at the incompressible plastic flow, lowers the mean plastic strain over about one bar
//!   width (6 % lower at 1 cm elements, 2 % on a 0.4 m bar): the tip lies 0 … 6 % below the closed form.

use crate::common::*;

/// Axial stretch and plastic strain of the uniaxial law at the nominal traction `p`: S = p / λ,
/// (λ² − 1)/2 = S/E + (S − σ_y)/H (bisection on λ).
fn uniaxial_closed_form(p: f64) -> (f64, f64) {
    let (e, sy, h) = (200e9f64, 250e6f64, 20e9f64);
    let g = |lam: f64| {
        let s = p / lam;
        0.5 * (lam * lam - 1.0) - s / e - (s - sy).max(0.0) / h
    };
    let (mut lo, mut hi) = (1.0f64, 1.1f64);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if g(mid) < 0.0 { lo = mid } else { hi = mid }
    }
    let lam = 0.5 * (lo + hi);
    (lam, ((p / lam - sy) / h).max(0.0))
}

fn plastic_bar(traction: f64) -> f64 {
    let mut bld = B::new("bar", "");
    let bar = bld.add(
        "fe_solid",
        "Bar",
        300.0,
        100.0,
        &[
            ("physics", ch("Elastoplastic J2 (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("size", n(0.01)),
            ("min_size", n(0.01)),
            ("E", n(200e9)),
            ("nu", n(0.3)),
            ("rho", n(7800.0)),
            ("sy", n(250e6)),
            ("h_iso", n(20e9)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(bar, solid_box([0.0; 3], [0.2, 0.02, 0.02], vec![plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("tip", [0.2, 0.0, 0.0], [1.0, 0.0, 0.0])]));
    bld.fix(bar, "root", 100.0, 100.0);
    let p = bld.add("pressure", "Pull", 500.0, 100.0, &[("p", n(traction)), ("flip", b(true))]);
    bld.con(p, "surface", bar, "tip");
    let mut pr = bld.p;
    static_study(&mut pr);
    let r = run(&pr, 0);
    if traction > 250e6 {
        let ep = last(&r, "Bar", "equivalent plastic strain max");
        let (_, ep_exact) = uniaxial_closed_form(traction);
        assert!(rel(ep, ep_exact) < 0.01, "equivalent plastic strain {ep} vs {ep_exact}");
    }
    last(&r, "Bar", "tip mean displacement x")
}

#[test]
fn j2_plastic_bar_uniaxial() {
    let (l, e, sy) = (0.2f64, 200e9f64, 250e6f64);

    let p = 0.8 * sy;
    let ux = plastic_bar(p);
    assert!(rel(ux, p * l / e) < 0.02, "elastic: {ux} vs {}", p * l / e);

    let p = 1.2 * sy;
    let ux = plastic_bar(p);
    let (lam, _) = uniaxial_closed_form(p);
    let exact = l * (lam - 1.0);
    assert!(ux < 1.005 * exact && ux > 0.94 * exact, "plastic: {ux} vs {exact}");
}

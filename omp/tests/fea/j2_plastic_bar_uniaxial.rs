//! J2 elastoplastic multiphysics solid (ChMaterial3DStressPlasticJ2) under uniaxial tension, against the closed form
//! of the implemented law (J2 with linear isotropic hardening on the 2nd Piola-Kirchhoff stress, Green-Lagrange strain).
//!
//! A steel bar (L = 0.4 m, 0.02 × 0.02 m, L/w = 20, Hexa 8, E = 200 GPa, ν = 0.3, σ_y = 250 MPa, H = 20 GPa) is
//! clamped at its root and pulled by a tip pressure P (nominal, on the reference area) in a nonlinear static study. In
//! the free gauge half x ∈ [0.2, 0.4] m (10 bar widths away from the clamped root, where Saint-Venant end effects
//! vanish) the state is purely uniaxial with S = P / λ (λ the axial stretch), Green-Lagrange strain
//! E = (λ² − 1)/2 = S/E + ε_p and, for S > σ_y, plastic strain ε_p = (S − σ_y)/H (= equivalent plastic strain, since
//! the law is written for the 2nd Piola-Kirchhoff stress).
//!
//! * P = 0.8 σ_y (elastic): gauge elongation matches P·(L/2)/E within 0.5 %, full tip within 2 %;
//! * P = 1.2 σ_y (plastic): gauge elongation matches (L/2)(λ − 1) within 0.5 %, gauge plastic strain matches ε_p
//!   within 1 %, and the bar-mean equivalent plastic strain channel matches ε_p within 2 % (Q1P0 mean-dilatation Hexa 8
//!   resolves the 3D bonded-root corner stress concentration in global `max`, while the free bar and mean follow the 1D
//!   closed form).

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

fn plastic_bar(traction: f64) -> (f64, f64) {
    let l = 0.4f64;
    let l_mid = 0.5 * l;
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
    bld.set_fe(
        bar,
        solid_box(
            [0.0; 3],
            [l, 0.02, 0.02],
            vec![
                plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("mid", [l_mid, 0.0, 0.0], [1.0, 0.0, 0.0]),
                plane_area("tip", [l, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ],
        ),
    );
    bld.fix(bar, "root", 100.0, 100.0);
    let p = bld.add("pressure", "Pull", 500.0, 100.0, &[("p", n(traction)), ("flip", b(true))]);
    bld.con(p, "surface", bar, "tip");
    let mut pr = bld.p;
    static_study(&mut pr);
    let r = run(&pr, 0);
    let u_mid = last(&r, "Bar", "mid mean displacement x");
    let u_tip = last(&r, "Bar", "tip mean displacement x");
    let u_gauge = u_tip - u_mid;
    if traction > 250e6 {
        let (_, ep_exact) = uniaxial_closed_form(traction);
        let lam_g = 1.0 + u_gauge / l_mid;
        let ep_gauge = 0.5 * (lam_g * lam_g - 1.0) - (traction / lam_g) / 200e9;
        assert!(rel(ep_gauge, ep_exact) < 0.01, "gauge plastic strain {ep_gauge} vs {ep_exact}");
        let ep_mean = last(&r, "Bar", "equivalent plastic strain mean");
        assert!(rel(ep_mean, ep_exact) < 0.02, "mean equivalent plastic strain {ep_mean} vs {ep_exact}");
    }
    (u_tip, u_gauge)
}

#[test]
fn j2_plastic_bar_uniaxial() {
    let (l, e, sy) = (0.4f64, 200e9f64, 250e6f64);
    let l_gauge = 0.5 * l;

    let p = 0.8 * sy;
    let (ux, ug) = plastic_bar(p);
    assert!(rel(ug, p * l_gauge / e) < 0.005, "elastic gauge: {ug} vs {}", p * l_gauge / e);
    assert!(rel(ux, p * l / e) < 0.02, "elastic tip: {ux} vs {}", p * l / e);

    let p = 1.2 * sy;
    let (ux, ug) = plastic_bar(p);
    let (lam, _) = uniaxial_closed_form(p);
    let exact_gauge = l_gauge * (lam - 1.0);
    let exact = l * (lam - 1.0);
    assert!(rel(ug, exact_gauge) < 0.005, "plastic gauge: {ug} vs {exact_gauge}");
    assert!(ux < 1.005 * exact && ux > 0.97 * exact, "plastic tip: {ux} vs {exact}");
}

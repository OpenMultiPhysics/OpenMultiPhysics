//! Ogden multiphysics solid fed by the material library: example `fea_ogden_treloar` (the preset 'Natural Rubber (Ogden,
//! Treloar)', mu = 0.63, 0.0012, -0.01 MPa, alpha = 1.3, 5.0, -2.0, bulk modulus 200 MPa, K / G ≈ 473) in uniaxial
//! tension against the incompressible solution P(l) = sum_i mu_i (l^(alpha_i - 1) - l^(-alpha_i / 2 - 1)).
//!
//! A strip L = 0.1 m, 0.01 x 0.01 m, clamped at one end, nominal stress P = 0.3 MPa: stretch 1.3273, tip displacement
//! 32.73 mm. Tolerance 2 %: with Q1P0 mean-dilatation Hexa 8 volumetric locking is eliminated and only the physical
//! clamped-end lateral restraint (~1 % over L / w = 10) and minor compressibility (K / G ≈ 473) remain.

use crate::common::*;

const MU: [f64; 3] = [0.63e6, 1.2e3, -1.0e4];
const ALPHA: [f64; 3] = [1.3, 5.0, -2.0];

fn nominal_stress(l: f64) -> f64 {
    (0..3).map(|i| MU[i] * (l.powf(ALPHA[i] - 1.0) - l.powf(-ALPHA[i] / 2.0 - 1.0))).sum()
}

#[test]
fn ogden_treloar_strip_uniaxial() {
    let p = 0.3e6;
    let (mut a, mut b) = (1.0f64, 3.0f64);
    for _ in 0..200 {
        let m = 0.5 * (a + b);
        if nominal_stress(m) < p {
            a = m;
        } else {
            b = m;
        }
    }
    let lam = 0.5 * (a + b);
    assert!((lam - 1.3273).abs() < 1e-3, "analytic stretch {lam}");

    let pr = demo_id("fea_ogden_treloar");
    // the library preset reached the part with its physical 200 MPa bulk modulus
    let strip = pr.components.iter().find(|c| c.name == "Strip").expect("strip");
    assert_eq!(strip.params.get("ogden_mu1"), Some(&Value::Num(0.63e6)));
    assert_eq!(strip.params.get("ogden_a2"), Some(&Value::Num(5.0)));
    assert_eq!(strip.params.get("kappa"), Some(&Value::Num(200e6)));
    let r = run(&pr, 0);
    let ux = last(&r, "Strip", "tip mean displacement x");
    let exact = (lam - 1.0) * 0.1;
    assert!(rel(ux, exact) < 0.02, "tip displacement {ux} vs {exact}");
}

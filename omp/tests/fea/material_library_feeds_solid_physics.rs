//! The material library feeds the multiphysics solid models of `fe_solid`
//! (`materials::apply_material_to_component_params`): J2 plasticity from a Johnson-Cook curve, Mooney-Rivlin and Ogden
//! from the hyperelastic data (and from each other: Mooney-Rivlin and neo-Hookean are exact Ogden terms).
//!
//! Expected:
//! * S355 (Johnson-Cook A = 355 MPa, B = 510 MPa, n = 0.26, quasi-static, 20 °C): `sy` = 355 MPa and the linear + Voce
//!   flow stress of the part within 7 % of the Johnson-Cook curve at plastic strains 0.05 … 0.3 (the power law has an
//!   infinite slope at 0, which the saturating curve cannot follow below about 0.03);
//! * natural-rubber Mooney-Rivlin preset: C10, C01 as stored, kappa = 2 / D1 = 200 MPa; as Ogden physics its terms are
//!   (2 C10, 2) and (-2 C01, -2), which have the same initial shear modulus 2 (C10 + C01) = 0.4 MPa;
//! * natural-rubber Ogden preset: the Treloar / Ogden coefficients, kappa = 200 MPa, initial shear modulus
//!   (mu_1 alpha_1 + mu_2 alpha_2 + mu_3 alpha_3) / 2 = 0.4225 MPa; as Mooney-Rivlin physics the neo-Hookean equivalent
//!   C10 = G0 / 2, C01 = 0.

use crate::common::*;
use omp::materials::{MaterialState, apply_material_to_component_params, find_builtin_material};
use std::collections::BTreeMap;

fn applied(id: &str, physics: &str) -> BTreeMap<String, Value> {
    let mat = find_builtin_material(id).unwrap_or_else(|| panic!("material {id}"));
    let mut params = BTreeMap::new();
    params.insert("physics".to_string(), ch(physics));
    apply_material_to_component_params(&mat, &MaterialState::default(), &[], "fe_solid", &mut params);
    params
}

fn num(m: &BTreeMap<String, Value>, k: &str) -> f64 {
    match m.get(k) {
        Some(Value::Num(v)) => *v,
        other => panic!("attribute {k}: {other:?}"),
    }
}

#[test]
fn johnson_cook_steel_gives_the_j2_flow_curve() {
    let m = applied("steel_s355", "Elastoplastic J2 (multiphysics)");
    let (sy, h, sinf, delta) = (num(&m, "sy"), num(&m, "h_iso"), num(&m, "sigma_inf"), num(&m, "voce_delta"));
    assert_rel_below(sy, 355e6, 1e-9, "sy");
    assert_eq!(num(&m, "h_kin"), 0.0);
    assert!(sinf >= sy && delta >= 0.0 && h >= 0.0);
    // linear and saturating hardening fitted together: the relative error of the flow stress stays below
    // 6 % from 1 % plastic strain up (the fit gives 5.7 % at 0.01, 2.9 % at 0.02 and 4.8 % at 0.3; a single
    // Voce term was 16 % low at 0.01)
    for ep in [0.01, 0.02, 0.05, 0.1, 0.2, 0.3] {
        let part = sy + h * ep + (sinf - sy) * (1.0 - (-delta * ep).exp());
        let jc = 355e6 + 510e6 * ep.powf(0.26);
        assert_rel_below(part, jc, 0.06, &format!("plastic strain {ep}: part vs Johnson-Cook"));
    }
}

#[test]
fn mooney_rivlin_preset_feeds_mooney_rivlin_and_ogden() {
    let mr = applied("natural_rubber_mr", "Hyperelastic Mooney-Rivlin (multiphysics)");
    assert!(rel(num(&mr, "c10"), 0.1667e6) < 1e-12 && rel(num(&mr, "c01"), 0.0333e6) < 1e-12);
    assert_rel_below(num(&mr, "kappa"), 200e6, 1e-12, "kappa");

    let og = applied("natural_rubber_mr", "Hyperelastic Ogden (multiphysics)");
    assert!(rel(num(&og, "ogden_mu1"), 2.0 * 0.1667e6) < 1e-12 && num(&og, "ogden_a1") == 2.0);
    assert!(rel(num(&og, "ogden_mu2"), -2.0 * 0.0333e6) < 1e-12 && num(&og, "ogden_a2") == -2.0);
    assert_eq!(num(&og, "ogden_mu3"), 0.0);
    // the unused third term has mu = 0 (the exponent is left at the part's default)
    let g0 = 0.5 * (num(&og, "ogden_mu1") * num(&og, "ogden_a1") + num(&og, "ogden_mu2") * num(&og, "ogden_a2"));
    assert_rel_below(g0, 2.0 * (0.1667e6 + 0.0333e6), 1e-12, "initial shear modulus");
}

#[test]
fn ogden_preset_feeds_ogden_and_mooney_rivlin() {
    let og = applied("natural_rubber_ogden", "Hyperelastic Ogden (multiphysics)");
    for (k, (mu, a)) in [(0.63e6, 1.3), (1.2e3, 5.0), (-1.0e4, -2.0)].into_iter().enumerate() {
        assert_rel_below(num(&og, &format!("ogden_mu{}", k + 1)), mu, 1e-12, &format!("ogden_mu{}", k + 1));
        assert_rel_below(num(&og, &format!("ogden_a{}", k + 1)), a, 1e-12, &format!("ogden_a{}", k + 1));
    }
    assert_rel_below(num(&og, "kappa"), 200e6, 1e-12, "kappa");
    let g0 = 0.5 * (0.63e6 * 1.3 + 1.2e3 * 5.0 + 1.0e4 * 2.0);
    assert_rel_below(g0, 0.4225e6, 1e-9, "initial shear modulus");

    let mr = applied("natural_rubber_ogden", "Hyperelastic Mooney-Rivlin (multiphysics)");
    assert_rel_below(num(&mr, "c10"), 0.5 * g0, 1e-12, "c10 vs g0/2");
    assert_eq!(num(&mr, "c01"), 0.0);
    assert_rel_below(num(&mr, "kappa"), 200e6, 1e-12, "kappa");
}

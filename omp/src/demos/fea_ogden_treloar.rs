#![allow(unused_imports)]
use super::*;
use crate::fe::ElemShape;
use crate::materials::{ConstitutiveParams, MaterialState, apply_material_to_component_params, find_builtin_material};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

/// Nominal (first Piola-Kirchhoff) stress of the incompressible Ogden material in uniaxial tension at stretch
/// `l`: P = sum_i mu_i (l^(alpha_i - 1) - l^(-alpha_i / 2 - 1)).
pub fn ogden_uniaxial_nominal_stress(mu: &[f64; 3], alpha: &[f64; 3], l: f64) -> f64 {
    (0..3).map(|i| mu[i] * (l.powf(alpha[i] - 1.0) - l.powf(-alpha[i] / 2.0 - 1.0))).sum()
}

/// Stretch at which the incompressible uniaxial Ogden material carries the nominal stress `p` (bisection on the monotone
/// branch λ ≥ 1).
fn ogden_uniaxial_stretch(mu: &[f64; 3], alpha: &[f64; 3], p: f64) -> f64 {
    let (mut lo, mut hi) = (1.0, 10.0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if ogden_uniaxial_nominal_stress(mu, alpha, mid) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

pub fn build() -> Project {
    let mat = find_builtin_material("natural_rubber_ogden").expect("preset natural_rubber_ogden");
    // the check value of the description follows from the coefficients of the preset
    let check = match &mat.constitutive {
        Some(ConstitutiveParams::Ogden { mu, alpha, .. }) => {
            let l = ogden_uniaxial_stretch(mu, alpha, 0.3e6);
            format!("{l:.3} (tip displacement {:.1} mm)", (l - 1.0) * 100.0)
        }
        _ => "1.327 (tip displacement 32.7 mm)".to_string(),
    };
    let mut b = B::new(
        "Ogden rubber strip - Treloar uniaxial (multiphysics)",
        &format!("A natural-rubber strip (0.1 × 0.01 × 0.01 m, Hexa 8) clamped at one end and pulled by a nominal stress of 0.3 MPa in a nonlinear static study. \
         The material is the library preset 'Natural Rubber (Ogden, Treloar)' (Ogden 1972 coefficients for the Treloar 1944 data: μ = 0.63, 0.0012, -0.01 MPa, α = 1.3, 5.0, -2.0; initial shear modulus 0.4225 MPa), \
         written to the part by the material library (ogden_mu1..3, ogden_a1..3). The bulk modulus is set to 20 MPa (K/G ≈ 47, nearly incompressible) because the Hexa 8 element locks with the preset's 200 MPa. \
         Check: incompressible uniaxial Ogden, P(λ) = Σ μ_i (λ^(α_i-1) - λ^(-α_i/2-1)) = 0.3 MPa gives λ = {check} (the neo-Hookean material with the same initial modulus gives λ = 1.30: the Ogden terms stiffen it at larger stretch, the strain-stiffening of rubber). \
         The clamped end and the slight compressibility change it by a few per cent."),
    );
    b.p.materials.push(mat.clone());
    let mut params: std::collections::BTreeMap<String, Value> = std::collections::BTreeMap::new();
    params.insert("physics".into(), ch("Hyperelastic Ogden (multiphysics)"));
    apply_material_to_component_params(&mat, &MaterialState::default(), &[], "fe_solid", &mut params);
    params.insert("kappa".into(), n(20e6));
    params.insert("element".into(), ch("Hexa 8 (corotational)"));
    params.insert("gravity".into(), Value::Bool(false));
    let ps: Vec<(&str, Value)> = params.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let bar = b.add("fe_solid", "Strip", 360.0, 200.0, &ps);
    if let Some(c) = b.p.comp_mut(bar) {
        c.material = Some(mat.id.clone());
    }
    b.set_geom_mesh(
        bar,
        solid_box_asset([0.0; 3], [0.1, 0.01, 0.01], vec![plane_iface("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_iface("tip", [0.1, 0.0, 0.0], [1.0, 0.0, 0.0])], 0.0025),
        ElemShape::Hex8,
        0.0025,
        0.0025,
        1.3,
    );
    b.fix(bar, "root", 140.0, 200.0);
    let p = b.add("pressure", "Pull", 580.0, 200.0, &[("p", n(0.3e6)), ("flip", Value::Bool(true))]);
    b.con(p, "surface", bar, "tip");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = true;
    s.gravity = [0.0; 3];
    b.p
}

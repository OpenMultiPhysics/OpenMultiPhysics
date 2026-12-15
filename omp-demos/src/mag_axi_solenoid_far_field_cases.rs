#![allow(unused_imports)]
use super::*;
use omp_core::fe::{BoolOp, Feature, Shape};
use omp_core::mag::link::MagInlineRegion;
use omp_core::model::{Case, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

fn reg(name: &str, material: &str, features: Vec<Feature>) -> MagInlineRegion {
    MagInlineRegion {
        id: None,
        name: name.into(),
        material: material.into(),
        features,
        sigma: Some(0.0),
        j_src: None,
        pm_dir: None,
        bh_points: None,
        use_total_potential: None,
    }
}

fn rect(cx: f64, cy: f64, w: f64, h: f64) -> Feature {
    Feature { op: BoolOp::Union, shape: Shape::Rect { center: [cx, cy], size: [w, h], angle: 0.0 } }
}

/// Finite thick solenoid in free space (2D axisymmetric magnetostatics, `mag_domain_axi`): r in [45, 55] mm, length 0.2 m,
/// N = 200 turns at I = 5 A, inside an air box of r < 0.12 m and |z| < 0.15 m, with the outer boundary either
/// A = 0 ('Dirichlet A=0') or a Kelvin-transformation far-field ('Kelvin far-field') and with linear (Tri3) or quadratic
/// (Tri6) elements.
///
/// Analytic reference: the field on the axis of a cylindrical current sheet of radius r and half length a at height z is
/// B_z = mu_0 K / 2 [ (z + a) / sqrt(r^2 + (z + a)^2) - (z - a) / sqrt(r^2 + (z - a)^2) ], K = N I / L the sheet current
/// per length; integrating over the 10 mm winding thickness gives B_z(0) = 5.619 mT and B_z(z = 50 mm) = 5.202 mT
/// (Jackson, Classical Electrodynamics, sec. 5.5, solenoid fields).
pub fn build() -> Project {
    let mut b = B::new(
        "Finite solenoid in free space - Tri3 / Tri6 elements and Kelvin far-field versus A = 0 boundary (axisymmetric, cases)",
        "2D axisymmetric magnetostatic model (Static study) of a thick solenoid: winding r = 45 ... 55 mm, length 0.2 m, 200 turns, 5 A (1000 A turns), in an air box of \
radius 0.12 m and half height 0.15 m. Four cases cross the element order [elem] (Tri3 linear, Tri6 quadratic) with the outer boundary [air_bc] ('Dirichlet A=0': \
the box acts as a flux-confining shell; 'Kelvin far-field': the box is mapped to the exterior of an inversion circle so that the field decays as in unbounded space). \
Analytic check (field on the axis of a current sheet, integrated over the winding thickness; Jackson, Classical Electrodynamics, sec. 5.5): B_z(0) = 5.619 mT and \
B_z(z = 50 mm) = 5.202 mT, |H| = B / mu_0 = 4 471 A/m at the centre. Prototype (4 mm elements): Tri3 with A = 0: 5.082 mT (-9.6 %); Tri3 with Kelvin: 5.687 mT (+1.2 %, \
still converging: 5.774 mT at 8 mm); Tri6 with A = 0: 4.977 mT (-11.4 %, the truncation error does not shrink with the mesh); Tri6 with Kelvin: 5.571 mT (-0.9 %) at \
the centre and 5.176 mT (-0.5 %) at z = 50 mm, the same to 1e-3 at 8, 5 and 3.5 mm. The stored energy also grows with the open boundary (1.61e-2 J with A = 0 \
against 1.86e-2 J with the Kelvin far-field and Tri6).",
    );
    let regions = vec![
        reg("air", "Air", vec![rect(0.06, 0.0, 0.12, 0.30)]),
        reg("coil", "Air", vec![rect(0.05, 0.0, 0.01, 0.20)]),
    ];
    let dom = b.add(
        "mag_domain_axi",
        "SolenoidDomain",
        300.0,
        180.0,
        &[
            ("formulation", ch("Magnetostatic")),
            ("elem", Value::Param("elem".into())),
            ("size", n(0.004)),
            ("air_bc", Value::Param("air_bc".into())),
        ],
    );
    b.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());
    let coil = b.add(
        "mag_winding",
        "Winding",
        120.0,
        180.0,
        &[("region", txt("coil")), ("type", ch("Stranded")), ("turns", i(200)), ("polarity", i(1)), ("i_src", f(FnSpec::Const { v: 5.0 }))],
    );
    let p_c = b.add("mag_field_probe", "CentreBz", 480.0, 100.0, &[("pos", v3(0.0, 0.0, 0.0)), ("component", ch("Bz"))]);
    let p_h = b.add("mag_field_probe", "CentreH", 480.0, 180.0, &[("pos", v3(0.0, 0.0, 0.0)), ("component", ch("|H|"))]);
    let p_o = b.add("mag_field_probe", "Axis50mm", 480.0, 260.0, &[("pos", v3(0.0, 0.05, 0.0)), ("component", ch("Bz"))]);
    for c in [coil, p_c, p_h, p_o] {
        b.con(c, "domain", dom, "domain");
    }
    let combos = [("Tri3, A = 0", "Tri3", "Dirichlet A=0"), ("Tri3, Kelvin", "Tri3", "Kelvin far-field"), ("Tri6, A = 0", "Tri6", "Dirichlet A=0"), ("Tri6, Kelvin", "Tri6", "Kelvin far-field")];
    b.p.cases.cases = combos.iter().map(|c| Case { name: c.0.into(), active: true }).collect();
    b.p.cases.choice_params = vec![
        ChoiceCaseParam {
            name: "elem".into(),
            description: "element order".into(),
            options: vec!["Tri3".into(), "Tri6".into()],
            values: combos.iter().map(|c| c.1.into()).collect(),
        },
        ChoiceCaseParam {
            name: "air_bc".into(),
            description: "outer boundary of the air box".into(),
            options: vec!["Dirichlet A=0".into(), "Kelvin far-field".into()],
            values: combos.iter().map(|c| c.2.into()).collect(),
        },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}

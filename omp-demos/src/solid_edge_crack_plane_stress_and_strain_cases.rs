#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// Plane strain versus plane stress for a single-edge cracked panel under remote tension. K_I = sigma sqrt(pi a) F(a/b) of the Tada handbook (F = 1.122 - 0.231 l + 10.55 l^2 - 21.71 l^3 + 30.382 l^4, l = a/b; Tada, Paris and Irwin, The Stress Analysis of Cracks Handbook, 3rd ed.) holds for a prescribed remote stress in both conditions; the J integral is J = K^2/E' with E' = E (plane stress) or E/(1 - nu^2) (plane strain) (Anderson, Fracture Mechanics, ch. 2).
pub fn build() -> Project {
    let mut b = B::new(
        "Single-edge cracked panel - plane stress versus plane strain, K_I and J (cases)",
        concat!(
            "Aluminium panel 0.1 m wide and 0.4 m high (E = 70 GPa, nu = 0.33, 10 mm thick) with an edge crack of length a under 100 MPa remote tension (Crack 2D, 'Edge crack (tension)', half model, Q8 spider mesh with quarter-point elements at the tip). The six cases combine the crack length a = 20, 40 and 60 mm with the 'Plane strain' and 'Plane stress' conditions.
",
            "Analytic check: for a prescribed remote stress K_I = sigma sqrt(pi a) F(a/b) = 34.41, 74.65 and 174.95 MPa sqrt(m) in both conditions (interaction integral, plane strain: 34.21, 74.84 and 175.06; plane stress: 34.21, 74.84 and 175.07, within 0.6 % of the handbook and within 0.01 % of each other). The J integral follows J = K^2/E': plane strain E' = E/(1 - nu^2) = 78.55 GPa gives 14.9, 71.3 and 390.2 kJ/m^2 (formula with the handbook K: 15.1, 70.9 and 389.6), plane stress E' = E gives 16.7, 80.0 and 437.9 kJ/m^2 (formula 16.9, 79.6 and 437.2). The ratio J(plane stress)/J(plane strain) is 1/(1 - nu^2) = 1.1222 (simulated 1.1223 for all three lengths).",
        ),
    );
    let part = b.add(
        "fe_solid",
        "AlPanel",
        280.0,
        160.0,
        &[("element", ch("Tetra 10 (corotational)")), ("E", n(70.0e9)), ("nu", n(0.33))],
    );
    b.set_geom_mesh(
        part,
        solid_box_asset(
            [0.0, 0.0, 0.0],
            [0.1, 0.2, 0.01],
            vec![
                all_iface("domain"),
                plane_iface("ligament", [0.0, 0.0, 0.0], [0.0, -1.0, 0.0]),
                plane_iface("top", [0.0, 0.2, 0.0], [0.0, 1.0, 0.0]),
            ],
            0.02,
        ),
        ElemShape::Tet10,
        0.02,
        0.02,
        1.3,
    );
    let sup = b.add("fixed_support", "LigamentSupport", 100.0, 110.0, &[]);
    let load = b.add("force", "RemoteTension", 100.0, 220.0, &[("dir", v3(0.0, 1.0e5, 0.0))]);
    b.con(sup, "to", part, "ligament");
    b.con(load, "to", part, "top");
    let analysis = b.add(
        "solid_crack_2d",
        "Edge-cracked panel",
        500.0,
        160.0,
        &[
            ("config", ch("Edge crack (tension)")),
            ("b", n(0.1)),
            ("h", n(0.2)),
            ("a", Value::Param("a".into())),
            ("sigma", n(100000000.0)),
            ("e", n(70000000000.0)),
            ("nu", n(0.33)),
            ("plane", Value::Param("plane".into())),
            ("thickness", n(0.01)),
            ("n_rings", i(22)),
            ("n_rays", i(14)),
            ("r_domain", n(0.6)),
        ],
    );
    b.con(analysis, "part", part, "domain");
    b.p.cases.cases = vec![Case { name: "Plane strain, a = 20 mm".into(), active: true }, Case { name: "Plane strain, a = 40 mm".into(), active: true }, Case { name: "Plane strain, a = 60 mm".into(), active: true }, Case { name: "Plane stress, a = 20 mm".into(), active: true }, Case { name: "Plane stress, a = 40 mm".into(), active: true }, Case { name: "Plane stress, a = 60 mm".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "a".into(), unit: "m".into(), description: String::new(), values: vec![0.02, 0.04, 0.06, 0.02, 0.04, 0.06] },
    ];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam { name: "plane".into(), description: String::new(), options: vec!["Plane strain".into(), "Plane stress".into()], values: vec!["Plane strain".into(), "Plane strain".into(), "Plane strain".into(), "Plane stress".into(), "Plane stress".into(), "Plane stress".into()] },
    ];
    let s = &mut b.p.study;
s.kind = StudyKind::Static;
    b.p
}

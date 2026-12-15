#![allow(unused_imports)]
use super::*;
use omp_core::fe::{BoolOp, Feature, Shape};
use omp_core::mag::link::MagInlineRegion;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

fn reg(name: &str, material: &str, features: Vec<Feature>, bh_points: Option<Vec<[f64; 2]>>) -> MagInlineRegion {
    MagInlineRegion {
        id: None,
        name: name.into(),
        material: material.into(),
        features,
        sigma: Some(0.0),
        j_src: None,
        pm_dir: None,
        bh_points,
        use_total_potential: None,
    }
}

/// Linear magnetizable sphere (mu_r = 10, radius a = 20 mm) at the centre of a Helmholtz pair (R = 80 mm, 200 A turns per coil), 3D
/// magnetostatic scalar potential with linear (Tet4) and quadratic (Tet10) elements on the same coarse meshes.
///
/// Analytic check (Jackson, Classical Electrodynamics, sec. 5.10, with the outer boundary of the air ball at R_b = 65 mm kept as a
/// perturbation potential phi = 0): the source field is uniform, H0 = B_z(0)/mu_0 = 1788.9 A/m, over the sphere. With k = (a/R_b)^3
/// the field inside is H_in = H0 [1 - q (1 - k)], q = (mu_r - 1) / (mu_r (1 - k) + k + 2), so B_in / B_0 = mu_r H_in / H0 = 2.5558
/// (free space, k = 0: 3 mu_r / (mu_r + 2) = 2.5), B_in = 5.745 mT.
pub fn build() -> Project {
    let mut b = B::new(
        "Magnetizable sphere in a Helmholtz field - Tet4 and Tet10 elements on coarse meshes (3D magnetostatics, cases)",
        "3D magnetostatic scalar potential (reduced potential phi_r with Biot-Savart coil sources, Static study) of a linear magnetizable sphere (mu_r = 10, radius a = 20 mm, region 'iron_core' with a linear B-H table) at the centre of a Helmholtz coil pair \
(R = 80 mm, spacing 80 mm, 100 turns at 2 A per coil, as in the Helmholtz example), inside an air ball of radius 65 mm with the perturbation potential grounded on its surface. Four cases compare linear (Tet4) and quadratic (Tet10) elements on two mesh sizes [elem] and [size]: 12 mm and 8 mm (12 mm is 1.7 elements across the sphere radius). \
Analytic check: the coil field over the sphere is uniform to 0.4 % over the sphere (B_0 = 2.248 mT, H_0 = 1788.9 A/m), so the field inside a linear sphere is uniform to that order too (Jackson, Classical Electrodynamics, sec. 5.10; the grounded outer surface at R_b = 65 mm is included in the closed form): \
H_in = H_0 [1 - q (1 - k)] with k = (a / R_b)^3 = 0.0291 and q = (mu_r - 1) / (mu_r (1 - k) + k + 2) = 0.7668, i.e. B_in = mu_r H_in mu_0 = 2.5558 B_0 = 5.745 mT (free space: 3 mu_r / (mu_r + 2) B_0 = 5.62 mT, 2.2 % lower; the boundary matters at this size of the ball). \
On the axis 10 mm outside the sphere's surface (z = 30 mm) the dipole of the sphere adds to the source field: B_z = B_s(30 mm) + mu_0 H_0 d (1/R_b^3 + 2/z^3) with d = q a^3, 3.276 mT. \
Measured B_z at the centre / inside point (0, 10 mm, 0) / (0, 0, 30 mm): Tet4 12 mm 5.850 / 5.852 / 3.358 mT (+1.8 % inside), Tet4 8 mm 5.815 / 5.813 / 3.195 mT (+1.2 %), Tet10 12 mm 5.746 / 5.746 / 3.201 mT (+0.015 %), Tet10 8 mm 5.746 / 5.745 / 3.271 mT (+0.007 %): \
quadratic elements on the 12 mm mesh are about 80 times more accurate inside the sphere than linear ones on the 8 mm mesh (the piecewise constant field of a Tet4 mesh cannot follow the field of the sphere), and the stored energy of all four meshes agrees to 0.03 % (2.509 mJ). \
Run time per case 2 to 30 s.",
    );
    let mu0 = 4e-7 * std::f64::consts::PI;
    let mu_r = 10.0;
    let regions = vec![
        reg(
            "air",
            "Air",
            vec![
                Feature { op: BoolOp::Union, shape: Shape::Sphere { center: [0.0; 3], r: 0.065 } },
                Feature { op: BoolOp::Subtract, shape: Shape::Sphere { center: [0.0; 3], r: 0.02 } },
            ],
            None,
        ),
        reg(
            "iron_core",
            "Air",
            vec![Feature { op: BoolOp::Union, shape: Shape::Sphere { center: [0.0; 3], r: 0.02 } }],
            Some(vec![[0.0, 0.0], [1e4, mu0 * mu_r * 1e4], [1e6, mu0 * mu_r * 1e6]]),
        ),
    ];
    let dom = b.add(
        "mag_domain_3d",
        "SphereDomain",
        300.0,
        180.0,
        &[
            ("solver", ch("Scalar potential (φ_m/φ_r)")),
            ("formulation", ch("Magnetostatic")),
            ("elem", Value::Param("elem".into())),
            ("size", Value::Param("size".into())),
            ("air_bc", ch("Dirichlet (grounded)")),
        ],
    );
    b.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());
    let coil = |b: &mut B, name: &str, y: f32, z: f64| {
        b.add(
            "mag_winding",
            name,
            120.0,
            y,
            &[
                ("region", txt("air")),
                ("type", ch("Stranded")),
                ("turns", i(100)),
                ("polarity", i(1)),
                ("i_src", f(FnSpec::Const { v: 2.0 })),
                ("coil_shape", ch("Circular loop")),
                ("center", v3(0.0, 0.0, z)),
                ("axis", v3(0.0, 0.0, 1.0)),
                ("radius", n(0.08)),
            ],
        )
    };
    let c1 = coil(&mut b, "BottomCoil", 120.0, -0.04);
    let c2 = coil(&mut b, "TopCoil", 240.0, 0.04);
    let p0 = b.add("mag_field_probe", "CenterProbe", 480.0, 100.0, &[("pos", v3(0.0, 0.0, 0.0)), ("component", ch("Bz"))]);
    let p1 = b.add("mag_field_probe", "InsideProbe", 480.0, 180.0, &[("pos", v3(0.0, 0.01, 0.0)), ("component", ch("Bz"))]);
    let p2 = b.add("mag_field_probe", "AxisProbe30mm", 480.0, 260.0, &[("pos", v3(0.0, 0.0, 0.03)), ("component", ch("Bz"))]);
    for c in [c1, c2, p0, p1, p2] {
        b.con(c, "domain", dom, "domain");
    }
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    let combos = [("Tet4", 0.012), ("Tet10", 0.012), ("Tet4", 0.008), ("Tet10", 0.008)];
    b.p.cases.cases = combos.iter().map(|(e, h)| Case { name: format!("{e}, {:.0} mm", h * 1000.0), active: true }).collect();
    b.p.cases.params = vec![CaseParam { name: "size".into(), unit: "m".into(), description: "target mesh size of the domain".into(), values: combos.iter().map(|c| c.1).collect() }];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "elem".into(),
        description: "element order of the 3D magnetic mesh".into(),
        options: vec!["Tet4".into(), "Tet10".into()],
        values: combos.iter().map(|c| c.0.to_string()).collect(),
    }];
    b.p
}

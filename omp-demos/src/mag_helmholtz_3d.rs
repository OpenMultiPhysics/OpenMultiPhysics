#![allow(unused_imports)]
use super::*;
use omp_core::fe::{BoolOp, Feature, Shape};
use omp_core::mag::link::MagInlineRegion;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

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

/// 3D Helmholtz coil pair (radius R = 0.08 m, separation d = R = 0.08 m at z = +/- 0.04 m).
/// Analytic check: centerline axial flux density at the origin is
/// B_z(0) = (4/5)^(3/2) * mu_0 * N * I / R = 0.71554 * 4*pi*1e-7 * (100 * 2.0) / 0.08 = 2.248 mT,
/// with flat axial uniformity near z = 0 (B_z(0, 0, 20 mm) within 0.5% of B_z(0)).
pub fn build() -> Project {
    let mut b = B::new(
        "Helmholtz coil pair - uniform 3D axial field (scalar phi_r + Biot-Savart)",
        "3D magnetostatic reduced scalar potential (φ_r) with Biot–Savart coil sources (Static study): two coaxial circular coils of radius R = 80 mm carrying N = 100 turns at I = 2.0 A (200 A·turns each) placed at z = −40 mm and z = +40 mm (Helmholtz spacing d = R). Analytic check: the centerline field at the midpoint (0, 0, 0) is B_z(0) = (4/5)^(3/2)·μ₀·N·I/R = 2.248 mT (within < 0.5%), and the Helmholtz condition ∂²B_z/∂z² = 0 keeps B_z(0, 0, 20 mm) within 0.5% of B_z(0).",
    );

    let regions = vec![reg(
        "air",
        "Air",
        vec![Feature {
            op: BoolOp::Union,
            shape: Shape::Sphere { center: [0.0; 3], r: 0.065 },
        }],
    )];

    let dom = b.add(
        "mag_domain_3d",
        "HelmholtzAir",
        300.0,
        180.0,
        &[
            ("solver", ch("Scalar potential (φ_m/φ_r)")),
            ("formulation", ch("Magnetostatic")),
            ("elem", ch("Tet4")),
            ("size", n(0.012)),
            ("air_bc", ch("Dirichlet (grounded)")),
        ],
    );
    b.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());

    let c1 = b.add(
        "mag_winding",
        "BottomCoil",
        120.0,
        120.0,
        &[
            ("region", txt("air")),
            ("type", ch("Stranded")),
            ("turns", i(100)),
            ("polarity", i(1)),
            ("i_src", f(FnSpec::Const { v: 2.0 })),
            ("coil_shape", ch("Circular loop")),
            ("center", v3(0.0, 0.0, -0.04)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("radius", n(0.08)),
        ],
    );
    let c2 = b.add(
        "mag_winding",
        "TopCoil",
        120.0,
        240.0,
        &[
            ("region", txt("air")),
            ("type", ch("Stranded")),
            ("turns", i(100)),
            ("polarity", i(1)),
            ("i_src", f(FnSpec::Const { v: 2.0 })),
            ("coil_shape", ch("Circular loop")),
            ("center", v3(0.0, 0.0, 0.04)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("radius", n(0.08)),
        ],
    );

    let p0 = b.add(
        "mag_field_probe",
        "CenterProbe",
        480.0,
        120.0,
        &[("pos", v3(0.0, 0.0, 0.0)), ("component", ch("Bz"))],
    );
    let p_off = b.add(
        "mag_field_probe",
        "AxialProbe20mm",
        480.0,
        240.0,
        &[("pos", v3(0.0, 0.0, 0.02)), ("component", ch("Bz"))],
    );

    b.con(c1, "domain", dom, "domain");
    b.con(c2, "domain", dom, "domain");
    b.con(p0, "domain", dom, "domain");
    b.con(p_off, "domain", dom, "domain");

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}

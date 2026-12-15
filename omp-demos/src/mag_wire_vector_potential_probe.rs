#![allow(unused_imports)]
use super::*;
use omp_core::fe::{BoolOp, Feature, Shape};
use omp_core::mag::link::MagInlineRegion;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

fn reg(id: u32, name: &str, material: &str, sigma: Option<f64>, features: Vec<Feature>) -> MagInlineRegion {
    MagInlineRegion {
        id: Some(id),
        name: name.into(),
        material: material.into(),
        features,
        sigma,
        j_src: None,
        pm_dir: None,
        bh_points: None,
        use_total_potential: None,
    }
}

fn disc(r: f64, op: BoolOp) -> Feature {
    Feature { op, shape: Shape::Circle { center: [0.0, 0.0], r } }
}

/// Vector-potential probes around a long straight wire (2D planar magnetostatics, Tri6 elements): radius a = 10 mm, I = 100 A,
/// 1 m deep, in an air disc of radius R = 0.2 m with A_z = 0 on its rim.
///
/// Analytic reference (Ampere's law, B = curl A, Jackson sec. 5.4): outside the wire B_phi = mu_0 I / (2 pi r) and
/// A_z(r) = (mu_0 I / 2 pi) ln(R / r) with mu_0 I / 2 pi = 20 uWb/m, so A_z = 37.94, 24.08 and 10.22 uWb/m at r = 30, 60 and
/// 120 mm, and every doubling of the radius lowers it by (mu_0 I / 2 pi) ln 2 = 13.86 uWb/m.
pub fn build() -> Project {
    let mut b = B::new(
        "Vector-potential probes around a straight wire (2D planar magnetostatics)",
        "A 100 A line current (copper wire of radius 10 mm, 1 m deep) in an air disc of radius 0.2 m with A_z = 0 on its rim (Static study, Tri6 elements of 6 mm). \
Three field probes on the +x axis at r = 30, 60 and 120 mm use the signal component 'Az' and read the out-of-plane vector potential A_z in Wb/m. \
Analytic check (Ampere's law, B = curl A): A_z(r) = (mu_0 I / 2 pi) ln(R / r) with mu_0 I / 2 pi = 20 uWb/m, i.e. 37.94, 24.08 and 10.22 uWb/m, and the difference between \
neighbouring probes (a doubling of r) is (mu_0 I / 2 pi) ln 2 = 13.86 uWb/m, which the FE potentials reproduce within 1 to 2 %. The Bx / By channels of the same probes give \
B_phi = mu_0 I / (2 pi r) = 0.667, 0.333 and 0.167 mT. In an axisymmetric domain the 'Az' channel is the flux function r*A_phi in Wb (flux / 2 pi) instead.",
    );
    let (a, r_box, current) = (0.01, 0.2, 100.0);
    let regions = vec![
        reg(0, "air", "Air", None, vec![disc(r_box, BoolOp::Union), disc(a, BoolOp::Subtract)]),
        reg(1, "wire", "Copper", Some(0.0), vec![disc(a, BoolOp::Union)]),
    ];
    let dom = b.add(
        "mag_domain_2d",
        "WireDomain",
        300.0,
        180.0,
        &[
            ("formulation", ch("Magnetostatic")),
            ("depth", n(1.0)),
            ("elem", ch("Tri6")),
            ("size", n(0.006)),
            ("air_bc", ch("Dirichlet A=0")),
        ],
    );
    b.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());
    let w = b.add(
        "mag_winding",
        "Wire",
        120.0,
        180.0,
        &[
            ("region", txt("wire")),
            ("type", ch("Stranded")),
            ("turns", i(1)),
            ("polarity", i(1)),
            ("i_src", f(FnSpec::Const { v: current })),
        ],
    );
    b.con(w, "domain", dom, "domain");
    for (k, r) in [0.03, 0.06, 0.12].into_iter().enumerate() {
        let p = b.add(
            "mag_field_probe",
            &format!("Az_r{:.0}mm", r * 1000.0),
            480.0,
            80.0 + 100.0 * k as f32,
            &[("pos", v3(r, 0.0, 0.0)), ("component", ch("Az"))],
        );
        b.con(p, "domain", dom, "domain");
    }
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}

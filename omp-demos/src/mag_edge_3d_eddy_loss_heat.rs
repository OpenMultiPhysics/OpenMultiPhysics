#![allow(unused_imports)]
use super::*;
use omp_core::fe::{BoolOp, Feature, Shape};
use omp_core::mag::link::MagInlineRegion;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

fn reg(name: &str, material: &str, sigma: f64, features: Vec<Feature>) -> MagInlineRegion {
    MagInlineRegion {
        id: None,
        name: name.into(),
        material: material.into(),
        features,
        sigma: Some(sigma),
        j_src: None,
        pm_dir: None,
        bh_points: None,
        use_total_potential: None,
    }
}

fn ring(op: BoolOp) -> Feature {
    Feature { op, shape: Shape::Torus { center: [0.0; 3], axis: [0.0, 0.0, 1.0], major: 0.06, minor: 0.02 } }
}


/// Joule heat of the eddy currents in an aluminium sphere (radius 30 mm, sigma = 3.5e7 S/m) after a ring-coil current step to
/// 100 A, delivered through the 'heat' interface of the 3D edge-element domain to a 0.5 J/K thermal mass without ambient.
/// Analytic reference: the sphere first shields the field like a perfect diamagnet, with induced moment m = -(2 pi a^3 / mu0) B0,
/// and the eddy currents dissipate exactly the energy stored in that moment, W = |m| B0 / 2 = pi a^3 B0^2 / mu0 = 0.57 J
/// for B0 = 92 mT (the ring field is 24 % stronger at the rim than at the centre, and the model gives about 0.50 J).
pub fn build() -> Project {
    let mut b = B::new(
        "3D edge-element eddy-current loss heating a thermal mass (3D + heat)",
        "An aluminium sphere (radius 30 mm, sigma = 3.5e7 S/m) in the hole of a toroidal ring coil (100 turns) in an air box of side 0.2 m (3D edge-element A-V solver, Tet4 45 mm graded to 11 mm, formulation 'Transient (MQS)', backward Euler, 80 steps of 0.5 ms to 40 ms). The coil current steps from 0 to 100 A within 0.5 ms. The eddy-current loss of the domain goes through the domain's 'heat' interface into a 0.5 J/K thermal mass without any heat path to an ambient. Analytic check: the sphere first excludes the field like a perfect diamagnet (induced moment m = -(2 pi a^3 / mu0) B0) and the eddy currents dissipate the energy stored in it, W = pi a^3 B0^2 / mu0 = 0.57 J for the 92 mT final field at the centre; the ring field is not uniform, and the model gives 0.50 J. The mass rises by W / C ≈ 1 K, and the heat that left the domain (the sum of loss times step) equals C times the temperature rise. One run takes a few seconds.",
    );
    let regions = vec![
        reg("air", "Air", 0.0, vec![Feature { op: BoolOp::Union, shape: Shape::Box { center: [0.0; 3], size: [0.2; 3], rot: [0.0; 3] } }, ring(BoolOp::Subtract), Feature { op: BoolOp::Subtract, shape: Shape::Sphere { center: [0.0; 3], r: 0.03 } }]),
        reg("coil", "Copper", 0.0, vec![ring(BoolOp::Union)]),
        reg("ball", "Aluminium", 3.5e7, vec![Feature { op: BoolOp::Union, shape: Shape::Sphere { center: [0.0; 3], r: 0.03 } }]),
    ];
    let dom = b.add(
        "mag_domain_3d",
        "SphereDomain",
        360.0,
        200.0,
        &[
            ("formulation", ch("Transient (MQS)")),
            ("solver", ch("Edge elements (H(curl) A-V)")),
            ("elem", ch("Tet4")),
            ("size", n(0.045)),
            ("gauge", ch("Tree-cotree")),
            ("air_bc", ch("Dirichlet (grounded)")),
        ],
    );
    b.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());
    let coil = b.add(
        "mag_winding",
        "RingCoil",
        130.0,
        200.0,
        &[
            ("region", txt("coil")),
            ("type", ch("Stranded")),
            ("turns", i(100)),
            ("polarity", i(1)),
            ("i_src", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 5e-4, y1: 100.0 })),
            ("coil_shape", ch("Region / Mesh")),
            ("center", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    let probe = b.add("mag_field_probe", "SphereCentre", 360.0, 330.0, &[("pos", v3(0.0, 0.0, 0.0)), ("component", ch("Bz"))]);
    let mass = b.add("th_mass", "Sphere", 600.0, 300.0, &[("c", n(0.5)), ("T0", n(298.15))]);
    b.con(coil, "domain", dom, "domain");
    b.con(probe, "domain", dom, "domain");
    b.con(dom, "heat", mass, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.04;
    s.dt = 5e-4;
    s.out_dt = 5e-4;
    s.gravity = [0.0; 3];
    b.p
}

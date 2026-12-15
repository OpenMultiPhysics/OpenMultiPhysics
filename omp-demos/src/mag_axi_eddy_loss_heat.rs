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

fn rect(cx: f64, cy: f64, w: f64, h: f64) -> Feature {
    Feature { op: BoolOp::Union, shape: Shape::Rect { center: [cx, cy], size: [w, h], angle: 0.0 } }
}

/// Joule heat of the eddy currents in a conducting rod, delivered through the 'heat' interface of an axisymmetric domain to a
/// thermal mass (no ambient: all heat stays in the mass). Rod radius 25 mm, sigma = 2e6 S/m, length 0.6 m, in a 0.7 m long
/// 100-turn solenoid whose current steps to 10 A.
///
/// Analytic reference: with the coil current held, the source supplies I dPsi = B0^2 V / mu0 while the rod's field energy grows
/// by B0^2 V / (2 mu0), so the heat released while the field soaks in is W = B0^2 V / (2 mu0) with B0 = 1.61 mT the applied
/// axial field and V = pi R^2 L = 1.178 dm^3: W = 1.21 mJ for a long rod (the 0.6 m rod, finite end regions, gives about 10 %
/// less). The thermal mass of C = 1 mJ/K rises by W / C.
pub fn build() -> Project {
    let mut b = B::new(
        "Axisymmetric eddy-current loss heating a thermal mass (2D axisymmetric + heat)",
        "A conducting rod (radius 25 mm, length 0.6 m, sigma = 2e6 S/m) on the axis of a 0.7 m long, 100-turn solenoid whose current steps from 0 to 10 A within 50 us (2D axisymmetric Transient MQS domain, Tri6 elements of 7 mm, 160 steps of 12.5 us to 2 ms). The eddy-current loss of the domain goes through the domain's 'heat' interface into a 1 mJ/K thermal mass without any heat path to an ambient. Analytic check: with the coil current held, the source supplies B0² V / mu0 while the field energy in the rod grows by B0² V / (2 mu0), so the Joule heat is W = B0² V / (2 mu0) = 1.21 mJ for a long rod (B0 = 1.61 mT, V = 1.178 dm³); the 0.6 m rod loses some of it at its ends and the model gives about 1.05 mJ. The mass rises by W / C ≈ 1.1 K, and the heat that left the domain (the sum of loss times step) equals C times the temperature rise.",
    );
    let regions = vec![
        reg("air", "Air", 0.0, vec![rect(0.05, 0.0, 0.10, 0.90)]),
        reg("rod", "Air", 2.0e6, vec![rect(0.0125, 0.0, 0.025, 0.60)]),
        reg("coil", "Air", 0.0, vec![rect(0.0325, 0.0, 0.005, 0.70)]),
    ];
    let dom = b.add(
        "mag_domain_axi",
        "RodDomain",
        300.0,
        180.0,
        &[("formulation", ch("Transient (MQS)")), ("elem", ch("Tri6")), ("size", n(0.007)), ("air_bc", ch("Dirichlet A=0"))],
    );
    b.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());
    let coil = b.add(
        "mag_winding",
        "Solenoid",
        120.0,
        180.0,
        &[
            ("region", txt("coil")),
            ("type", ch("Stranded")),
            ("turns", i(100)),
            ("polarity", i(1)),
            ("i_src", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 5e-5, y1: 10.0 })),
        ],
    );
    let gap = b.add("mag_field_probe", "GapBz", 480.0, 60.0, &[("pos", v3(0.0275, 0.0, 0.0)), ("component", ch("Bz"))]);
    let rod = b.add("th_mass", "Rod", 560.0, 220.0, &[("c", n(1.0e-3)), ("T0", n(298.15))]);
    for c in [coil, gap] {
        b.con(c, "domain", dom, "domain");
    }
    b.con(dom, "heat", rod, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.002;
    s.dt = 1.25e-5;
    s.out_dt = 1.25e-5;
    s.gravity = [0.0; 3];
    b.p
}

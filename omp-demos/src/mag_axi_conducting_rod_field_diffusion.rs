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

/// Diffusion of a step in the axial field into a long conducting rod (2D axisymmetric transient MQS, Tri6 elements): rod radius
/// R = 25 mm, sigma = 2e6 S/m, length 0.6 m, inside a 0.7 m long thin solenoid whose current steps to 10 A.
///
/// Analytic reference (Smythe, Static and Dynamic Electricity, diffusion into a long cylinder; Jackson sec. 5.18): the axial field
/// satisfies the diffusion equation mu_0 sigma dB/dt = laplace B, so on the axis
/// B(0, t) / B_inf = 1 - 2 sum_n exp(-j_n^2 t / tau_0) / (j_n J_1(j_n)), tau_0 = mu_0 sigma R^2 = 1.571 ms,
/// j_n the zeros of J_0 (the slowest time constant is tau_0 / j_1^2 = 0.272 ms). Values: 0.598, 0.807, 0.908, 0.956, 0.979, 0.990 at
/// t = 0.4, 0.6, 0.8, 1.0, 1.2, 1.4 ms (t measured from the middle of the 50 us current ramp).
pub fn build() -> Project {
    let mut b = B::new(
        "Field diffusion into a conducting rod after a current step (2D axisymmetric, transient MQS)",
        "A conducting rod (radius 25 mm, length 0.6 m, sigma = 2e6 S/m, mu_r = 1) sits on the axis of a 0.7 m long solenoid (100 turns, radius 32.5 mm) in a 0.9 m \
high air box of radius 0.1 m (A = 0 outside). The coil current steps from 0 to 10 A within 50 us (Transient MQS study, Tri6 elements of 7 mm, 40 steps of 50 us to 2 ms). \
The eddy currents first shield the axis; the field then diffuses in. Analytic check for a long rod (Smythe, Static and Dynamic Electricity): \
B(0,t)/B_inf = 1 - 2 sum exp(-j_n^2 t/tau_0) / (j_n J1(j_n)), tau_0 = mu_0 sigma R^2 = 1.571 ms, j_n the zeros of J0, which gives 0.598, 0.807, 0.908, 0.956, 0.979 and 0.990 \
at 0.4, 0.6, ... 1.4 ms. The ratio of the 'RodAxis Bz' to the applied field in the gap between rod and coil ('GapBz', 1.61 mT, which the rod barely changes) is \
0.599, 0.799, 0.900, 0.950, 0.975 and 0.988 at the same times (within 1 %), approaching 1.0 with the slowest time constant tau_0 / 5.783 = 0.27 ms. \
The solenoid field of the ideal infinitely long coil would be mu_0 N I / L = 1.80 mT; the finite box lowers it to 1.61 mT.",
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
    let axis = b.add("mag_field_probe", "RodAxis", 480.0, 120.0, &[("pos", v3(0.0, 0.0, 0.0)), ("component", ch("Bz"))]);
    let gap = b.add("mag_field_probe", "GapBz", 480.0, 240.0, &[("pos", v3(0.0275, 0.0, 0.0)), ("component", ch("Bz"))]);
    for c in [coil, axis, gap] {
        b.con(c, "domain", dom, "domain");
    }
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.002;
    s.dt = 5e-5;
    s.out_dt = 1e-4;
    s.gravity = [0.0; 3];
    b.p
}

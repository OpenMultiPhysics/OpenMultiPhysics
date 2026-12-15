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

/// Field diffusion into an aluminium sphere (radius a = 30 mm, sigma = 3.5e7 S/m) after a current step of a ring coil
/// (100 turns, 100 A, torus R = 60 mm, r = 20 mm): 3D edge elements, transient MQS (backward Euler, 0.5 ms steps, 40 ms).
///
/// Analytic reference: for a conducting sphere in a suddenly applied uniform field the field at the centre follows
/// B(0, t) / B_inf = 1 + 2 sum_{n >= 1} (-1)^n exp(-n^2 t / tau_1), tau_1 = mu_0 sigma a^2 / pi^2 = 4.01 ms
/// (the eigenvalues of the sphere are k a = n pi; Batygin and Toptygin, Problems in Electrodynamics), with t from the middle of the current ramp.
pub fn build() -> Project {
    let mut b = B::new(
        "Field diffusion into an aluminium sphere after a coil current step (3D edge elements, transient MQS)",
        "The geometry of the time-harmonic sphere example: an aluminium sphere (radius 30 mm, sigma = 3.5e7 S/m) in the hole of a toroidal ring coil (100 turns, 60 mm / 20 mm) in an air box of side 0.2 m (3D edge-element A-V solver, Tet4 45 mm graded to 11 mm, \
formulation 'Transient (MQS)', backward Euler, 80 steps of 0.5 ms to 40 ms). The coil current steps from 0 to 100 A (10 kA turns) within 0.5 ms; eddy currents first shield the sphere, then the field diffuses in. \
Analytic check (sphere in a suddenly applied uniform field, eigenvalues k a = n pi): B(0,t) / B_inf = 1 + 2 sum (-1)^n exp(-n^2 t / tau_1), tau_1 = mu_0 sigma a^2 / pi^2 = 4.01 ms, t from the middle of the ramp (0.25 ms), which gives 0.262, 0.530, 0.711, 0.824, 0.893, 0.961, 0.986 and 0.999 at \
4, 6, 8, 10, 12, 16, 20 and 30 ms. The probe 'SphereCentre' (B_z at the centre, normalised by its value at 40 ms, 92.6 mT) gives 0.348, 0.579, 0.740, 0.841, 0.903, 0.965, 0.987 and 0.999: the difference falls from 0.09 at 4 ms to 0.01 at 12 ms and below 0.005 from 16 ms on. \
The early values are higher because the field of the ring is not uniform (it is 24 % stronger at the rim of the sphere than at the centre, and the outer shells diffuse in faster) and because of the first backward-Euler steps; the late-time decay constant of the slowest mode, from 20 to 28 ms, is 3.91 ms against tau_1 = 4.01 ms (-2.6 %). \
The coil flux linkage ends at 88.3 mWb (L = 0.883 mH) and the eddy loss of the domain peaks at 79 W during the current ramp and falls to zero once the field is established. One run takes about 20 s.",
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
    b.con(coil, "domain", dom, "domain");
    b.con(probe, "domain", dom, "domain");
    b.note(360.0, 90.0, "tau_1 = mu0 sigma a^2 / pi^2 = 4.01 ms; B(0,t)/B_inf = 1 + 2 sum (-1)^n exp(-n^2 t / tau_1).");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.04;
    s.dt = 5e-4;
    s.out_dt = 2e-3;
    s.gravity = [0.0; 3];
    b.p
}

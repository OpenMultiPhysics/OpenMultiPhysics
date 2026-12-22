use crate::prelude::*;
use omp_core::fe::{BoolOp, Feature, Shape};
use omp_core::mag::link::MagInlineRegion;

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

/// Eddy loss of an aluminium sphere (radius a = 30 mm, sigma = 3.5e7 S/m) in the field of a ring coil (100 turns, 100 A peak, torus R = 60 mm, r = 20 mm),
/// 3D edge elements, time-harmonic MQS (Frequency study 1 to 3.5 Hz, Tet4, Tree-cotree gauge).
///
/// Analytic reference: below the skin-depth limit the electric field in the sphere is E = -j omega A, A the vector potential of the coil, so
/// P = (sigma omega^2 / 2) integral |A_phi|^2 dV (peak phasors). With A_phi of the ring from the filament-loop formula (Jackson sec. 5.5, elliptic integrals,
/// torus cross-section integrated) this is 0.3015 W at 2 Hz for N I = 1e4 A turns; the finite skin depth multiplies it by the exact factor of a conducting
/// sphere in a uniform field (Landau and Lifshitz, Electrodynamics of Continuous Media, sec. 59), 0.9994, 0.9970 and 0.9928 at 1, 2.25 and 3.5 Hz (a / delta = 0.35, 0.53, 0.66),
/// giving 0.0753, 0.380 and 0.917 W. For a uniform field of amplitude B0 it reduces to P = pi sigma omega^2 B0^2 a^5 / 15.
/// The frequencies stay where the skin depth (delta = 45.5 mm at 3.5 Hz) is not smaller than the 45 mm target element size.
pub fn build() -> Project {
    let mut b = B::new(
        "Aluminium sphere in a ring-coil field - eddy loss versus frequency (3D edge elements, time-harmonic MQS)",
        "A solid aluminium sphere (radius 30 mm, sigma = 3.5e7 S/m, mu_r = 1) sits in the hole of a toroidal coil (100 turns, major radius 60 mm, cross-section radius 20 mm, uniform current density, 100 A peak = 10 kA turns) in an air box of side 0.2 m (A x n = 0 outside). \
3D edge-element A-V solver (Tet4, 45 mm mesh graded to 11 mm at the surfaces, Tree-cotree gauge), formulation 'Time-harmonic (MQS)', Frequency study 1, 2.25 and 3.5 Hz. The sphere carries the only conductivity (the regions of the air and of the coil have sigma = 0), so the Joule loss of the domain is the loss of the sphere. \
Read the loss from the spectrum 'eddy loss' of the domain (the channels 'total eddy loss' and the winding 'eddy loss' belong to the static field and stay 0 in a Frequency study). \
Analytic check: far below the skin depth E = -j omega A with A the vector potential of the coil, so P = (sigma omega^2 / 2) integral |A_phi|^2 dV (peak phasors); for a uniform field B0 this is P = pi sigma omega^2 B0^2 a^5 / 15. With A_phi of the ring from the elliptic-integral loop formula (Jackson sec. 5.5; the field at the centre is \
1.0325 mT per 100 A turns, +24 % at r = 30 mm) the low-frequency loss is 0.3015 W at 2 Hz for the 10 kA turns, and the loss at the three frequencies scales with f^2 and the finite skin depth (a / delta = 0.35, 0.53, 0.66) lowers it by the exact factor of a sphere in a uniform field (Landau and Lifshitz sec. 59): 0.9994, 0.9970, 0.9928. Reference values 0.0753, 0.380 and 0.917 W. \
Computed 0.058, 0.294 and 0.708 W (the ratios to the reference are 0.77, 0.77 and 0.77 at all three frequencies, so the f^2 law is reproduced to 1 %). The constant deficit is the field of the model: the same coil and mesh in the magnetostatic solver give 0.929 mT per 100 A turns at the centre instead of 1.0325 mT (-10 %: the box boundary A x n = 0 at 0.1 m and the mesh), \
and P scales with the square of the field: 0.81 x the reference gives 0.061, 0.308 and 0.742 W, within 5 % of the computed values. The loss is the same (0.233 W at 2 Hz in the earlier 2 / 5 / 8 Hz sweep) with the Tree-cotree, Regularized and Tree-cotree + reg gauges and for meshes from 45 mm to 28 mm (0.233 to 0.238 W). The frequencies are limited to 3.5 Hz so that the skin depth (45.5 mm at 3.5 Hz, 30 mm at 8 Hz) is never smaller than the 45 mm target element size (the model check then has nothing to flag): the 2 / 5 / 8 Hz sweep needs a mesh of 30 mm or finer (0.238, 1.472 and 3.693 W with a 30 mm mesh, about 165 s per run instead of 30 s). One run takes about 30 s.",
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
            ("formulation", ch("Time-harmonic (MQS)")),
            ("solver", ch("Edge elements (H(curl) A-V)")),
            ("elem", ch("Tet4")),
            ("size", n(0.045)),
            ("gauge", ch("Tree-cotree")),
            ("air_bc", ch("Dirichlet (grounded)")),
            ("freq", n(1.0)),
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
            ("i_src", f(FnSpec::Const { v: 1.0 })),
            ("ac_mag", n(100.0)),
            ("ac_phase", n(0.0)),
            ("coil_shape", ch("Region / Mesh")),
            ("center", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    b.con(coil, "domain", dom, "domain");
    b.note(360.0, 90.0, "Loss of the sphere: spectrum 'eddy loss'. Reference 0.0753 / 0.380 / 0.917 W at 1 / 2.25 / 3.5 Hz (box-free coil field); computed 0.058 / 0.294 / 0.708 W.");
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.f_min = 1.0;
    s.f_max = 3.5;
    s.n_freq = 3;
    s.freq_log = false;
    s.gravity = [0.0; 3];
    b.p
}

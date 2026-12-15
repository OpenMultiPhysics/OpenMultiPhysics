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

fn rect(cx: f64, cy: f64, w: f64, h: f64) -> Feature {
    Feature { op: BoolOp::Union, shape: Shape::Rect { center: [cx, cy], size: [w, h], angle: 0.0 } }
}

/// Two attracting NdFeB permanent magnets (B_r = 1.20 T) coupled to 3D rigid bodies on elastic bushings.
/// Analytic check: 2D surface-charge strip integral for width 2a = 20 mm, height h = 10 mm, depth L = 20 mm,
/// M = B_r / (mu_0 * mu_rec) = 9.095e5 A/m across a g = 4 mm gap gives equal and opposite attraction
/// F_y ~ +/- 37.6 N at initial g = 4 mm (increasing to +/- 39.5 N at deflected static equilibrium g ~ 3.21 mm on the 1e5 N/m mounts).
pub fn build() -> Project {
    let mut b = B::new(
        "Permanent magnet dipole attraction (2D + 3D mechanics)",
        "2D planar Magnetostatic domain coupled to two 3D Chrono rigid bodies (Static equilibrium study): two 20 × 10 mm NdFeB permanent magnets (B_r = 1.20 T, μ_rec = 1.05, both magnetized along +y, depth 20 mm) separated by a 4 mm air gap exert equal and opposite Coulomb–Eggs virtual-work attraction forces on bodies held by 10⁵ N/m elastic bushings. Analytic check: integrating the 2D equivalent pole-sheet attraction f(d) = (μ₀ M²/π)[2a·atan(2a/d) − ½ d·ln(1 + 4a²/d²)] over the four pole face pairs yields F_y ≈ ±37.6 N at g = 4 mm and ±39.5 N at the deflected equilibrium g ≈ 3.21 mm (±0.395 mm deflection on each 10⁵ N/m mount).",
    );

    let regions = vec![
        reg("air", "Air", vec![rect(0.0, 0.0, 0.12, 0.12)]),
        reg("pm_lower", "N42 NdFeB", vec![rect(0.0, -0.007, 0.020, 0.010)]),
        reg("pm_upper", "N42 NdFeB", vec![rect(0.0, 0.007, 0.020, 0.010)]),
    ];

    let dom = b.add(
        "mag_domain_2d",
        "MagnetDomain",
        240.0,
        160.0,
        &[
            ("formulation", ch("Magnetostatic")),
            ("depth", n(0.02)),
            ("elem", ch("Tri3")),
            ("size", n(0.0012)),
            ("air_bc", ch("Dirichlet A=0")),
        ],
    );
    b.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());

    let pm_lo = b.add(
        "mag_magnet",
        "LowerPM",
        100.0,
        100.0,
        &[
            ("region", txt("pm_lower")),
            ("grade", ch("Custom")),
            ("Br", n(1.20)),
            ("mu_rec", n(1.05)),
            ("Hcj", n(9.5e5)),
            ("dir_mode", ch("Uniform")),
            ("dir", v3(0.0, 1.0, 0.0)),
        ],
    );
    let pm_hi = b.add(
        "mag_magnet",
        "UpperPM",
        100.0,
        220.0,
        &[
            ("region", txt("pm_upper")),
            ("grade", ch("Custom")),
            ("Br", n(1.20)),
            ("mu_rec", n(1.05)),
            ("Hcj", n(9.5e5)),
            ("dir_mode", ch("Uniform")),
            ("dir", v3(0.0, 1.0, 0.0)),
        ],
    );
    let probe = b.add(
        "mag_field_probe",
        "GapProbe",
        240.0,
        40.0,
        &[("pos", v3(0.0, 0.0, 0.0)), ("component", ch("By"))],
    );

    let link_lo = b.add(
        "mag_motion_link",
        "LowerLink",
        420.0,
        100.0,
        &[
            ("region", txt("pm_lower")),
            ("air_regions", txt("air")),
            ("motion", ch("Translation")),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("force_method", ch("Virtual work")),
        ],
    );
    let link_hi = b.add(
        "mag_motion_link",
        "UpperLink",
        420.0,
        220.0,
        &[
            ("region", txt("pm_upper")),
            ("air_regions", txt("air")),
            ("motion", ch("Translation")),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("force_method", ch("Virtual work")),
        ],
    );

    let gnd = b.add("ground", "Bench", 760.0, 160.0, &[]);
    let body_lo = b.add(
        "body",
        "LowerBody",
        580.0,
        100.0,
        &[("mass", n(0.03)), ("pos", v3(0.0, -0.007, 0.0))],
    );
    b.set_geom(body_lo, box_asset("LowerBody", [0.0; 3], [0.02, 0.01, 0.02], [0.0; 3]));
    let body_hi = b.add(
        "body",
        "UpperBody",
        580.0,
        220.0,
        &[("mass", n(0.03)), ("pos", v3(0.0, 0.007, 0.0))],
    );
    b.set_geom(body_hi, box_asset("UpperBody", [0.0; 3], [0.02, 0.01, 0.02], [0.0; 3]));

    let mount_lo = b.add(
        "bushing",
        "LowerMount",
        670.0,
        100.0,
        &[
            ("pos", v3(0.0, -0.007, 0.0)),
            ("kt", v3(1e5, 1e5, 1e5)),
            ("ct", v3(50.0, 50.0, 50.0)),
        ],
    );
    let mount_hi = b.add(
        "bushing",
        "UpperMount",
        670.0,
        220.0,
        &[
            ("pos", v3(0.0, 0.007, 0.0)),
            ("kt", v3(1e5, 1e5, 1e5)),
            ("ct", v3(50.0, 50.0, 50.0)),
        ],
    );

    b.con(pm_lo, "domain", dom, "domain");
    b.con(pm_hi, "domain", dom, "domain");
    b.con(probe, "domain", dom, "domain");
    b.con(link_lo, "domain", dom, "domain");
    b.con(link_hi, "domain", dom, "domain");
    b.con(link_lo, "body", body_lo, "frame");
    b.con(link_hi, "body", body_hi, "frame");
    b.con(mount_lo, "A", body_lo, "frame");
    b.con(mount_lo, "B", gnd, "frame");
    b.con(mount_hi, "A", body_hi, "frame");
    b.con(mount_hi, "B", gnd, "frame");

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = true;
    s.gravity = [0.0; 3];
    b.p
}

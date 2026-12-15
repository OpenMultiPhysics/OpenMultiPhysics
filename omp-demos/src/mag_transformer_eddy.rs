#![allow(unused_imports)]
use super::*;
use omp_core::fe::{BoolOp, Feature, Shape};
use omp_core::mag::link::MagInlineRegion;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

fn reg(name: &str, material: &str, sigma: Option<f64>, features: Vec<Feature>) -> MagInlineRegion {
    MagInlineRegion {
        id: None,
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

fn rect(cx: f64, cy: f64, w: f64, h: f64) -> Feature {
    Feature { op: BoolOp::Union, shape: Shape::Rect { center: [cx, cy], size: [w, h], angle: 0.0 } }
}

fn sub_rect(cx: f64, cy: f64, w: f64, h: f64) -> Feature {
    Feature { op: BoolOp::Subtract, shape: Shape::Rect { center: [cx, cy], size: [w, h], angle: 0.0 } }
}

/// 2D planar E-core transformer with primary/secondary windings and a solid copper shield (Time-harmonic MQS).
/// Analytic check: copper skin depth delta = sqrt(2 / (omega * mu_0 * sigma)) with sigma = 5.8e7 S/m
/// decreases from 9.35 mm at 50 Hz (nearly uniform induced current across the 14 mm shield) to
/// 2.09 mm at 1 kHz (strong skin-effect crowding and steep rise in eddy-current power loss).
pub fn build() -> Project {
    let mut b = B::new(
        "E-core transformer - skin depth and eddy-current loss (2D MQS)",
        "2D planar Time-Harmonic MQS frequency sweep (50 Hz to 1 kHz) of a laminated Silicon-steel M19 E-core transformer (80 × 80 mm, depth 50 mm) with a 100-turn primary winding (5 A AC), a 50-turn secondary winding, and two solid copper flux-shielding bars (16 × 14 mm, σ = 5.8×10⁷ S/m) seated in the windows. Analytic check: the electromagnetic skin depth in copper δ = √(2/(ω·μ₀·σ)) drops from 9.35 mm at 50 Hz (comparable to the 7 mm shield half-thickness) to 2.09 mm at 1 kHz, concentrating induced eddy currents J_z near the bar perimeter and driving total eddy loss upward across the sweep.",
    );

    let regions = vec![
        reg("air", "Air", Some(0.0), vec![rect(0.0, 0.0, 0.14, 0.14)]),
        reg(
            "core",
            "Non-oriented electrical steel (M19-class)",
            Some(0.0),
            vec![
                rect(0.0, 0.0, 0.080, 0.080),
                sub_rect(-0.018, 0.0, 0.020, 0.056),
                sub_rect(0.018, 0.0, 0.020, 0.056),
            ],
        ),
        reg("pri_go", "Air", Some(0.0), vec![rect(-0.013, 0.008, 0.006, 0.030)]),
        reg("pri_ret", "Air", Some(0.0), vec![rect(0.013, 0.008, 0.006, 0.030)]),
        reg("sec_go", "Air", Some(0.0), vec![rect(-0.022, 0.008, 0.006, 0.030)]),
        reg("sec_ret", "Air", Some(0.0), vec![rect(0.022, 0.008, 0.006, 0.030)]),
        reg(
            "shield",
            "Copper",
            Some(5.8e7),
            vec![rect(-0.018, -0.017, 0.016, 0.014), rect(0.018, -0.017, 0.016, 0.014)],
        ),
    ];

    let dom = b.add(
        "mag_domain_2d",
        "ECoreDomain",
        320.0,
        200.0,
        &[
            ("formulation", ch("Time-harmonic (MQS)")),
            ("depth", n(0.05)),
            ("elem", ch("Tri6")),
            ("size", n(0.0025)),
            ("air_bc", ch("Dirichlet A=0")),
            ("freq", n(50.0)),
        ],
    );
    b.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());

    let pri = b.add(
        "mag_winding",
        "Primary",
        140.0,
        140.0,
        &[
            ("region", txt("pri_go")),
            ("return_region", txt("pri_ret")),
            ("type", ch("Stranded")),
            ("turns", i(100)),
            ("polarity", i(1)),
            ("ac_mag", n(5.0)),
            ("ac_phase", n(0.0)),
        ],
    );
    let sec = b.add(
        "mag_winding",
        "Secondary",
        140.0,
        260.0,
        &[
            ("region", txt("sec_go")),
            ("return_region", txt("sec_ret")),
            ("type", ch("Stranded")),
            ("turns", i(50)),
            ("polarity", i(1)),
            ("ac_mag", n(0.0)),
            ("ac_phase", n(0.0)),
        ],
    );
    let p_core = b.add(
        "mag_field_probe",
        "CoreProbe",
        500.0,
        140.0,
        &[("pos", v3(0.0, 0.0, 0.0)), ("component", ch("|B|"))],
    );
    let p_shield = b.add(
        "mag_field_probe",
        "ShieldProbe",
        500.0,
        260.0,
        &[("pos", v3(0.018, -0.017, 0.0)), ("component", ch("Jz"))],
    );

    b.con(pri, "domain", dom, "domain");
    b.con(sec, "domain", dom, "domain");
    b.con(p_core, "domain", dom, "domain");
    b.con(p_shield, "domain", dom, "domain");

    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.f_min = 50.0;
    s.f_max = 1000.0;
    s.n_freq = 5;
    s.freq_log = true;
    s.gravity = [0.0; 3];
    b.p
}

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

/// 2D axisymmetric induction heater (1 to 10 kHz Time-harmonic MQS) around a cylindrical steel billet.
/// Analytic check: for R_b = 25 mm, h_b = 120 mm, sigma = 2.0e6 S/m (mu_r = 1 above Curie temp)
/// and N = 10 turns at I_pk = 100 A in a finite-length coil (D = 80 mm, h_c = 120 mm -> Nagaoka factor
/// K_N ~ 0.77, H_0 ~ K_N*N*I/h_b ~ 6420 A/m), the skin depth at 10 kHz is delta = sqrt(2/(omega*mu_0*sigma)) = 3.56 mm
/// (xi = sqrt(2)*R_b/delta = 9.93), and the Bessel eddy-power formula P ~ pi*R_b*h_b*(H_0^2/(sigma*delta))*Phi(xi) predicts ~ 49 W.
pub fn build() -> Project {
    let mut b = B::new(
        "Induction heating of a cylindrical billet (2D axi MQS)",
        "2D axisymmetric Time-Harmonic MQS frequency sweep (1 kHz to 10 kHz) of a 10-turn coaxial copper coil (r ∈ [35, 45] mm, I_pk = 100 A) surrounding a cylindrical steel billet (R_b = 25 mm, h_b = 120 mm, σ = 2.0×10⁶ S/m, μ_r = 1 above Curie temperature). Analytic check: at 10 kHz the skin depth is δ = √(2/(ω·μ₀·σ)) = 3.56 mm (ξ = √2·R_b/δ = 9.93); accounting for the finite coil aspect ratio (D/h_c = 80/120 mm, Nagaoka factor K_N ≈ 0.77, H₀ ≈ 6420 A/m), the cylindrical Bessel eddy-loss formula predicts P ≈ 49 W concentrated in the outer δ rim.",
    );

    // Axisymmetric (r, z) meridional half-plane: r >= 0
    let regions = vec![
        reg("air", "Air", Some(0.0), vec![rect(0.045, 0.0, 0.090, 0.180)]),
        reg("billet", "Air", Some(2.0e6), vec![rect(0.0125, 0.0, 0.025, 0.120)]),
        reg("coil", "Air", Some(0.0), vec![rect(0.040, 0.0, 0.010, 0.120)]),
    ];

    let dom = b.add(
        "mag_domain_axi",
        "HeaterDomain",
        300.0,
        180.0,
        &[
            ("formulation", ch("Time-harmonic (MQS)")),
            ("elem", ch("Tri3")),
            ("size", n(0.002)),
            ("air_bc", ch("Dirichlet A=0")),
            ("freq", n(10000.0)),
        ],
    );
    b.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());

    let coil = b.add(
        "mag_winding",
        "InductorCoil",
        120.0,
        180.0,
        &[
            ("region", txt("coil")),
            ("type", ch("Stranded")),
            ("turns", i(10)),
            ("polarity", i(1)),
            ("ac_mag", n(100.0)),
            ("ac_phase", n(0.0)),
        ],
    );
    let p_skin = b.add(
        "mag_field_probe",
        "SkinProbe",
        480.0,
        120.0,
        &[("pos", v3(0.024, 0.0, 0.0)), ("component", ch("Jz"))],
    );
    let p_axis = b.add(
        "mag_field_probe",
        "AxisProbe",
        480.0,
        240.0,
        &[("pos", v3(0.002, 0.0, 0.0)), ("component", ch("|B|"))],
    );

    b.con(coil, "domain", dom, "domain");
    b.con(p_skin, "domain", dom, "domain");
    b.con(p_axis, "domain", dom, "domain");

    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.f_min = 1000.0;
    s.f_max = 10000.0;
    s.n_freq = 5;
    s.freq_log = true;
    s.gravity = [0.0; 3];
    b.p
}

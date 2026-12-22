use crate::prelude::*;
use omp_core::fe::{BoolOp, Feature, Shape};
use omp_core::mag::link::MagInlineRegion;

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

/// 2D axisymmetric induction heater (10 kHz Transient MQS) around a cylindrical steel billet whose eddy-current loss heats a
/// thermal mass through the domain's 'heat' interface.
/// Analytic check: for R_b = 25 mm, h_b = 120 mm, sigma = 2.0e6 S/m (mu_r = 1 above Curie temp)
/// and N = 10 turns at I_pk = 100 A in a finite-length coil (D = 80 mm, h_c = 120 mm -> Nagaoka factor
/// K_N ~ 0.77, H_0 ~ K_N*N*I/h_b ~ 6420 A/m), the skin depth at 10 kHz is delta = sqrt(2/(omega*mu_0*sigma)) = 3.56 mm
/// (xi = sqrt(2)*R_b/delta = 9.93), and the Bessel eddy-power formula P ~ pi*R_b*h_b*(H_0^2/(sigma*delta))*Phi(xi) predicts ~ 49 W
/// (the time-harmonic solve of the same model gives 49.5 W). The billet's heat capacity is time-compressed (C = 0.05 J/K instead of
/// m*c_p = 1.84 kg * 490 J/(kg K) = 900 J/K) so that the 3 ms window shows the temperature: dT = P*t/C = 49.5 W * 3 ms / 0.05 J/K = 2.97 K
/// at the periodic steady-state loss (about 2.7 K with the build-up of the eddy currents in the first ms).
pub fn build() -> Project {
    let mut b = B::new(
        "Induction heating of a cylindrical billet (2D axi MQS)",
        "2D axisymmetric Transient MQS model of a 10-turn coaxial copper coil (r ∈ [35, 45] mm, sinusoidal current I_pk = 100 A at 10 kHz, 3 ms = 30 cycles, 5 µs steps) surrounding a cylindrical steel billet (R_b = 25 mm, h_b = 120 mm, σ = 2.0×10⁶ S/m, μ_r = 1 above Curie temperature). The eddy-current (Joule) loss of the domain goes through its 'heat' interface into the thermal mass 'Billet' (adiabatic over the window: convection at h = 20 W/m²K over the 0.023 m² surface would remove only 0.5 W per kelvin of heating). Analytic check: at 10 kHz the skin depth is δ = √(2/(ω·μ₀·σ)) = 3.56 mm (ξ = √2·R_b/δ = 9.93); accounting for the finite coil aspect ratio (D/h_c = 80/120 mm, Nagaoka factor K_N ≈ 0.77, H₀ ≈ 6420 A/m), the cylindrical Bessel eddy-loss formula predicts P ≈ 49 W concentrated in the outer δ rim (the time-harmonic solve of the same mesh gives 49.5 W; the transient loss oscillates at twice the drive frequency between 0 and 87 W around it). The billet's heat capacity is time-compressed: C = 0.05 J/K stands for the real m·c_p = 1.84 kg × 490 J/(kg·K) = 900 J/K (a real billet warms by P/C = 55 mK/s) so that the 3 ms window shows a temperature rise: ΔT = P·t/C = 49.5 W × 3 ms / 0.05 J/K = 2.97 K for the periodic steady-state loss, about 2.7 K in the run because the eddy currents build up during the first millisecond (energy delivered 0.136 J).",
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
            ("formulation", ch("Transient (MQS)")),
            ("elem", ch("Tri3")),
            ("size", n(0.002)),
            ("air_bc", ch("Dirichlet A=0")),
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
            ("i_src", f(FnSpec::Sine { amp: 100.0, freq: 10000.0, phase: 0.0, offset: 0.0 })),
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

    // Joule heat of the billet into its thermal mass (time-compressed heat capacity, see the description)
    let billet = b.add("th_mass", "Billet", 480.0, 330.0, &[("c", n(0.05)), ("T0", n(298.15))]);
    b.con(dom, "heat", billet, "node");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.003;
    s.dt = 5e-6;
    s.out_dt = 5e-6;
    s.gravity = [0.0; 3];
    b.p
}

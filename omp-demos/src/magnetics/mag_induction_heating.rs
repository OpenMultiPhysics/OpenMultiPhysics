use crate::prelude::*;

/// 2D axisymmetric induction heater (10 kHz Transient MQS) around a cylindrical steel billet whose eddy-current loss heats a
/// thermal mass through the domain's 'heat' interface.
/// Analytic check: for R_b = 25 mm, h_b = 120 mm, sigma = 2.0e6 S/m (mu_r = 1 above Curie temp)
/// and N = 10 turns at I_pk = 2000 A in a finite-length coil (D = 80 mm, h_c = 120 mm -> Nagaoka factor
/// K_N ~ 0.77, H_0 ~ K_N*N*I/h_b ~ 128 kA/m), the skin depth at 10 kHz is delta = sqrt(2/(omega*mu_0*sigma)) = 3.56 mm
/// (xi = sqrt(2)*R_b/delta = 9.93), and the Bessel eddy-power formula P ~ pi*R_b*h_b*(H_0^2/(sigma*delta))*Phi(xi)
/// predicts ~ 19.6 kW (the loss scales with I^2; the time-harmonic solve of the same model gives 19.8 kW). The billet's
/// heat capacity is the real one, m*c_p = 1.84 kg * 490 J/(kg K) = 900 J/K, so it warms at P/C = 22 K/s; the 3 ms window
/// covers the build-up of the eddy currents and 54 J, a rise of 0.060 K (final 298.2105 K).
pub fn build() -> Project {
    let mut b = B::new(
        "Induction heating of a cylindrical billet (2D axi MQS)",
        "How fast does an induction coil heat a steel billet to forging temperature? The model map shows the field domain with the coil and the billet's heat capacity; the field plot shows the eddy currents crowded into the skin of the billet.\n\n\
Model: 2D axisymmetric transient magnetoquasistatics of a 10-turn copper coil (r = 35 to 45 mm, I_pk = 2000 A at 10 kHz, about 280 V peak) around a billet (R_b = 25 mm, h_b = 120 mm, σ = 2.0×10⁶ S/m, μ_r = 1 as above the Curie temperature), 3 ms = 30 cycles in 5 µs steps. The Joule loss goes through the domain's 'heat' interface into the thermal mass 'Billet' (C = 900 J/K = 1.84 kg × 490 J/(kg·K), adiabatic, constant properties).\n\n\
Checks: skin depth δ = √(2/(ω·μ₀·σ)) = 3.56 mm (ξ = √2·R_b/δ = 9.93). With the finite coil (D/h_c = 80/120 mm, Nagaoka factor ≈ 0.77, H₀ ≈ 128 kA/m) the cylindrical Bessel formula predicts ≈ 19.6 kW; the time-harmonic solve of the same mesh gives 19.8 kW, about 105 W/cm² of billet surface. At that power the billet warms by 22 K/s, so reaching forging heat takes about a minute. The 3 ms run delivers 54 J (the eddy currents build up in the first milliseconds) and warms the billet by 0.060 K.",
    );

    // Axisymmetric (r, z) meridional half-plane: r >= 0
    let regions = vec![
        mag_region_opt("air", "Air", Some(0.0), vec![fe_rect(0.045, 0.0, 0.090, 0.180)]),
        mag_region_opt("billet", "Air", Some(2.0e6), vec![fe_rect(0.0125, 0.0, 0.025, 0.120)]),
        mag_region_opt("coil", "Air", Some(0.0), vec![fe_rect(0.040, 0.0, 0.010, 0.120)]),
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
            ("i_src", f(FnSpec::Sine { amp: 2000.0, freq: 10000.0, phase: 0.0, offset: 0.0 })),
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

    // Joule heat of the billet into its thermal mass
    let billet = b.add("th_mass", "Billet", 480.0, 330.0, &[("c", n(900.0)), ("T0", n(298.15))]);
    b.con(dom, "heat", billet, "node");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.003;
    s.dt = 5e-6;
    s.out_dt = 5e-6;
    s.gravity = [0.0; 3];
    b.p
}

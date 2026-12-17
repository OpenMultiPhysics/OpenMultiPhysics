//! Turbomachinery & aeroelasticity verification: zero-leakage isentropic p*V^gamma = const,
//! clearance leakage drop in eta_vol, Theodorsen C(k) limits, V-g/p-k flutter, and divergence speed.

use omp::turbo::flutter::{
    TypicalSectionParams, solve_flutter_pk, solve_flutter_vg, static_divergence_speed, theodorsen_c,
};
use omp::turbo::pd_compressor::{
    CompressorKind, PdCompressorConfig, RootsLobeGeometry, ScrollGeometry, evaluate_efficiency_map,
    simulate_pd_compressor_cycle,
};

#[test]
fn scroll_compressor_isentropic_limit_and_leakage_drop() {
    let mut scroll_noleak = ScrollGeometry::default();
    scroll_noleak.leakage_cd = 0.0;
    let cfg_noleak = PdCompressorConfig { kind: CompressorKind::Scroll(scroll_noleak), ..Default::default() };
    let res_noleak = simulate_pd_compressor_cycle(&cfg_noleak, 360).expect("scroll no-leak");

    // During closed compression (before discharge port opens), verify exact p * V^gamma = const
    let p0 = res_noleak.pressure_pa[0];
    let v0 = res_noleak.volume_m3[0];
    let pv_gamma0 = p0 * v0.powf(cfg_noleak.gamma);
    for ((&th, &p), &v) in
        res_noleak.crank_angle_rad.iter().zip(res_noleak.pressure_pa.iter()).zip(res_noleak.volume_m3.iter())
    {
        if th <= scroll_noleak.compression_angle_rad - 1e-4 {
            let pv_gamma = p * v.powf(cfg_noleak.gamma);
            let rel = (pv_gamma - pv_gamma0).abs() / pv_gamma0;
            assert!(rel < 1e-6, "isentropic invariant drifted at theta={th}: rel={rel}");
        }
    }

    // Adding radial/flank clearance leakage must reduce volumetric efficiency
    let cfg_leak = PdCompressorConfig::default();
    let res_leak = simulate_pd_compressor_cycle(&cfg_leak, 360).expect("scroll with leak");
    assert!(
        res_leak.volumetric_efficiency < res_noleak.volumetric_efficiency,
        "leakage eta_vol={} must be below zero-leakage {}",
        res_leak.volumetric_efficiency,
        res_noleak.volumetric_efficiency
    );

    let map = evaluate_efficiency_map(&cfg_leak, &[2.5, 4.0], &[2400.0, 4800.0]).expect("map");
    assert_eq!(map.len(), 4);

    // Roots lobe check
    let roots_cfg = PdCompressorConfig {
        kind: CompressorKind::Roots(RootsLobeGeometry::default()),
        p_discharge_pa: 150_000.0,
        ..Default::default()
    };
    let roots_res = simulate_pd_compressor_cycle(&roots_cfg, 120).expect("roots blower");
    assert!(roots_res.indicated_power_w > 0.0);
    assert!(roots_res.volumetric_efficiency > 0.3 && roots_res.volumetric_efficiency < 1.0);
}

#[test]
fn theodorsen_c_limits_vg_pk_flutter_and_divergence_speed() {
    // Theodorsen asymptotic checks
    let c0 = theodorsen_c(1e-9);
    assert!((c0.re - 1.0).abs() < 1e-6 && c0.im.abs() < 1e-6);

    let c_mid = theodorsen_c(0.1);
    assert!((c_mid.re - 0.831924).abs() < 1e-4 && (c_mid.im + 0.172302).abs() < 1e-4);

    let c_inf = theodorsen_c(1.0e4);
    assert!((c_inf.re - 0.5).abs() < 1e-4 && c_inf.im.abs() < 1e-3);

    // Divergence speed formula verification
    let params = TypicalSectionParams::default();
    let k_alpha = params.torsional_stiffness_per_span();
    let e_qc = 1.0 + 2.0 * params.elastic_axis_a; // quarter-chord offset from EA (equals 2 * (0.5 + a))
    let expected_u_div =
        (k_alpha / (std::f64::consts::PI * params.air_density_kg_m3 * params.semi_chord_b_m.powi(2) * e_qc)).sqrt();
    let u_div = static_divergence_speed(&params);
    assert!((u_div - expected_u_div).abs() / expected_u_div < 1e-12);
    assert!((u_div - 72.1688).abs() < 1e-2);

    // V-g vs p-k flutter speed & frequency agreement
    let ks: Vec<f64> = (8..=150).map(|i| 0.015 * i as f64).collect();
    let vg = solve_flutter_vg(&params, &ks).expect("V-g solve");
    let us: Vec<f64> = (10..=68).map(|v| v as f64).collect();
    let pk = solve_flutter_pk(&params, &us).expect("p-k solve");

    let uf_vg = vg.flutter_speed_m_s.expect("V-g flutter speed");
    let wf_vg = vg.flutter_frequency_rad_s.expect("V-g flutter freq");
    let uf_pk = pk.flutter_speed_m_s.expect("p-k flutter speed");
    let wf_pk = pk.flutter_frequency_rad_s.expect("p-k flutter freq");

    assert!((uf_vg - 50.91).abs() < 0.2, "V-g U_F={uf_vg}");
    assert!((wf_vg - 33.94).abs() < 0.2, "V-g omega_F={wf_vg}");
    assert!((uf_vg - uf_pk).abs() / uf_vg < 5e-3, "V-g {uf_vg} vs p-k {uf_pk}");
    assert!((wf_vg - wf_pk).abs() / wf_vg < 5e-3, "V-g {wf_vg} vs p-k {wf_pk}");

    // Independent published aeroelastic benchmark: Goland (1945) / Goland & Luke (1948),
    // "The flutter of a uniform wing with tip weights," J. Aeronaut. Sci. 15(5), 255–260:
    //   Uniform cantilever wing: span L = 20 ft (6.096 m), semi-chord b = 3 ft (0.9144 m),
    //   m = 35.71 kg/m, I_alpha = 8.64 kg*m, EI = 9.7728e6 N*m^2, GJ = 9.876e5 N*m^2,
    //   EA at 33% chord (a = -0.34), CG at 43% chord (x_alpha = 0.20), r_alpha^2 = 0.2894,
    //   sea-level air rho = 1.225 kg/m^3 -> mu = m / (pi * rho * b^2) = 11.10,
    //   uncoupled fundamental cantilever frequencies:
    //     omega_h = 3.5160 * sqrt(EI / (m L^4)) = 49.47 rad/s,
    //     omega_alpha = (pi / (2 L)) * sqrt(GJ / I_alpha) = 87.09 rad/s.
    // Exact 2-DOF Theodorsen typical-section root (unit mode overlap):
    //   U_F,2dof = 132.54 m/s, omega_F,2dof = 71.46 rad/s (k_F = 0.493).
    // Goland & Luke's continuous cantilever beam has U_F = 137.2 m/s (307 mph), omega_F = 70.7 rad/s;
    // the -3.4% shift of the 2-DOF typical section comes from omitting the cantilever bending-torsion
    // mode-shape overlap integral gamma_{h,alpha} = int(phi_1 * sin(pi y / 2L)) / (||phi_1|| ||sin||) = 0.9586
    // (2-mode Rayleigh-Ritz with gamma_{h,alpha} = 0.9586 gives 136.75 m/s, 70.0 rad/s).
    let goland = TypicalSectionParams {
        semi_chord_b_m: 0.9144,
        mass_ratio_mu: 11.10,
        elastic_axis_a: -0.34,
        cg_offset_x_alpha: 0.20,
        r_alpha_sq: 0.2894,
        omega_h_rad_s: 49.47,
        omega_alpha_rad_s: 87.09,
        g_h: 0.0,
        g_alpha: 0.0,
        air_density_kg_m3: 1.225,
    };
    let ks_g: Vec<f64> = (15..=300).map(|i| 0.005 * i as f64).collect();
    let vg_g = solve_flutter_vg(&goland, &ks_g).expect("Goland V-g solve");
    let us_g: Vec<f64> = (40..=180).step_by(2).map(|v| v as f64).collect();
    let pk_g = solve_flutter_pk(&goland, &us_g).expect("Goland p-k solve");

    let uf_goland_vg = vg_g.flutter_speed_m_s.expect("Goland V-g flutter speed");
    let wf_goland_vg = vg_g.flutter_frequency_rad_s.expect("Goland V-g flutter freq");
    let uf_goland_pk = pk_g.flutter_speed_m_s.expect("Goland p-k flutter speed");
    let wf_goland_pk = pk_g.flutter_frequency_rad_s.expect("Goland p-k flutter freq");

    // 0.5% check against exact 2-DOF Theodorsen determinant root (covers dk = 0.005 / dU = 2 m/s interpolation).
    assert!(
        (uf_goland_vg - 132.54).abs() / 132.54 < 0.005,
        "Goland section 2-DOF V-g flutter speed {uf_goland_vg:.2} m/s vs exact 2-DOF 132.54 m/s"
    );
    assert!(
        (wf_goland_vg - 71.46).abs() / 71.46 < 0.005,
        "Goland section 2-DOF V-g flutter freq {wf_goland_vg:.2} rad/s vs exact 2-DOF 71.46 rad/s"
    );
    assert!(
        (uf_goland_pk - 132.54).abs() / 132.54 < 0.005,
        "Goland section 2-DOF p-k flutter speed {uf_goland_pk:.2} m/s vs exact 2-DOF 132.54 m/s"
    );
    assert!(
        (wf_goland_pk - 71.46).abs() / 71.46 < 0.005,
        "Goland section 2-DOF p-k flutter freq {wf_goland_pk:.2} rad/s vs exact 2-DOF 71.46 rad/s"
    );
    assert!((uf_goland_vg - uf_goland_pk).abs() / uf_goland_vg < 5e-3, "Goland V-g {uf_goland_vg} vs p-k {uf_goland_pk}");
    // Continuous-beam Goland & Luke (1948) cross-check (5% band covers the exact -3.4% mode-overlap shift).
    assert!(
        (uf_goland_vg - 137.2).abs() / 137.2 < 0.05,
        "Goland-Luke (1948) V-g flutter speed {uf_goland_vg:.2} m/s vs continuous-beam 137.2 m/s"
    );
    assert!(
        (wf_goland_vg - 70.7).abs() / 70.7 < 0.03,
        "Goland-Luke (1948) V-g flutter freq {wf_goland_vg:.2} rad/s vs continuous-beam 70.7 rad/s"
    );
}

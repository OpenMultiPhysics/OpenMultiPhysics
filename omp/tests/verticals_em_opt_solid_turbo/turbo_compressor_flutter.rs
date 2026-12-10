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
    let cfg_noleak = PdCompressorConfig {
        kind: CompressorKind::Scroll(scroll_noleak),
        ..Default::default()
    };
    let res_noleak = simulate_pd_compressor_cycle(&cfg_noleak, 360).expect("scroll no-leak");

    // During closed compression (before discharge port opens), verify exact p * V^gamma = const
    let p0 = res_noleak.pressure_pa[0];
    let v0 = res_noleak.volume_m3[0];
    let pv_gamma0 = p0 * v0.powf(cfg_noleak.gamma);
    for ((&th, &p), &v) in res_noleak
        .crank_angle_rad
        .iter()
        .zip(res_noleak.pressure_pa.iter())
        .zip(res_noleak.volume_m3.iter())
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
        (k_alpha / (std::f64::consts::PI * params.air_density_kg_m3 * params.semi_chord_b_m.powi(2) * e_qc))
            .sqrt();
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
}

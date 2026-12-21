//! Civilian automotive / EV crashworthiness verification: Johnson-Cook adiabatic stress-strain
//! with Taylor-Quinney heating, Taylor anvil calibration, and Abramowicz-Jones crash tube energy balance.

use omp::impact::crush::{
    CrashSledConfig, TaylorImpactConfig, abramowicz_jones_square_mean_force, simulate_crash_tube_impact,
    simulate_taylor_anvil_impact,
};
use omp::impact::johnson_cook::{JohnsonCookParams, simulate_adiabatic_uniaxial_jc};

#[test]
fn johnson_cook_adiabatic_heating_and_rate_hardening() {
    for mat in [JohnsonCookParams::ofhc_copper(), JohnsonCookParams::al_6061_t6(), JohnsonCookParams::steel_4340()] {
        let trace_slow = simulate_adiabatic_uniaxial_jc(&mat, 0.35, 1.0, 200, false);
        let trace_fast_iso = simulate_adiabatic_uniaxial_jc(&mat, 0.35, 2000.0, 200, false);
        let trace_fast_adi = simulate_adiabatic_uniaxial_jc(&mat, 0.35, 2000.0, 200, true);

        let sig_slow = *trace_slow.stress_pa.last().unwrap();
        let sig_fast_iso = *trace_fast_iso.stress_pa.last().unwrap();
        let sig_fast_adi = *trace_fast_adi.stress_pa.last().unwrap();

        assert!(sig_fast_iso > sig_slow, "{}: high rate must harden", mat.name);
        assert!(sig_fast_adi < sig_fast_iso, "{}: adiabatic T* must soften", mat.name);
        let temp_rise = trace_fast_adi.temp_k.last().unwrap() - mat.t_ref_k;
        assert!(temp_rise > 10.0, "{}: expected significant T-Q heating, got {temp_rise} K", mat.name);
        assert!(*trace_fast_adi.damage.last().unwrap() > 0.0);

        // Analytical flow stress spot check on last isothermal step
        let ep_f = *trace_fast_iso.plastic_strain.last().unwrap();
        let expected = mat.flow_stress(ep_f, 2000.0, mat.t_ref_k);
        assert!(
            (sig_fast_iso - expected).abs() / expected < 1e-4,
            "{}: radial return {} vs analytical {}",
            mat.name,
            sig_fast_iso,
            expected
        );
    }
}

#[test]
fn taylor_anvil_calibration_and_abramowicz_jones_crush_energy() {
    let cfg_150 = TaylorImpactConfig::default();
    let t_res = simulate_taylor_anvil_impact(&cfg_150, 1000);
    // Strain-history-averaged adiabatic Johnson-Cook 1D Taylor (1948) ODE prediction for Cu at V0 = 150 m/s:
    // Lf/L0 ~ 0.7335, Df/D0 ~ 1.5318.
    assert!(
        (t_res.length_ratio_lf_l0 - 0.7335).abs() < 0.005,
        "unexpected Cu 150 m/s Taylor ratio {}",
        t_res.length_ratio_lf_l0
    );
    assert!(
        (t_res.mushroom_diameter_ratio - 1.5318).abs() < 0.005,
        "unexpected Cu 150 m/s mushroom ratio {}",
        t_res.mushroom_diameter_ratio
    );
    assert!(t_res.energy_balance_rel_err < 1e-5, "energy_err={}", t_res.energy_balance_rel_err);

    // Check physical low-velocity limit (Df/D0 -> 1 as v -> 0) and strict monotonic scaling with velocity
    let mut cfg_low = cfg_150;
    cfg_low.impact_velocity_m_s = 1.0;
    let t_low = simulate_taylor_anvil_impact(&cfg_low, 1000);
    assert!(t_low.mushroom_diameter_ratio < 1.01, "V=1 m/s Df/D0={}", t_low.mushroom_diameter_ratio);
    assert!(t_low.length_ratio_lf_l0 > 0.999);

    let mut cfg_250 = cfg_150;
    cfg_250.impact_velocity_m_s = 250.0;
    let t_250 = simulate_taylor_anvil_impact(&cfg_250, 1000);
    assert!(t_250.length_ratio_lf_l0 < t_res.length_ratio_lf_l0 && t_res.length_ratio_lf_l0 < t_low.length_ratio_lf_l0);
    assert!(
        t_250.mushroom_diameter_ratio > t_res.mushroom_diameter_ratio
            && t_res.mushroom_diameter_ratio > t_low.mushroom_diameter_ratio
    );
    assert!((t_250.length_ratio_lf_l0 - 0.5109).abs() < 0.005, "250 m/s Lf/L0={}", t_250.length_ratio_lf_l0);

    // Abramowicz-Jones EV crash tube impact (Al 6061-T6 square box)
    let cfg = CrashSledConfig::default();
    let res = simulate_crash_tube_impact(&cfg, 2.0e-5).expect("crush simulation");

    // Analytical formula verification
    let sigma_0 =
        0.5 * (cfg.material.a_pa + cfg.material.flow_stress(0.25, cfg.material.eps_dot_0, cfg.material.t_ref_k));
    let expected_pm = abramowicz_jones_square_mean_force(sigma_0, 0.080, 0.0025);
    assert!((res.static_mean_force_n - expected_pm).abs() / expected_pm < 1e-12);

    assert!(res.peak_to_mean_ratio > 1.1);
    assert!(res.sea_j_per_kg > 10_000.0);
    assert!(res.energy_balance_rel_err < 1e-10, "crush energy conservation residual={}", res.energy_balance_rel_err);
}

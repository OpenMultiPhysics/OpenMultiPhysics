//! Civilian automotive / EV crashworthiness verification: Johnson-Cook adiabatic stress-strain
//! with Taylor-Quinney heating, Taylor anvil calibration, and Abramowicz-Jones crash tube energy balance.
//!
//! References:
//! - W. Abramowicz and N. Jones, "Dynamic axial crushing of square tubes", Int. J. Impact Eng. 2(2),
//!   179-208 (1984): mean crush force of a square box of mean side `c` and wall `t`,
//!   `P_m = 52.22 * M_0 * (c / t)^(1/3)` with `M_0 = sigma_0 * t^2 / 4`, i.e. `13.055 * sigma_0 * t^2 * (c / t)^(1/3)`.
//!   Flow stress `sigma_0 = (A + sigma_JC(eps = 0.25)) / 2` of Al 6061-T6 with the Johnson-Cook set
//!   A = 324 MPa, B = 114 MPa, n = 0.42 (reference rate and temperature, so rate and thermal factors are 1):
//!   `sigma_JC(0.25) = 324 + 114 * 0.25^0.42 = 387.685 MPa`, `sigma_0 = 355.843 MPa`;
//!   for `c = 80 mm`, `t = 2.5 mm`: `P_m = 13.055 * 355.843e6 * (2.5e-3)^2 * 32^(1/3) = 92.179 kN`.
//!   The test writes this formula out itself and does not call the library function.
//! - Taylor anvil: the `Lf/L0`, `Df/D0` values are regression pins of the 1D Taylor ODE of this solver (no closed form
//!   with these inputs); the comparison against the published Taylor-bar experiments is in
//!   `taylor_bar_published_data.rs`.

use omp::impact::crush::{
    CrashSledConfig, TaylorImpactConfig, simulate_crash_tube_impact, simulate_taylor_anvil_impact,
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
    // Regression pins of this solver's strain-history-averaged adiabatic Johnson-Cook 1D Taylor (1948) ODE for Cu at
    // V0 = 150 m/s: Lf/L0 ~ 0.7335, Df/D0 ~ 1.5318. They are not published data; the experiments are compared in
    // `taylor_bar_published_data.rs`.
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

    // Abramowicz-Jones mean force written out from the paper (see the header): Al 6061-T6 A = 324 MPa, B = 114 MPa,
    // n = 0.42; square box c = 80 mm, t = 2.5 mm (the default `CrashSledConfig`). At the reference rate and
    // temperature the Johnson-Cook rate and thermal factors are 1.
    let (a_jc, b_jc, n_jc) = (324.0e6_f64, 114.0e6_f64, 0.42_f64);
    let (c_side, t_wall) = (0.080_f64, 0.0025_f64);
    let sigma_0 = 0.5 * (a_jc + (a_jc + b_jc * 0.25_f64.powf(n_jc)));
    assert!((sigma_0 - 355.843e6).abs() < 2.0e3, "sigma_0 = {sigma_0} vs 355.843e6 Pa");
    let expected_pm = 13.055 * sigma_0 * t_wall * t_wall * (c_side / t_wall).cbrt();
    assert!((expected_pm - 92_178.9).abs() < 1.0, "hand value {expected_pm} vs 92 178.9 N");
    assert!(
        (res.static_mean_force_n - expected_pm).abs() / expected_pm < 1e-6,
        "A-J mean force {} vs closed form {expected_pm}",
        res.static_mean_force_n
    );

    // Sled kinetic energy 0.5 * 350 kg * (15.5 m/s)^2 and specific energy absorption E_abs / (rho * A * stroke) with
    // A = 4 c t = 8e-4 m^2, rho = 2700 kg/m^3, written out independently.
    let ke0 = 0.5 * 350.0 * 15.5 * 15.5;
    assert!((res.initial_ke_j - ke0).abs() / ke0 < 1e-12, "KE0 {} vs {ke0}", res.initial_ke_j);
    let m_crushed = 2700.0 * (4.0 * c_side * t_wall) * res.max_crush_stroke_m;
    assert!(
        (res.sea_j_per_kg - res.absorbed_energy_j / m_crushed).abs() / res.sea_j_per_kg < 1e-9,
        "SEA {} vs E_abs / m_crushed {}",
        res.sea_j_per_kg,
        res.absorbed_energy_j / m_crushed
    );
    // The absorbed energy cannot exceed the initial kinetic energy; the rest is the residual kinetic energy.
    assert!(res.absorbed_energy_j <= ke0 * (1.0 + 1e-9), "E_abs {} > KE0 {ke0}", res.absorbed_energy_j);

    assert!(res.peak_to_mean_ratio > 1.1);
    assert!(res.sea_j_per_kg > 10_000.0);
    assert!(res.energy_balance_rel_err < 1e-10, "crush energy conservation residual={}", res.energy_balance_rel_err);
}

//! Hatchard/Kim/Feng 4-stage Li-ion thermal runaway kinetics: adiabatic accelerating-rate
//! calorimetry (ARC) onset temperature, self-heating spike, SEI passivation behavior, and exact
//! enthalpy conservation m * c_p * (T_final - T_0) = sum_k H_k * W_k * Delta_c_k.
//! Sources: Hatchard et al. (2001) J. Electrochem. Soc. 148(7):A755; Kim et al. (2007) J. Power Sources 170(2):476.

use omp::apps::battery_safety::{kinetics_rates, simulate_arc, KineticsParams, KineticsState};

#[test]
fn hatchard_kim_feng_arc_onset_and_exact_energy_conservation() {
    let p = KineticsParams::nmc_18650();

    // Analytic total chemical enthalpy and adiabatic temperature rise
    let e_tot = p.total_chemical_energy_j();
    let dt_ad = p.adiabatic_temp_rise_k();
    assert!((e_tot - 20_307.8).abs() < 2.0, "expected ~20.31 kJ/cell, got {e_tot:.2} J");
    assert!((dt_ad - e_tot / p.heat_capacity()).abs() < 1e-12);

    // Verify ARC onset threshold (0.02 K/min) lies in the SEI decomposition band ~85-105 °C
    let mut onset_temp_c = None;
    for tc in 60..=130 {
        let s = KineticsState::initial(&p, 273.15 + tc as f64);
        let (_, q) = kinetics_rates(&p, &s);
        let rate_k_per_min = (q.total_w() / p.heat_capacity()) * 60.0;
        if rate_k_per_min >= 0.02 {
            onset_temp_c = Some(tc as f64);
            break;
        }
    }
    let onset_c = onset_temp_c.expect("ARC onset temperature must exist in 60..130 °C");
    assert!(
        (80.0..=110.0).contains(&onset_c),
        "SEI onset temperature {onset_c} °C outside open-literature ARC band 80-110 °C"
    );

    // (a) Standard passivated Kim et al. (2007) NMC 18650 ARC from 150 °C (423.15 K) over 1200 s:
    // triggers violent thermal runaway near t ~ 302 s while Stage-2 SEI film regeneration
    // exp(-t_sei / t_sei_ref) physically leaves residual anode reactant (c_ne > 0.1).
    let t0_k = 423.15;
    let res = simulate_arc(&p, t0_k, 1.0, 1200.0, 0.02);

    assert!(res.t_onset_k.is_some(), "ARC self-heating onset should trigger");
    assert!(res.t_runaway_s.is_some(), "adiabatic runaway (>10 K/s) should trigger");
    assert!(
        res.peak_rate_k_per_s > 50.0,
        "expected violent self-heating spike >50 K/s, got {:.2} K/s",
        res.peak_rate_k_per_s
    );
    assert!(
        res.energy_balance_rel_err < 1e-8,
        "adiabatic energy balance error {:.3e} exceeded 1e-8 (sensible {:.2} J vs chemical {:.2} J)",
        res.energy_balance_rel_err,
        res.sensible_gain_j,
        res.energy_released_j
    );
    assert!(
        res.final_state.c_ne > 0.10 && res.t_peak_k < t0_k + dt_ad - 20.0,
        "Stage-2 SEI passivation should retain residual anode (c_ne = {:.4}, T_peak = {:.2} K vs unpassivated limit {:.2} K)",
        res.final_state.c_ne,
        res.t_peak_k,
        t0_k + dt_ad
    );

    // (b) Unpassivated full-conversion check (t_sei_ref = 1e6 -> exp(-t_sei/t_sei_ref) ~ 1):
    // all four stages go to completion and T_peak converges to the exact adiabatic limit T_0 + ΔT_ad.
    let mut p_full = p.clone();
    p_full.t_sei_ref = 1.0e6;
    let res_full = simulate_arc(&p_full, t0_k, 1.0, 1200.0, 0.02);
    let expected_peak_k = t0_k + dt_ad;
    assert!(res_full.t_runaway_s.is_some(), "unpassivated ARC must trigger runaway");
    assert!(
        res_full.energy_balance_rel_err < 1e-8,
        "unpassivated energy balance error {:.3e} exceeded 1e-8",
        res_full.energy_balance_rel_err
    );
    assert!(
        (res_full.t_peak_k - expected_peak_k).abs() < 1.0,
        "unpassivated peak temperature {:.2} K vs exact adiabatic limit {:.2} K",
        res_full.t_peak_k,
        expected_peak_k
    );
}

#[test]
fn lfp_has_lower_adiabatic_rise_than_nmc_at_equal_mass_basis() {
    let nmc = KineticsParams::nmc_18650();
    let lfp = KineticsParams::lfp_prismatic_50ah();
    assert!(
        lfp.adiabatic_temp_rise_k() < nmc.adiabatic_temp_rise_k(),
        "LFP ΔT_ad ({:.1} K) should be lower than NMC ΔT_ad ({:.1} K)",
        lfp.adiabatic_temp_rise_k(),
        nmc.adiabatic_temp_rise_k()
    );
}

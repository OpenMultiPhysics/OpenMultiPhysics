//! Lifetime, reliability and fatigue engine: ASTM E1049 rainflow, Palmgren-Miner / S-N / mean stress,
//! spectral (Dirlik, narrow band, Tovo-Benasciutti, Steinberg) fatigue, thermal-cycling and aging life
//! laws, rolling bearing life, battery fade, and the life monitor components on model runs.

#[path = "../common/mod.rs"]
mod common;

mod arrhenius_ten_degree_rule;
mod basquin_inversion_two_points_marin;
mod battery_fade_wang_schmalstieg;
mod bearing_iso281_l10;
mod coffin_manson_norris_landzberg_lesit;
mod life_alt_arrhenius_power_law_and_zero_failure_sizing;
mod life_aging_feedback_coupling;
mod life_cantilever_demo_damage_equals_n_over_n;
mod life_capacitor_mkp_ripple_hotspot_and_voltage_life;
mod life_circuit_sine_monitor_and_tool;
mod life_creep_crack_gear_wear_monitors;
mod life_gearbox_bearing_demo_l10;
mod life_igbt_power_cycling_demo;
mod life_laws_closed_form_table;
mod life_mission_profile_aging_closed_forms;
mod life_mission_weighted_annual_damage_and_macro_swing;
mod life_monitor_model_checks;
mod life_monitor_units_and_windows;
mod life_power_module_competing_risks_weibull;
mod life_semiconductor_tddb_e_model;
mod material_sn_curve_from_library;
mod mean_stress_goodman_gerber;
mod miner_constant_amplitude_and_blocks;
mod rainflow_astm_e1049_example;
mod random_vibration_miles_equation;
mod spectral_dirlik_monte_carlo_rainflow;
mod spectral_dirlik_vs_narrow_band;
mod steinberg_three_band;
mod welch_psd_parseval;
mod life_aging_feedback_bearing_and_gear_backlash;

/// Runs case 0 and evaluates the life monitors unless the run already did (the hook in `run::run_case_with_mode`).
pub(crate) fn run_life(p: &common::Project) -> common::CaseResult {
    let mut r = common::run(p, 0);
    let has = r.metrics.iter().any(|m| p.components.iter().any(|c| omp::life::is_life(&c.kind) && c.name == m.0));
    if !has {
        omp::life::finalize(p, 0, &mut r);
    }
    r
}

/// Value of the monitor metric `comp`:`name`.
pub(crate) fn metric(r: &common::CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics
        .iter()
        .find(|m| m.0 == comp && m.1 == name)
        .unwrap_or_else(|| {
            panic!(
                "metric {comp}:{name} (have {:?})",
                r.metrics.iter().filter(|m| m.0 == comp).map(|m| m.1.clone()).collect::<Vec<_>>()
            )
        })
        .2
}

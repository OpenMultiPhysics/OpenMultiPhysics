//! E6 lifetime, reliability and fatigue engine: ASTM E1049 rainflow, Palmgren-Miner / S-N / mean stress,
//! spectral (Dirlik, narrow band, Tovo-Benasciutti, Steinberg) fatigue, thermal-cycling and aging life
//! laws, rolling bearing life, battery fade, and the life monitor components on model runs.

#[path = "../common/mod.rs"]
mod common;

mod e6_arrhenius_ten_degree_rule;
mod e6_basquin_inversion_two_points_marin;
mod e6_battery_fade_wang_schmalstieg;
mod e6_bearing_iso281_l10;
mod e6_coffin_manson_norris_landzberg_lesit;
mod e6_life_cantilever_demo_damage_equals_n_over_n;
mod e6_life_circuit_sine_monitor_and_tool;
mod e6_life_gearbox_bearing_demo_l10;
mod e6_life_igbt_power_cycling_demo;
mod e6_life_monitor_model_checks;
mod e6_mean_stress_goodman_gerber;
mod e6_miner_constant_amplitude_and_blocks;
mod e6_material_sn_curve_from_e1;
mod e6_rainflow_astm_e1049_example;
mod e6_spectral_dirlik_monte_carlo_rainflow;
mod e6_spectral_dirlik_vs_narrow_band;
mod e6_steinberg_three_band;
mod e6_welch_psd_parseval;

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
    r.metrics.iter().find(|m| m.0 == comp && m.1 == name).unwrap_or_else(|| panic!("metric {comp}:{name} (have {:?})", r.metrics.iter().filter(|m| m.0 == comp).map(|m| m.1.clone()).collect::<Vec<_>>())).2
}

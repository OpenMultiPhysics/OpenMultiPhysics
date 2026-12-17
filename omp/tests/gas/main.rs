//! Gas dynamics, Cantera chemistry, combustion and rocket nozzles integration tests.

#[path = "../common/mod.rs"]
mod common;

/// Returns `true` when Cantera is linked. Otherwise panics if `OMP_REQUIRE_CANTERA=1`,
/// or logs a skip message and returns `false`.
pub(crate) fn require_cantera() -> bool {
    if omp::gas::cantera::available() {
        return true;
    }
    if std::env::var("OMP_REQUIRE_CANTERA").as_deref() == Ok("1") {
        panic!("Cantera is not available (OMP_REQUIRE_CANTERA=1)");
    }
    eprintln!("skipped: Cantera not available");
    false
}

mod a1_g6_cantera_kinetics_and_flames;
mod chem_burner_flame_adiabatic_temperature;
mod chem_cj_speed;
mod chem_equilibrium_methane_air_flame_temperature;
mod chem_flame_speed_methane_air;
mod chem_fv_kinetics_more_than_64_species;
mod chem_global_ammonia_conserves_mass_and_elements;
mod chem_ignition_reactor_consistency;
mod chem_properties_air_vs_tables;
mod chem_reactor_gas_interface_initial_state;
mod chem_reactor_heat_reverse_and_coarse_step;
mod chem_sensitivity_finite_difference;
mod chem_sensitivity_rate_scaling_sum;
mod chem_transport_air_vs_tables;
mod echem_catalyst_and_fc_live_coupling;
mod exact_riemann_lax_and_blast;
mod fanno_choking_length;
mod gas_acoustic_duct_kirchhoff_dispersion;
mod gas_blowdown;
mod gas_cantera_ignition_delay_respects_t_max;
mod gas_cantera_parallel_cases_with_chemistry;
mod gas_chemistry_options_coverage;
mod gas_compressor_shaft_power_first_law;
mod gas_cv_ignition;
mod gas_cylinder_crank_work_first_law;
mod gas_cylinder_heat_to_node_matches_wall_loss;
mod gas_cylinder_motoring;
mod gas_duct_feed_filling_closed_form;
mod gas_ecu_injector_fueling_chain;
mod gas_ecu_lambda_follows_commanded_fueling;
mod gas_engine_3d;
mod gas_engine_single;
mod gas_fuel_air_otto;
mod gas_hcci;
mod gas_helmholtz;
mod gas_helmholtz_end_correction;
mod gas_mech_phi_alcohol_fuel_bound_oxygen;
mod gas_mic_monopole_radiation;
mod gas_muffler_tl;
mod gas_net_junction_conservation;
mod gas_nozzle_bartz_regen_cooling;
mod gas_nozzle_converging_choked_thrust;
mod gas_nozzle_converging_diverging_design;
mod gas_nozzle_lumped_back_pressure_regimes;
mod gas_organ_pipe;
mod gas_orifice_helmholtz_freq;
mod gas_pipe_friction_flow;
mod gas_pipe_wall_heat_outlet_temperature;
mod gas_quarter_wave_resonance;
mod gas_rde;
mod gas_reflected_shock;
mod gas_rotary_engine_shaft_heat_and_ecu_chain;
mod gas_shock_tube;
mod gas_sod_grid_convergence;
mod gas_source_injector_fill_closed_volume;
mod gas_spark_advance_ca50_shift;
mod gas_spring_piston_frequency;
mod gas_tank_filling;
mod gas_throttle_area_and_flow;
mod gas_turbine_shaft_energy_balance;
mod gas_turbojet;
mod gas_turbojet_power_balance;
mod gas_valve_cam_and_check_flow;
mod gas_volume_mixing;
mod gas_wall_heat_reverse_and_coarse_step;
mod gas_wankel_4rotor_exhaust;
mod oblique_shock_and_expansion;
mod rayleigh_heat_choking;
mod rocket_nozzle_2d_divergence_loss;
mod rocket_nozzle_3d_matches_2d;
mod rocket_nozzle_external_cross_flow_side_load;
mod rocket_nozzle_fv_chemistry_ordering;
mod rocket_nozzle_fv_kinetics_vs_cantera;
mod rocket_nozzle_fv_mass_balance;
mod rocket_nozzle_fv_over_expanded_shock_enters_bell;
mod rocket_nozzle_ideal;
mod stirred_reactor_energy_balance;
mod turbo_compressor_flutter;

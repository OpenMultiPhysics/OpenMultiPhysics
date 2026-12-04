//! Gas dynamics, Cantera chemistry, combustion and rocket nozzles integration tests.

#[path = "../common/mod.rs"]
mod common;

mod chem_cj_speed;
mod chem_flame_speed_methane_air;
mod chem_fv_kinetics_more_than_64_species;
mod chem_global_ammonia_conserves_mass_and_elements;
mod chem_reactor_heat_interface;
mod gas_acoustic_duct_kirchhoff_dispersion;
mod gas_blowdown;
mod gas_cantera_ignition_delay_respects_t_max;
mod gas_cantera_parallel_cases_with_chemistry;
mod gas_combustor_wall_heat_interface;
mod gas_cv_ignition;
mod gas_cylinder_motoring;
mod gas_engine_3d;
mod gas_engine_single;
mod gas_fuel_air_otto;
mod gas_hcci;
mod gas_helmholtz;
mod gas_mech_phi_alcohol_fuel_bound_oxygen;
mod gas_muffler_tl;
mod gas_nozzle_converging_choked_thrust;
mod gas_nozzle_converging_diverging_design;
mod gas_nozzle_lumped_back_pressure_regimes;
mod gas_organ_pipe;
mod gas_orifice_helmholtz_freq;
mod gas_pipe_friction_flow;
mod gas_rde;
mod gas_reflected_shock;
mod gas_shock_tube;
mod gas_spring_piston_frequency;
mod gas_tank_filling;
mod gas_turbojet;
mod gas_turbojet_power_balance;
mod gas_volume_mixing;
mod gas_wall_heat_interface;
mod rocket_nozzle_2d_divergence_loss;
mod rocket_nozzle_3d_matches_2d;
mod rocket_nozzle_external_cross_flow_side_load;
mod rocket_nozzle_fv_chemistry_ordering;
mod rocket_nozzle_fv_kinetics_vs_cantera;
mod rocket_nozzle_fv_mass_balance;
mod rocket_nozzle_fv_over_expanded_shock_enters_bell;
mod rocket_nozzle_ideal;
mod stirred_reactor_energy_balance;

//! Cross-solver agreement tests against publicly accessible results of other solvers.
//!
//! Agreement with another solver shows that two codes solve the same model consistently; it is
//! reported separately from validation against analytic solutions, conservation laws, or
//! experimental measurements.

#[path = "../common/mod.rs"]
mod common;

mod adams_joints;
mod backstep_profiles;
mod battery_discharge;
mod battery_pack_cooling;
mod boiling_and_films;
mod bolt_tightening_sequence;
mod capacitance_and_circuits;
mod cells_and_stacks;
mod compressible_flow;
mod compression_and_spray;
mod conduction_and_radiation;
mod contact_impact_and_wear;
mod contactor_closing;
mod converter_losses;
mod current_heated_bodies;
mod cylinder_3d;
mod ducts_and_silencers;
mod eddy_braking;
mod electronics_cooling;
mod exchangers_and_lines;
mod external_flow;
mod fire_code_conduction;
mod flag_fsi;
mod flame_speed;
mod fracture_and_delamination;
mod free_surface_and_marine;
mod frictional_heating;
mod heat_pipe;
mod iftomm_mechanisms;
mod induction_heating;
mod internal_flow;
mod laminates;
mod large_deflection_and_buckling;
mod lattice_update_rate;
mod le10_stress_and_cost;
mod line_impedance_and_reflection;
mod loudspeaker;
mod lpbf_distortion;
mod magnetic_force_and_inductance;
mod mbb_beam;
mod mechanisms_and_gears;
mod mhd_channel;
mod modes_and_random_vibration;
mod nafems_element_errors;
mod participating_radiation;
mod permanent_magnet_motors;
mod plastic_cantilever;
mod plasticity;
mod r744_heat_pump;
mod rf_benchmarks;
mod rotors_and_bearings;
mod rubber_and_sma;
mod runaway_spread;
mod simscale_cfd;
mod simscale_structural;
mod simscale_thermal;
mod simscale_topopt_michell;
mod simscale_wave2_fea;
mod simscale_wave2_multiphysics;
mod spark_gap_and_induction;
mod strain_life_and_counting;
mod structures_in_fluid;
mod submarine_cable;
mod team_curves;
mod thermal_bridges;
mod thermal_contact_and_stress;
mod thermoelectric_leg;
mod topology_and_uncertainty;
mod washing_machine;
mod water_hammer;

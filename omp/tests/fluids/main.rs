//! Real-fluid property library (`omp::fluids`): multiparameter Helmholtz equations of state, flashes,
//! transport properties, the multi-fluid mixture model of refrigerant blends, incompressible secondary fluids,
//! and the refrigerant tables built from them.

#[path = "../common/mod.rs"]
mod common;

mod fluids_blend_bubble_dew_reference;
mod fluids_blend_tables_match_mixture;
mod fluids_blend_temperature_glide;
mod fluids_critical_point;
mod fluids_flash_round_trips;
mod fluids_incompressible_glycols;
mod fluids_mixture_consistency;
mod fluids_out_of_range_behaviour;
mod fluids_r290_loop_energy_balance;
mod fluids_r410a_pseudo_pure_saturation;
mod fluids_r454b_loop_glide;
mod fluids_refrig_table_matches_eos;
mod fluids_saturation_reference_points;
mod fluids_thermodynamic_consistency;
mod fluids_transport_reference;

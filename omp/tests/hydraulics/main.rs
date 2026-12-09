//! Liquid hydraulic and coolant network (`hyd_*`) integration tests.

#[path = "../common/mod.rs"]
mod common;

mod hyd_pipe_user_friction_laminar_turbulent;
mod hyd_pipe_user_htc_dittus_boelter;
mod hydraulics_bubbly_mixture_wave_speed;
mod hydraulics_column_separation_vapour_clamp;
mod hydraulics_cylinder_relief_force_balance;
mod hydraulics_ev_cooling_energy_balance;
mod hydraulics_friction_colebrook;
mod hydraulics_henry_gas_release;
mod hydraulics_hose_viscoelastic_creep;
mod hydraulics_injector_cylinder_mass_balance;
mod hydraulics_injector_pilot_substeps;
mod hydraulics_parallel_orifices_mass_balance;
mod hydraulics_piezo_bouc_wen_hysteresis;
mod hydraulics_piezo_injector_stroke;
mod hydraulics_pipe_darcy_pressure_drop;
mod hydraulics_plunger_delivery_per_stroke;
mod hydraulics_pump_operating_point;
mod hydraulics_rayleigh_collapse_time;
mod hydraulics_thermostat_hysteresis;
mod hydraulics_unsteady_friction_laminar_decay;
mod hydraulics_validation_wiring;
mod hydraulics_water_hammer_joukowsky;

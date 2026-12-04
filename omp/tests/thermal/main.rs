//! Thermal networks, conduction, convection, radiation and thermo-elasticity integration tests.

#[path = "../common/mod.rs"]
mod common;

mod battery_runaway_propagation;
mod conduction_1d_exact;
mod fe_radiation_exact;
mod thermal_circuit_loss_into_network;
mod thermal_coolant_flow_downstream;
mod thermal_device_loss_energy_audit;
mod thermal_expansion_magnitude;
mod thermal_fe_plate_resistor_heating;
mod thermal_fe_robin_energy_conservation;
mod thermal_fin_tanh;
mod thermal_flow_mass_balance_rule;
mod thermal_heat_examples_connection_rules;
mod thermal_heat_pipe_limit;
mod thermal_heat_pipe_transient_capillary_limit;
mod thermal_isolated_masses_energy;
mod thermal_pump_motor;
mod thermal_radiation_convection_steady_state;
mod thermal_radiation_large_delta_t;
mod thermal_rc_network_time_constant;
mod thermal_reaction_adiabatic_rise;
mod thermal_reaction_semenov;
mod thermal_stress_constrained_bar;

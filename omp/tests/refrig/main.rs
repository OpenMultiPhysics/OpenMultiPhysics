//! Refrigeration and heat-pump cycles integration tests.

#[path = "../common/mod.rs"]
mod common;

/// Gate for a test that needs Cantera: see `common::require_cantera` (visible skip, or a failure when
/// `OMP_REQUIRE_CANTERA` is set).
pub(crate) fn require_cantera() -> bool {
    common::require_cantera()
}

/// Switches every `ref_compressor` in `p` to the given refrigerant choice label (e.g. a native
/// Rust multiparameter Helmholtz EOS so pure cycle/loop tests do not depend on Cantera).
pub(crate) fn set_comp_fluid(p: &mut common::Project, label: &str) {
    let ids: Vec<u32> = p.components.iter().filter(|c| c.kind == "ref_compressor").map(|c| c.id).collect();
    for id in ids {
        p.set(id, "fluid", common::ch(label));
    }
}

mod refrig_accumulator_valve_closure;
mod refrig_ahri_eev_loop;
mod refrig_ahri_polynomial;
mod refrig_capillary_orifice_flow_isenthalpic;
mod refrig_co2_transcritical_component_balances;
mod refrig_condenser_heat_to_thermal_node;
mod refrig_cycle_energy_balance;
mod refrig_dynamic_charge;
mod refrig_dynamic_node_energy_balance;
mod refrig_eev_characteristic_and_stepper;
mod refrig_fridge_cycle_points;
mod refrig_frost_defrost_mass_balance;
mod refrig_ideal_cycle_cengel;
mod refrig_ihx_dynamic_converges;
mod refrig_ihx_effectiveness_balance;
mod refrig_line_flow_reversal_symmetry;
mod refrig_moist_coil_wet_model;
mod refrig_oversized_crossflow_condenser;
mod refrig_pid_room_balance;
mod refrig_receiver_txv_refrigerant_side_balance;
mod refrig_saturation_properties;
mod refrig_shaft_flywheel_energy;
mod refrig_shaft_power;
mod refrig_spin_up_ramp_is_continuous;
mod refrigerator_pulldown_balance;
mod ref_pump_and_turbine_rankine_orc;

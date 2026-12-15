//! Integration validation tests for standalone & coupled vertical physics model-map components:
//! electrochemistry (`echem_*`), liquid-metal MHD & academic point kinetics (`mhd_blanket_duct`,
//! `th_point_kinetics`), RF waveguide & SIMP topology optimization (`rf_waveguide_2d`,
//! `topopt_simp_2d`), and soft pneumatic cavity / Nitinol stent (`soft_pneumatic_actuator`,
//! `soft_nitinol_stent`).

mod support;

mod echem_catalyst_brick_component;
mod echem_dac_sorbent_component;
mod echem_fuel_cell_component;
mod echem_p2d_cell_component;
mod mhd_blanket_duct_component;
mod rf_waveguide_2d_component;
mod soft_nitinol_stent_component;
mod soft_pneumatic_actuator_component;
mod th_point_kinetics_component;
mod topopt_simp_2d_component;
mod bc_import_fuel_cell_temperature;
mod bc_import_ignored_kind_is_reported;

//! Validation tests for additive manufacturing (`omp::am`), electrochemistry / aftertreatment /
//! direct air capture (`omp::electrochem`), and liquid-metal MHD / academic point kinetics &
//! natural-circulation thermal-hydraulics (`omp::mhd`), plus validation of all 7 flagship demos.

#[path = "../common/mod.rs"]
mod common;

mod am_induction_curie_km;
mod am_lpbf_cantilever_compensation;
mod demos_validate_zero_errors;
mod echem_aftertreatment_doc_dpf;
mod echem_dac_isotherm_conservation;
mod echem_p2d_faraday_conservation;
mod echem_pemfc_pemwe_nernst;
mod mhd_hartmann_shercliff_hunt;
mod mhd_point_kinetics_thermosyphon;
mod welding_element_birth_contact3d_and_am_components;

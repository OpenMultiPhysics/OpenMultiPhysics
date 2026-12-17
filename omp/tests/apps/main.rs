//! Flagship thermal-management application tests: EV battery thermal safety (Hatchard/Kim/Feng
//! kinetics, venting, crush trigger, propagation), low-GWP heat pump EN 14825 SCOP / reverse-cycle
//! defrost / 0D leak-to-LFL safety, and AI data-center liquid cooling pod hydraulic/thermal balance
//! and N+1 CDU pump failover.

#[path = "../common/mod.rs"]
mod common;

mod battery_safety_arc_and_energy;
mod battery_safety_vent_crush_and_propagation;
mod datacenter_pod_balance_and_failover;
mod desktop_workflow_open_edit_undo_run_save;
mod refrig_en14825_scop_and_defrost;
mod refrig_lfl_dispersion_and_ventilation;

//! Linear/sparse solvers, parallel execution, diagnostics and cancellation integration tests.

#[path = "../common/mod.rs"]
mod common;

mod case_plan_follows_cores_threads_and_limit;
mod case_plan_spreads_cfd_cases_over_devices;
mod direct_solver_equilibration_rigid_face;
mod frequency_redundant_constraints;
mod parallel_cases_match_serial_cases;
mod parallel_static_solves;
mod pardiso_advice;
mod solver_diagnostics;
mod solver_explicit_leapfrog_and_euler;
mod solver_explicit_lumping_axial_bar_period;
mod sparse_solvers_agree;
mod static_solver_large_model;
mod stop_run;

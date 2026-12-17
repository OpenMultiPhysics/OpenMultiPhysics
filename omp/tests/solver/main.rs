//! Linear/sparse solvers, parallel execution, diagnostics and cancellation integration tests.

#[path = "../common/mod.rs"]
mod common;

mod case_plan_follows_cores_threads_and_limit;
mod case_plan_spreads_cfd_cases_over_devices;
mod cosim_interface_energy_error;
mod direct_solver_equilibration_rigid_face;
mod divergence_message_and_partial_results;
mod frequency_redundant_constraints;
mod integrator_order_harmonic_oscillator;
mod parallel_cases_fe_contact_match_serial;
mod parallel_cases_match_serial_cases;
mod parallel_static_solves;
mod pardiso_advice;
mod robust_direct_solver_swap_spring_chain;
mod robust_hht_newmark_cardan_joint;
mod robust_hht_newmark_constraint_violation;
mod robust_hht_newmark_double_pendulum;
mod robust_multirate_energy_closure;
mod robust_vi_solver_swap_induction_brake;
mod solver_diagnostics;
mod solver_explicit_leapfrog_and_euler;
mod solver_explicit_lumping_axial_bar_period;
mod sparse_solvers_agree;
mod static_solver_large_model;
mod stop_run;
mod study_adaptive_and_multicore;
mod threads_match_serial_motor_mag;

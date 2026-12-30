//! Optimization, surrogate modeling, sensitivity analysis, and Monte Carlo UQ validation tests.

#[path = "../common/mod.rs"]
mod common;

mod cad_shape_fd_and_workcell_kpis;
mod cal_lut_export_tables;
mod cal_rc_recovers_parameters;
mod cal_thermal_demo_project;
mod inverse_problems;
mod mc_copula_and_surrogate_uq;
mod mc_ishigami_sobol;
mod mop_tournament_cop;
mod opt_analytic_benchmarks;
mod opt_audit_regressions;
mod opt_circuit_dc_ac_ad;
mod opt_ev_charger_dab;
mod opt_formula_2d_aero_porpoising;
mod opt_formula_porpoising_suspension;
mod opt_gas_acoustic_ad;
mod opt_kpi_and_runner;
mod opt_mcp_workflow;
mod opt_pinn_and_surrogates;
mod opt_pinn_examples;
mod opt_thermal_net_ad;
mod opt_wbm_adjoint_grad;
mod rel_cantilever_demo_form_sorm;
mod rel_form_linear_nataf;
mod rel_sampling_methods;
mod rel_sorm_parabolic_vs_mc;
mod rf_beam_random_modulus_response;
mod rf_cantilever_demo_fe_vs_closed_form;
mod rf_field_covariance_marginals_mesh;
mod rf_kl_exponential_eigenvalues;
mod user_kpi_matches_rms;

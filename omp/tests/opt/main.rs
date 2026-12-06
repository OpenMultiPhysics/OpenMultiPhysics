//! Optimization, surrogate modeling, sensitivity analysis, and Monte Carlo UQ validation tests.

#[path = "../common/mod.rs"]
mod common;

mod mc_copula_and_surrogate_uq;
mod mc_ishigami_sobol;
mod opt_analytic_benchmarks;
mod opt_audit_regressions;
mod opt_circuit_dc_ac_ad;
mod opt_ev_charger_dab;
mod opt_gas_acoustic_ad;
mod opt_kpi_and_runner;
mod opt_mcp_workflow;
mod opt_pinn_and_surrogates;
mod opt_pinn_examples;
mod opt_thermal_net_ad;
mod opt_wbm_adjoint_grad;

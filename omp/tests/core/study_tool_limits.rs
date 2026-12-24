//! The MCP tools `run_doe`, `run_optimization` and `run_monte_carlo` run the same study code as `omp-cli doe`, `opt` and
//! `mc`, under limits of their own. These tests pin what is specific to the tools and must stay as it is when the shared
//! code changes: the messages for a model without the setup, the argument checks, the caps, the result kept in the session
//! (read back by `get_design_space_summary`) and the model-error refusal.

use crate::common::mcp::{call, json_of, ok};
use omp::mcp::tools::Local;
use serde_json::json;

const OPT_MODEL: &str = "opt_thermal_adjoint_heatsink";
const MC_MODEL: &str = "mc_gas_blowdown_uncertainty";

#[test]
fn a_model_without_the_setup_names_the_tool_that_defines_it() {
    let l = Local::new();
    ok(&l, "new_model", json!({}));
    for (tool, define) in [("run_doe", "define_optimization"), ("run_optimization", "define_optimization"), ("run_monte_carlo", "define_monte_carlo")] {
        let e = call(&l, tool, json!({})).unwrap_err();
        assert!(e.contains("project.") && e.contains(&format!("call {define} first")), "{tool}: {e}");
    }
}

#[test]
fn argument_checks_and_caps() {
    let l = Local::new();
    ok(&l, "load_example", json!({"name": OPT_MODEL}));
    assert!(call(&l, "run_doe", json!({"doe_samples": 0})).unwrap_err().contains("'doe_samples' must be >= 1"));
    assert!(call(&l, "run_doe", json!({"max_wall_s": -1})).unwrap_err().contains("'max_wall_s' must be positive"));
    assert!(call(&l, "run_doe", json!({"doe_sampler": "nope"})).is_err());
    assert!(call(&l, "run_optimization", json!({"max_evals": 0})).unwrap_err().contains("'max_evals' must be >= 1"));
    assert!(call(&l, "run_optimization", json!({"max_evals": 5000})).unwrap_err().contains("exceeds hard cap 2000"));
    ok(&l, "load_example", json!({"name": MC_MODEL}));
    assert!(call(&l, "run_monte_carlo", json!({"n_samples": 0})).unwrap_err().contains("'n_samples' must be >= 1"));
    // the cap depends on whether the study samples a surrogate or the solver; a count above both is refused
    assert!(call(&l, "run_monte_carlo", json!({"n_samples": 1_000_000_000u64})).unwrap_err().contains("exceeds cap"));
}

#[test]
fn a_run_is_kept_in_the_session_and_listed_in_the_design_space_summary() {
    let l = Local::new();
    ok(&l, "load_example", json!({"name": OPT_MODEL}));
    let r = json_of(&l, "run_doe", json!({"doe_samples": 6, "top_k": 3}));
    assert!(r["n_evaluated"].as_u64().is_some_and(|n| n > 0), "{r}");
    let s = json_of(&l, "get_design_space_summary", json!({"include_mc": false}));
    assert!(s.to_string().contains("DOE"), "the design log names the DOE run: {s}");
    ok(&l, "load_example", json!({"name": MC_MODEL}));
    let m = json_of(&l, "run_monte_carlo", json!({"n_samples": 64}));
    assert!(m["n_samples"].as_u64().is_some_and(|n| n > 0), "{m}");
    let s = json_of(&l, "get_design_space_summary", json!({}));
    assert!(s.to_string().contains("Monte Carlo"), "{s}");
}

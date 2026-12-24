//! A DOE run that was asked for checkpoints writes the candidates it has finished to a results file: opened, the file
//! holds the optimization result with its candidates. The run is short (a few dozen evaluations of the thermal heat sink
//! example), so the file the test reads is the last one, written when the run ends; a run of the tool without the
//! arguments is unchanged and creates no file.

use crate::checkpoint_support::{scratch, wait_for};
use crate::common::mcp::{call, ok};
use omp::mcp::tools::Local;
use serde_json::{Value, json};

#[test]
fn a_doe_run_writes_its_candidates_to_the_checkpoint_file() {
    omp::mcp::checkpoint::lower_min_interval_for_tests();
    let dir = scratch("doe");
    let file = dir.join("doe.ompr");
    let l = Local::new();
    ok(&l, "load_example", json!({"name": "opt_thermal_adjoint_heatsink"}));
    let r: Value = serde_json::from_str(&ok(
        &l,
        "run_doe",
        json!({"doe_samples": 12, "checkpoint_every_s": 0.02, "checkpoint_path": file.display().to_string()}),
    ))
    .unwrap();
    let n = r["n_evaluated"].as_u64().expect("n_evaluated") as usize;
    assert!(n > 0, "{r}");
    let (_, _, opt, _) = wait_for(30, "the checkpoint file", || omp::run::load_file_full(&file).ok());
    let opt = opt.expect("the checkpoint holds the optimization result");
    assert_eq!(opt.candidates.len(), n, "the file holds the candidates of the run");
    assert!(opt.best_index.is_some());

    // the same call without the arguments gives the same counts and writes nothing else
    let l2 = Local::new();
    ok(&l2, "load_example", json!({"name": "opt_thermal_adjoint_heatsink"}));
    let plain: Value = serde_json::from_str(&ok(&l2, "run_doe", json!({"doe_samples": 12}))).unwrap();
    assert_eq!(plain["n_evaluated"], r["n_evaluated"]);
    assert!(plain.get("checkpoint").is_none(), "{plain}");

    // Monte Carlo and the other studies accept the arguments and say that no file is written
    let l3 = Local::new();
    ok(&l3, "load_example", json!({"name": "mc_gas_blowdown_uncertainty"}));
    let mc: Value = serde_json::from_str(&ok(&l3, "run_monte_carlo", json!({"n_samples": 64, "checkpoint_every_s": 0.02}))).unwrap();
    assert!(mc["checkpoint"].as_str().is_some_and(|s| s.contains("no checkpoint file")), "{mc}");
    assert!(call(&l3, "run_monte_carlo", json!({"n_samples": 64, "checkpoint_every_s": 0.001})).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

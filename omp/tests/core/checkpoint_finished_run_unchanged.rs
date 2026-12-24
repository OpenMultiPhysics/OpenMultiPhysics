//! A run that finishes is not changed by asking for checkpoints: the saved results have no partial marker and the same
//! samples as the run without the arguments, and a call without them takes the path it always took (no checkpoint file
//! is created anywhere). Wall-clock fields differ between two runs, so the files are compared by their content.

use crate::checkpoint_support::*;
use crate::common::mcp::{call, ok};
use serde_json::json;

#[test]
fn a_finished_run_with_checkpoints_equals_one_without() {
    omp::mcp::checkpoint::lower_min_interval_for_tests();
    let dir = scratch("finished");
    let p = rc_project(20.0);

    let plain = session(&p, &dir, "plain");
    ok(&plain, "run_study", json!({}));
    let plain_file = dir.join("plain.ompr");
    ok(&plain, "save_model", json!({"path": plain_file.display().to_string(), "with_results": true}));

    let with = session(&p, &dir, "with");
    let ck = dir.join("with_ck.ompr");
    let text = ok(&with, "run_study", json!({"checkpoint_every_s": 0.1, "checkpoint_path": ck.display().to_string()}));
    assert!(!text.contains("last checkpoint"), "a finished run reports no stop checkpoint: {text}");
    let with_file = dir.join("with.ompr");
    ok(&with, "save_model", json!({"path": with_file.display().to_string(), "with_results": true}));

    let (_, a, _, _) = omp::run::load_file_full(&plain_file).unwrap();
    let (_, b, _, _) = omp::run::load_file_full(&with_file).unwrap();
    assert!(a[0].partial_info().is_none() && b[0].partial_info().is_none());
    assert!(a[0].sections.is_empty() && b[0].sections.is_empty(), "no section may be left in a finished result");
    assert_eq!(times(&a[0]), times(&b[0]));
    assert_eq!(series(&a[0], "Body", "temperature"), series(&b[0], "Body", "temperature"));
    assert_eq!(a[0].error, b[0].error);
    // the file at the path of the caller holds the complete run and no marker
    let (_, c, _, _) = omp::run::load_file_full(&ck).expect("the checkpoint path holds the finished run");
    assert!(c[0].partial_info().is_none());
    assert_eq!(series(&c[0], "Body", "temperature"), series(&a[0], "Body", "temperature"));

    // without the arguments nothing is written to the default folder for this run
    let before = std::fs::read_dir(omp::mcp::checkpoint::default_dir()).map(|d| d.count()).unwrap_or(0);
    ok(&plain, "run_study", json!({}));
    let after = std::fs::read_dir(omp::mcp::checkpoint::default_dir()).map(|d| d.count()).unwrap_or(0);
    assert_eq!(before, after);
    // the interval is checked
    let e = call(&plain, "run_study", json!({"checkpoint_every_s": 0.001})).unwrap_err();
    assert!(e.contains("at least"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

//! A long transient run in a background job writes a partial results file while it runs, and a last one when it is
//! cancelled. The model is a thermal mass cooling through a resistance (see `checkpoint_support`), run for 10^7 s of model
//! time so that it cannot finish. The file is read while the job runs: it must be partial with 0 < t_done < t_end, hold the
//! samples up to t_done, and those samples must equal a normal run of the same model at the same times (same step, so the
//! same numbers). A cancel must leave a file marked "cancelled" that reaches at least as far, and the job must name the file.

use crate::checkpoint_support::*;
use crate::common::mcp::ok;
use serde_json::json;
use std::sync::MutexGuard;

fn table_guard() -> MutexGuard<'static, ()> {
    crate::common::job_table_guard()
}

#[test]
fn a_running_job_writes_a_partial_file_and_a_cancel_writes_the_last_one() {
    let _t = table_guard();
    omp::mcp::checkpoint::lower_min_interval_for_tests();
    let dir = scratch("partial");
    let t_end = 1.0e7;
    let l = session(&rc_project(t_end), &dir, "long");
    let file = dir.join("ck.ompr");
    let reply = ok(
        &l,
        "run_study",
        json!({"background": true, "checkpoint_every_s": 0.1, "checkpoint_path": file.display().to_string()}),
    );
    let id = job_id(&reply);

    // a partial file appears while the job runs (the live preview of a case is refreshed every 0.4 s)
    let first = wait_for(60, "the first checkpoint", || partial_case(&file));
    let info = first.partial_info().expect("marker");
    assert!(info.t_done > 0.0 && info.t_done < info.t_end, "{info:?}");
    assert_eq!(info.t_end, t_end);
    assert_eq!(info.reason, "timer", "{info:?}");
    let status = ok(&l, "job_status", json!({"job": id}));
    assert!(status.contains(", running") && status.contains("checkpoint:") && status.contains("ck.ompr"), "{status}");
    // opening the file says it is partial
    let l2 = omp::mcp::tools::Local::new();
    let opened = ok(&l2, "open_model", json!({"path": file.display().to_string()}));
    assert!(opened.contains("PARTIAL") && opened.contains("timer"), "{opened}");

    // cancel: the job ends and the last file says why, and reaches at least as far
    ok(&l, "job_cancel", json!({"job": id}));
    wait_for(60, "the job to end", || (!ok(&l, "job_status", json!({"job": id})).contains(", running")).then_some(()));
    let last = partial_case(&file).expect("the final checkpoint is a partial file");
    let li = last.partial_info().unwrap();
    assert_eq!(li.reason, "cancelled", "{li:?}");
    assert!(li.t_done >= info.t_done && li.t_done < t_end, "{li:?} vs {info:?}");
    let status = ok(&l, "job_status", json!({"job": id}));
    assert!(status.contains("cancelled") && status.contains("ck.ompr"), "{status}");

    // the samples are those of a normal run at the same times (a prefix of a run that goes a little further than t_done;
    // t_done is not a multiple of the step, so a run that ends exactly there would round its last step differently)
    let reference = reference_run(&rc_project(li.t_done + 5.0), &dir, "reference");
    let (tp, tr) = (times(&last), times(&reference));
    assert!(tr.len() >= tp.len(), "the reference run is shorter than the checkpoint: {} vs {}", tr.len(), tp.len());
    assert!((tp[tp.len() - 1] - li.t_done).abs() < 1e-9, "t_done {} is not the last sample time {}", li.t_done, tp[tp.len() - 1]);
    for (a, b) in tp.iter().zip(&tr) {
        assert!((a - b).abs() < 1e-9, "times differ: {a} vs {b}");
    }
    let (sp, sr) = (series(&last, "Body", "temperature"), series(&reference, "Body", "temperature"));
    let worst = sp.iter().zip(&sr).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(worst < 1e-9, "the checkpoint samples differ from the run by {worst} K");
    let _ = std::fs::remove_dir_all(&dir);
}

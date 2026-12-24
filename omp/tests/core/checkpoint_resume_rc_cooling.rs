//! Resume of a transient run from a checkpoint. A thermal mass cools through a resistance to an ambient that ramps with
//! the time (T_amb = 300 K + 0.5 K/s t), so that a clock that restarted at zero after the seam would show at once: the
//! analytic solution is T(t) = a + b (t - tau) + (T0 - a + b tau) exp(-t / tau), tau = R C = 50 s.
//!
//! The first run is a background job that cannot finish (10^7 s of model time); it is cancelled after its first
//! checkpoint. The second run resumes from that file with a study that ends 40 s after the checkpoint. It must give the
//! stitched series (the checkpoint's samples, then the continued ones, no sample twice), equal within 1e-6 K to a run of
//! the same model that was not interrupted, and within 0.2 K (the error of the step, dt = 0.05 s) of the analytic curve,
//! at every sample on both sides of the seam. A model with a component that has a state a checkpoint does not hold (a rigid
//! body) and a model that differs from the checkpoint's are refused with the reason.

use crate::checkpoint_support::*;
use crate::common::mcp::{call, ok};
use crate::common::*;
use serde_json::json;
use std::sync::MutexGuard;

fn table_guard() -> MutexGuard<'static, ()> {
    crate::common::job_table_guard()
}

#[test]
fn a_resumed_run_equals_the_uninterrupted_one_and_the_analytic_curve() {
    let _t = table_guard();
    omp::mcp::checkpoint::lower_min_interval_for_tests();
    let dir = scratch("resume");

    // 1. a run that is interrupted
    let l = session(&rc_project(1.0e7), &dir, "first");
    let file = dir.join("ck.ompr");
    let id = job_id(&ok(
        &l,
        "run_study",
        json!({"background": true, "checkpoint_every_s": 0.1, "checkpoint_path": file.display().to_string()}),
    ));
    wait_for(60, "the first checkpoint", || partial_case(&file));
    ok(&l, "job_cancel", json!({"job": id}));
    wait_for(60, "the job to end", || (!ok(&l, "job_status", json!({"job": id})).contains(", running")).then_some(()));
    let head = partial_case(&file).expect("final checkpoint");
    let t_done = head.partial_info().unwrap().t_done;
    assert!(t_done > 0.0, "{t_done}");
    let t_final = t_done + 40.0;

    // 2. the same model, ending 40 s after the checkpoint, resumed from the file; the job id works too
    let shorter = rc_project(t_final);
    let r = session(&shorter, &dir, "resumed");
    let text = ok(&r, "run_study", json!({"resume_from": file.display().to_string()}));
    assert!(text.contains("resumed from") && !text.contains("FAILED"), "{text}");
    let out = dir.join("resumed.ompr");
    ok(&r, "save_model", json!({"path": out.display().to_string(), "with_results": true}));
    let (_, mut got, _, _) = omp::run::load_file_full(&out).unwrap();
    let got = got.remove(0);
    assert!(got.partial_info().is_none(), "the stitched result is complete");
    assert!(got.log.iter().any(|l| l.contains("resumed from") && l.contains("ck.ompr")), "{:?}", got.log);

    // the id of the job that wrote the checkpoint names it as well
    let r2 = session(&shorter, &dir, "resumed_by_job");
    let by_job = ok(&r2, "run_study", json!({"resume_from": id}));
    assert!(by_job.contains("resumed from") && !by_job.contains("FAILED"), "{by_job}");

    // 3. the same model, not interrupted
    let reference = reference_run(&shorter, &dir, "uninterrupted");
    let (tg, tr) = (times(&got), times(&reference));
    assert_eq!(tg.len(), tr.len(), "stitched series has {} samples, the uninterrupted run {}", tg.len(), tr.len());
    assert!(tg.windows(2).all(|w| w[1] > w[0]), "a sample repeats or the time goes back at the seam");
    for (a, b) in tg.iter().zip(&tr) {
        assert!((a - b).abs() < 1e-9, "{a} vs {b}");
    }
    let (sg, sr) = (series(&got, "Body", "temperature"), series(&reference, "Body", "temperature"));
    let worst = sg.iter().zip(&sr).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(worst < 1e-6, "the resumed run differs from the uninterrupted one by {worst} K");
    // and both follow the analytic curve, before and after the seam (a clock that restarted at 0 would be far off)
    let seam = tg.iter().position(|t| *t >= t_done).unwrap();
    for (i, (t, v)) in tg.iter().zip(&sg).enumerate() {
        let err = (v - analytic(*t)).abs();
        assert!(err < 0.2, "sample {i} (t = {t}, {} the seam): {v} K against {} K", if i < seam { "before" } else { "after" }, analytic(*t));
    }
    assert!(tg.last().unwrap() - t_done > 39.0, "the continued part reaches the end of the study");

    // 4. refusals
    let cur = rc_project(t_final);
    let mut with_body = cur.clone();
    with_body.add("body", [10.0, 10.0]);
    let blockers = omp::mcp::checkpoint::resume_blockers(&with_body);
    assert_eq!(blockers.len(), 1, "{blockers:?}");
    let e = omp::mcp::checkpoint::plan_resume(&with_body, &file.display().to_string(), None).err().expect("refused");
    assert!(e.contains(&blockers[0]) && e.contains("from t = 0"), "{e}");
    // a different model: an extra thermal mass
    let mut other = cur.clone();
    other.add("th_mass", [10.0, 10.0]);
    let e = omp::mcp::checkpoint::plan_resume(&other, &file.display().to_string(), None).err().expect("refused");
    assert!(e.contains("different model") && e.contains("only in the current model"), "{e}");
    // a file that is not a checkpoint of a running study
    let e = call(&r, "run_study", json!({"resume_from": out.display().to_string()})).unwrap_err();
    assert!(e.contains("no partial run"), "{e}");
    let e = call(&r, "run_study", json!({"resume_from": "j99999"})).unwrap_err();
    assert!(e.contains("no checkpoint") || e.contains("job"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

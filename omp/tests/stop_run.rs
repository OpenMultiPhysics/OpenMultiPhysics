//! The Stop button (cancel flag) ends every study kind: a transient study keeps the steps
//! computed so far, other studies end with `run::STOPPED`.

mod common;
use common::*;
use omp::run::STOPPED;
use std::sync::atomic::Ordering;

/// Runs case 0 and presses Stop at the first progress report.
fn stopped(id: &str) -> CaseResult {
    let p = demo_id(id);
    let cancel = AtomicBool::new(false);
    run_case(&p, 0, &cancel, &mut |_| cancel.store(true, Ordering::Relaxed))
}

#[test]
fn stop_run() {
    // transient: partial results, no error
    let r = stopped("pendulum");
    assert!(r.error.is_none(), "{:?}", r.error);
    assert!(r.time.len() >= 2 && r.time.len() < 20, "{} samples", r.time.len());
    assert!(r.log.iter().any(|l| l.starts_with("cancelled at")));
    // modal (between modes) and frequency response (inside the Chrono bridge sweep)
    for id in ["cantilever_modal", "harmonic_plate"] {
        let r = stopped(id);
        assert_eq!(r.error.as_deref(), Some(STOPPED), "{id}");
    }
}

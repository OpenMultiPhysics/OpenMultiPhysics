//! Runs that do not finish: an explicit integrator far above its stability limit, and a run stopped by its time limit.
//!
//! # Diverged explicit run
//! A soft cantilever (6 m, E = 100 MPa, rho = 1000 kg/m^3, 20 Euler beam elements of h = 0.3 m) falls under gravity with
//! the leapfrog rule. The explicit rule is stable only below `dt_crit = 2 / omega_max`, with `omega_max` of the order of
//! `2 c / h` for the axial wave speed `c = sqrt(E / rho) = 316 m/s` (Courant limit, Hughes, The Finite Element Method,
//! sec. 9.2): about 1 ms for this mesh. At dt = 10 ms the amplitude of the highest mode grows by a factor of order
//! `omega dt` per step, so the state is `NaN` within a few dozen steps. What the user must get:
//! - the model check warns before the run, naming the step and the stability limit, so the failure was announced;
//! - the samples before the blow-up are kept (the first samples are finite and are the free fall `g t^2 / 2` of the tip);
//! - the failure is reported, not hidden in a run that looks finished: either the case carries an error that says the
//!   state diverged, or the post-run audit fails on the non-finite values (a run whose data are `NaN` must never pass);
//! - the same model with a step well below the limit (0.1 ms) runs clean (finite, bounded, audit passes), so the failure
//!   comes from the step.
//!
//! # Time limit
//! `run_study` with `timeout_s = 1` on a model that needs far longer (the pendulum example stretched to 600 s at a step of
//! 0.1 ms, 6 million steps) must stop the run and return the partial results: the reply starts with the stopped note and
//! the case lists the samples computed so far (not zero, fewer than the full run), and the results stay available to
//! `get_results`.

use crate::common::*;
use omp::audit::AuditStatus;
use omp::mcp::tools::{Local, call_tool};
use serde_json::json;
use std::sync::Arc;

fn cantilever(integrator: Integrator, dt: f64, t_end: f64) -> Project {
    let mut p = demo_id("cantilever_modal");
    p.study.kind = StudyKind::Transient;
    p.study.integrator = integrator;
    p.study.gravity = [0.0, 0.0, -9.81];
    p.study.dt = dt;
    p.study.t_end = t_end;
    p.study.out_dt = dt;
    p
}

fn run_unchecked(p: &Project) -> CaseResult {
    run_case(p, 0, &AtomicBool::new(false), &mut |_| {})
}

#[test]
fn explicit_step_far_above_the_limit_is_announced_and_reported() {
    let p = cantilever(Integrator::Leapfrog, 0.01, 10.0);
    // the model check warns about the step before the run
    let warned: Vec<String> =
        validation_texts(&p).into_iter().filter(|t| t.contains("explicit stability limit")).collect();
    assert_eq!(warned.len(), 1, "one warning about the explicit stability limit: {warned:?}");
    assert!(
        warned[0].starts_with("warning") && warned[0].contains("dt = 0.01 s") && warned[0].contains("diverge"),
        "{}",
        warned[0]
    );

    let r = run_unchecked(&p);
    // the warning is also in the run log, before the assembly
    let at = |what: &str| r.log.iter().position(|l| l.contains(what));
    let (w, a) = (
        at("explicit stability limit").expect("warning in the log"),
        at("assembling the Chrono system").expect("assembly line"),
    );
    assert!(w < a, "the warning comes before the assembly (lines {w} and {a})");

    // the samples before the blow-up are kept: finite, and the free fall g t^2 / 2 of the tip over the first steps
    let tip = channel(&r, "Beam", "end B displacement z");
    assert_eq!(tip.len(), r.time.len());
    assert!(r.time.len() > 5, "{} samples", r.time.len());
    let finite = tip.iter().take_while(|v| v.is_finite()).count();
    assert!(finite >= 5, "only {finite} finite samples before the blow-up");
    for k in 1..4 {
        let free_fall = -0.5 * 9.81 * r.time[k].powi(2);
        assert!(
            (tip[k] - free_fall).abs() <= 0.02 * free_fall.abs(),
            "sample {k} (t = {} s): tip {} m vs the free fall {free_fall} m",
            r.time[k],
            tip[k]
        );
    }
    assert!(tip.iter().any(|v| !v.is_finite() || v.abs() > 1e6), "the run was expected to diverge at dt = 10 ms");

    // the failure must be reported as an error naming divergence (and never silently succeed)
    let err = r.error.as_deref().expect("a diverged / NaN run must populate CaseResult::error");
    assert!(err.contains("diverge"), "error must say that the state diverged: {err}");
    assert!(
        err.contains("explicit stability limit") || err.contains("dt = 0.01"),
        "error should mention the explicit step / stability limit: {err}"
    );
}

#[test]
fn explicit_step_below_the_limit_runs_clean() {
    let p = cantilever(Integrator::Leapfrog, 1e-4, 0.05);
    let r = run(&p, 0);
    let tip = channel(&r, "Beam", "end B displacement z");
    assert!(tip.iter().all(|v| v.is_finite() && v.abs() < 0.05), "tip displacement left [-0.05, 0.05] m: {tip:?}");
    let a = r.audit.as_ref().expect("audit");
    assert_eq!(a.status, AuditStatus::Pass, "{}", a.summary);
}

#[test]
fn run_study_time_limit_returns_the_partial_results() {
    let l = Local::new();
    let cancel = Arc::new(AtomicBool::new(false));
    let call = |tool: &str, args: serde_json::Value| {
        call_tool(&l, tool, &args, &cancel).unwrap_or_else(|e| panic!("{tool} {args}: {e}"))
    };
    call("load_example", json!({"name": "pendulum"}));
    call(
        "set_study",
        json!({"kind": "transient", "stepping_mode": "fixed", "t_end": 2000.0, "dt": 1e-4, "out_dt": 0.2}),
    );
    let t0 = Instant::now();
    let s = call("run_study", json!({"timeout_s": 1}));
    let wall = t0.elapsed().as_secs_f64();
    assert!(s.starts_with("stopped after the 1 s time limit"), "{s}");
    assert!(wall < 30.0, "the run took {wall} s: the time limit did not stop it");
    // "case [0] '...' (...): ok in 1.00 s wall; N samples, t = 0 ... T s": a partial result, not an error
    let line = s.lines().find(|l| l.starts_with("case [0]")).unwrap_or_else(|| panic!("case line in: {s}"));
    assert!(line.contains(": ok in"), "{line}");
    let samples: usize = line
        .split(" samples")
        .next()
        .and_then(|h| h.rsplit(' ').next())
        .and_then(|n| n.parse().ok())
        .unwrap_or_else(|| panic!("sample count in: {line}"));
    assert!(samples >= 3 && samples < 10001, "{samples} samples of a 10001-sample run: {line}");
    // the partial results are in the session
    let got = call("get_results", json!({"query": "Rod", "samples": 2}));
    assert!(got.contains("Rod |"), "{got}");
}

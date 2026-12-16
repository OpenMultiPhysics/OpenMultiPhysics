//! Transient cases running at the same time (the application's and `omp-cli`'s `run_cases`) give the same channels as
//! the same cases run one after the other.
//!
//! The three cases of the spring-mass example (spring stiffness as case parameter) are each run alone with `run_case`
//! and then together through `run_cases`; every channel must agree to 1e-9 of its range (nothing in a case depends on
//! the others: own Chrono system, shared state only behind locks, the assembly lock serializing the model
//! construction). The log of the first case starts with the plan (after its wall-clock stamp), once per run.
//! The plan itself is checked by `case_plan_follows_cores_threads_and_limit` and `case_plan_spreads_cfd_cases_over_devices`.

use crate::common::*;
use omp::run::{RunMsg, run_cases};

/// The text of a log line without its leading time stamp (`[HH:MM:SS.mmm] text`, or `[HH:MM:SS.mmm +  12.34 s] text` for
/// the lines of a running case).
fn without_stamp(line: &str) -> &str {
    match line.strip_prefix('[').and_then(|l| l.split_once("] ")) {
        Some((_, text)) => text,
        None => line,
    }
}

#[test]
fn parallel_cases_match_serial_cases() {
    let p = demo_id("spring_mass_cases");
    let cases: Vec<usize> = (0..p.cases.cases.len()).filter(|i| p.cases.cases[*i].active).collect();
    assert!(cases.len() >= 3, "the example has three cases");
    let serial: Vec<CaseResult> = cases.iter().map(|c| run(&p, *c)).collect();

    let cancel = AtomicBool::new(false);
    let (tx, rx) = std::sync::mpsc::channel();
    let mut done: Vec<CaseResult> = vec![];
    let mut plan_lines = vec![];
    std::thread::scope(|s| {
        let (p, cases, cancel) = (&p, &cases, &cancel);
        s.spawn(move || run_cases(p, cases, cancel, &tx, false));
        for m in rx {
            match m {
                RunMsg::Done(r) => done.push(*r),
                RunMsg::Log { line, .. } if without_stamp(&line).starts_with(&format!("{} cases, ", cases.len())) => {
                    plan_lines.push(line)
                }
                _ => {}
            }
        }
    });
    assert_eq!(plan_lines.len(), 1, "the plan is logged once per run: {plan_lines:?}");
    done.sort_by_key(|r| r.case);
    assert_eq!(done.len(), serial.len());
    for (a, b) in serial.iter().zip(&done) {
        assert!(b.error.is_none(), "{:?}", b.error);
        assert_eq!(a.case, b.case);
        assert_eq!(a.time.len(), b.time.len(), "case {}", a.case);
        assert_eq!(a.channels.len(), b.channels.len(), "case {}", a.case);
        for (k, ch) in a.channels.iter().enumerate() {
            if ch.comp == "Solver" && (ch.name.contains("wall time") || ch.name.contains("real-time factor")) {
                continue;
            }
            let range = a.data[k].iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1e-12);
            for (i, (x, y)) in a.data[k].iter().zip(&b.data[k]).enumerate() {
                assert!(
                    (x - y).abs() <= 1e-9 * range,
                    "case {} {}:{} sample {i}: {x:e} serial, {y:e} parallel",
                    a.case,
                    ch.comp,
                    ch.name
                );
            }
        }
    }
}

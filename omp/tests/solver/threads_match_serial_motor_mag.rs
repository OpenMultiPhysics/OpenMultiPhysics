//! The thread count does not change the results: a case that runs alone (all cores for its OpenMP team and its
//! parallel co-simulation waves) and the same case run at the same time as one copy per core (one OpenMP thread and a
//! one-core share each, so every wave runs its tasks one after the other) give bit-identical channels, for a machine
//! drive on a shaft with a power converter and for a winding on a magnetic circuit.
//!
//! Reference: the model itself run with the other thread count. The model's equations do not depend on the schedule, and
//! every task of a step writes its own state, so the order of the floating-point operations of each channel is the
//! same however the tasks are spread over threads: the results must be equal to the last bit, not to a tolerance
//! (a difference of one unit in the last place already shows a shared accumulator or a data race). Only the wall-clock
//! channels of the solver (wall time per step, real-time factor) differ and are skipped.
//!
//! The drive is the PMSM field-oriented-control example (machine, inverter, current and speed loops, flywheel on a Chrono
//! shaft); the winding model is the saturable C-core with an air gap (winding, reluctance network, plunger). The run is a few
//! hundred steps. With a single core there is nothing to compare and the test returns early.

use crate::common::*;
use omp::model::Case;
use omp::run::{RunMsg, run_cases};

fn threads_match_serial(id: &str) {
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(64);
    if cores < 2 {
        println!("skipped: one core, no thread counts to compare");
        return;
    }
    let mut p = demo_id(id);
    p.study.threads = 0;
    // alone: all cores
    let alone = run(&p, 0);
    // `cores` copies at the same time: one thread each
    p.cases.cases = (0..cores).map(|i| Case { name: format!("copy {i}"), active: true }).collect();
    p.cases.params.clear();
    let cases: Vec<usize> = (0..cores).collect();
    let cancel = AtomicBool::new(false);
    let (tx, rx) = std::sync::mpsc::channel();
    let mut plan = String::new();
    let mut done: Vec<CaseResult> = vec![];
    std::thread::scope(|s| {
        let (p, cases, cancel) = (&p, &cases, &cancel);
        s.spawn(move || run_cases(p, cases, cancel, &tx, false));
        for m in rx {
            match m {
                RunMsg::Done(r) => done.push(*r),
                RunMsg::Log { line, .. } if line.contains(" at a time") => plan = line,
                _ => {}
            }
        }
    });
    assert!(plan.contains(&format!("{cores} cases, {cores} at a time")), "every copy runs at the same time: {plan}");
    done.sort_by_key(|r| r.case);
    assert_eq!(done.len(), cores);
    for r in &done {
        assert!(r.error.is_none(), "{id} copy {}: {:?}", r.case, r.error);
        assert_eq!(r.time.len(), alone.time.len(), "{id} copy {}", r.case);
        assert_eq!(r.channels.len(), alone.channels.len(), "{id} copy {}", r.case);
        for (k, ch) in alone.channels.iter().enumerate() {
            if ch.comp == "Solver" && (ch.name.contains("wall time") || ch.name.contains("real-time factor")) {
                continue;
            }
            for (i, (a, b)) in alone.data[k].iter().zip(&r.data[k]).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{id} copy {} {}:{} sample {i}: {a:e} alone, {b:e} with one thread",
                    r.case,
                    ch.comp,
                    ch.name
                );
            }
        }
    }
}

#[test]
fn threads_match_serial_machine_drive() {
    threads_match_serial("el_pmsm_foc");
}

#[test]
fn threads_match_serial_winding_magnetic_circuit() {
    threads_match_serial("mag_c_core_reluctance");
}

//! Transient cases running at the same time (the application's and `omp-cli`'s `run_cases`) give the same
//! channels as the same cases run one after the other, and the plan that decides how many run at once follows
//! the cores, the study's thread count, the user limit and the OpenCL devices of a model with CFD domains.
//!
//! * Parallel against serial: the three cases of the spring-mass example (spring stiffness as case
//!   parameter), each run alone with `run_case` and then together through `run_cases`; every channel must
//!   agree to 1e-9 of its range (nothing in a case depends on the others: own Chrono system, shared state
//!   only behind locks, the assembly lock serializing the model construction).
//! * The log of the first case starts with the plan, once per run.
//! * `CasePlan`: workers and threads per case for a model without CFD (8 cores: 3 cases get 2 threads each; the
//!   user limit 1 gives one worker and the study's own thread count); a CFD model runs its cases one after
//!   the other with no or one device, and at the same time with two (as many as the devices hold lattices:
//!   huge devices hold all, tiny ones one each); a domain that names its device keeps the old behaviour.

mod common;
use common::*;
use omp::run::{CasePlan, RunMsg, run_cases};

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
                RunMsg::Log { line, .. } if line.starts_with(&format!("{} cases, ", cases.len())) => plan_lines.push(line),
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
            let range = a.data[k].iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1e-12);
            for (i, (x, y)) in a.data[k].iter().zip(&b.data[k]).enumerate() {
                assert!((x - y).abs() <= 1e-9 * range, "case {} {}:{} sample {i}: {x:e} serial, {y:e} parallel", a.case, ch.comp, ch.name);
            }
        }
    }
}

#[test]
fn case_plan_follows_cores_threads_and_limit() {
    let mut p = demo_id("spring_mass_cases");
    p.study.threads = 0;
    let plan = CasePlan::new(&p, 3, 8, None);
    assert_eq!((plan.workers, plan.threads), (3, Some(2)));
    assert_eq!(plan.thread_budget(), 2);
    let plan = CasePlan::new(&p, 20, 8, None);
    assert_eq!((plan.workers, plan.threads), (8, Some(1)));
    // the user limit; a case that runs alone keeps all cores
    let plan = CasePlan::new(&p, 3, 8, Some(1));
    assert_eq!((plan.workers, plan.threads), (1, None));
    assert_eq!(plan.thread_budget(), 8);
    // a fixed thread count of the study: cores / threads cases at a time, no change of the count
    p.study.threads = 4;
    let plan = CasePlan::new(&p, 5, 8, None);
    assert_eq!((plan.workers, plan.threads), (2, None));
}

#[test]
fn case_plan_spreads_cfd_cases_over_devices() {
    let p = demo_id("cfd_cylinder_2d");
    // no device list or one device: one case after the other, as before
    for devices in [vec![], vec![(0, 16384u64)]] {
        let plan = CasePlan::with_devices(&p, 4, 8, None, &devices);
        assert_eq!(plan.workers, 1, "{devices:?}");
        assert!(plan.cfd_serial && plan.devices.is_empty());
    }
    // two big devices hold the lattices of all cases at once
    let plan = CasePlan::with_devices(&p, 4, 8, None, &[(0, 16384), (1, 16384)]);
    assert_eq!(plan.workers, 4);
    assert_eq!(plan.devices.iter().map(|d| d.0).collect::<Vec<_>>(), vec![0, 1]);
    assert!(!plan.cfd_serial);
    // devices that hold one lattice each: two cases at a time
    let plan = CasePlan::with_devices(&p, 4, 8, None, &[(0, 1), (1, 1)]);
    assert_eq!(plan.workers, 2);
    // the user limit stays in charge
    let plan = CasePlan::with_devices(&p, 4, 8, Some(1), &[(0, 16384), (1, 16384)]);
    assert_eq!(plan.workers, 1);
    assert!(plan.devices.is_empty(), "a case that runs alone keeps the helper's choice of the fastest device");
    // a domain that names its device: nothing to spread
    let mut named = p.clone();
    for c in named.components.iter_mut().filter(|c| c.kind == "cfd_domain") {
        c.params.insert("device".into(), Value::Int(0));
    }
    let plan = CasePlan::with_devices(&named, 4, 8, None, &[(0, 16384), (1, 16384)]);
    assert_eq!(plan.workers, 1);
    assert!(plan.cfd_serial);
}

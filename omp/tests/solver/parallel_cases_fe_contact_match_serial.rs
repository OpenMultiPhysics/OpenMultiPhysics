//! Cases run at the same time (`run_cases`, as the application and `omp-cli` do) give the same channels as the same
//! cases run one after the other, for a finite-element static solve and for a smooth-contact transient (the spring-mass
//! example of `parallel_cases_match_serial_cases` covers a plain multibody run).
//!
//! Each model has four cases; every channel of every case must agree to 1e-9 of its range (nothing in a case depends on
//! the others: own Chrono system, shared state only behind locks). Shared engine state (mesh and solver caches, contact
//! materials, collision settings) is the likely way for a case to leak into another, so the tests also check each
//! case against physics that does not depend on the other cases:
//! - FE static: an Euler cantilever (L = 1 m, 10 mm square section, tip load 0.1 N) with Young's modulus E = 70, 110, 200,
//!   300 GPa as the case parameter. The tip deflection of a linear beam is `P L^3 / (3 E I)`, so `u E` is the same in
//!   every case. Tolerance 1e-4 of the mean (the load is far inside the linear range: `(u / L)^2` is below 1e-6).
//! - Contact: a sphere (r = 0.1 m, 4.19 kg) is dropped 5 cm onto a floor of restitution 1 (smooth contact, Hertz) with the
//!   ball's restitution e = 0.2, 0.4, 0.6, 0.8 as the case parameter. The rebound speed after the first impact must rise
//!   with e (a case that reads another case's value would break the order) and stay below the impact speed
//!   `sqrt(2 g h) = 0.99 m/s`.

use crate::common::*;
use omp::model::{Case, CaseParam, ContactMethod};
use omp::run::{RunMsg, run_cases};

/// Sets `cases` as four cases of the parameter `name` with the given values.
fn four_cases(p: &mut Project, name: &str, values: [f64; 4]) {
    p.cases.cases = (0..4).map(|i| Case { name: format!("{name} {}", values[i]), active: true }).collect();
    p.cases.params =
        vec![CaseParam { name: name.into(), unit: String::new(), description: String::new(), values: values.to_vec() }];
}

/// Runs the four cases of `p` one after the other and together, and compares every channel.
fn parallel_equals_serial(p: &Project) -> Vec<CaseResult> {
    let cases: Vec<usize> = (0..p.cases.cases.len()).collect();
    let serial: Vec<CaseResult> = cases.iter().map(|c| run(p, *c)).collect();
    let cancel = AtomicBool::new(false);
    let (tx, rx) = std::sync::mpsc::channel();
    let mut done: Vec<CaseResult> = vec![];
    std::thread::scope(|s| {
        let (cases, cancel) = (&cases, &cancel);
        s.spawn(move || run_cases(p, cases, cancel, &tx, false));
        for m in rx {
            if let RunMsg::Done(r) = m {
                done.push(*r);
            }
        }
    });
    done.sort_by_key(|r| r.case);
    assert_eq!(done.len(), serial.len(), "every case finishes");
    for (a, b) in serial.iter().zip(&done) {
        assert!(b.error.is_none(), "case {}: {:?}", b.case, b.error);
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
    done
}

#[test]
fn parallel_fe_static_cases_match_serial() {
    let mut p = beam_cantilever("Euler beam", 1.0, 0.01, 2e11, 0.1, 0.1);
    let young = [70e9, 110e9, 200e9, 300e9];
    p.components
        .iter_mut()
        .find(|c| c.name == "Beam")
        .expect("beam")
        .params
        .insert("E".into(), Value::Param("E".into()));
    four_cases(&mut p, "E", young);
    let done = parallel_equals_serial(&p);
    // u E is the same in every case: P L^3 / (3 I)
    let ue: Vec<f64> = done.iter().zip(young).map(|(r, e)| -last(r, "Beam", "end B displacement z") * e).collect();
    let mean = ue.iter().sum::<f64>() / ue.len() as f64;
    let exact = 0.1 * 1.0f64.powi(3) / (3.0 * 0.01f64.powi(4) / 12.0);
    assert!(rel(mean, exact) < 0.01, "tip deflection times E: {mean} vs P L^3 / (3 I) = {exact}");
    for (i, v) in ue.iter().enumerate() {
        assert!(rel(*v, mean) < 1e-4, "case {i}: u E = {v} vs the mean {mean} (all cases: {ue:?})");
    }
}

#[test]
fn parallel_smc_contact_cases_match_serial() {
    let (r, h) = (0.1, 0.05);
    let mut bld = B::new("restitution cases", "");
    bld.add("floor", "Floor", 0.0, 0.0, &[("restitution", n(1.0)), ("friction", n(0.0))]);
    let ball = bld.add(
        "body",
        "Ball",
        100.0,
        0.0,
        &[
            ("density", n(1000.0)),
            ("pos", v3(0.0, 0.0, r + h)),
            ("collide", b(true)),
            ("restitution", Value::Param("e".into())),
            ("friction", n(0.0)),
        ],
    );
    bld.set_geom(ball, sphere_asset("Ball", [0.0; 3], r));
    let mut p = bld.p;
    p.study.gravity = [0.0, 0.0, -9.81];
    p.study.contact_method = ContactMethod::Smc;
    p.study.t_end = 0.4;
    p.study.dt = 1e-4;
    p.study.out_dt = 1e-3;
    four_cases(&mut p, "e", [0.2, 0.4, 0.6, 0.8]);
    let done = parallel_equals_serial(&p);
    // rebound speed (largest upward speed after the impact at 0.1 s) rises with e and stays below the impact speed
    let v_impact = (2.0 * 9.81 * h).sqrt();
    let rebound: Vec<f64> =
        done.iter().map(|r| channel(r, "Ball", "velocity z").iter().cloned().fold(f64::MIN, f64::max)).collect();
    assert!(rebound.windows(2).all(|w| w[1] > w[0]), "rebound speeds must rise with e: {rebound:?}");
    assert!(
        rebound.iter().all(|v| *v > 0.0 && *v < v_impact),
        "rebound speeds {rebound:?} vs the impact speed {v_impact}"
    );
}

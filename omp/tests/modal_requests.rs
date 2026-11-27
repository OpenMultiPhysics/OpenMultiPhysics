//! Modal studies of larger models (40 or more degrees of freedom) return the requested number of
//! modes, up to what the model has, damped or not, including stiff models with a rigid-body mode.
//! Reference: a chain of M equal shafts and torsion springs with stiffness-proportional damping.

mod common;
use common::*;
use std::f64::consts::PI;

const J: f64 = 0.1;

fn chain(m: usize, k: f64, c: f64, grounded: bool) -> Project {
    let mut bld = B::new("shaft chain", "");
    let mut prev = grounded.then(|| bld.add("shaft_ground", "Fix", 0.0, 0.0, &[]));
    for i in 0..m {
        let disc = bld.add("shaft", &format!("D{i}"), 100.0 * i as f32, 0.0, &[("inertia", n(J))]);
        if let Some(p) = prev {
            let s = bld.add("torsion_spring", &format!("T{i}"), 100.0 * i as f32, 100.0, &[("k", n(k)), ("c", n(c))]);
            bld.con(s, "A", disc, "shaft");
            bld.con(s, "B", p, "shaft");
        }
        prev = Some(disc);
    }
    let mut p = bld.p;
    p.study.kind = StudyKind::Modal;
    p
}

/// Runs `ask` modes and compares the `expect` returned ones with mode j of the chain.
fn check(m: usize, k: f64, c: f64, grounded: bool, damped: bool, ask: usize, expect: usize) {
    let mut p = chain(m, k, c, grounded);
    p.study.damped_modal = damped;
    p.study.n_modes = ask;
    let r = run(&p, 0);
    assert_eq!(r.modes.len(), expect, "{m} shafts, damped {damped}, asked {ask}");
    for (j, mode) in r.modes.iter().enumerate() {
        let angle = if grounded { (2 * j + 1) as f64 / (2 * (2 * m + 1)) as f64 } else { j as f64 / (2 * m) as f64 };
        let w = 2.0 * (k / J).sqrt() * (PI * angle).sin();
        if w == 0.0 {
            assert!(mode.freq < 1e-3, "rigid mode at {} Hz", mode.freq);
            continue;
        }
        assert!(rel(mode.freq, w / (2.0 * PI)) < 1e-4, "mode {j} (damped {damped}, asked {ask}): {} Hz", mode.freq);
        if damped {
            assert!((mode.damping - c * w / (2.0 * k)).abs() < 1e-4, "mode {j}: damping ratio {}", mode.damping);
        }
    }
}

#[test]
fn modal_requests() {
    for damped in [false, true] {
        for (ask, expect) in [(5, 5), (38, 38), (44, 44), (45, 45), (500, 45)] {
            check(45, 1000.0, 0.5, true, damped, ask, expect);
        }
        // few modes of a large model (iterative solvers), without and with a rigid-body mode
        check(150, 1000.0, 0.5, true, damped, 5, 5);
        check(150, 1e8, 100.0, false, damped, 4, 4);
    }
}

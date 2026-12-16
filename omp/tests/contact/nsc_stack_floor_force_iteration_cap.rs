//! Non-smooth (NSC) contact: the floor force under a tower of ten cubes converges to the total weight as the
//! iteration cap of the complementarity solver rises.
//!
//! Ten cubes of 0.2 m (density 1000 kg/m^3, 8 kg each, friction 0.3) stand on top of each other on a floor and rest under
//! gravity 9.81 m/s^2. At rest the floor carries the total weight, `W = 10 * 8 * 9.81 = 784.8 N`, whatever the contact
//! solver does inside the step: a solve that has converged returns the force that holds the tower in place (Newton's
//! second law with zero acceleration, the contact forces being the Lagrange multipliers of the non-penetration
//! constraints). The iterative projected SOR solver passes the weight up through nine interfaces at a few iterations per
//! interface, so a low cap leaves the force of the lower interfaces unconverged and the floor force jitters about `W`
//! from step to step. Raising the cap must remove that residual.
//!
//! The metric is the largest deviation of the floor force from `W` over the settled samples (t > 0.5 s, 250 steps), as a
//! fraction of `W`, for the caps 25, 50, 100, 200 and 600 iterations per step (the base budget with contacts is 600; the
//! study parameter lowers it). Criteria:
//! - the deviation does not rise when the cap rises (25 % slack: between the unconverged caps the jitter of the iterates changes by tens of percent),
//! - the lowest cap is at least 100 times worse than the highest (the test sees the unconverged state),
//! - at 600 iterations the deviation is below 1e-3,
//! - the time-averaged floor force stays within 2 % of `W` at every cap: the solver error is a fluctuation, not a net
//!   impulse, so the tower neither sinks nor rises on average. The tolerance covers the drift of the tower's momentum
//!   over the window.

use crate::common::*;
use omp::model::{ContactMethod, LinearSolver, MulticoreMode};

const BOXES: usize = 10;
const SIDE: f64 = 0.2;
const MASS: f64 = 1000.0 * SIDE * SIDE * SIDE;
const G: f64 = 9.81;

fn tower(max_iters: i32) -> Project {
    let mut bld = B::new("tower", "");
    let fl = bld.add("floor", "Floor", 0.0, 0.0, &[("friction", n(0.3)), ("restitution", n(0.0))]);
    bld.set_geom(fl, box_asset("Floor", [0.0, 0.0, -0.1], [40.0, 40.0, 0.2], [0.0; 3]));
    for i in 0..BOXES {
        let name = format!("Box{}", i + 1);
        let bx = bld.add(
            "body",
            &name,
            200.0 + 100.0 * i as f32,
            0.0,
            &[
                ("density", n(1000.0)),
                ("pos", v3(0.0, 0.0, 0.5 * SIDE + SIDE * i as f64)),
                ("collide", b(true)),
                ("friction", n(0.3)),
                ("restitution", n(0.0)),
            ],
        );
        bld.set_geom(bx, box_asset(&name, [0.0; 3], [SIDE, SIDE, SIDE], [0.0; 3]));
    }
    let mut p = bld.p;
    p.study.gravity = [0.0, 0.0, -G];
    p.study.contact_method = ContactMethod::Nsc;
    p.study.solver = Some(LinearSolver::Psor);
    p.study.multicore = MulticoreMode::Off;
    p.study.max_iters = max_iters;
    p.study.collision_envelope = 0.005;
    p.study.collision_margin = 0.002;
    p.study.t_end = 1.0;
    p.study.dt = 2e-3;
    p.study.out_dt = 2e-3;
    p
}

#[test]
fn nsc_stack_floor_force_iteration_cap() {
    let weight = BOXES as f64 * MASS * G;
    let caps = [25, 50, 100, 200, 600];
    let mut dev = vec![];
    for cap in caps {
        let r = run(&tower(cap), 0);
        let fz = channel(&r, "Floor", "contact force z");
        // the floor force is the force on the floor: downward, so negative
        let settled: Vec<f64> = r.time.iter().zip(&fz).filter(|(t, _)| **t > 0.5).map(|(_, f)| -*f).collect();
        let worst = settled.iter().map(|f| (f - weight).abs() / weight).fold(0.0, f64::max);
        let mean = settled.iter().sum::<f64>() / settled.len() as f64;
        println!("cap {cap}: largest deviation {worst:.3e} of the weight {weight:.1} N, mean {mean:.3} N");
        assert!(rel(mean, weight) < 0.02, "cap {cap}: mean floor force {mean} N vs the weight {weight} N");
        dev.push(worst);
    }
    for k in 1..dev.len() {
        assert!(
            dev[k] <= dev[k - 1] * 1.25,
            "the deviation rises from {:.3e} (cap {}) to {:.3e} (cap {})",
            dev[k - 1],
            caps[k - 1],
            dev[k],
            caps[k]
        );
    }
    let last = dev[dev.len() - 1];
    assert!(last < 1e-3, "cap {}: deviation {last:.3e} of the weight", caps[caps.len() - 1]);
    assert!(
        dev[0] > 100.0 * last,
        "cap {}: deviation {:.3e} is not clearly above the converged {last:.3e}",
        caps[0],
        dev[0]
    );
}

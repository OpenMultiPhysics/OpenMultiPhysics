//! Solver diagnostics channels of the Energy Monitor: Newton iterations per step of an implicit time
//! stepper (>= 1 once the run has stepped, within the iteration limit), iterations / residual of an
//! iterative solver (0 for a direct solver), wall time per step and real-time factor, and the summary
//! lines of the run log.

use crate::common::*;
use omp::model::LinearSolver;

fn pendulum(integrator: Integrator, solver: Option<LinearSolver>) -> Project {
    let mut bld = B::new("pendulum diagnostics", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let link = bld.add("body", "Link", 150.0, 0.0, &[("density", n(500.0)), ("pos", v3(0.25, 0.0, 0.0))]);
    bld.set_geom(link, box_asset("Link", [0.0; 3], [0.5, 0.05, 0.05], [0.0; 3]));
    let j = bld.add(
        "revolute",
        "Hinge",
        75.0,
        100.0,
        &[("loc_mode", ch("Absolute")), ("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))],
    );
    bld.con(j, "A", link, "frame");
    bld.con(j, "B", gnd, "frame");
    bld.add("energy_probe", "Energy", 300.0, 100.0, &[]);
    let mut p = bld.p;
    p.study.t_end = 0.5;
    p.study.dt = 1e-3;
    p.study.out_dt = 1e-3;
    p.study.integrator = integrator;
    p.study.solver = solver;
    p
}

#[test]
fn solver_diagnostics() {
    // implicit Euler (Newton iterations) with the direct solver
    let r = run(&pendulum(Integrator::EulerImplicit, None), 0);
    let newton = channel(&r, "Energy", "Newton iterations per step");
    assert!(newton.len() > 100);
    assert!(newton[1..].iter().all(|v| *v >= 1.0 && *v <= 20.0), "Newton iterations {:?}", &newton[1..6]);
    assert!(newton.iter().cloned().fold(0.0, f64::max) >= 1.0);
    // direct solver: no iterative solver iterations
    assert!(channel(&r, "Energy", "linear solver iterations").iter().all(|v| *v == 0.0));
    // wall time and real-time factor are measured
    let wall = channel(&r, "Energy", "wall time per step");
    assert!(wall[1..].iter().all(|v| *v > 0.0), "wall time per step {:?}", &wall[1..4]);
    let rtf = channel(&r, "Energy", "real-time factor (wall time / simulated time)");
    assert!(rtf[1..].iter().all(|v| *v > 0.0));
    // wall time / (step 1e-3 s) = real-time factor
    let k = wall.len() / 2;
    assert!(rel(rtf[k], wall[k] / 1e-3) < 1e-6, "rtf {} vs wall/dt {}", rtf[k], wall[k] / 1e-3);
    // run log summary
    let log = r.log.join("\n");
    assert!(log.contains("Newton iterations per step mean"), "log:\n{log}");
    assert!(log.contains("mean real-time factor"), "log:\n{log}");

    // iterative variational-inequality solver: iterations counted, residual reported
    let r = run(&pendulum(Integrator::EulerImplicitLinearized, Some(LinearSolver::Psor)), 0);
    let iters = channel(&r, "Energy", "linear solver iterations");
    let mean = iters[1..].iter().sum::<f64>() / (iters.len() - 1) as f64;
    assert!(mean >= 1.0 && iters.iter().cloned().fold(0.0, f64::max) <= 600.0, "PSOR iterations per step: mean {mean}");
    assert!(channel(&r, "Energy", "linear solver residual").iter().all(|v| v.is_finite() && *v >= 0.0));
    assert!(r.log.join("\n").contains("solver iterations per step mean"), "log:\n{}", r.log.join("\n"));
}

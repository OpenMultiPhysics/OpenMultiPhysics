//! Constraint drift of HHT-alpha and Newmark on four constrained mechanisms: double pendulum, spherical-revolute
//! crank, Cardan joint and SCARA robot.
//!
//! Reference: a rigid joint holds its constraint exactly, so the position-level violation is zero in exact
//! arithmetic. A DAE integrator holds it to the solver tolerance; drift above 1e-5 (m or rad) on mechanisms of about
//! 1 m size would show up as visible joint separation. Measured peaks at the example step of 1 ms: 1e-10 (double
//! pendulum), 1.6e-9 (crank), 1.3e-6 (Cardan joint with Newmark, the largest) and 1e-11 (SCARA robot). The bound is
//! 1e-5, a factor of 8 above the largest. Runs are cut to 1 s. Run time: eight short runs.

use crate::common::*;

#[test]
fn hht_and_newmark_hold_the_constraints() {
    for id in ["double_pendulum", "rev_sph", "ujoint", "robot_scara"] {
        for integrator in [Integrator::Hht, Integrator::Newmark] {
            let mut p = demo_id(id);
            p.study.integrator = integrator;
            p.study.t_end = p.study.t_end.min(1.0);
            p.study.out_dt = p.study.out_dt.min(0.01);
            let r = run(&p, 0);
            assert_run_finite(&format!("{id}/{integrator:?}"), &r);
            let v = channel(&r, "Solver", "max. constraint violation");
            let peak = v.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            assert!(peak < 1e-5, "{id}/{integrator:?}: constraint violation peaks at {peak:.3e}");
        }
    }
}

//! Constraint violation of a joint (norm of ChLinkBase::GetConstraintViolation) of a pendulum released
//! horizontally. The default integrator (linearized implicit Euler: one linear solve per step, velocity-level
//! constraint) does not resolve the centripetal acceleration inside a step, so the hinge point drifts off
//! its circle by about ½·a·dt² = ½·ω²·r·dt² per step: the worst violation scales as dt² and peaks at the
//! bottom of the swing, where ω is largest (ω² from energy conservation: ω² = m·g·L / I_end). Checked: the
//! worst violation is between ¼ and 1 times ½·ω_max²·L·dt² (L = 1 m the rod length; the measured value is
//! ½ of it, i.e. r = L/2), doubling dt multiplies it by 4 (3.5 to 4.5), the per-joint channel equals the
//! system-wide maximum, and the Newton integrator HHT keeps the hinge closed to round-off.

use crate::common::*;

const L: f64 = 1.0;
const T: f64 = 0.05;
const G: f64 = 9.81;

fn pendulum(integrator: Integrator, dt: f64) -> Project {
    let mut bld = B::new("pendulum violation", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let link = bld.add("body", "Link", 150.0, 0.0, &[("density", n(500.0)), ("pos", v3(0.5 * L, 0.0, 0.0))]);
    bld.set_geom(link, box_asset("Link", [0.0; 3], [L, T, T], [0.0; 3]));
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
    p.study.t_end = 2.0;
    p.study.dt = dt;
    p.study.out_dt = 2e-3;
    p.study.integrator = integrator;
    p
}

#[test]
fn joint_constraint_violation() {
    // peak angular speed from energy: m·g·(L/2) = ½·I·ω², I = m·(L² + T²)/12 + m·(L/2)² about the hinge
    let i_per_m = (L * L + T * T) / 12.0 + 0.25 * L * L;
    let omega2 = G * L / i_per_m;
    let mut worst = vec![];
    for dt in [1e-3, 2e-3] {
        let r = run(&pendulum(Integrator::EulerImplicitLinearized, dt), 0);
        let joint = channel(&r, "Hinge", "constraint violation");
        let all = channel(&r, "Energy", "max. constraint violation (all links)");
        // the only link of the model: the system maximum is the joint's value
        for (a, b) in joint.iter().zip(&all) {
            assert!((a - b).abs() <= 1e-12 + 1e-9 * a.abs(), "joint {a} vs system {b}");
        }
        // the pendulum swung through the bottom with the speed expected from energy conservation
        let w = channel(&r, "Link", "angular speed |ω|").iter().cloned().fold(0.0, f64::max);
        assert!(rel(w * w, omega2) < 0.03, "peak ω² {} vs m·g·L/I = {omega2}", w * w);
        let v = joint.iter().cloned().fold(0.0, f64::max);
        let bound = 0.5 * omega2 * L * dt * dt;
        assert!(v <= bound && v >= 0.25 * bound, "dt {dt}: worst violation {v} m vs ½·ω²·L·dt² = {bound} m");
        worst.push(v);
    }
    // second order in dt
    let ratio = worst[1] / worst[0];
    assert!(ratio > 3.5 && ratio < 4.5, "doubling dt: violation ×{ratio} (expected ×4): {worst:?}");

    // HHT solves the constraints with Newton iterations: closed to round-off
    let r = run(&pendulum(Integrator::Hht, 1e-3), 0);
    let hht = channel(&r, "Hinge", "constraint violation").iter().cloned().fold(0.0, f64::max);
    assert!(hht < 1e-9, "HHT hinge violation {hht} m");
}

//! Force component application point on a translating rigid body:
//! 1. Default (`local = false`, `point_local = false`, `point_space_fixed = false`): `point` is
//!    specified in world coordinates at t = 0 and attached to that material point on the body so
//!    that a translating body driven by a global-direction force through its center of mass does
//!    not accumulate a spurious (-Delta x) x F torque.
//!    Check: 1 kg cube starting at (1, 0, 0) m with vx = 2 m/s, vertical global force Fz = 10 N at
//!    point = (1, 0, 0) m in zero gravity reaches z = 0.5 * (Fz / m) * t^2 = 5.0 m at t = 1 s with
//!    zero angular velocity (|omega| < 1e-6 rad/s).
//! 2. Explicit `point_space_fixed = true`: the application point stays frozen at (1, 0, 0) in world
//!    space, producing the Eulerian moment (p0 - x(t)) x F = (0, +vx * t * Fz, 0) about Y, so
//!    omega_y(t) = (vx * Fz / Iy) * t^2 / 2.

use crate::common::*;

fn run_translating_body(space_fixed: bool) -> CaseResult {
    let mut bld = B::new("translating force", "");
    let body = bld.add(
        "body",
        "Cube",
        200.0,
        100.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(1.0)),
            ("inertia", v3(1.0, 1.0, 1.0)),
            ("pos", v3(1.0, 0.0, 0.0)),
            ("vel", v3(2.0, 0.0, 0.0)),
        ],
    );
    bld.set_geom(body, box_asset("Cube", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let mut f_params = vec![
        ("type", ch("Force")),
        ("dir", v3(0.0, 0.0, 10.0)),
        ("point", v3(1.0, 0.0, 0.0)),
        ("fn", f(FnSpec::Const { v: 1.0 })),
    ];
    if space_fixed {
        f_params.push(("point_space_fixed", b(true)));
    }
    let ld = bld.add("force", "Lift", 400.0, 100.0, &f_params);
    bld.con(ld, "to", body, "frame");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.1;
    p.study.integrator = Integrator::Hht;
    run(&p, 0)
}

#[test]
fn force_point_moves_with_translating_body_by_default() {
    let r = run_translating_body(false);
    let x = last(&r, "Cube", "position x");
    let z = last(&r, "Cube", "position z");
    let wx = last(&r, "Cube", "angular velocity x");
    let wy = last(&r, "Cube", "angular velocity y");
    let wz = last(&r, "Cube", "angular velocity z");
    assert!(rel(x, 3.0) < 1e-3, "x(1 s) = {x} m vs 3.0 m");
    assert!(rel(z, 5.0) < 1e-3, "z(1 s) = {z} m vs 5.0 m");
    assert!(
        wx.abs() < 1e-6 && wy.abs() < 1e-6 && wz.abs() < 1e-6,
        "spurious rotation under body-attached global force: omega = ({wx}, {wy}, {wz}) rad/s"
    );
}

#[test]
fn force_point_space_fixed_opt_in_applies_eulerian_torque() {
    let r = run_translating_body(true);
    let wy = last(&r, "Cube", "angular velocity y");
    // tau_y(t) = ((1,0,0) - (1 + 2t, 0, z)) x (0,0,10) = (0, +20 t, 0) => omega_y(1) = 10 rad/s
    assert!(rel(wy, 10.0) < 2e-2, "space-fixed omega_y(1 s) = {wy} rad/s vs 10.0 rad/s");
}

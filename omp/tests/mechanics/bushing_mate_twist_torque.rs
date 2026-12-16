//! A bushing of type "Mate" (ChLoadBodyBodyBushingMate) reports its torque: a block on the bushing loaded by a moment
//! T about the vertical axis twists by T/k_rz and the bushing torque channel shows T (it used to read zero for the
//! mate type, because the torque was read through the wrong class).
//!
//! 8 kg block (0.2 m cube of 1000 kg/m³) on a bushing with k_z = 1e4 N/m and k_rz = 100 N·m/rad, static solution with a
//! 5 N·m moment about Z and gravity. The bushing frame stays aligned with the ground, so in its local frame the force
//! is m·g = 78.48 N along z (carried against gravity) and the torque T = 5 N·m. The twist is T/k_rz = 0.05 rad =
//! 2.865°. Tolerance 1 %: the static solution is linear in these loads (the run gave T = 5.00000 N·m).

use crate::common::*;

#[test]
fn bushing_mate_twist_torque() {
    let (side, rho, g, kz, krz, t) = (0.2f64, 1000.0f64, 9.81f64, 1e4f64, 100.0f64, 5.0f64);
    let m = rho * side.powi(3);
    let mut bld = B::new("mate bushing", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let blk = bld.add("body", "Block", 100.0, 0.0, &[("pos", v3(0.0, 0.0, 1.0))]);
    bld.set_geom(blk, box_asset("Block", [0.0; 3], [side, side, side], [0.0; 3]));
    let bu = bld.add(
        "bushing",
        "Mount",
        50.0,
        0.0,
        &[
            ("pos", v3(0.0, 0.0, 1.0)),
            ("type", ch("Mate (6 DOF, ChLinkMate-style)")),
            ("kt", v3(1e6, 1e6, kz)),
            ("kr", v3(1e4, 1e4, krz)),
            ("ct", v3(10.0, 10.0, 10.0)),
            ("cr", v3(1.0, 1.0, 1.0)),
        ],
    );
    let mo = bld.add("force", "Twist", 150.0, 0.0, &[("type", ch("Moment")), ("dir", v3(0.0, 0.0, t))]);
    bld.con(bu, "A", blk, "frame");
    bld.con(bu, "B", gnd, "frame");
    bld.con(mo, "to", blk, "frame");
    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    p.study.gravity = [0.0, 0.0, -g];
    let r = run(&p, 0);
    let tz = last(&r, "Mount", "bushing Tz (local)");
    let fz = last(&r, "Mount", "bushing Fz (local)");
    let yaw = last(&r, "Block", "orientation yaw (Z)").to_radians();
    assert!(rel(yaw, t / krz) < 1e-2, "twist {yaw} rad vs {}", t / krz);
    assert!(rel(tz.abs(), t) < 1e-2, "bushing torque {tz} N·m vs {t}");
    assert!(rel(fz.abs(), m * g) < 1e-2, "bushing force {fz} N vs weight {}", m * g);
}

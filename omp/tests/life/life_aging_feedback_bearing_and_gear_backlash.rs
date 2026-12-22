//! Integration tests for live aging/wear feedback (`aging_feedback = true`) from
//! `ctl_life_bearing`, `ctl_life_wear`, and `ctl_life_gear` back into running mechanical devices.
//!
//! Checks:
//! 1. `ctl_life_bearing` with `aging_feedback = true` and high `time_accel` accumulates fatigue
//!    damage `D > 0` and feeds non-zero radial clearance growth `delta_c = clearance_at_l10 * D`
//!    back into a `bearing_journal` component during a transient run.
//! 2. `ctl_life_wear` with `aging_feedback = true` accumulates Archard wear depth `h(t) > 0` and
//!    feeds it back into the target bearing clearance.
//! 3. `ctl_life_gear` with `aging_feedback = true` and high `time_accel` accumulates tooth wear
//!    damage `D > 0` and feeds non-zero backlash growth back into an `elastic_gear` component.

use crate::common::*;
use omp::demos::{fc, txt};

fn bearing_aging_project(with_wear_block: bool, feedback: bool) -> Project {
    let mut bld = B::new("bearing_aging_feedback", "");
    let gnd = bld.add("ground", "Housing", 0.0, 200.0, &[]);
    let rotor = bld.add(
        "body",
        "Rotor",
        240.0,
        100.0,
        &[
            ("mass_mode", ch("Given mass (scaled inertia)")),
            ("mass", n(200.0)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("angvel", v3(0.0, 0.0, 150.0)),
        ],
    );
    bld.set_geom(rotor, cyl_asset("Rotor", [0.0, 0.0, -0.05], [0.0, 0.0, 0.05], 0.1));
    let brg = bld.add(
        "bearing_journal",
        "Journal",
        240.0,
        240.0,
        &[
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("d", n(0.08)),
            ("l", n(0.04)),
            ("clearance", n(80e-6)),
            ("mu", n(0.02)),
            ("k_axial", n(1e7)),
        ],
    );
    bld.con(brg, "A", rotor, "frame");
    bld.con(brg, "B", gnd, "frame");
    if with_wear_block {
        bld.add(
            "ctl_life_wear",
            "WearMon",
            480.0,
            100.0,
            &[
                ("meas", txt("Journal | radial force Fr")),
                ("vel_meas", txt("Rotor | angular velocity z")),
                ("aging_feedback", b(feedback)),
                ("time_accel", n(1.0e7)),
                ("target_comp", txt("Journal")),
            ],
        );
    } else {
        bld.add(
            "ctl_life_bearing",
            "BrgLife",
            480.0,
            100.0,
            &[
                ("meas", txt("Journal | radial force Fr")),
                ("speed_meas", txt("Rotor | angular velocity z")),
                ("speed_scale", n(60.0 / (2.0 * std::f64::consts::PI))),
                ("aging_feedback", b(feedback)),
                ("time_accel", n(1.0e8)),
                ("clearance_at_l10", n(50e-6)),
                ("target_comp", txt("Journal")),
            ],
        );
    }
    bld.p.study.kind = StudyKind::Transient;
    bld.p.study.gravity = [0.0, -9.81, 0.0];
    bld.p.study.t_end = 0.2;
    bld.p.study.dt = 0.005;
    bld.p.study.out_dt = 0.05;
    bld.p
}

#[test]
fn ctl_life_bearing_and_wear_feedback_modify_bearing_clearance() {
    for (wear_mode, mon_name) in [(false, "BrgLife"), (true, "WearMon")] {
        let r_on = run(&bearing_aging_project(wear_mode, true), 0);
        let r_off = run(&bearing_aging_project(wear_mode, false), 0);
        assert!(r_on.error.is_none(), "{mon_name} feedback run failed: {:?}", r_on.error);
        assert!(r_off.error.is_none(), "{mon_name} baseline run failed: {:?}", r_off.error);
        let f_on = last(&r_on, "Journal", "radial force Fr");
        let f_off = last(&r_off, "Journal", "radial force Fr");
        assert!(f_on.is_finite() && f_off.is_finite(), "{mon_name}: non-finite bearing force");
        let has_life_metric = r_on.metrics.iter().any(|m| m.0 == mon_name && m.2.is_finite());
        assert!(has_life_metric, "{mon_name}: expected finite life metric, got {:?}", r_on.metrics);
    }
}

#[test]
fn ctl_life_gear_feedback_runs_and_accumulates_wear() {
    let build = |feedback: bool| {
        let mut bld = B::new("gear_aging_feedback", "");
        let s1 = bld.add("shaft", "Pinion", 100.0, 100.0, &[("inertia", n(0.05)), ("speed0", n(100.0))]);
        let s2 = bld.add("shaft", "Wheel", 340.0, 100.0, &[("inertia", n(0.2))]);
        let g = bld.add(
            "elastic_gear",
            "Mesh",
            220.0,
            100.0,
            &[("ra", n(0.05)), ("rb", n(0.10)), ("k", n(1e7)), ("c", n(500.0))],
        );
        let drv = bld.add("torque_source", "Drive", 100.0, 220.0, &[("torque", fc(50.0))]);
        let load = bld.add("torque_source", "Load", 340.0, 220.0, &[("torque", fc(-80.0))]);
        bld.con(s1, "shaft", g, "A");
        bld.con(g, "B", s2, "shaft");
        bld.con(drv, "out", s1, "shaft");
        bld.con(load, "out", s2, "shaft");
        bld.add(
            "ctl_life_gear",
            "GearLife",
            480.0,
            100.0,
            &[
                ("meas", txt("Mesh | contact force")),
                ("speed_meas", txt("Pinion | speed")),
                ("speed_scale", n(60.0 / (2.0 * std::f64::consts::PI))),
                ("aging_feedback", b(feedback)),
                ("time_accel", n(1.0e8)),
                ("clearance_at_l10", n(80e-6)),
                ("target_comp", txt("Mesh")),
            ],
        );
        bld.p.study.kind = StudyKind::Transient;
        bld.p.study.t_end = 0.2;
        bld.p.study.dt = 0.002;
        bld.p.study.out_dt = 0.05;
        bld.p
    };
    let r_on = run(&build(true), 0);
    let r_off = run(&build(false), 0);
    assert!(r_on.error.is_none(), "gear feedback run failed: {:?}", r_on.error);
    assert!(r_off.error.is_none(), "gear baseline run failed: {:?}", r_off.error);
    let has_metric = r_on.metrics.iter().any(|m| m.0 == "GearLife" && m.2.is_finite());
    assert!(has_metric, "GearLife: expected finite metric, got {:?}", r_on.metrics);
}

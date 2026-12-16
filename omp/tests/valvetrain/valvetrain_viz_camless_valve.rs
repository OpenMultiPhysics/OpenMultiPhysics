//! A camless valve (electro-hydraulic actuator, no cam) is drawn with an actuator piston on its stem and no cam: its
//! `Visual::Valvetrain` has no cam and no parts, and the frames still carry the valve lift (cam angle and cam lift are 0).
//!
//! Model: the camless actuator of `valvetrain_camless_actuator_force` (supply open from 20 deg to 340 deg of the 720 deg
//! cycle at 300 rpm, 15 mm² piston, 120 bar supply, valve of 60 g on a 100 N / 30 N/mm spring): the valve settles at
//! (172.5 − 100) N / 30 N/mm = 2.4167 mm at 170 ms. Tolerances: the frame value equals the channel to 1e-9; the drawn
//! piston rod (the tube of the actuator tone) is lowered by the lift between the rest frame and the frame at 170 ms.

use crate::common::*;
use omp::assemble::Visual;
use omp::valvetrain::viz::{Tone, V_ANGLE, V_CAM_LIFT, V_VALVE_LIFT};

#[test]
fn camless_valve_frames_drive_the_actuator_drawing() {
    let (area, f0, k) = (15e-6, 100.0, 30.0e3);
    let mut b = B::new("camless valve visual", "");
    let valve = b.add(
        "vt_valve",
        "Valve",
        0.0,
        0.0,
        &[("mass", n(60.0)), ("diameter", n(30.0)), ("k_seat", n(5e5)), ("seat_zeta", n(0.4))],
    );
    let spring = b.add(
        "vt_spring",
        "Spring",
        0.0,
        200.0,
        &[("preload", n(f0)), ("rate", n(k * 1e-3)), ("damping", n(25.0)), ("mass", n(30.0))],
    );
    let act = b.add(
        "vt_actuator",
        "Actuator",
        200.0,
        0.0,
        &[
            ("t_on", n(20.0)),
            ("t_off", n(340.0)),
            ("period", n(720.0)),
            ("speed_drive", ch("Speed function")),
            ("rpm", f(FnSpec::Const { v: 300.0 })),
            ("angle0", n(0.0)),
            ("area", n(area * 1e6)),
            ("v0", n(2.0)),
            ("p_supply", n(120.0)),
            ("p_return", n(5.0)),
        ],
    );
    b.con(spring, "valve", valve, "spring");
    b.con(act, "valve", valve, "actuator");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.2;
    s.dt = 1e-4;
    s.out_dt = 1e-3;
    let r = run(&b.p, 0);

    let Some(Visual::Valvetrain { viz, .. }) = r.visuals.iter().find(|v| matches!(v, Visual::Valvetrain { .. })) else {
        panic!("no valvetrain visual")
    };
    assert!(viz.cam.is_none(), "no cam");
    assert!(viz.parts.is_empty(), "no followers");
    assert_eq!(viz.n_values, 3, "angle, cam lift and valve lift only");
    assert!((viz.head_d - 0.030).abs() < 1e-12);

    let lift = channel(&r, "Valve", "lift");
    let i = (0..r.time.len())
        .min_by(|&a, &b| (r.time[a] - 0.17).abs().partial_cmp(&(r.time[b] - 0.17).abs()).unwrap())
        .unwrap();
    let sc = &r.frames[i].scalars;
    assert_eq!(sc.len(), 3);
    assert!((sc[V_VALVE_LIFT] - lift[i]).abs() < 1e-9, "frame value {} vs channel {}", sc[V_VALVE_LIFT], lift[i]);
    let lift_eq_mm = ((120.0 - 5.0) * 1e5 * area - f0) / k * 1e3;
    assert!(
        rel(sc[V_VALVE_LIFT], lift_eq_mm) < 5e-3,
        "settled lift {} mm vs force balance {lift_eq_mm:.4} mm",
        sc[V_VALVE_LIFT]
    );
    assert_eq!((sc[V_ANGLE], sc[V_CAM_LIFT]), (0.0, 0.0), "no cam: its values are 0");

    let rod =
        |vals: &[f64]| viz.draw(vals).tubes.iter().find(|t| t.0 == Tone::Arm).map(|t| t.2[2]).expect("actuator rod");
    let dz = rod(&r.frames[0].scalars) - rod(sc);
    assert!(
        (dz - (sc[V_VALVE_LIFT] - r.frames[0].scalars[V_VALVE_LIFT]) * 1e-3).abs() < 1e-9,
        "the rod is lowered by the lift: {dz} m"
    );
}

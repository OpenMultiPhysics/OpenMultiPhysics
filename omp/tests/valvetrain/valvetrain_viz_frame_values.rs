//! The animation frames of a valvetrain run carry the values the 3D viewer draws the valve from, and they are the
//! result channels of the same step: in every recorded frame `Snapshot::scalars` holds the cam angle [deg], the cam
//! lift [mm], the valve lift [mm] and the lifts [mm] of the lifter and rocker, equal to the channels `Cam:angle`,
//! `Cam:lift`, `Valve:lift`, `Lifter:lift` and `Rocker:lift` at that sample. Drawing a frame moves the valve by its lift
//! (the stem end is at L − lift, the valve spring is compressed by the lift) and turns the cam.
//!
//! Model: the rocker-ratio model (polydyne cam of 6.5 mm lift, roller lifter, rocker 25 / 40 mm, valve of 113 g on a
//! 340 N / 52 N/mm spring) with the camshaft at 600 rpm from 90 deg: the lobe (118 deg to 242 deg of the cam) opens at
//! t = 7.8 ms and peaks (1.6 × 6.5 = 10.4 mm) at t = 25 ms; the run lasts 40 ms. The cam turns 3.6 deg per ms.
//! Tolerances: the values equal the channels to 1e-9 (same arrays); the drawn stem end and spring length follow the lift
//! to 1e-9 m; the cam nose marker turns by the cam angle between two frames to 1e-3 rad.

use crate::common::*;
use omp::assemble::Visual;
use omp::valvetrain::viz::{Tone, V_ANGLE, V_CAM_LIFT, V_VALVE_LIFT};

fn model() -> Project {
    let k = 2.0e6;
    let mut b = B::new("valvetrain frames", "");
    let cam = b.add(
        "vt_cam",
        "Cam",
        0.0,
        0.0,
        &[
            ("profile", ch("Polydyne (high speed)")),
            ("lift", n(6.5)),
            ("nose", n(180.0)),
            ("dur_open", n(62.0)),
            ("dur_close", n(62.0)),
            ("ramp_h", n(0.20)),
            ("ramp_dur", n(18.0)),
            ("nose_k", n(4.0)),
            ("base_r", n(18.0)),
            ("speed_drive", ch("Speed function")),
            ("rpm", f(FnSpec::Const { v: 600.0 })),
            ("angle0", n(90.0)),
        ],
    );
    let lifter = b.add(
        "vt_tappet",
        "Lifter",
        200.0,
        0.0,
        &[
            ("mass", n(75.0)),
            ("k_in", n(k)),
            ("zeta", n(0.05)),
            ("lash", n(0.0)),
            ("return_force", n(0.0)),
            ("face", ch("Roller")),
            ("r_roller", n(11.0)),
        ],
    );
    let rocker = b.add(
        "vt_rocker",
        "Rocker",
        400.0,
        0.0,
        &[
            ("l_in", n(25.0)),
            ("l_out", n(40.0)),
            ("inertia", n(77.0)),
            ("k_in", n(k)),
            ("k_arm", n(k)),
            ("zeta", n(0.02)),
            ("lash", n(0.0)),
            ("return_force", n(0.0)),
        ],
    );
    let valve = b.add(
        "vt_valve",
        "Valve",
        600.0,
        0.0,
        &[
            ("mass", n(113.0)),
            ("k_tip", n(k)),
            ("zeta", n(0.05)),
            ("tip_lash", n(0.0)),
            ("k_seat", n(5.0e5)),
            ("seat_zeta", n(0.4)),
        ],
    );
    let spring = b.add(
        "vt_spring",
        "Spring",
        600.0,
        200.0,
        &[("preload", n(340.0)), ("rate", n(52.0)), ("damping", n(2.5)), ("mass", n(30.0))],
    );
    b.con(cam, "follower", lifter, "in");
    b.con(lifter, "out", rocker, "in");
    b.con(rocker, "out", valve, "in");
    b.con(spring, "valve", valve, "spring");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.04;
    s.dt = 5e-5;
    s.out_dt = 1e-3;
    b.p
}

#[test]
fn frames_carry_the_channel_values_the_viewer_draws() {
    let r = run(&model(), 0);
    assert_eq!(r.frames.len(), r.time.len(), "one frame per output sample");
    let Some(Visual::Valvetrain { viz, .. }) = r.visuals.iter().find(|v| matches!(v, Visual::Valvetrain { .. })) else {
        panic!("no valvetrain visual in the result")
    };
    assert_eq!((viz.n_values, viz.slot), (5, 0));
    let chans = [
        channel(&r, "Cam", "angle"),
        channel(&r, "Cam", "lift"),
        channel(&r, "Valve", "lift"),
        channel(&r, "Lifter", "lift"),
        channel(&r, "Rocker", "lift"),
    ];
    let last = r.frames.len() - 1;
    for k in [0, 5, 10, 20, 25, 30, last] {
        let sc = &r.frames[k].scalars;
        assert_eq!(sc.len(), 5, "frame {k} (t = {} s)", r.time[k]);
        for (i, ch) in chans.iter().enumerate() {
            assert!((sc[i] - ch[k]).abs() < 1e-9, "frame {k}, value {i}: {} vs channel {}", sc[i], ch[k]);
        }
    }
    // the valve actually opens during the run (10.4 mm at the peak of the lobe) and the cam turns 3.6 deg per ms
    let peak = r.frames.iter().map(|f| f.scalars[V_VALVE_LIFT]).fold(0.0, f64::max);
    assert!((peak - 10.4).abs() < 0.1, "peak valve lift in the frames {peak} mm");
    let turn = (r.frames[11].scalars[V_ANGLE] - r.frames[10].scalars[V_ANGLE]).rem_euclid(360.0);
    assert!((turn - 3.6).abs() < 0.05, "cam turned {turn} deg per ms");
    let cam_peak = r.frames.iter().map(|f| f.scalars[V_CAM_LIFT]).fold(0.0, f64::max);
    assert!((cam_peak - 6.5).abs() < 0.05, "peak cam lift in the frames {cam_peak} mm");
}

#[test]
fn drawn_valve_spring_and_cam_follow_the_frame_values() {
    let r = run(&model(), 0);
    let Some(Visual::Valvetrain { viz, .. }) = r.visuals.iter().find(|v| matches!(v, Visual::Valvetrain { .. })) else {
        panic!("no valvetrain visual in the result")
    };
    let (rest, open) = (
        0,
        r.frames
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.scalars[V_VALVE_LIFT].total_cmp(&b.1.scalars[V_VALVE_LIFT]))
            .unwrap()
            .0,
    );
    let lift = r.frames[open].scalars[V_VALVE_LIFT] * 1e-3;
    assert!(lift > 0.009, "valve lift at the peak frame {lift} m");
    let (d0, d1) = (viz.draw(&r.frames[rest].scalars), viz.draw(&r.frames[open].scalars));
    let stem = |d: &omp::valvetrain::viz::Draw| d.tubes.iter().find(|t| t.0 == Tone::Valve).map(|t| t.2[2]).unwrap();
    let l0 = r.frames[rest].scalars[V_VALVE_LIFT] * 1e-3;
    assert!(((stem(&d0) - stem(&d1)) - (lift - l0)).abs() < 1e-9, "the stem end is lowered by the lift");
    let span = |d: &omp::valvetrain::viz::Draw| {
        let pts = &d.lines.iter().find(|l| l.0 == Tone::Spring).expect("spring").1;
        let (lo, hi) = pts.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, p| (a.0.min(p[2]), a.1.max(p[2])));
        hi - lo
    };
    assert!(((span(&d0) - span(&d1)) - (lift - l0)).abs() < 1e-9, "the spring is compressed by the lift");
    // the cam nose marker turns with the cam angle (counter-clockwise in the x–z plane, as the cam angle grows)
    let nose = |d: &omp::valvetrain::viz::Draw| {
        let m = &d.lines.iter().find(|l| l.0 == Tone::Mark).expect("nose marker").1;
        (m[1][2] - m[0][2]).atan2(m[1][0] - m[0][0])
    };
    let (a0, a1) = (r.frames[10].scalars[V_ANGLE], r.frames[20].scalars[V_ANGLE]);
    let turned = (nose(&viz.draw(&r.frames[20].scalars)) - nose(&viz.draw(&r.frames[10].scalars))
        + 3.0 * std::f64::consts::PI)
        .rem_euclid(std::f64::consts::TAU)
        - std::f64::consts::PI;
    assert!(
        (turned - (a1 - a0).to_radians()).abs() < 1e-3,
        "nose turned {turned} rad vs cam angle change {} rad",
        (a1 - a0).to_radians()
    );
}

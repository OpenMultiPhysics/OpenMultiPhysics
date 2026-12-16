//! A valve of a valvetrain is drawn in the 3D viewer from a `Visual::Valvetrain` (the `vt_*` parts are not Chrono
//! bodies) and the per-frame values in `Snapshot::scalars`. Specification of the assembler, checked by assembling a
//! small model (polydyne cam of 6.5 mm lift on an 18 mm base circle, roller lifter of 11 mm, pushrod, rocker 25 / 40 mm,
//! valve with the default 36 mm head on one spring):
//! * one `Visual::Valvetrain` per `vt_valve`, with the cam profile (720 samples over one revolution, peak 6.5 mm), the
//!   roller face, the chain lifter, pushrod, rocker in the order of the wiring, the rocker arm lengths in metres and
//!   the head diameter and spring count of the valve;
//! * the values of a frame are laid out as cam angle, cam lift, valve lift, then the lifts of the parts that have a
//!   result channel of their own (lifter, rocker; the passive pushrod has none): 5 values, read from the same step as
//!   the result channels;
//! * the initial snapshot already carries them, and drawing them at rest puts the head on the seat;
//! * the visual and the snapshot survive JSON, and a snapshot saved before `scalars` existed still loads (empty).

use crate::common::*;
use omp::assemble::{Visual, assemble};
use omp::run::{Snapshot, snapshot};
use omp::valvetrain::viz::{Face, N_BASE, N_SAMPLES, PartKind, Tone, Viz};
use std::sync::Arc;

fn model() -> Project {
    let k = 2.0e6;
    let mut b = B::new("valvetrain visual", "");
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
            ("rpm", f(FnSpec::Const { v: 60.0 })),
            ("angle0", n(90.0)),
        ],
    );
    let lifter = b.add(
        "vt_tappet",
        "Lifter",
        200.0,
        0.0,
        &[("mass", n(75.0)), ("k_in", n(k)), ("zeta", n(0.05)), ("face", ch("Roller")), ("r_roller", n(11.0))],
    );
    let rod = b.add("vt_pushrod", "Rod", 300.0, 0.0, &[]);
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
        ],
    );
    let valve = b.add(
        "vt_valve",
        "Valve",
        600.0,
        0.0,
        &[("mass", n(113.0)), ("k_tip", n(k)), ("zeta", n(0.05)), ("k_seat", n(5.0e5)), ("seat_zeta", n(0.4))],
    );
    let spring = b.add(
        "vt_spring",
        "Spring",
        600.0,
        200.0,
        &[("preload", n(340.0)), ("rate", n(52.0)), ("damping", n(2.5)), ("mass", n(30.0))],
    );
    b.con(cam, "follower", lifter, "in");
    b.con(lifter, "out", rod, "in");
    b.con(rod, "out", rocker, "in");
    b.con(rocker, "out", valve, "in");
    b.con(spring, "valve", valve, "spring");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.01;
    s.dt = 1e-4;
    s.out_dt = 1e-3;
    b.p
}

fn viz_of(visuals: &[Visual]) -> Arc<Viz> {
    let all: Vec<&Arc<Viz>> =
        visuals.iter().filter_map(|v| if let Visual::Valvetrain { viz, .. } = v { Some(viz) } else { None }).collect();
    assert_eq!(all.len(), 1, "one visual for the one valve");
    all[0].clone()
}

#[test]
fn valve_visual_carries_the_cam_the_chain_and_the_valve() {
    let built = assemble(&model(), 0).expect("assembly");
    let Some(Visual::Valvetrain { name, .. }) = built.visuals.iter().find(|v| matches!(v, Visual::Valvetrain { .. }))
    else {
        panic!("no valvetrain visual")
    };
    assert_eq!(name, "Valve");
    let viz = viz_of(&built.visuals);
    let cam = viz.cam.as_ref().expect("cam");
    assert_eq!(cam.name, "Cam");
    assert_eq!(cam.lift.len(), N_SAMPLES);
    assert_eq!(cam.slope.len(), N_SAMPLES);
    assert!((cam.base_r - 0.018).abs() < 1e-12, "base radius {} m", cam.base_r);
    assert_eq!(cam.face, Face::Roller);
    assert!((cam.face_r - 0.011).abs() < 1e-12, "roller radius {} m", cam.face_r);
    let peak = cam.lift.iter().cloned().fold(0.0f32, f32::max) as f64;
    assert!((peak - 6.5e-3).abs() < 5e-5, "peak lift {peak} m");
    let kinds: Vec<PartKind> = viz.parts.iter().map(|p| p.kind).collect();
    assert_eq!(kinds, vec![PartKind::Tappet, PartKind::Pushrod, PartKind::Rocker]);
    let rocker = &viz.parts[2];
    assert!(
        (rocker.dims[0] - 0.025).abs() < 1e-12 && (rocker.dims[1] - 0.040).abs() < 1e-12,
        "rocker arms {:?} m",
        rocker.dims
    );
    // lifted parts get a value after the three base values; the pushrod follows its neighbours
    assert_eq!((viz.parts[0].lift, viz.parts[1].lift, viz.parts[2].lift), (Some(N_BASE), None, Some(N_BASE + 1)));
    assert_eq!((viz.n_values, viz.slot, viz.springs), (5, 0, 1));
    assert!((viz.head_d - 0.036).abs() < 1e-12, "default head diameter {} m", viz.head_d);
    // the bounds cover the stroke: the head at the nominal lift is below the seat plane
    assert!(viz.lo[2] < -0.005 && viz.hi[2] > viz.stem_len(), "bounds {:?} {:?}", viz.lo, viz.hi);
}

#[test]
fn initial_snapshot_carries_the_values_and_draws_the_valve_at_rest() {
    let mut built = assemble(&model(), 0).expect("assembly");
    let viz = viz_of(&built.visuals);
    let snap = snapshot(&mut built, 0.0);
    assert_eq!(snap.scalars.len(), viz.n_values, "one value per drawn quantity: {:?}", snap.scalars);
    assert!(snap.scalars.iter().all(|v| v.is_finite()));
    // valve lift at the start is 0 up to the compression of the seat (below a micrometre): the cam is on its base circle
    // at the start angle of 90 deg
    assert!(snap.scalars[2].abs() < 0.01, "valve lift {} mm", snap.scalars[2]);
    let d = viz.draw(&snap.scalars);
    let head_z = d
        .tris
        .iter()
        .filter(|t| t.0 == Tone::Valve)
        .flat_map(|t| t.1.iter().map(|p| p[2]))
        .fold(f64::INFINITY, f64::min);
    assert!(head_z.abs() < 2e-5, "head face at z = {head_z} m, on the seat plane");
}

#[test]
fn visual_and_snapshot_survive_json_and_old_snapshots_load() {
    let built = assemble(&model(), 0).expect("assembly");
    let viz = viz_of(&built.visuals);
    let v = Visual::Valvetrain { comp: 5, name: "Valve".into(), viz: viz.clone() };
    let j = serde_json::to_string(&v).unwrap();
    let Visual::Valvetrain { comp, viz: back, .. } = serde_json::from_str::<Visual>(&j).expect("round trip") else {
        panic!("not a valvetrain visual")
    };
    assert_eq!(comp, 5);
    assert_eq!((back.n_values, back.parts.len()), (viz.n_values, viz.parts.len()));
    assert_eq!(back.cam.as_ref().map(|c| c.lift.len()), Some(N_SAMPLES));

    let snap = Snapshot { t: 0.25, scalars: vec![90.0, 0.0, 0.0, 0.0, 0.0], ..Default::default() };
    let s = serde_json::to_string(&snap).unwrap();
    assert!(s.contains("scalars"));
    assert_eq!(serde_json::from_str::<Snapshot>(&s).unwrap().scalars, snap.scalars);
    // a frame saved before the field existed (and any frame without valvetrain values) has no `scalars`
    let old = r#"{"t":0.5,"bodies":[],"nodes":[],"mp":[],"field":[],"stress":[]}"#;
    let old: Snapshot = serde_json::from_str(old).expect("old snapshot");
    assert!(old.scalars.is_empty());
    assert_eq!(old.t, 0.5);
    assert!(!serde_json::to_string(&old).unwrap().contains("scalars"), "empty values are not written");
}

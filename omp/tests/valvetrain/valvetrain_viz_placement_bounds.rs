//! Placement and bounds of the valvetrain drawing. A `vt_valve` has the display attributes `pos` (seat centre [m]), `axis`
//! (stem direction) and `roll` [deg] (turn about the axis); `Visual::Valvetrain` carries them as an origin and a quaternion
//! that `Viz::draw` applies to the whole drawing. Specification of the assembler, checked by assembling small models:
//! * with the default placement valves are lined up along the camshaft axis, side by side at the spacing max(2.6 head
//!   diameters, 4 cam widths): a camless valve of 30 mm head sits 0.078 m after the previous one; a valve with a position
//!   is placed at it, whatever the others do;
//! * the stem of a valve with axis (1, 0, 0) is drawn along +x, from the given position;
//! * the bounds of the visual cover the drawing in every pose of the stroke: cam at its peak lift (6.5 mm), lifter and
//!   rocker at their largest lifts (the cam lift through the ratios of the chain: 6.5 mm at the rocker input) and the
//!   valve at its nominal lift (about 10.4 mm), at any cam angle;
//! * a camless valve, whose lift is not known when the model is assembled, gets a stroke of a quarter of its head
//!   diameter in the bounds (7.5 mm below the seat for 30 mm).

use crate::common::*;
use omp::assemble::{Visual, assemble};
use omp::valvetrain::viz::{Tone, Viz};
use std::sync::Arc;

fn rocker_model(extra: &[(&'static str, Value)]) -> Project {
    let k = 2.0e6;
    let mut b = B::new("valvetrain placement", "");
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
        ],
    );
    let lifter = b.add(
        "vt_tappet",
        "Lifter",
        200.0,
        0.0,
        &[("mass", n(75.0)), ("k_in", n(k)), ("zeta", n(0.05)), ("face", ch("Roller")), ("r_roller", n(11.0))],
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
        ],
    );
    let mut attrs: Vec<(&'static str, Value)> =
        vec![("mass", n(113.0)), ("k_tip", n(k)), ("zeta", n(0.05)), ("k_seat", n(5.0e5)), ("seat_zeta", n(0.4))];
    attrs.extend(extra.iter().cloned());
    let valve = b.add("vt_valve", "Valve", 600.0, 0.0, &attrs);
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
    s.t_end = 0.01;
    s.dt = 1e-4;
    s.out_dt = 1e-3;
    b.p
}

/// Camless valves "V0", "V1", ... with a 30 mm head, the attributes of valve k given by `extra[k]`.
fn camless_model(extra: &[Vec<(&'static str, Value)>]) -> Project {
    let mut b = B::new("camless placement", "");
    for (i, ex) in extra.iter().enumerate() {
        let y = 300.0 * i as f32;
        let mut attrs: Vec<(&'static str, Value)> =
            vec![("mass", n(60.0)), ("diameter", n(30.0)), ("k_seat", n(5e5)), ("seat_zeta", n(0.4))];
        attrs.extend(ex.iter().cloned());
        let valve = b.add("vt_valve", &format!("V{i}"), 0.0, y, &attrs);
        let spring = b.add(
            "vt_spring",
            &format!("S{i}"),
            0.0,
            y + 200.0,
            &[("preload", n(100.0)), ("rate", n(30.0)), ("damping", n(25.0)), ("mass", n(30.0))],
        );
        let act = b.add(
            "vt_actuator",
            &format!("A{i}"),
            200.0,
            y,
            &[("speed_drive", ch("Speed function")), ("rpm", f(FnSpec::Const { v: 300.0 })), ("angle0", n(0.0))],
        );
        b.con(spring, "valve", valve, "spring");
        b.con(act, "valve", valve, "actuator");
    }
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.01;
    s.dt = 1e-4;
    s.out_dt = 1e-3;
    b.p
}

fn vizs(p: &Project) -> Vec<(String, Arc<Viz>)> {
    let built = assemble(p, 0).expect("assembly");
    built
        .visuals
        .iter()
        .filter_map(
            |v| if let Visual::Valvetrain { name, viz, .. } = v { Some((name.clone(), viz.clone())) } else { None },
        )
        .collect()
}

fn dir(v: &Viz, tone: Tone) -> [f64; 3] {
    let d = v.draw(&vec![0.0; v.n_values]);
    let t = d.tubes.iter().find(|t| t.0 == tone).expect("tube");
    let e = [t.2[0] - t.1[0], t.2[1] - t.1[1], t.2[2] - t.1[2]];
    let l = (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt();
    [e[0] / l, e[1] / l, e[2] / l]
}

#[test]
fn valves_without_a_position_line_up_and_a_given_position_is_kept() {
    let p = camless_model(&[vec![], vec![], vec![("pos", v3(1.0, 2.0, 3.0))]]);
    let v = vizs(&p);
    assert_eq!(v.iter().map(|x| x.0.as_str()).collect::<Vec<_>>(), ["V0", "V1", "V2"]);
    assert_eq!(v[0].1.origin, [0.0, 0.0, 0.0]);
    assert!(
        (v[1].1.origin[1] - 2.6 * 0.030).abs() < 1e-12 && v[1].1.origin[0] == 0.0,
        "second valve at {:?}",
        v[1].1.origin
    );
    assert_eq!(v[2].1.origin, [1.0, 2.0, 3.0], "a given position is used as it is");
    assert_eq!(v[2].1.quat, [1.0, 0.0, 0.0, 0.0], "default orientation");
}

#[test]
fn axis_and_roll_orient_the_drawing_about_the_given_position() {
    let p = rocker_model(&[("pos", v3(0.5, 0.2, 0.1)), ("axis", v3(1.0, 0.0, 0.0))]);
    let v = vizs(&p);
    let viz = &v[0].1;
    assert_eq!(viz.origin, [0.5, 0.2, 0.1]);
    let d = dir(viz, Tone::Valve);
    assert!((d[0] - 1.0).abs() < 1e-9 && d[1].abs() < 1e-9 && d[2].abs() < 1e-9, "stem direction {d:?}");
    // the seat ring is centred on the position
    let d = viz.draw(&vec![0.0; viz.n_values]);
    let ring = &d.lines.iter().find(|l| l.0 == Tone::Fixed).unwrap().1;
    let mid = |k: usize| {
        let (lo, hi) = ring.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, p| (a.0.min(p[k]), a.1.max(p[k])));
        0.5 * (lo + hi)
    };
    assert!(
        (mid(0) - 0.5).abs() < 1e-9 && (mid(1) - 0.2).abs() < 1e-9 && (mid(2) - 0.1).abs() < 1e-9,
        "seat centre ({}, {}, {})",
        mid(0),
        mid(1),
        mid(2)
    );

    // roll 90 deg about the stem (+z): the camshaft turns from y to -x
    let p = rocker_model(&[("roll", n(90.0))]);
    let d = dir(&vizs(&p)[0].1, Tone::Shaft);
    assert!((d[0] + 1.0).abs() < 1e-9 && d[1].abs() < 1e-9, "camshaft direction {d:?}");
}

#[test]
fn bounds_cover_the_whole_stroke_of_the_cam_chain_and_valve() {
    for extra in [vec![], vec![("pos", v3(0.5, 0.2, 0.1)), ("axis", v3(1.0, 1.0, 0.0)), ("roll", n(30.0))]] {
        let v = vizs(&rocker_model(&extra));
        let viz = &v[0].1;
        assert!(viz.n_values >= 4, "angle, cam lift, valve lift and the lifted parts: {}", viz.n_values);
        let nv = viz.n_values;
        for angle in (0..360).step_by(11) {
            for (cam, valve) in [(6.5, 10.3), (0.0, 0.0), (3.0, 5.0)] {
                let mut vals = vec![cam; nv];
                vals[0] = angle as f64;
                vals[2] = valve;
                let (lo, hi) = viz.draw(&vals).bounds();
                for k in 0..3 {
                    assert!(
                        lo[k] >= viz.lo[k] - 1e-9 && hi[k] <= viz.hi[k] + 1e-9,
                        "{extra:?}: angle {angle}, {vals:?}, axis {k}: {} .. {} outside {} .. {}",
                        lo[k],
                        hi[k],
                        viz.lo[k],
                        viz.hi[k]
                    );
                }
            }
        }
    }
}

#[test]
fn camless_bounds_include_a_stroke_of_a_quarter_of_the_head_diameter() {
    let v = vizs(&camless_model(&[vec![]]));
    let viz = &v[0].1;
    assert!(viz.cam.is_none());
    let (lo, _) = viz.draw(&[0.0, 0.0, 7.5]).bounds();
    assert!(
        viz.lo[2] <= lo[2] + 1e-9 && lo[2] < -0.0074,
        "head at the stroke {} inside the bounds {}",
        lo[2],
        viz.lo[2]
    );
}

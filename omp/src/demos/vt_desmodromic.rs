#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Project, StudyKind, Value};

/// Desmodromic versus spring-closed valve on the same opening cam: two finger-follower valves with the same cam, the
/// second one with a closing cam and a closing arm instead of the valve spring doing the work alone.
pub fn build() -> Project {
    let mut b = B::new(
        "Desmodromic valve versus spring valve - float on a speed ramp",
        "Two racing finger-follower valves driven by the same polydyne opening cam (6 mm cam lift, rocker 1.5:1, valve lift 8.85 mm at 0.15 mm lash, 120° flanks). \
         The upper valve closes with a valve spring only (200 N preload, 30 N/mm); the lower valve is desmodromic: a second cam of 9 mm lift (the opening profile scaled by the rocker ratio, so that it is the upper bound of the valve lift) presses a closing arm that pulls the valve onto its seat through a collar with 0.05 mm clearance, and only a light 120 N return spring is left. \
         The camshaft speed ramps from 2000 to 6500 cam rpm (engine speeds of 4000 to 13000 rpm) in 3 s. \
         Analytic check: the spring-closed valve floats when the spring cannot give the reduced mass its deceleration, ω² = F_spring(x) / (m_eff·|x″|) (reported as 'kinematic float speed (cam)', about 2600 cam rpm); below it the valve lift equals the kinematic lift 1.5·h − lash (peak 8.85 mm), with no bounces and a seating velocity of 0.1 to 0.3 m/s; from about 2400 to 2750 rpm the first bounces appear, the seating velocity jumps to m/s and above 3500 rpm the valve flies past 10 mm (spring force over 1 kN, Hertz stress flagged). \
         The desmodromic valve is held by the closing arm at any speed: its lift stays below the bound B + clearance = 9.05 mm of the closing cam (peak 9.05 to 9.08 mm, 0.2 mm above the kinematic lift = lash + clearance), it does not bounce up to about 5000 rpm (a few bounces only at the highest speeds, where it lands at 1.5 m/s) and its seating velocity is the velocity of the closing ramp of the cam, 0.3 to 0.5 m/s at 2000 to 3000 rpm growing roughly in proportion to the speed to 1.5 m/s. The price is the closing cam load: seat force peaks of kN at every landing (channel 'seat force') and the Hertz stress on the 9 mm closing cam.",
    );
    let sp = |lift: f64, ramp_h: f64| -> Vec<(&'static str, Value)> {
        vec![
            ("profile", ch("Polydyne (high speed)")),
            ("lift", n(lift)),
            ("nose", n(180.0)),
            ("dur_open", n(60.0)),
            ("dur_close", n(60.0)),
            ("ramp_h", n(ramp_h)),
            ("ramp_dur", n(18.0)),
            ("nose_k", n(4.0)),
            ("base_r", n(16.0)),
            ("speed_drive", ch("Speed function")),
            ("rpm", f(FnSpec::Ramp { y0: 2000.0, slope: 1500.0 })),
        ]
    };
    let cam = b.add("vt_cam", "Opening cam", 80.0, 280.0, &sp(6.0, 0.15));
    let ccam = b.add("vt_cam", "Closing cam", 80.0, 520.0, &sp(9.0, 0.225));
    let finger = |b: &mut B, name: &str, y: f32| {
        b.add("vt_rocker", name, 330.0, y, &[("l_in", n(20.0)), ("l_out", n(30.0)), ("inertia", n(25.0)), ("k_in", n(1.0e6)), ("k_arm", n(3.0e5)), ("zeta", n(0.02)), ("return_force", n(10.0))])
    };
    let fa = finger(&mut b, "Finger A", 120.0);
    let fb = finger(&mut b, "Finger B", 330.0);
    let arm = b.add("vt_desmo", "Closing arm", 330.0, 520.0, &[("l_in", n(20.0)), ("l_out", n(20.0)), ("inertia", n(25.0)), ("k_in", n(1.0e6)), ("k_arm", n(3.0e5)), ("return_force", n(10.0)), ("clearance", n(0.05))]);
    let vp = [("mass", n(60.0)), ("k_tip", n(3.0e5)), ("zeta", n(0.05)), ("tip_lash", n(0.15)), ("k_seat", n(5.0e5)), ("seat_zeta", n(0.4))];
    let va = b.add("vt_valve", "Spring valve", 620.0, 120.0, &vp);
    let vb = b.add("vt_valve", "Desmo valve", 620.0, 330.0, &vp);
    let sa = b.add("vt_spring", "Valve spring", 620.0, 240.0, &[("preload", n(200.0)), ("rate", n(30.0)), ("damping", n(2.0)), ("mass", n(25.0))]);
    let sb = b.add("vt_spring", "Return spring", 780.0, 330.0, &[("preload", n(120.0)), ("rate", n(12.0)), ("damping", n(1.0)), ("mass", n(10.0))]);
    b.con(cam, "follower", fa, "in");
    b.con(cam, "follower", fb, "in");
    b.con(fa, "out", va, "in");
    b.con(fb, "out", vb, "in");
    b.con(ccam, "follower", arm, "in");
    b.con(arm, "out", vb, "close");
    b.con(sa, "valve", va, "spring");
    b.con(sb, "valve", vb, "spring");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 3.0;
    s.dt = 1e-4;
    s.out_dt = 1e-3;
    b.p
}

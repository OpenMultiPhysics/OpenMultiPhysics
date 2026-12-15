#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Desmodromic versus spring-closed valve on the same opening cam: two finger-follower valves driven by the same cam,
/// the upper one closed by a conventional valve spring and the lower one positively closed by a closing cam and
/// desmodromic closing arm with no valve return spring.
pub fn build() -> Project {
    let mut b = B::new(
        "Desmodromic valve versus spring valve - float on a speed ramp",
        "Two racing finger-follower valves driven by the same polydyne opening cam (6 mm cam lift, rocker 1.5:1, valve lift 8.85 mm at 0.15 mm lash, 120° flanks). \
         The upper valve closes with a conventional valve spring (200 N preload, 30 N/mm); the lower valve is a true springless desmodromic valve with no valve return spring: a second cam of 9 mm lift (the opening profile scaled by the rocker ratio, acting as the upper bound of the valve lift) drives a closing arm that positively pulls the valve onto its seat through a zero-clearance collar (0.00 mm closer clearance, matching racing Ducati desmodromic setup; only a 10 N anti-rattle helper force holds the rockers on their cams). \
         The camshaft speed ramps from 2000 to 6500 cam rpm (engine speeds of 4000 to 13000 rpm) in 3 s. \
         Analytic check: the spring-closed valve floats when the spring cannot supply the required deceleration of the reduced mass, ω² = F_spring(x) / (m_eff·|x″|) (reported as 'kinematic float speed (cam)', ~2600 cam rpm); below it the valve lift equals the kinematic lift 1.5·h − lash (peak 8.85 mm) with no bounces; above 3500 cam rpm it floats severely (lift past 15 mm, peaking near 33 mm, >100 bounces, seating velocity >20 m/s, spring force ~1.2 kN). \
         The springless desmodromic valve has zero spring force and no spring float speed: the closing arm holds its lift to the 9.00 mm closing cam bound at any speed (peak 9.03 mm including elastic compliance at 6500 cam rpm, 0.18 mm above the 8.85 mm kinematic lift), keeps seating velocity bounded (peak ~2.3 m/s vs ~21 m/s on the spring valve), and limits seat rebounds to ~22 minor high-speed events at the top of the ramp. The trade-off is the positive closing load carried by the closing cam (closing force ~10 kN, peak torque ~110 N·m, Hertz stress ~4.1 GPa).",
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
    let arm = b.add("vt_desmo", "Closing arm", 330.0, 520.0, &[("l_in", n(20.0)), ("l_out", n(20.0)), ("inertia", n(25.0)), ("k_in", n(1.0e6)), ("k_arm", n(3.0e5)), ("return_force", n(10.0)), ("clearance", n(0.0))]);
    let vp = [("mass", n(60.0)), ("k_tip", n(3.0e5)), ("zeta", n(0.05)), ("tip_lash", n(0.15)), ("k_seat", n(5.0e5)), ("seat_zeta", n(0.4))];
    let va = b.add("vt_valve", "Spring valve", 620.0, 120.0, &vp);
    let vb = b.add("vt_valve", "Desmo valve", 620.0, 330.0, &vp);
    let sa = b.add("vt_spring", "Valve spring", 620.0, 240.0, &[("preload", n(200.0)), ("rate", n(30.0)), ("damping", n(2.0)), ("mass", n(25.0))]);
    b.con(cam, "follower", fa, "in");
    b.con(cam, "follower", fb, "in");
    b.con(fa, "out", va, "in");
    b.con(fb, "out", vb, "in");
    b.con(ccam, "follower", arm, "in");
    b.con(arm, "out", vb, "close");
    b.con(sa, "valve", va, "spring");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 3.0;
    s.dt = 1e-4;
    s.out_dt = 1e-3;
    b.p
}

#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Overhead-valve pushrod valvetrain of a pushrod V8 intake valve: cam → roller lifter → pushrod → rocker (ratio 1.6) → valve,
/// with a single valve spring, driven by a camshaft whose speed ramps up through the valve float speed.
pub fn build() -> Project {
    let mut b = B::new(
        "OHV pushrod valvetrain - valve float on a speed ramp",
        "Pushrod valvetrain of an intake valve (cam → roller lifter → 280 mm tube pushrod → rocker 1.6:1 → valve, one 340 N / 52 N/mm spring) with a polydyne cam (6.5 mm cam lift, 124° flanks of which 18° clearance ramps, valve lift 10.15 mm at 0.25 mm lash). \
         The camshaft speed ramps from 1000 to 3500 rpm (cam rpm = half the engine rpm) in 2.5 s, slowly enough for every cam revolution to be quasi-steady. \
         Analytic check: a rigid train floats when the spring can no longer give the reduced mass its deceleration on the closing side of the nose, ω² = F_spring(x) / (m_eff·|x″|) with x = r·h − lash the valve lift and m_eff the reduced mass of valve, spring, rocker, pushrod and lifter at the valve; the kinematic float speed (about 2290 cam rpm) is reported as metric 'kinematic float speed (cam)'. \
         Expected: up to about 1750 rpm the valve lift follows the kinematic lift (peak 10.15 mm, within 0.15 mm), no bounces, seating velocity 0.1 m/s at 1250 rpm growing in proportion to the speed to about 0.5 m/s at 1750 rpm, and the seat force settles at the spring preload (340 N). \
         From about 2000 rpm the seating velocity rises above 0.8 m/s and the lift overshoots the kinematic lift a little (10.26 mm); the first bounces appear at the kinematic float speed of 2300 rpm (the 'bounces' count rises from 0 and passes 90 by 3500 rpm), above 2500 rpm the lifter loses the cam for a large part of every revolution (channel 'cam separation'), the valve flies over 19 mm, the spring force exceeds 1.3 kN, the seating velocity reaches 12 m/s and the Hertz stress is flagged. \
         The mean load torque of the cam is the spring work per revolution over 2π, close to the damping losses only (a few N·m).",
    );
    let cam = b.add(
        "vt_cam",
        "Cam",
        60.0,
        200.0,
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
            ("rpm", f(FnSpec::Ramp { y0: 1000.0, slope: 1000.0 })),
        ],
    );
    let lifter = b.add("vt_tappet", "Lifter", 240.0, 200.0, &[("mass", n(75.0)), ("k_in", n(3.0e5)), ("zeta", n(0.05)), ("lash", n(0.0)), ("return_force", n(25.0)), ("face", ch("Roller")), ("r_roller", n(11.0))]);
    let rod = b.add("vt_pushrod", "Pushrod", 420.0, 200.0, &[("mass", n(50.0)), ("length", n(280.0)), ("diameter", n(8.0)), ("wall", n(1.1))]);
    let rocker = b.add("vt_rocker", "Rocker", 600.0, 200.0, &[("l_in", n(25.0)), ("l_out", n(40.0)), ("inertia", n(77.0)), ("k_in", n(1.0e6)), ("k_arm", n(2.0e5)), ("zeta", n(0.02)), ("return_force", n(12.0))]);
    let valve = b.add("vt_valve", "Valve", 790.0, 200.0, &[("mass", n(113.0)), ("k_tip", n(2.0e5)), ("zeta", n(0.05)), ("tip_lash", n(0.25)), ("k_seat", n(5.0e5)), ("seat_zeta", n(0.4))]);
    let spring = b.add("vt_spring", "Spring", 790.0, 360.0, &[("preload", n(340.0)), ("rate", n(52.0)), ("damping", n(2.5)), ("mass", n(30.0))]);
    b.con(cam, "follower", lifter, "in");
    b.con(lifter, "out", rod, "in");
    b.con(rod, "out", rocker, "in");
    b.con(rocker, "out", valve, "in");
    b.con(spring, "valve", valve, "spring");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 2.5;
    s.dt = 1e-4;
    s.out_dt = 1e-3;
    b.p
}

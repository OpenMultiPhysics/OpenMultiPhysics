//! Rocker arm ratio at a quasi-static camshaft speed: the valve lift is the ratio l_out/l_in times the cam lift, and the
//! force at the rocker input is the ratio times the force at the valve tip (the virtual work is conserved across the arm).
//!
//! Source: kinematics and the moment balance of a rigid lever about its pivot, F_in·l_in = F_tip·l_out and
//! x_valve = (l_out/l_in)·x_cam (Norton, Cam Design and Manufacturing Handbook, ch. on follower trains; Heywood,
//! Internal Combustion Engine Fundamentals, valve gear). Model: polydyne cam (6.5 mm lift, 62° flanks), roller lifter,
//! rocker with l_in = 25 mm and l_out = 40 mm (ratio 1.6) or 25 mm (ratio 1.0), valve of 113 g on a 340 N / 52 N/mm
//! spring, zero lash and no return forces, camshaft at 60 rpm (inertia forces ≈ 0.05 % of the spring force) and contact
//! stiffnesses of 2·10⁶ N/mm. Runs of the model give peak valve lifts of 10.397 mm (ratio 1.6, 1.6·6.5 = 10.4 mm) and
//! 6.499 mm (ratio 1.0), peak forces at the rocker input of 1408 N and 678 N against 880 N and 678 N at the tip.
//! Tolerances: lift within 0.02 mm of r·h_cam at every sample (the elastic deflection of the chain under 880 N is
//! about 0.003 mm; the seat is compressed by 0.7 µm); force ratio within 1 % where the tip force exceeds 20 N.

use crate::common::*;

fn model(l_out: f64) -> Project {
    let k = 2.0e6;
    let mut b = B::new("rocker ratio", "");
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
            ("l_out", n(l_out)),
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
    s.t_end = 0.45; // the lobe spans 118°…242° of the cam: t = 0.08…0.42 s from the start angle of 90°
    s.dt = 1e-4;
    s.out_dt = 1e-3;
    b.p
}

#[test]
fn valve_lift_and_force_follow_the_rocker_ratio() {
    for (l_out, ratio) in [(40.0, 1.6), (25.0, 1.0)] {
        let r = run(&model(l_out), 0);
        let (cam, valve) = (channel(&r, "Cam", "lift"), channel(&r, "Valve", "lift"));
        let (f_in, f_tip) = (channel(&r, "Rocker", "contact force"), channel(&r, "Valve", "drive force at the tip"));
        let peak_cam = cam.iter().cloned().fold(0.0, f64::max);
        let peak_valve = valve.iter().cloned().fold(0.0, f64::max);
        assert!((peak_cam - 6.5).abs() < 1e-3, "cam peak lift {peak_cam} mm");
        assert!(
            (peak_valve - ratio * 6.5).abs() < 0.02,
            "ratio {ratio}: peak valve lift {peak_valve} mm vs {} mm",
            ratio * 6.5
        );
        let mut n_force = 0;
        for k in 0..r.time.len() {
            assert!(
                (valve[k] - ratio * cam[k]).abs() < 0.02,
                "ratio {ratio}, t = {}: valve lift {} mm vs r·h_cam {} mm",
                r.time[k],
                valve[k],
                ratio * cam[k]
            );
            if f_tip[k] > 20.0 {
                assert!(
                    rel(f_in[k], ratio * f_tip[k]) < 0.01,
                    "ratio {ratio}, t = {}: F_in {} N vs r·F_tip {} N",
                    r.time[k],
                    f_in[k],
                    ratio * f_tip[k]
                );
                n_force += 1;
            }
        }
        assert!(n_force > 100, "ratio {ratio}: only {n_force} samples under load");
    }
}

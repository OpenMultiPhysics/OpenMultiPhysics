//! Cam torque on a Chrono camshaft: the kinetic energy the shaft loses is the work the valvetrain takes from it.
//!
//! A free camshaft of inertia J = 0.5 kg·m² spinning at 600 rpm (cam angle = shaft angle, start angle 90°) drives one
//! cam → roller lifter → rocker 1.6:1 → valve on a 340 N / 52 N/mm spring (contact stiffnesses 5·10⁵ N/mm, zero lash).
//! The valvetrain loads the shaft with the torque of the channel 'load torque on the shaft', so the power balance of the
//! rigid rotor d/dt(½·J·ω²) = −T·ω holds at every instant:
//! ½·J·(ω0² − ω(t)²) = ∫ T·ω dt, with ω0 = 62.83 rad/s. A run of the model shows the speed dipping to 62.62 rad/s
//! during the lift (6.5 J of kinetic energy stored in the spring, F_0·x + ½·k·x² = 6.4 J at the 10.4 mm peak) and
//! returning to 62.825 rad/s at the end of the lobe.
//! Tolerance: 3 % of the largest energy exchanged, 0.2 J of 6.5 J (the torque is applied to the shaft one step after it
//! is computed from the shaft state of the step start; the cam angle over a step follows a quadratic extrapolation;
//! the trapezoid rule over the 1 ms samples).

use crate::common::*;

#[test]
fn camshaft_kinetic_energy_loss_is_the_cam_work() {
    let (j, w0) = (0.5, 600.0 * std::f64::consts::PI / 30.0);
    let k = 5e5;
    let mut b = B::new("camshaft flywheel", "");
    let shaft = b.add(
        "shaft",
        "Camshaft",
        0.0,
        300.0,
        &[("inertia", n(j)), ("speed0", n(w0)), ("angle0", n(std::f64::consts::FRAC_PI_2))],
    );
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
            ("speed_drive", ch("Shaft interface (Chrono shaft)")),
            ("ratio", n(1.0)),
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
    b.con(cam, "shaft", shaft, "shaft");
    b.con(cam, "follower", lifter, "in");
    b.con(lifter, "out", rocker, "in");
    b.con(rocker, "out", valve, "in");
    b.con(spring, "valve", valve, "spring");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.35;
    s.dt = 1e-4;
    s.out_dt = 1e-3;
    let r = run(&b.p, 0);
    let (w, tq) = (channel(&r, "Camshaft", "speed"), channel(&r, "Cam", "load torque on the shaft"));
    assert!(rel(w[0], w0) < 1e-6, "initial speed {} rad/s", w[0]);
    let lost: Vec<f64> = w.iter().map(|w| 0.5 * j * (w0 * w0 - w * w)).collect();
    let e_max = lost.iter().fold(0.0f64, |a, l| a.max(l.abs()));
    assert!(e_max > 3.0, "energy exchanged with the valvetrain {e_max} J");
    let mut work = 0.0;
    for i in 1..w.len() {
        work += 0.5 * (tq[i - 1] * w[i - 1] + tq[i] * w[i]) * (r.time[i] - r.time[i - 1]);
        assert!(
            (lost[i] - work).abs() < 0.03 * e_max,
            "t = {}: kinetic energy lost {} J vs ∫T·ω dt {work} J",
            r.time[i],
            lost[i]
        );
    }
}

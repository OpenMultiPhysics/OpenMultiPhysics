//! Step convergence of the cam torque exchange: the energy defect between the camshaft and the valvetrain is first
//! order in the step and equals half a step of the cam power.
//!
//! Model of `valvetrain_cam_torque_flywheel_energy`: a free camshaft (J = 0.5 kg m^2, 600 rpm) drives a cam, roller
//! lifter, 1.6:1 rocker and valve on a 340 N / 52 N/mm spring. The rigid shaft obeys d/dt (J w^2 / 2) = -T w exactly, so
//! the energy balance `D(t) = J (w0^2 - w(t)^2) / 2 - integral of T w dt` is zero for the exact solution.
//! The cam torque is computed from the shaft state at the start of a step and applied over the whole step (one-step
//! lag), so over the step n the shaft takes `T_n w_n h` while the trapezoid of the recorded samples credits
//! `(T_n w_n + T_{n+1} w_{n+1}) h / 2`. The difference of a step is `h (T_n w_n - T_{n+1} w_{n+1}) / 2`, which sums to
//! `D(t) = h P(t) / 2` (the first sample has P = 0: the cam is off its lobe at the start and at the end). Hence:
//! - the largest defect equals half a step of the peak cam power, `h P_max / 2` (5 % tolerance: the peak of D and the peak
//!   of P differ by the O(h) variation of P between steps);
//! - the defect is first order in the step: for the steps 0.4 ms and 0.1 ms (a factor 4) the ratio is 4 +/- 0.5;
//! - the energy the cam exchanges with the shaft (the largest `J (w0^2 - w^2) / 2`) differs by less than 1 % between the
//!   steps (the exchange converges, it does not grow with the step).
//! The samples are written at every step, so the trapezoid error of sampling does not mix with the step error.
//! Measured: defect 0.1733 J at 0.4 ms and 0.04346 J at 0.1 ms against `h P_max / 2` = 0.1707 and 0.04288 J (P_max =
//! 855 W, E_max = 6.53 J).

use crate::common::*;

const J: f64 = 0.5;

fn cam_run(dt: f64) -> CaseResult {
    let w0 = 600.0 * std::f64::consts::PI / 30.0;
    let k = 5e5;
    let mut b = B::new("camshaft flywheel", "");
    let shaft = b.add(
        "shaft",
        "Camshaft",
        0.0,
        300.0,
        &[("inertia", n(J)), ("speed0", n(w0)), ("angle0", n(std::f64::consts::FRAC_PI_2))],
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
    s.dt = dt;
    s.out_dt = dt;
    run(&b.p, 0)
}

/// (largest energy defect [J], peak cam power [W], largest energy exchanged [J]) of a run.
fn defect(r: &CaseResult) -> (f64, f64, f64) {
    let w0 = 600.0 * std::f64::consts::PI / 30.0;
    let (w, tq) = (channel(r, "Camshaft", "speed"), channel(r, "Cam", "load torque on the shaft"));
    assert!(rel(w[0], w0) < 1e-6, "initial speed {} rad/s", w[0]);
    let (mut work, mut worst, mut p_max, mut e_max) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..w.len() {
        let lost = 0.5 * J * (w0 * w0 - w[i] * w[i]);
        e_max = e_max.max(lost.abs());
        p_max = p_max.max((tq[i] * w[i]).abs());
        if i > 0 {
            work += 0.5 * (tq[i - 1] * w[i - 1] + tq[i] * w[i]) * (r.time[i] - r.time[i - 1]);
            worst = worst.max((lost - work).abs());
        }
    }
    (worst, p_max, e_max)
}

#[test]
fn cam_energy_defect_is_half_a_step_of_the_cam_power() {
    let steps = [4e-4, 1e-4];
    let m: Vec<(f64, f64, f64)> = steps.iter().map(|dt| defect(&cam_run(*dt))).collect();
    for (dt, (d, p, e)) in steps.iter().zip(&m) {
        println!("dt = {dt}: defect {d:.5} J, h P_max / 2 = {:.5} J, E_max {e:.3} J", 0.5 * dt * p);
        assert!(e.abs() > 3.0, "energy exchanged with the valvetrain {e} J");
        assert!(rel(*d, 0.5 * dt * p) < 0.05, "dt = {dt}: energy defect {d} J vs h P_max / 2 = {} J", 0.5 * dt * p);
    }
    let ratio = m[0].0 / m[1].0;
    assert!((ratio - 4.0).abs() <= 0.25, "defect ratio for a 4x step: {ratio} (expected 4 for a first-order exchange)");
    assert!(
        rel(m[0].2, m[1].2) < 5e-3,
        "energy exchanged: {} J at {} s vs {} J at {} s",
        m[0].2,
        steps[0],
        m[1].2,
        steps[1]
    );
}

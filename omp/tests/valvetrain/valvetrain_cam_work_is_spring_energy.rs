//! Work of the camshaft up to the peak valve lift is the energy stored in the valve spring.
//!
//! Source: the energy balance of a conservative train opened slowly: the work ∫ T·ω dt done by the cam from the base
//! circle to the instant of peak lift (valve at rest there, so no kinetic energy) is the potential energy of the linear
//! valve spring, W = F_0·x + ½·k·x², plus the elastic energy of the contacts, which is a few mJ (Σ ½·F²/k over contacts
//! of 5·10⁵ N/mm at 1.4 kN and 0.9 kN) and the damping losses, mJ as well. Train: cam (6.5 mm polydyne lobe, 62° flanks)
//! at 60 rpm → roller lifter → rocker 1.6:1 → valve (113 g) on a spring of F_0 = 340 N and k = 52 N/mm, all contacts at
//! 5·10⁵ N/mm, no lash. The camshaft torque is the channel 'load torque on the shaft' (positive while the cam opens the
//! valve) and ω the speed channel. A run of the model gives a peak lift of 10.39 mm, so W_spring = 3.53 + 2.81 = 6.34 J.
//! Tolerance: 1 % (energy in the contacts and the dissipation are ≈ 0.15 %, the quasi-static inertia terms of the 0.2 kg
//! moving mass at 60 rpm ≈ 0.1 %, the trapezoid rule over the 1 ms samples of a smooth torque).

use crate::common::*;

#[test]
fn camshaft_work_to_peak_lift_is_the_spring_energy() {
    let k = 5e5;
    let (f0, rate) = (340.0, 52.0e3); // N, N/m
    let mut b = B::new("cam work", "");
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
        &[("preload", n(f0)), ("rate", n(rate * 1e-3)), ("damping", n(2.5)), ("mass", n(30.0))],
    );
    b.con(cam, "follower", lifter, "in");
    b.con(lifter, "out", rocker, "in");
    b.con(rocker, "out", valve, "in");
    b.con(spring, "valve", valve, "spring");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.45;
    s.dt = 1e-4;
    s.out_dt = 1e-3;
    let r = run(&b.p, 0);
    let (lift, tq, rpm) =
        (channel(&r, "Valve", "lift"), channel(&r, "Cam", "load torque on the shaft"), channel(&r, "Cam", "speed"));
    let i_pk = (0..lift.len()).max_by(|&a, &b| lift[a].partial_cmp(&lift[b]).unwrap()).unwrap();
    let x = lift[i_pk] * 1e-3;
    assert!(x > 0.010, "peak valve lift {} mm", lift[i_pk]);
    let mut work = 0.0;
    for i in 0..i_pk {
        let w = |j: usize| tq[j] * rpm[j] * std::f64::consts::PI / 30.0;
        work += 0.5 * (w(i) + w(i + 1)) * (r.time[i + 1] - r.time[i]);
    }
    let e_spring = f0 * x + 0.5 * rate * x * x;
    assert!(
        rel(work, e_spring) < 0.01,
        "cam work to peak lift {work} J vs spring energy F_0·x + ½·k·x² = {e_spring} J (x = {} mm)",
        x * 1e3
    );
}

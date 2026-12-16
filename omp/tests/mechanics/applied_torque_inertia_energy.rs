//! Applied torque on a single shaft (ChShaftsAppliedTorque, no reaction partner): J·ω̇ = T(t). For T = T₀·sin(Ω·t)
//! the speed is ω = T₀/(J·Ω)·(1 − cos Ω·t) and the angle θ = T₀/(J·Ω)·(t − sin(Ω·t)/Ω); the work of the torque (the
//! "power" channel T·ω integrated in time) is the kinetic energy ½·J·ω², which the energy probe reports for the shaft.
//! Source: Newton's second law for rotation, work–energy theorem.
//!
//! J = 0.2 kg·m², T₀ = 3 N·m, Ω = 2π rad/s: ω peaks at 2·T₀/(J·Ω) = 4.775 rad/s (t = 0.5 s) and returns to 0 at t = 1 s,
//! θ(1 s) = 2.387 rad, peak kinetic energy 2.28 J. Tolerances: the torque is updated once per 1 ms step, so the speed can lag
//! by up to T₀·dt/J = 0.015 rad/s (checked to that value); the angle to 0.01 rad; work against kinetic energy to 1 % of the
//! peak energy (trapezoid of the 10 ms output samples, error (Ω·h)²/12 ≈ 0.03 % plus the step lag).

use crate::common::*;

#[test]
fn applied_torque_inertia_energy() {
    let (j, t0) = (0.2f64, 3.0f64);
    let om = 2.0 * std::f64::consts::PI;
    let mut bld = B::new("applied torque on a shaft", "");
    let disc = bld.add("shaft", "Disc", 0.0, 0.0, &[("inertia", n(j))]);
    let drive = bld.add(
        "applied_torque",
        "Drive",
        100.0,
        0.0,
        &[("torque", f(FnSpec::Sine { amp: t0, freq: 1.0, phase: 0.0, offset: 0.0 }))],
    );
    bld.add("energy_probe", "Energy", 0.0, 100.0, &[]);
    bld.con(drive, "shaft", disc, "shaft");
    let mut p = bld.p;
    p.study.t_end = 1.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.01;
    let r = run(&p, 0);
    let (w, th) = (channel(&r, "Disc", "speed"), channel(&r, "Disc", "angle"));
    let pw = channel(&r, "Drive", "power");
    let ke = channel(&r, "Energy", "kinetic energy (shafts)");
    let ke_peak = ke.iter().cloned().fold(0.0, f64::max);
    assert!(rel(ke_peak, 0.5 * j * (2.0 * t0 / (j * om)).powi(2)) < 1e-2, "peak kinetic energy {ke_peak} J");
    let mut work = 0.0;
    for k in 0..r.time.len() {
        let t = r.time[k];
        let w_exact = t0 / (j * om) * (1.0 - (om * t).cos());
        let th_exact = t0 / (j * om) * (t - (om * t).sin() / om);
        assert!((w[k] - w_exact).abs() < t0 * 1e-3 / j, "t = {t}: speed {} vs {w_exact}", w[k]);
        assert!((th[k] - th_exact).abs() < 1e-2, "t = {t}: angle {} vs {th_exact}", th[k]);
        if k > 0 {
            work += 0.5 * (pw[k] + pw[k - 1]) * (r.time[k] - r.time[k - 1]);
        }
        assert!(
            (work - ke[k]).abs() < 1e-2 * ke_peak,
            "t = {t}: work of the torque {work} J vs kinetic energy {} J",
            ke[k]
        );
    }
}

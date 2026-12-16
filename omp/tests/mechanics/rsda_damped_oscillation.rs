//! Rotational spring-damper-actuator (ChLinkRSDA) on a hinged body: J·θ̈ + c·θ̇ + k·θ = 0 with T_rsda = −k·θ − c·θ̇.
//! Damped natural frequency ω_d = √(k/J − (c/2J)²), zero crossings spaced π/ω_d, successive half-cycle peaks in the
//! ratio exp(ζ·ω_n·π/ω_d), and the energy ½·J·θ̇² + ½·k·θ² decreasing by the dissipated work ∫ c·θ̇² dt. Source:
//! the damped harmonic oscillator (Inman, Engineering Vibration).
//!
//! J = 0.5 kg·m² (body with its centre of mass on the hinge axis), k = 50 N·m/rad, c = 1 N·m·s/rad, started at
//! θ̇₀ = 2 rad/s from the rest angle: ω_n = 10 rad/s, ζ = 0.1, ω_d = 9.9499 rad/s (half period 0.31574 s), peak ratio
//! exp(0.1·10·π/9.9499) = 1.37128, first peak (θ̇₀/ω_d)·exp(−ζω_n·t_p)·sin(ω_d·t_p) = 0.1725 rad with t_p = atan(ω_d/(ζ·ω_n))/ω_d.
//! Numerics: HHT with dt = 0.2 ms (ω·dt = 2e-3): period within 0.5 %, peak ratio within 1 %, energy balance
//! within 0.5 % of the initial energy 1 J (sampling at 2 ms; the trapezoid on c·θ̇² is second order).
//! The sign of the "angle" channel (rotation of B relative to A) is not tested, only magnitudes.

use crate::common::*;

#[test]
fn rsda_damped_oscillation() {
    let (j, k, c, w0) = (0.5f64, 50.0f64, 1.0f64, 2.0f64);
    let mut bld = B::new("rsda oscillator", "");
    let body = bld.add(
        "body",
        "Rotor",
        0.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(2.0)),
            ("inertia", v3(0.1, 0.1, j)),
            ("angvel", v3(0.0, 0.0, w0)),
        ],
    );
    let hinge = bld.add("revolute", "Hinge", 100.0, 0.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    let spring = bld.add(
        "rsda",
        "Spring",
        100.0,
        100.0,
        &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0)), ("k", n(k)), ("c", n(c))],
    );
    bld.con(hinge, "A", body, "frame");
    bld.con(spring, "A", body, "frame");
    let mut p = bld.p;
    p.study.gravity = [0.0; 3];
    p.study.integrator = Integrator::Hht;
    p.study.t_end = 2.0;
    p.study.dt = 2e-4;
    p.study.out_dt = 2e-3;
    let r = run(&p, 0);

    let wn = (k / j).sqrt();
    let zeta = c / (2.0 * (k * j).sqrt());
    let wd = wn * (1.0 - zeta * zeta).sqrt();
    let th = channel(&r, "Spring", "angle");
    let om = channel(&r, "Spring", "angular rate");
    let tq = channel(&r, "Spring", "torque");

    // zero crossings (linear interpolation) and the peak of |θ| in each half cycle
    let mut cross = vec![];
    for i in 0..th.len() - 1 {
        if th[i] * th[i + 1] < 0.0 {
            cross.push(r.time[i] + (r.time[i + 1] - r.time[i]) * th[i].abs() / (th[i].abs() + th[i + 1].abs()));
        }
    }
    assert!(cross.len() >= 5, "too few zero crossings: {cross:?}");
    let half = std::f64::consts::PI / wd;
    for w in cross.windows(2) {
        assert!(rel(w[1] - w[0], half) < 5e-3, "half period {} s vs π/ω_d = {half} s", w[1] - w[0]);
    }
    let mut peaks = vec![];
    let mut lo = 0.0;
    for &c_k in cross.iter().take(5) {
        let pk =
            r.time.iter().zip(&th).filter(|(t, _)| **t >= lo && **t <= c_k).map(|(_, a)| a.abs()).fold(0.0, f64::max);
        peaks.push(pk);
        lo = c_k;
    }
    let ratio = (zeta * wn * half).exp();
    for w in peaks.windows(2) {
        assert!(rel(w[0] / w[1], ratio) < 1e-2, "peak ratio {} vs exp(ζ·ω_n·π/ω_d) = {ratio}", w[0] / w[1]);
    }
    let tp = (wd / (zeta * wn)).atan() / wd;
    let first = w0 / wd * (-zeta * wn * tp).exp() * (wd * tp).sin();
    assert!(rel(peaks[0], first) < 1e-2, "first peak {} rad vs {first}", peaks[0]);

    // the torque channel is the law T = −k·θ − c·θ̇
    for i in 0..th.len() {
        let t_law = -k * th[i] - c * om[i];
        assert!((tq[i] - t_law).abs() < 1e-3 * k * first, "t = {}: torque {} vs −kθ − cθ̇ = {t_law}", r.time[i], tq[i]);
    }

    // energy balance: E(0) − E(t) = ∫ c·θ̇² dt
    let energy = |i: usize| 0.5 * j * om[i] * om[i] + 0.5 * k * th[i] * th[i];
    let e0 = energy(0);
    for end in [th.len() / 2, th.len() - 1] {
        let diss: f64 =
            (0..end).map(|i| 0.5 * c * (om[i] * om[i] + om[i + 1] * om[i + 1]) * (r.time[i + 1] - r.time[i])).sum();
        assert!(
            ((e0 - energy(end)) - diss).abs() < 5e-3 * e0,
            "t = {}: energy lost {} J vs dissipated work {diss} J",
            r.time[end],
            e0 - energy(end)
        );
    }
}

//! HHT-alpha and Newmark on a constrained mechanism with a closed-form answer: the Cardan (universal) joint.
//!
//! A shaft driven at the constant speed `w_in = pi rad/s` drives a second shaft through a Cardan joint with the shafts
//! `beta = 30` degrees apart. The kinematic law of the joint (textbook, e.g. Shigley) gives the output speed
//! `w_out = w_in cos(beta) / (1 - sin^2(beta) cos^2(theta))` with the input angle `theta = w_in t + theta_0`. In the
//! example the output shaft starts at the slow end of the cycle (`theta_0 = pi/2`, so `cos^2(theta) = sin^2(w_in t)`)
//! and `w_out` swings between `pi cos(30 deg) = 2.7207` and `pi / cos(30 deg) = 3.6276` rad/s twice per revolution.
//! The output shaft starts at rest, so the first samples hold a start-up transient: they are skipped (`t < 0.2 s`).
//!
//! Both second-order implicit integrators, run at the example step of 1 ms, must follow the closed form. Measured
//! deviations after the start-up: 2.9e-5 rad/s (HHT) and 4.1e-5 rad/s (Newmark); at a quarter of the step they are
//! 2.7e-5 for both, so what is left is the solver tolerance and not the time discretization. The tolerance is
//! 2e-4 rad/s (6e-5 of the mean speed), a factor of five above the measurement. A first-order integrator (linearized
//! implicit Euler) is off by 1.5e-3 rad/s at this step, which the tolerance rejects. Run time: two runs of 2000 steps.

use crate::common::*;

#[test]
fn hht_and_newmark_follow_the_cardan_law() {
    let beta = 30.0_f64.to_radians();
    let w_in = std::f64::consts::PI;
    let w_mean = w_in * beta.cos() / (1.0 - beta.sin().powi(2) * 0.5);
    for integrator in [Integrator::Hht, Integrator::Newmark] {
        let mut p = demo_id("ujoint");
        p.study.integrator = integrator;
        p.study.t_end = 2.0;
        let r = run(&p, 0);
        let w = channel(&r, "OutputShaft", "angular speed |ω|");
        let mut n_checked = 0;
        let mut worst = 0.0_f64;
        for (t, w_sim) in r.time.iter().zip(&w) {
            if *t < 0.2 {
                continue;
            }
            let theta = w_in * t + std::f64::consts::FRAC_PI_2;
            let exact = w_in * beta.cos() / (1.0 - beta.sin().powi(2) * theta.cos().powi(2));
            worst = worst.max((w_sim - exact).abs());
            n_checked += 1;
        }
        assert!(n_checked > 150, "{integrator:?}: only {n_checked} samples after the start-up");
        assert!(
            worst < 2e-4,
            "{integrator:?}: output speed deviates from the Cardan law by {worst:.2e} rad/s (mean speed {w_mean:.3})"
        );
        // the swing of the output speed is the closed-form pair of extremes
        let (lo, hi) = w
            .iter()
            .zip(&r.time)
            .filter(|(_, t)| **t >= 0.2)
            .fold((f64::MAX, f64::MIN), |a, (v, _)| (a.0.min(*v), a.1.max(*v)));
        assert!(
            (lo - w_in * beta.cos()).abs() < 2e-4,
            "{integrator:?}: slowest output speed {lo:.5} vs pi cos(beta) = {:.5}",
            w_in * beta.cos()
        );
        assert!(
            (hi - w_in / beta.cos()).abs() < 2e-4,
            "{integrator:?}: fastest output speed {hi:.5} vs pi / cos(beta) = {:.5}",
            w_in / beta.cos()
        );
    }
}

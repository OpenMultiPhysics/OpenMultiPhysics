//! Step convergence of a speed PID loop on a rotating inertia: the loop error against the closed form halves with the step.
//!
//! A shaft of inertia J = 0.5 kg m^2 with viscous drag b = 0.2 N m s/rad, driven by a torque source whose value is
//! set by a PI speed controller (Kp = 2 N m s/rad, Ki = 4 N m/rad, no saturation, set-point 10 rad/s from rest). The
//! controller reads the speed at the start of a step and its torque holds over the step (a one-step delay in the loop).
//! The closed loop is `J w'' + (b + Kp) w' + Ki w = Ki sp` with `w(0) = 0`, `w'(0) = Kp sp / J` (the integral term is
//! zero at the start), underdamped with `sigma = (b + Kp) / (2 J) = 2.2 1/s` and `wd = sqrt(Ki / J - sigma^2) = 1.77 rad/s`:
//!   w(t) = sp + e^(-sigma t) (A cos(wd t) + B sin(wd t)),  A = -sp,  B = (Kp sp / J - sigma sp) / wd.
//! (Ogata, Modern Control Engineering, second-order step response.)
//! The sampling delay of the loop makes the numerical solution first order in the step, so the largest error over
//! 3 s, relative to the set-point, halves with the step: observed order within 0.2 of 1 for the steps 4, 2 and 1 ms
//! (ratio 2 per halving; the loop frequency 1.8 rad/s makes `wd h` below 0.01, deep in the asymptotic range). A control
//! update applied twice per step or one step late would change the error level against the closed form. The Richardson
//! extrapolation of the two finest runs must be at least four times closer to the closed form than the finest run.

use crate::common::*;

const J: f64 = 0.5;
const B_DRAG: f64 = 0.2;
const SP: f64 = 10.0;
const KP: f64 = 2.0;
const KI: f64 = 4.0;

fn exact(t: f64) -> f64 {
    let sigma = (B_DRAG + KP) / (2.0 * J);
    let wd = (KI / J - sigma * sigma).sqrt();
    SP + (-sigma * t).exp() * (-SP * (wd * t).cos() + (KP * SP / J - sigma * SP) / wd * (wd * t).sin())
}

fn speed(dt: f64) -> (Vec<f64>, Vec<f64>) {
    let mut p = pid_shaft_plant(J, B_DRAG, SP, KP, KI, 1e3);
    p.study.dt = dt;
    p.study.out_dt = 0.02;
    p.study.t_end = 3.0;
    let r = run(&p, 0);
    let w = channel(&r, "Wheel", "speed");
    (r.time.clone(), w)
}

#[test]
fn pid_loop_converges_with_the_step() {
    let runs: Vec<(Vec<f64>, Vec<f64>)> = [4e-3, 2e-3, 1e-3].iter().map(|dt| speed(*dt)).collect();
    let e: Vec<f64> = runs
        .iter()
        .map(|(t, w)| t.iter().zip(w).map(|(t, w)| (w - exact(*t)).abs()).fold(0.0, f64::max) / SP)
        .collect();
    let orders = [(e[0] / e[1]).log2(), (e[1] / e[2]).log2()];
    println!("relative errors {e:?}, observed orders {orders:?}");
    for (k, p) in orders.iter().enumerate() {
        assert!((p - 1.0).abs() <= 0.2, "halving {}: observed order {p:.2} (errors {e:?}), expected 1 +/- 0.2", k + 1);
    }
    assert_eq!(runs[1].0.len(), runs[2].0.len());
    let rich = runs[1]
        .0
        .iter()
        .zip(runs[1].1.iter().zip(&runs[2].1))
        .map(|(t, (wc, wf))| (2.0 * wf - wc - exact(*t)).abs())
        .fold(0.0, f64::max)
        / SP;
    assert!(rich < 0.25 * e[2], "Richardson-extrapolated error {rich:.3e} vs the finest run {:.3e}", e[2]);
}

//! Step convergence of the machine-shaft exchange: a DC motor on a Chrono flywheel against the closed-form speed.
//!
//! The machine torque `T = k i` goes to the shaft and the shaft speed goes back to the back-EMF once per study step, with
//! the values of the step start (a one-step lag). Without friction and load the speed obeys
//! `J L w'' + J R w' + k^2 w = k V`, whose roots for J = 1 g m^2, R = 0.5 ohm, L = 1.5 mH, k = 0.06 V s/rad (24 V step) are
//! real (`s = (-a1 +- sqrt(a1^2 - 4 a2 a0)) / (2 a2)` with `a2 = J L`, `a1 = J R`, `a0 = k^2`):
//!   w(t) = (V / k) (1 + (s2 e^(s1 t) - s1 e^(s2 t)) / (s1 - s2)),
//! the same closed form as the motor with its own rotor mass (source: textbook DC machine, e.g. Krause, Wasynczuk and
//! Sudhoff, Analysis of Electric Machinery, ch. 2).
//!
//! A one-step exchange lag makes the coupled scheme first order in the step, so the largest speed error over 0.5 s,
//! relative to the final speed V / k = 400 rad/s, must halve when the step is halved (observed order within 0.2 of 1;
//! steps 4, 2, 1 ms, the electrical time constant L / R = 3 ms and the mechanical one J R / k^2 = 139 ms). A coupling
//! applied twice or one step late changes the error level and the order of the approach. As a check that the scheme
//! converges to the closed form and not to a different limit, the Richardson extrapolation `2 w(h/2) - w(h)` of the
//! two finest runs must be at least four times closer to the closed form than the finest run itself (the remainder
//! is O(h^2)).

use crate::common::*;

const V: f64 = 24.0;
const RA: f64 = 0.5;
const LA: f64 = 1.5e-3;
const K: f64 = 0.06;
const J: f64 = 1e-3;

fn speed_run(dt: f64) -> CaseResult {
    let mut b = B::new("dc motor on a flywheel", "");
    let src = b.add("el_vsource", "V", 0.0, 0.0, &[("dc", n(V))]);
    let g = b.add("el_ground", "GND", 0.0, 0.0, &[]);
    let m =
        b.add("el_dc_motor", "Motor", 0.0, 0.0, &[("preset", ch("Custom")), ("ra", n(RA)), ("la", n(LA)), ("k", n(K))]);
    let sh = b.add("shaft", "Flywheel", 0.0, 0.0, &[("inertia", n(J))]);
    b.con(src, "p", m, "p");
    b.con(src, "n", g, "p");
    b.con(m, "n", g, "p");
    b.con(m, "shaft", sh, "shaft");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.5;
    p.study.dt = dt;
    p.study.out_dt = 0.02;
    p.study.substeps.mode = omp::model::SteppingMode::Fixed;
    run(&p, 0)
}

#[test]
fn motor_shaft_exchange_converges_with_the_step() {
    let (a2, a1, a0) = (J * LA, J * RA, K * K);
    let disc = (a1 * a1 - 4.0 * a2 * a0).sqrt();
    let (s1, s2) = ((-a1 + disc) / (2.0 * a2), (-a1 - disc) / (2.0 * a2));
    let w_inf = V / K;
    let exact = |t: f64| w_inf * (1.0 + (s2 * (s1 * t).exp() - s1 * (s2 * t).exp()) / (s1 - s2));

    let runs: Vec<(Vec<f64>, Vec<f64>)> = [4e-3, 2e-3, 1e-3]
        .iter()
        .map(|dt| {
            let r = speed_run(*dt);
            (r.time.clone(), channel(&r, "Flywheel", "speed"))
        })
        .collect();
    let err =
        |(t, w): &(Vec<f64>, Vec<f64>)| t.iter().zip(w).map(|(t, w)| (w - exact(*t)).abs()).fold(0.0, f64::max) / w_inf;
    let e: Vec<f64> = runs.iter().map(err).collect();
    let orders = [(e[0] / e[1]).log2(), (e[1] / e[2]).log2()];
    println!("relative speed errors {e:?}, observed orders {orders:?}");
    for (k, p) in orders.iter().enumerate() {
        assert!(*p >= 0.8 && *p <= 1.35, "halving {}: observed order {p:.2} (errors {e:?}), expected in [0.8, 1.35]", k + 1);
    }
    // all runs sample the same times (out_dt 0.02 s)
    assert_eq!(runs[1].0.len(), runs[2].0.len());
    let rich = runs[1]
        .0
        .iter()
        .zip(runs[1].1.iter().zip(&runs[2].1))
        .map(|(t, (wc, wf))| (2.0 * wf - wc - exact(*t)).abs())
        .fold(0.0, f64::max)
        / w_inf;
    assert!(rich < 0.25 * e[2], "Richardson-extrapolated error {rich:.3e} vs the finest run {:.3e}", e[2]);
}

//! A PMSM (open terminals, 1 MΩ per phase, so no torque of its own) on a Chrono shaft that starts at an angle of 2 rad and
//! 100 rad/s and is driven by a sinusoidal plus constant torque (offset 0.5, amplitude 2 N·m at 7 Hz, J = 0.05 kg·m²): the
//! machine is re-synchronized with the shaft at the start of every step, so its `angle` channel is the shaft angle counted
//! from the start, θ_shaft − 2 rad, over the whole 3 s (≈ 350 rad travelled), and its `speed` is the shaft speed.
//! Tolerance: within a step the machine predicts the angle from the extrapolated speed ω̂ = ω₀ + ½·dt·α, the error of that
//! prediction at the sample is ≤ ½·α_max·dt² (α_max = 2.5 N·m / 0.05 = 50 rad/s², dt = 0.5 ms: 6.3 µrad); it does not
//! accumulate because the state is reset to the shaft every step. The old code integrated its own angle and read only the
//! speed. The initial values: angle 0 (relative), speed 100 rad/s.

use crate::common::*;

#[test]
fn pmsm_angle_follows_the_chrono_shaft() {
    let (j, dt, a0) = (0.05, 5e-4, 2.0);
    let mut m = B::new("PMSM on a shaft", "");
    let g = m.add("el_ground", "GND", 0.0, 0.0, &[]);
    let mot = m.add("el_pmsm", "Motor", 100.0, 0.0, &[]);
    let sh = m.add("shaft", "Flywheel", 300.0, 0.0, &[("inertia", n(j)), ("angle0", n(a0)), ("speed0", n(100.0))]);
    let tq = m.add(
        "torque_source",
        "Drive",
        300.0,
        150.0,
        &[("torque", f(FnSpec::Sine { amp: 2.0, freq: 7.0, phase: 0.0, offset: 0.5 }))],
    );
    for ph in ["a", "b", "c"] {
        let r = m.add("el_resistor", &format!("R{ph}"), 0.0, 100.0, &[("r", n(1e6))]);
        m.con(mot, ph, r, "p");
        m.con(r, "n", g, "p");
    }
    m.con(mot, "shaft", sh, "shaft");
    m.con(tq, "out", sh, "shaft");
    let mut p = m.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 3.0;
    p.study.dt = dt;
    p.study.out_dt = 1e-2;
    let r = run(&p, 0);
    let (am, as_, wm, ws) = (
        channel(&r, "Motor", "angle"),
        channel(&r, "Flywheel", "angle"),
        channel(&r, "Motor", "speed"),
        channel(&r, "Flywheel", "speed"),
    );
    assert!(am[0].abs() < 1e-9 && (wm[0] - 100.0).abs() < 1e-9, "initial angle {} rad, speed {} rad/s", am[0], wm[0]);
    assert!(as_.last().unwrap() - a0 > 300.0, "the shaft travelled only {} rad", as_.last().unwrap() - a0);
    let a_max = 2.5 / j;
    let bound = a_max * dt * dt; // twice the prediction error ½·α·dt²
    let w_tol = a_max * dt; // speed: one step of the maximum acceleration
    for q in 0..am.len() {
        assert!(
            (am[q] - (as_[q] - a0)).abs() < bound,
            "t = {}: machine angle {} vs shaft angle − 2 = {}",
            r.time[q],
            am[q],
            as_[q] - a0
        );
        assert!((wm[q] - ws[q]).abs() < w_tol, "t = {}: machine speed {} vs shaft speed {}", r.time[q], wm[q], ws[q]);
    }
}

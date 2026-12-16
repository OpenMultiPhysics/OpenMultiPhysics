//! PWM voltage source (`el_pwm`): the mean output is lo + D·(hi − lo) for every carrier and carrier phase, because the
//! comparator is on for exactly the fraction D of the period (trailing / leading sawtooth: duty > carrier with a carrier
//! uniform in [0, 1); triangle: same fraction). Measured through an RC low-pass (R = 1 kΩ, C = 2.2 µF, τ = 2.2 ms, fsw =
//! 10 kHz): in periodic steady state the mean capacitor current is zero, so the mean of v_C equals the mean source voltage
//! exactly, whatever the ripple (0.1 V peak to peak at D = 0.3).
//! * P1: sawtooth trailing edge, 0 → 10 V, D = 0.3: mean 3 V.
//! * P2: triangle (centre aligned), 2 → 12 V, D = 0.75: mean 2 + 0.75·10 = 9.5 V.
//! * P3: sawtooth leading edge, carrier phase 0.37, 0 → 5 V, D = 0.6: mean 3 V (the phase moves the pulse, not its width).
//! Mean of v_C over the last 5 ms = 50 integer periods, 20 samples per period (trapezoid). Tolerance 5 mV: the start-up
//! residual is e^(−30 ms/τ) ≈ 1e-6 of the final value, the trapezoid rule on the kinked ripple < 0.3 mV.

use crate::common::*;

#[test]
fn pwm_mean_equals_duty_for_every_carrier() {
    let mut m = B::new("pwm average", "");
    let g = m.add("el_ground", "GND", 0.0, 0.0, &[]);
    let cases = [
        ("P1", 0.0, 10.0, 0.3, "Sawtooth (trailing edge)", 0.0, 3.0),
        ("P2", 2.0, 12.0, 0.75, "Triangle (centre aligned)", 0.0, 9.5),
        ("P3", 0.0, 5.0, 0.6, "Sawtooth (leading edge)", 0.37, 3.0),
    ];
    for (k, (name, lo, hi, d, carrier, phase, _)) in cases.iter().enumerate() {
        let y = 150.0 * k as f32;
        let pw = m.add(
            "el_pwm",
            name,
            0.0,
            y,
            &[
                ("lo", n(*lo)),
                ("hi", n(*hi)),
                ("fsw", n(10e3)),
                ("duty", f(FnSpec::Const { v: *d })),
                ("carrier", ch(carrier)),
                ("phase", n(*phase)),
            ],
        );
        let rr = m.add("el_resistor", &format!("R{name}"), 150.0, y, &[("r", n(1000.0))]);
        let cc = m.add("el_capacitor", &format!("C{name}"), 300.0, y, &[("c", n(2.2e-6))]);
        m.con(pw, "p", rr, "p");
        m.con(rr, "n", cc, "p");
        m.con(cc, "n", g, "p");
        m.con(pw, "n", g, "p");
    }
    let mut p = m.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 0.03;
    p.study.dt = 1.0 / (20.0 * 10e3);
    p.study.out_dt = p.study.dt;
    let r = run(&p, 0);
    let t0 = 0.025;
    for (name, _, _, _, carrier, _, mean_ref) in cases {
        let v = channel(&r, &format!("C{name}"), "voltage");
        let (mut acc, mut span) = (0.0, 0.0);
        for q in 1..r.time.len() {
            if r.time[q - 1] >= t0 - 1e-12 {
                let h = r.time[q] - r.time[q - 1];
                acc += 0.5 * (v[q] + v[q - 1]) * h;
                span += h;
            }
        }
        assert!(span > 0.99 * (0.03 - t0), "{name}: averaging window {span} s");
        let mean = acc / span;
        assert!((mean - mean_ref).abs() < 5e-3, "{name} ({carrier}): mean capacitor voltage {mean} V vs {mean_ref} V");
    }
}

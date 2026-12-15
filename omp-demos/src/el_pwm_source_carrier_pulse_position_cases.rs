#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// PWM voltage source with the three carriers. A carrier-compared PWM with duty D has the mean lo + D (hi - lo) and the RMS value sqrt(lo^2 + D (hi^2 - lo^2)) for lo = 0, whatever the carrier; the carrier only places the pulse inside the period (Erickson and Maksimovic, Fundamentals of Power Electronics, ch. 7 and 8, on trailing edge, leading edge and symmetrical modulation).
pub fn build() -> Project {
    let mut b = B::new(
        "PWM voltage source - trailing, leading and centre-aligned carriers (cases)",
        concat!(
            "A PWM voltage source (low level 0 V, high level 10 V, 10 kHz, duty 0.3) loads a 1 kohm resistor. The three cases select the carrier: 'Sawtooth (trailing edge)', 'Sawtooth (leading edge)' and 'Triangle (centre aligned)'; 1 ms (10 periods) with a 1 us step and output step.
",
            "Analytic check: the mean voltage is D V_hi = 3.0 V and the RMS voltage V_hi sqrt(D) = 5.477 V for all three carriers (simulated 3.000 V and 5.477 V over periods 4 to 10, differences below 1e-9). The pulse position differs: with the trailing-edge sawtooth the output is high at the start of each period, from 0 to D T = 30 us; with the leading-edge sawtooth the pulse sits at the end of the period, from (1 - D) T = 70 us to 100 us; the triangle carrier gives a symmetric pulse of the same width centred on the period boundary (high from 85 us to 115 us, i.e. 15 us on either side).",
        ),
    );
    let pwm = b.add(
        "el_pwm",
        "PWM",
        60.0,
        200.0,
        &[
            ("lo", n(0.0)),
            ("hi", n(10.0)),
            ("fsw", n(10000.0)),
            ("duty", fc(0.3)),
            ("carrier", Value::Param("carrier".into())),
            ("phase", n(0.0)),
        ],
    );
    let r = b.add(
        "el_resistor",
        "R",
        300.0,
        200.0,
        &[
            ("r", n(1000.0)),
        ],
    );
    let gnd = b.add(
        "el_ground",
        "GND",
        60.0,
        320.0,
        &[
        ],
    );
    b.con(pwm, "p", r, "p");
    b.con(r, "n", gnd, "p");
    b.con(pwm, "n", gnd, "p");
    b.p.cases.cases = vec![Case { name: "Trailing".into(), active: true }, Case { name: "Leading".into(), active: true }, Case { name: "Triangle".into(), active: true }];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam { name: "carrier".into(), description: String::new(), options: vec!["Sawtooth (trailing edge)".into(), "Sawtooth (leading edge)".into(), "Triangle (centre aligned)".into()], values: vec!["Sawtooth (trailing edge)".into(), "Sawtooth (leading edge)".into(), "Triangle (centre aligned)".into()] },
    ];
    let s = &mut b.p.study;
s.kind = StudyKind::Transient;
s.gravity = [0.0, 0.0, 0.0];
s.t_end = 0.001;
s.dt = 1.0e-6;
s.out_dt = 1.0e-6;
    b.p
}

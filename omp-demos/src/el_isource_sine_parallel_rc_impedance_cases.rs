#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// Parallel RC network driven by a sinusoidal current source (el_isource, wave Sine). In the sinusoidal steady state the voltage is V = I Z with Z = R/(1 + j w R C): |Z| = R/sqrt(1 + (w R C)^2), arg Z = -atan(w R C) (any circuit-theory text, e.g. Nilsson and Riedel, Electric Circuits, ch. 9).
pub fn build() -> Project {
    let mut b = B::new(
        "Sinusoidal current source into a parallel RC - impedance versus frequency (cases)",
        concat!(
            "A sinusoidal current source (amplitude 0.1 A, phase 30 degrees, damping 0) feeds a 100 ohm resistor in parallel with a 10 uF capacitor (corner frequency 1/(2 pi R C) = 159.2 Hz). The three cases set the source frequency to 50, 159.155 and 500 Hz; the simulation runs 100 ms (100 time constants R C = 1 ms) and the last cycles are fitted with a sine and a cosine.
",
            "Analytic check (steady state): |Z| = R/sqrt(1 + (2 pi f R C)^2) = 95.4, 70.7 and 30.3 ohm, so the voltage amplitude is 9.54 V, 7.07 V and 3.03 V, and the voltage lags the current by atan(2 pi f R C) = 17.44, 45.00 and 72.34 degrees. Simulated: 9.539 V, 7.071 V and 3.033 V with lags 17.44, 45.00 and 72.34 degrees (deviation below 0.02 % in amplitude and 0.01 degrees in phase). The time step is 10 us.",
        ),
    );
    let isource = b.add(
        "el_isource",
        "Isource",
        60.0,
        200.0,
        &[
            ("wave", ch("Sine")),
            ("amp", n(0.1)),
            ("freq", Value::Param("f".into())),
            ("phase", n(30.0)),
            ("offset", n(0.0)),
            ("damping", n(0.0)),
            ("delay", n(0.0)),
        ],
    );
    let r = b.add(
        "el_resistor",
        "R",
        300.0,
        200.0,
        &[
            ("r", n(100.0)),
        ],
    );
    let c = b.add(
        "el_capacitor",
        "C",
        300.0,
        320.0,
        &[
            ("c", n(1.0e-5)),
        ],
    );
    let gnd = b.add(
        "el_ground",
        "GND",
        60.0,
        400.0,
        &[
        ],
    );
    b.con(isource, "p", r, "p");
    b.con(isource, "p", c, "p");
    b.con(r, "n", gnd, "p");
    b.con(c, "n", gnd, "p");
    b.con(isource, "n", gnd, "p");
    b.p.cases.cases = vec![Case { name: "50 Hz".into(), active: true }, Case { name: "159.155 Hz".into(), active: true }, Case { name: "500 Hz".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "f".into(), unit: "Hz".into(), description: String::new(), values: vec![50.0, 159.155, 500.0] },
    ];
    let s = &mut b.p.study;
s.kind = StudyKind::Transient;
s.gravity = [0.0, 0.0, 0.0];
s.t_end = 0.1;
s.dt = 1.0e-5;
s.out_dt = 1.0e-5;
    b.p
}

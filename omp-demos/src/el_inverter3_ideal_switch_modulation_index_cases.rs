#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// Two-level three-phase inverter with sinusoidal PWM: in the linear range (m <= 1) the fundamental of the phase voltage with respect to the star point has the peak m Vdc/2 (Mohan, Undeland and Robbins, Power Electronics, ch. 8), and a star R-L load carries I = m Vdc/2 / |R + j w L| at the phase angle atan(w L/R).
pub fn build() -> Project {
    let mut b = B::new(
        "Three-phase inverter with ideal switches - phase current versus modulation index (cases)",
        concat!(
            "A 400 V DC link feeds a two-level three-phase inverter (switching model with 'Ideal switch' devices, R_on = 1 mohm, 5 kHz carrier, SPWM, no dead time, 50 Hz output) and a star-connected 10 ohm + 20 mH load. The case parameter [m] sets the modulation index to 0.3, 0.6 and 0.9. 0.1 s are simulated and the fundamental of phase a is fitted over the last 40 ms (two periods).
",
            "Analytic check: |R + j w L| = |10 + j 6.283| = 11.81 ohm, so the peak phase current is m Vdc/2/11.81 = 5.080, 10.161 and 15.241 A and it lags the phase voltage by atan(w L/R) = 32.14 degrees. Simulated: 5.079, 10.159 and 15.238 A (all within 0.02 %) with a lag of 32.15 degrees.",
        ),
    );
    let vdc = b.add(
        "el_vsource",
        "Vdc",
        60.0,
        140.0,
        &[
            ("dc", n(400.0)),
        ],
    );
    let inverter = b.add(
        "el_inverter3",
        "Inverter",
        260.0,
        140.0,
        &[
            ("model", ch("Switching (PWM, power devices)")),
            ("device", ch("Ideal switch")),
            ("fsw", n(5000.0)),
            ("dead", n(0.0)),
            ("thermal", no()),
            ("modulation", ch("SPWM (sinusoidal)")),
            ("m", Value::Param("m".into())),
            ("f_out", n(50.0)),
            ("r_on", n(0.001)),
        ],
    );
    let gnd = b.add(
        "el_ground",
        "GND",
        60.0,
        300.0,
        &[
        ],
    );
    let ra = b.add(
        "el_resistor",
        "Ra",
        460.0,
        40.0,
        &[
            ("r", n(10.0)),
        ],
    );
    let la = b.add(
        "el_inductor",
        "La",
        600.0,
        40.0,
        &[
            ("l", n(0.02)),
        ],
    );
    let rb = b.add(
        "el_resistor",
        "Rb",
        460.0,
        140.0,
        &[
            ("r", n(10.0)),
        ],
    );
    let lb = b.add(
        "el_inductor",
        "Lb",
        600.0,
        140.0,
        &[
            ("l", n(0.02)),
        ],
    );
    let rc = b.add(
        "el_resistor",
        "Rc",
        460.0,
        240.0,
        &[
            ("r", n(10.0)),
        ],
    );
    let lc = b.add(
        "el_inductor",
        "Lc",
        600.0,
        240.0,
        &[
            ("l", n(0.02)),
        ],
    );
    b.con(vdc, "p", inverter, "dcp");
    b.con(vdc, "n", gnd, "p");
    b.con(inverter, "dcn", gnd, "p");
    b.con(inverter, "a", ra, "p");
    b.con(ra, "n", la, "p");
    b.con(inverter, "b", rb, "p");
    b.con(rb, "n", lb, "p");
    b.con(inverter, "c", rc, "p");
    b.con(rc, "n", lc, "p");
    b.con(la, "n", lb, "n");
    b.con(lb, "n", lc, "n");
    b.p.cases.cases = vec![Case { name: "m = 0.3".into(), active: true }, Case { name: "m = 0.6".into(), active: true }, Case { name: "m = 0.9".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "m".into(), unit: "-".into(), description: String::new(), values: vec![0.3, 0.6, 0.9] },
    ];
    let s = &mut b.p.study;
s.kind = StudyKind::Transient;
s.gravity = [0.0, 0.0, 0.0];
s.t_end = 0.1;
s.dt = 1.0e-5;
s.out_dt = 1.0e-5;
s.circuit.sw_points = 20.0;
    b.p
}

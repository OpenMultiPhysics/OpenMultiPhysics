#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// Half-bridge leg models and carriers: a 400 V link feeds one half bridge (duty 0.4, 10 kHz, no dead time) into a 10 ohm + 5 mH load. The cases select the leg model (Averaged (ideal duty) or
/// Switching (PWM, power devices)), the device (MOSFET or Ideal switch) and the carrier (Triangle (centre aligned), Sawtooth (trailing edge), Sawtooth (leading edge)). In the periodic steady state
/// the mean load voltage is D V_dc; the load current of an RL load has the mean D V_dc/(R + r_on) and the peak-to-peak ripple (V_dc/R)(1 - exp(-D T/tau))(1 - exp(-(1 - D) T/tau))/(1 - exp(-T/tau)) with
/// tau = L/R, T = 1/f_sw, independent of where the pulse sits in the period, i.e. of the carrier (Erickson and Maksimovic, Fundamentals of Power Electronics, ch. 2).
pub fn build() -> Project {
    let mut b = B::new(
        "Half-bridge leg - averaged and switching models, MOSFET and ideal switch, three carriers (cases)",
        concat!(
            "A 400 V DC link, one half bridge (duty 0.4, 10 kHz, dead time 0) and a 10 ohm + 5 mH load (tau = 0.5 ms), 10 ms of simulation. The five cases compare the leg model 'Averaged (ideal duty)' (ideal, lossless, no carrier), the switching model with a 'MOSFET' (generic 650 V / 30 A) under the triangle carrier, and the switching model with an 'Ideal switch' (r_on = 1 mohm) under the 'Triangle (centre aligned)', 'Sawtooth (trailing edge)' and 'Sawtooth (leading edge)' carriers.
",
            "Analytic check (steady state of an RL load, Erickson and Maksimovic): mean load voltage D V_dc = 160 V and mean current D V_dc/(R + r_on) = 15.998 A for the ideal switch (simulated 15.9984 A in all three carrier cases) and exactly 16.000 A with no ripple for the averaged leg. The ripple is the same for every carrier, since the periodic solution only shifts in time: (V_dc/R)(1 - e^(-0.08))(1 - e^(-0.12))/(1 - e^(-0.2)) = 1.9186 A peak to peak (linear approximation V_dc D (1 - D)/(L f) = 1.92 A), simulated 1.9185 A for the three carriers of the ideal switch and 1.9167 A for the MOSFET. The MOSFET leg adds the conduction losses of the generic device: its mean current is 15.879 A (-0.7 %, an effective series resistance of 76 mohm inferred from 160 V/15.879 A - 10 ohm).",
        ),
    );
    let vdc = b.add(
        "el_vsource",
        "Vdc",
        60.0,
        200.0,
        &[
            ("dc", n(400.0)),
        ],
    );
    let half_bridge = b.add(
        "el_half_bridge",
        "Half bridge",
        300.0,
        200.0,
        &[
            ("model", Value::Param("model".into())),
            ("device", Value::Param("device".into())),
            ("carrier", Value::Param("carrier".into())),
            ("fsw", n(10000.0)),
            ("dead", n(0.0)),
            ("duty", fc(0.4)),
            ("thermal", no()),
            ("r_on", n(0.001)),
        ],
    );
    let r_load = b.add(
        "el_resistor",
        "R load",
        560.0,
        200.0,
        &[
            ("r", n(10.0)),
        ],
    );
    let l_load = b.add(
        "el_inductor",
        "L load",
        680.0,
        200.0,
        &[
            ("l", n(0.005)),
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
    b.con(vdc, "p", half_bridge, "dcp");
    b.con(vdc, "n", gnd, "p");
    b.con(half_bridge, "dcn", gnd, "p");
    b.con(half_bridge, "out", r_load, "p");
    b.con(r_load, "n", l_load, "p");
    b.con(l_load, "n", gnd, "p");
    b.p.cases.cases = vec![Case { name: "Averaged".into(), active: true }, Case { name: "MOSFET, triangle".into(), active: true }, Case { name: "Ideal switch, triangle".into(), active: true }, Case { name: "Ideal switch, trailing sawtooth".into(), active: true }, Case { name: "Ideal switch, leading sawtooth".into(), active: true }];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam { name: "model".into(), description: String::new(), options: vec!["Averaged (ideal duty)".into(), "Switching (PWM, power devices)".into()], values: vec!["Averaged (ideal duty)".into(), "Switching (PWM, power devices)".into(), "Switching (PWM, power devices)".into(), "Switching (PWM, power devices)".into(), "Switching (PWM, power devices)".into()] },
        ChoiceCaseParam { name: "device".into(), description: String::new(), options: vec!["MOSFET".into(), "Ideal switch".into()], values: vec!["MOSFET".into(), "MOSFET".into(), "Ideal switch".into(), "Ideal switch".into(), "Ideal switch".into()] },
        ChoiceCaseParam { name: "carrier".into(), description: String::new(), options: vec!["Triangle (centre aligned)".into(), "Sawtooth (trailing edge)".into(), "Sawtooth (leading edge)".into()], values: vec!["Triangle (centre aligned)".into(), "Triangle (centre aligned)".into(), "Triangle (centre aligned)".into(), "Sawtooth (trailing edge)".into(), "Sawtooth (leading edge)".into()] },
    ];
    let s = &mut b.p.study;
s.kind = StudyKind::Transient;
s.gravity = [0.0, 0.0, 0.0];
s.t_end = 0.01;
s.dt = 1.0e-6;
s.out_dt = 2.0e-6;
s.circuit.sw_points = 20.0;
    b.p
}

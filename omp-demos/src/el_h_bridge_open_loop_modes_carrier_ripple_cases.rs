#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// H-bridge open-loop modes: a 400 V link feeds a full bridge (10 kHz, ideal switches, no dead time) into a 10 ohm + 5 mH load. Four cases select the open-loop mode (Complementary legs (duty), Zero, Square wave (phase shift))
/// and the carrier. With bipolar PWM the output is V_ab = (2D - 1) V_dc on average; for D = 0.75 it is 200 V and the load current has the mean 20 A. The ripple of an RL load follows from the exact
/// periodic solution of i' = (v - R i)/L over the on and off intervals (Erickson and Maksimovic, Fundamentals of Power Electronics, ch. 2).
pub fn build() -> Project {
    let mut b = B::new(
        "H-bridge open-loop modes (complementary legs, zero, square wave) and carriers - RL ripple (cases)",
        concat!(
            "A 400 V DC link, one H-bridge (switching model, ideal switches, 10 kHz, no dead time, duty of leg A 0.75) and a 10 ohm + 5 mH load (tau = 0.5 ms), 10 ms, time step 0.25 us. The four cases compare the open-loop modes: bipolar PWM ('Complementary legs (duty)') with a centre-aligned triangle carrier and with a trailing-edge sawtooth, 'Zero' (both legs idle) and 'Square wave (phase shift)' (both legs at 50 % duty in anti-phase).
",
            "Analytic check (steady state of an RL load, Erickson and Maksimovic): complementary legs give V_ab = (2D - 1) V_dc = 200 V on average and a mean current of 200 V/10.001 ohm = 20.0 A (simulated 19.996 A in both carrier cases). The ripple depends on the pulse pattern: with the sawtooth carrier V_ab = +400 V for 50 us and 0 V for 50 us, giving (V_dc/R)(1 - e^(-0.1))^2/(1 - e^(-0.2)) = 1.9983 A peak to peak (simulated 1.9983 A); with the triangle carrier the two legs are centre aligned, V_ab is a 400 V pulse of 25 us twice per period and the ripple is (V_dc/R)(1 - e^(-0.05))^2/(1 - e^(-0.1)) = 0.9998 A (simulated 0.9998 A). 'Zero' gives no output: mean and ripple 0 A. The square wave is +/-400 V at 10 kHz: mean 0 A (simulated -0.0005 A) and ripple 2 (V_dc/R) tanh(T/(4 tau)) = 3.9967 A (simulated 3.9967 A).
",
            "Use a time step of at most 0.25 us for the triangle carrier: with 1 us the simulated ripple is 0.961 A, because the 25 us pulses are no longer resolved well enough.",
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
    let h_bridge = b.add(
        "el_hbridge",
        "H-bridge",
        300.0,
        200.0,
        &[
            ("model", ch("Switching (PWM, power devices)")),
            ("device", ch("Ideal switch")),
            ("fsw", n(10000.0)),
            ("dead", n(0.0)),
            ("thermal", no()),
            ("r_on", n(0.001)),
            ("ctrl", Value::Param("ctrl".into())),
            ("carrier", Value::Param("carrier".into())),
            ("duty", fc(0.75)),
            ("shift", fc(0.0)),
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
    b.con(vdc, "p", h_bridge, "dcp");
    b.con(vdc, "n", gnd, "p");
    b.con(h_bridge, "dcn", gnd, "p");
    b.con(h_bridge, "a", r_load, "p");
    b.con(r_load, "n", l_load, "p");
    b.con(l_load, "n", h_bridge, "b");
    b.p.cases.cases = vec![Case { name: "Complementary, triangle".into(), active: true }, Case { name: "Complementary, sawtooth".into(), active: true }, Case { name: "Zero".into(), active: true }, Case { name: "Square wave".into(), active: true }];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam { name: "ctrl".into(), description: String::new(), options: vec!["Complementary legs (duty)".into(), "Zero".into(), "Square wave (phase shift)".into()], values: vec!["Complementary legs (duty)".into(), "Complementary legs (duty)".into(), "Zero".into(), "Square wave (phase shift)".into()] },
        ChoiceCaseParam { name: "carrier".into(), description: String::new(), options: vec!["Triangle (centre aligned)".into(), "Sawtooth (trailing edge)".into()], values: vec!["Triangle (centre aligned)".into(), "Sawtooth (trailing edge)".into(), "Triangle (centre aligned)".into(), "Triangle (centre aligned)".into()] },
    ];
    let s = &mut b.p.study;
s.kind = StudyKind::Transient;
s.gravity = [0.0, 0.0, 0.0];
s.t_end = 0.01;
s.dt = 2.5e-7;
s.out_dt = 2.5e-7;
s.circuit.sw_points = 20.0;
    b.p
}

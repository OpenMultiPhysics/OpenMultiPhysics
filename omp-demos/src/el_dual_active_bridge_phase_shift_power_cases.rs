#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// Dual-active-bridge phase-shift cases: two H-bridges in 'Square wave (phase shift)' mode drive a series inductance and a 1:1 isolation transformer between two 400 V sources. Bridge 1 is the reference, bridge 2 is delayed by the case parameter phi.
/// The power transferred from V1 to V2 is P = V1 V2 phi (pi - phi)/(2 pi^2 f L) with phi in radians (Kheraluwala et al., 1992, IEEE Trans. Ind. Appl. 28(6); De Doncker et al., 1991, IEEE Trans. Ind. Appl. 27(1)).
pub fn build() -> Project {
    let mut b = B::new(
        "Dual active bridge - power transfer versus phase shift (cases)",
        concat!(
            "Dual active bridge: source V1 (400 V) feeds H-bridge 1, a 50 uH series inductance and a 1:1 ideal transformer; H-bridge 2 (also 400 V, 20 kHz, ideal switches) closes the loop to source V2 (400 V). Both bridges run in 'Square wave (phase shift)' mode, bridge 1 with shift 0 and bridge 2 delayed by the case parameter phi = 15, 30, 45, 60 and 90 degrees.
",
            "Analytic check (single phase shift, lossless): P = V1 V2 phi (pi - phi)/(2 pi^2 f L) with f = 20 kHz and L = 50 uH: 6111, 11111, 15000, 17778 and 20000 W (the maximum is at 90 degrees). Simulated mean powers over the last 1 ms (20 periods), source V1 delivers / source V2 absorbs: 6183/6093, 11259/11157, 15229/14792, 18086/17673 and 20476/19552 W. The mean of the two is 6138, 11208, 15010, 17880 and 20014 W, within 0.4 %, 0.9 %, 0.1 %, 0.6 % and 0.1 % of the formula; the difference between the sources is the ohmic loss (r_on = 1 mohm per switch, 10 mohm in the inductor) at the rms inductor current 16.6, 32.3, 46.9, 60.6 and 84.5 A.
",
            "The simulation time step and the output step are both 0.25 us: with a coarser output step the sampled power is not an average over the switching edges.",
        ),
    );
    let v1 = b.add(
        "el_vsource",
        "V1",
        60.0,
        100.0,
        &[
            ("dc", n(400.0)),
        ],
    );
    let bridge_1 = b.add(
        "el_hbridge",
        "Bridge 1",
        260.0,
        100.0,
        &[
            ("ctrl", ch("Square wave (phase shift)")),
            ("shift", fc(0.0)),
            ("model", ch("Switching (PWM, power devices)")),
            ("device", ch("Ideal switch")),
            ("fsw", n(20000.0)),
            ("dead", n(0.0)),
            ("thermal", no()),
            ("r_on", n(0.001)),
        ],
    );
    let lk = b.add(
        "el_inductor",
        "Lk",
        420.0,
        100.0,
        &[
            ("l", n(5.0e-5)),
            ("r", n(0.01)),
        ],
    );
    let isolation = b.add(
        "el_ideal_transformer",
        "Isolation",
        560.0,
        100.0,
        &[
            ("ratio", n(1.0)),
        ],
    );
    let bridge_2 = b.add(
        "el_hbridge",
        "Bridge 2",
        700.0,
        100.0,
        &[
            ("ctrl", ch("Square wave (phase shift)")),
            ("shift", Value::Param("phi".into())),
            ("model", ch("Switching (PWM, power devices)")),
            ("device", ch("Ideal switch")),
            ("fsw", n(20000.0)),
            ("dead", n(0.0)),
            ("thermal", no()),
            ("r_on", n(0.001)),
        ],
    );
    let v2 = b.add(
        "el_vsource",
        "V2",
        860.0,
        100.0,
        &[
            ("dc", n(400.0)),
        ],
    );
    let gnd1 = b.add(
        "el_ground",
        "GND1",
        60.0,
        260.0,
        &[
        ],
    );
    let gnd2 = b.add(
        "el_ground",
        "GND2",
        860.0,
        260.0,
        &[
        ],
    );
    b.con(v1, "p", bridge_1, "dcp");
    b.con(v1, "n", gnd1, "p");
    b.con(bridge_1, "dcn", gnd1, "p");
    b.con(bridge_1, "a", lk, "p");
    b.con(lk, "n", isolation, "p1");
    b.con(bridge_1, "b", isolation, "n1");
    b.con(isolation, "p2", bridge_2, "a");
    b.con(isolation, "n2", bridge_2, "b");
    b.con(v2, "p", bridge_2, "dcp");
    b.con(v2, "n", gnd2, "p");
    b.con(bridge_2, "dcn", gnd2, "p");
    b.p.cases.cases = vec![Case { name: "15 deg".into(), active: true }, Case { name: "30 deg".into(), active: true }, Case { name: "45 deg".into(), active: true }, Case { name: "60 deg".into(), active: true }, Case { name: "90 deg".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "phi".into(), unit: "deg".into(), description: String::new(), values: vec![15.0, 30.0, 45.0, 60.0, 90.0] },
    ];
    let s = &mut b.p.study;
s.kind = StudyKind::Transient;
s.gravity = [0.0, 0.0, 0.0];
s.t_end = 0.006;
s.dt = 2.5e-7;
s.out_dt = 2.5e-7;
s.circuit.sw_points = 20.0;
    b.p
}

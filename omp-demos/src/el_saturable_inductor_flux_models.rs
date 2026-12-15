#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// A 10 V DC step across a saturable choke (winding resistance 5 mOhm), run with the three saturation models of el_saturable_inductor as cases:
/// smooth L(i) (L0 = 10 mH, L_inf = 1 mH, I_sat = 5 A, n = 1), a flux table psi(i) sampled from the same curve, and a core B-H curve (M19 steel,
/// N = 100, A_c = 2 cm^2, l_c = 10 cm, stacking factor 0.95).
/// Analytic check: d(psi)/dt = V - R*i, so psi(t) = V*t = 10 mWb/ms to within 0.2 % for every model. For the smooth model
/// psi(i) = L_inf*i + (L0 - L_inf)*I_sat*atan(i/I_sat), which gives i = 1.012 A, 2.100 A, 3.359 A at t = 1, 2, 3 ms (integrated ODE: same to 4 digits);
/// the table follows within 0.5 %. The core model has its knee near psi = N*k*A_c*B = 0.03 Wb: the current is 0.11 A at 1 ms, 1.6 A at 3 ms and 17 A at 3.5 ms.
pub fn build() -> Project {
    let mut b = B::new(
        "Saturable inductor - flux-linkage step under three saturation models (cases)",
        "Voltage-step test of the saturable inductor: a 10 V DC source is switched across the choke at t = 0 (winding resistance 5 mΩ, zero initial current) and three cases select the saturation model (Case Setup choice parameter [model]): \"Smooth L(i)\" (L0 = 10 mH, L∞ = 1 mH, I_sat = 5 A, sharpness n = 1), \"Flux table psi(i)\" (a monotone table sampled from the same curve) and \"Core B-H\" (M19 silicon-steel B-H curve, N = 100 turns, A_c = 2 cm², l_c = 10 cm, no gap, stacking factor 0.95). Analytic check: dψ/dt = V − R·i, so the flux linkage is ψ(t) = V·t = 10 mWb per ms (0.2 % lower at 3 ms from the 5 mΩ drop) in all three cases, whatever the current does. For the smooth model ψ(i) = L∞·i + (L0 − L∞)·I_sat·atan(i/I_sat), which gives i = 1.012 A, 2.100 A and 3.359 A at 1, 2 and 3 ms (an RK4 integration of the same ODE agrees to four digits) while the differential inductance falls from 10 mH towards 1 mH; the flux table reproduces it within 0.5 %. The core model stays at a few tenths of an ampere until the flux linkage reaches the knee of the B-H curve (ψ ≈ N·k·A_c·B ≈ 0.03 Wb at B ≈ 1.6 T): the current is 0.11 A at 1 ms, 1.6 A at 3 ms and 17 A at 3.5 ms, an inrush spike limited only by the 5 mΩ resistance. Channels: flux linkage, current, L_diff of the choke.",
    );
    let vstep = b.add("el_vsource", "Vstep", 60.0, 160.0, &[("dc", n(10.0))]);
    let choke = b.add("el_saturable_inductor", "Choke", 300.0, 160.0, &[("model", Value::Param("model".into())), ("l0", n(0.01)), ("l_inf", n(0.001)), ("i_sat", n(5.0)), ("sat_n", n(1.0)), ("material", ch("M19 Silicon Steel")), ("n_turns", n(100.0)), ("a_c", n(0.0002)), ("l_c", n(0.1)), ("gap", n(0.0)), ("k_stack", n(0.95)), ("psi_table", f(FnSpec::Table { pts: vec![[0.0, 0.0], [1.0, 0.009883], [2.0, 0.019123], [5.0, 0.040343], [10.0, 0.059822], [20.0, 0.079662], [40.0, 0.10509], [100.0, 0.168438]] })), ("r", n(0.005)), ("ic", n(0.0))]);
    let gnd = b.add("el_ground", "GND", 180.0, 300.0, &[]);
    b.con(vstep, "p", choke, "p");
    b.con(choke, "n", gnd, "p");
    b.con(vstep, "n", gnd, "p");
    b.p.cases.cases = vec![
        Case { name: "Smooth L(i)".into(), active: true },
        Case { name: "Flux table psi(i)".into(), active: true },
        Case { name: "Core B-H".into(), active: true },
    ];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam { name: "model".into(), description: "saturation model of the choke".into(), options: vec!["Core B-H".into(), "Flux table psi(i)".into(), "Smooth L(i)".into()], values: vec!["Smooth L(i)".into(), "Flux table psi(i)".into(), "Core B-H".into()] },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.0036;
    s.dt = 5e-06;
    s.out_dt = 5e-06;
    b.p
}

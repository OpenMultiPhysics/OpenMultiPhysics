#![allow(unused_imports)]
use super::*;
use crate::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// Three oil lines at 1.3, 1.5 and 1.7 bar with 0.05 % undissolved air by volume at atmospheric pressure; the Henry model dissolves the air below the critical pressure, so the wave speed jumps by a factor of 30 across it.
pub fn build() -> Project {
    let mut b = B::new(
        "Aerated oil - Henry equilibrium air model, wave speed against line pressure",
        "Hydraulic oil (ISO VG 46, 40 °C) with 0.05 % air by volume (0.0005 at atmospheric pressure, isothermal, γ = 1) in three identical 20 m lines (d = 20 mm, wall 2 mm steel, anchored at the upstream end, 40 reaches). The air model is Henry equilibrium: the oil dissolves air up to the critical pressure p_c = p_sat + p_0·α/β, with the Bunsen coefficient β = 0.09 and the saturation pressure p_sat = 1.6 bar, and the mixture is a pure liquid above p_c. The lines operate at 1.3, 1.5 and 1.7 bar, a valve at the end closes in 2 ms and sends a pressure wave back. Check: p_c = 1.6 bar + 1.013 bar·0.0005/0.09 = 1.606 bar. Below it the compressible air that has not dissolved makes the mixture bulk modulus K_m = 1/(1/K_l + α_g/p) very soft and the wave speed low (a = √(K_m/ρ_m / (1 + c·K_m·D/(E·e))), c = 1 - ν/2); above it only the oil remains and the wave speed is that of a stiff liquid line. Analytic and simulated: 37.3 / 42.7 / 1265 m/s at 1.3 / 1.5 / 1.7 bar (the wave speed of the oil in the thin steel pipe, K = 1.5 GPa, ρ = 858 kg/m³), simulated 37.30, 42.72 and 1265.8 m/s. The low pressure lines transmit the surge slowly: the valve closure at t = 0.02 s produces a pressure rise travelling at 40 m/s, while the 1.7 bar line shows the usual fast wave with a period 4L/a = 63 ms. The model clamps the pressure of the mixture at atmospheric when it computes the wave speed.",
    );
    b.add(
        "hyd_setup",
        "HydraulicSettings",
        766.0,
        350.0,
        &[("air_model", ch("Henry equilibrium (air dissolves up to the critical pressure)")), ("air", n(0.0005)), ("gamma", n(1.0)), ("bunsen", n(0.09)), ("p_sat", n(1.6))],
    );
    let c2 = b.add("hyd_ambient", "Reservoir Low", 118.0, 110.0, &[("fluid", ch("Hydraulic oil ISO VG 46")), ("p", fc(1.3)), ("T", fc(313.15))]);
    let c3 = b.add(
        "hyd_pipe",
        "Pipe Low",
        290.0,
        110.0,
        &[
            ("mode", ch("Wave (method of characteristics)")),
            ("len", n(20.0)),
            ("d", n(20.0)),
            ("rough", n(1.5)),
            ("E_wall", n(200.0)),
            ("t_wall", n(2.0)),
            ("poisson", n(0.3)),
            ("nseg", i(40)),
            ("anchoring", ch("Anchored at the upstream end only")),
        ],
    );
    let c4 = b.add("hyd_valve_2way", "Valve Low", 462.0, 110.0, &[("kvs", n(0.2)), ("position", f(FnSpec::Table { pts: vec![[0.0, 1.0], [0.02, 1.0], [0.022, 0.0], [10.0, 0.0]] }))]);
    let c5 = b.add("hyd_ambient", "Outlet Low", 634.0, 110.0, &[("fluid", ch("Hydraulic oil ISO VG 46")), ("p", fc(1.25)), ("T", fc(313.15))]);
    let c6 = b.add("hyd_ambient", "Reservoir Mid", 118.0, 230.0, &[("fluid", ch("Hydraulic oil ISO VG 46")), ("p", fc(1.5)), ("T", fc(313.15))]);
    let c7 = b.add(
        "hyd_pipe",
        "Pipe Mid",
        290.0,
        230.0,
        &[
            ("mode", ch("Wave (method of characteristics)")),
            ("len", n(20.0)),
            ("d", n(20.0)),
            ("rough", n(1.5)),
            ("E_wall", n(200.0)),
            ("t_wall", n(2.0)),
            ("poisson", n(0.3)),
            ("nseg", i(40)),
            ("anchoring", ch("Anchored at the upstream end only")),
        ],
    );
    let c8 = b.add("hyd_valve_2way", "Valve Mid", 462.0, 230.0, &[("kvs", n(0.2)), ("position", f(FnSpec::Table { pts: vec![[0.0, 1.0], [0.02, 1.0], [0.022, 0.0], [10.0, 0.0]] }))]);
    let c9 = b.add("hyd_ambient", "Outlet Mid", 634.0, 230.0, &[("fluid", ch("Hydraulic oil ISO VG 46")), ("p", fc(1.45)), ("T", fc(313.15))]);
    let c10 = b.add("hyd_ambient", "Reservoir High", 118.0, 350.0, &[("fluid", ch("Hydraulic oil ISO VG 46")), ("p", fc(1.7)), ("T", fc(313.15))]);
    let c11 = b.add(
        "hyd_pipe",
        "Pipe High",
        290.0,
        350.0,
        &[
            ("mode", ch("Wave (method of characteristics)")),
            ("len", n(20.0)),
            ("d", n(20.0)),
            ("rough", n(1.5)),
            ("E_wall", n(200.0)),
            ("t_wall", n(2.0)),
            ("poisson", n(0.3)),
            ("nseg", i(40)),
            ("anchoring", ch("Anchored at the upstream end only")),
        ],
    );
    let c12 = b.add("hyd_valve_2way", "Valve High", 462.0, 350.0, &[("kvs", n(0.2)), ("position", f(FnSpec::Table { pts: vec![[0.0, 1.0], [0.02, 1.0], [0.022, 0.0], [10.0, 0.0]] }))]);
    let c13 = b.add("hyd_ambient", "Outlet High", 634.0, 350.0, &[("fluid", ch("Hydraulic oil ISO VG 46")), ("p", fc(1.65)), ("T", fc(313.15))]);
    b.con(c2, "node", c3, "in");
    b.con(c3, "out", c4, "in");
    b.con(c4, "out", c5, "node");
    b.con(c6, "node", c7, "in");
    b.con(c7, "out", c8, "in");
    b.con(c8, "out", c9, "node");
    b.con(c10, "node", c11, "in");
    b.con(c11, "out", c12, "in");
    b.con(c12, "out", c13, "node");
    b.p.cases.cases = ["Case 1"].iter().map(|c| Case { name: c.to_string(), active: true }).collect();
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.3;
    s.dt = 0.0002;
    s.out_dt = 0.001;
    s.gravity = [0.0; 3];
    b.p
}

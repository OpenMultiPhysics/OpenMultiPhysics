#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// Three oil lines at 1.3, 1.5 and 1.7 bar with 0.05 % undissolved air by volume at atmospheric pressure; the Henry model dissolves the air below the critical pressure, so the wave speed jumps by a factor of 30 across it.
pub fn build() -> Project {
    let mut b = B::new(
        "Aerated oil - Henry equilibrium air model, wave speed against line pressure",
        "Hydraulic oil (ISO VG 46, 40 °C, ρ = 857.8 kg/m³, K_l = 1.46 GPa) with 0.05 % free air by volume at atmospheric pressure (θ_free0 = 0.0005, isothermal, γ = 1) in three identical 20 m lines (d = 20 mm, wall 2 mm steel, anchored at the upstream end, 40 reaches). The air model is Henry equilibrium (Gholizadeh et al. 2012): with Bunsen coefficient β = 0.09 and saturation pressure p_sat = 1.6 bar, total gas content is θ_tot = θ_free0 + β·p_sat/p_0 and free gas θ_f(p) = max(θ_tot - β·p/p_0, 0) dissolves completely above the critical pressure p_c = p_sat + p_0·θ_free0/β = 1.606 bar. Below p_c, the free-gas volume ratio V_g = θ_f·(p_0/p)^(1/γ) gives the Henry equilibrium tangent bulk modulus K_e = (1 + V_g)/(1/K_l - dV_g/dp) with -dV_g/dp = (β/p_0)·(p_0/p)^(1/γ) + V_g/(γ·p) (capturing both gas compression and pressure-driven dissolution), yielding K_e = 1.193 MPa at 1.3 bar (V_g = 0.0212) and 1.565 MPa at 1.5 bar (V_g = 0.00634); above p_c all gas is dissolved and K_e = K_l = 1.457 GPa. With the Korteweg thin-wall pipe factor a = √(K_e/ρ / (1 + c·K_e·D/(E·e))), c = 1 - ν/2 = 0.85, the wave speeds at 1.3 / 1.5 / 1.7 bar are 37.30 / 42.71 / 1264.5 m/s (a 30x jump across p_c). The low-pressure lines transmit the 2 ms valve-closure surge at ~40 m/s, while the 1.7 bar line shows the stiff liquid wave with period 4L/a = 63 ms.",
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

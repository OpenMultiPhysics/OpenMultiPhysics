#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};
use omp_core::opt::schema::{
    CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig, SurrogateKind, VarKind,
};

/// Heat sink sizing with a PINN surrogate: Pareto optimization of heat sink area versus power resistor temperature.
/// Analytic check: at 24 V with R(25 C) = 4.8 Ohm and alpha = +0.004 /K, steady-state power is
/// Q = V^2 / (R_0 * (1 + alpha * (T_r - 25))) ~ 103 W near T_r ~ 64 C (nominal a_hs = 0.12 m^2,
/// h_conv = 25 W/(m^2*K), r_tim = 0.10 K/W). Across the interface pad dT_tim = Q * r_tim ~ 10.3 K, and
/// total heat sink conductance G_tot = (h_conv + h_rad) * a_hs with h_rad ~ 4*eps*sigma*T^3 ~ 5.8 W/(m^2*K).
pub fn build() -> Project {
    let mut b = B::new(
        "Heat sink sizing with a PINN surrogate - junction temperature versus area",
        "Electro-thermal sizing of a 4.8 Ω power resistor (α = +0.004 /K, 5 J/K) on a 24 V supply mounted via a thermal interface pad [r_tim] to a 0.3 kg aluminium heat sink cooled by convection [h_conv] over area [a_hs] and radiation (ε = 0.85) to 25 °C air. Multi-fidelity optimization with an MlpPinn surrogate explores the Pareto trade-off between heat sink area [a_hs] and steady resistor temperature under T_r ≤ 85 °C. Analytic steady-state check: at 24 V with α = +0.004 /K, Q ≈ 103 W at ≈ 64 °C nominal; ΔT_tim = Q·r_tim ≈ 10.3 K and total thermal conductance G_tot = (h_conv + h_rad)·a_hs with h_rad ≈ 4εσT³ ≈ 5.8 W/(m²·K).",
    );
    let v = b.add("el_vsource", "Supply", 60.0, 140.0, &[("dc", n(24.0))]);
    let r = b.add("el_resistor", "PowerResistor", 240.0, 140.0, &[("r", n(4.8)), ("thermal", Value::Bool(true)), ("c_th", n(5.0)), ("alpha_r", n(0.004))]);
    let g = b.add("el_ground", "GND", 160.0, 280.0, &[]);
    let tim = b.add("th_conduction", "ThermalPad", 240.0, 320.0, &[("mode", ch("Thermal resistance")), ("r", Value::Param("r_tim".into()))]);
    let hs = b.add("th_mass", "HeatSink", 420.0, 320.0, &[("mode", ch("Mass × specific heat")), ("m", n(0.3)), ("cp", n(900.0)), ("T0", n(298.15))]);
    let conv = b.add("th_convection", "AirCooling", 600.0, 260.0, &[("h", Value::Param("h_conv".into())), ("area", Value::Param("a_hs".into())), ("Tf", f(FnSpec::Const { v: 298.15 }))]);
    let rad = b.add("th_radiation", "Radiation", 600.0, 400.0, &[("emissivity", n(0.85)), ("area", Value::Param("a_hs".into())), ("Tenv", f(FnSpec::Const { v: 298.15 }))]);
    b.con(v, "p", r, "p");
    b.con(r, "n", g, "p");
    b.con(v, "n", g, "p");
    b.con(r, "heat", tim, "a");
    b.con(tim, "b", hs, "node");
    b.con(conv, "surface", hs, "node");
    b.con(rad, "surface", hs, "node");

    b.p.cases.cases = vec![Case { name: "Nominal".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "a_hs".into(), unit: "m²".into(), description: "heat sink surface area".into(), values: vec![0.12] },
        CaseParam { name: "h_conv".into(), unit: "W/(m²·K)".into(), description: "convective heat transfer coefficient".into(), values: vec![25.0] },
        CaseParam { name: "r_tim".into(), unit: "K/W".into(), description: "thermal interface pad resistance".into(), values: vec![0.10] },
    ];
    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar { param: "a_hs".into(), kind: VarKind::Continuous { lo: 0.04, hi: 0.24, log_scale: false }, unit: "m²".into(), initial: Some(0.12) },
            DesignVar { param: "h_conv".into(), kind: VarKind::Continuous { lo: 12.0, hi: 55.0, log_scale: false }, unit: "W/(m²·K)".into(), initial: Some(25.0) },
            DesignVar { param: "r_tim".into(), kind: VarKind::Continuous { lo: 0.05, hi: 0.35, log_scale: false }, unit: "K/W".into(), initial: Some(0.10) },
        ],
        objectives: vec![
            Objective { name: "Heat sink area".into(), expr: "a_hs".into(), goal: OptGoal::Minimize, weight: 1.0, unit: "m²".into() },
            Objective { name: "Resistor temperature".into(), expr: "final(\"PowerResistor.temperature\")".into(), goal: OptGoal::Minimize, weight: 1.0, unit: "°C".into() },
        ],
        constraints: vec![Constraint {
            name: "Resistor temp <= 85 C".into(),
            expr: "final(\"PowerResistor.temperature\")".into(),
            op: CmpOp::Le,
            limit: 85.0,
            tol: 0.0,
        }],
        settings: OptSettings {
            method: OptMethod::MultiFidelity,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 16,
            max_evals: 22,
            surrogate: SurrogateConfig { kind: SurrogateKind::MlpPinn, verify_top_k: 6, ..Default::default() },
            ..Default::default()
        },
    });
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 500.0;
    s.dt = 1.0;
    s.out_dt = 5.0;
    s.gravity = [0.0; 3];
    b.p
}

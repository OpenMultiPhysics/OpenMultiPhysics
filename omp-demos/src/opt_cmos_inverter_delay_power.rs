#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};
use omp_core::opt::schema::{CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, VarKind};

/// Electro-thermal MOSFET inverter stage: two-objective Pareto optimization of switching delay vs power.
/// Analytic check: at 100 kHz (T/2 = 5 us) and C_load = 50 nF, rising-edge RC constant tau = R_pull*C_load
/// yields normalized delay deficit ~ (tau/T)*(1 - exp(-T/(2*tau))), while power ~ V_dd^2/(2*R_pull) + C_load*V_dd^2*f.
pub fn build() -> Project {
    let mut b = B::new(
        "Electro-thermal MOSFET inverter - switching delay versus power (Pareto)",
        "Electro-thermal switching inverter stage (100 kHz, C_load = 50 nF, C_gate = 1 nF) coupled through the MOSFET heat interface to a lumped package thermal mass (2e-5 J/K) and convective cooling (50 W/(m²·K) over 10 cm² to 40 °C air). NSGA-II sweeps supply voltage [v_dd] in [5, 15] V and pull-up resistance [r_pull] in [30, 300] Ω to trace the Pareto front between normalized rising-edge delay deficit (0.5·v_dd − mean(V_out))/v_dd and average supply power, subject to Q1 peak junction temperature ≤ 95 °C. Analytic check: τ = R_pull·C_load gives delay deficit ≈ (τ/T)·(1 − exp(−T/(2τ))) (≈ 0.29 at R_pull = 80 Ω) and total power P ≈ V_dd²/(2·R_pull) + C_load·V_dd²·f (≈ 1.13 W at 10 V, 80 Ω).",
    );
    let vdd = b.add("el_vsource", "Vdd", 80.0, 100.0, &[("wave", ch("DC")), ("dc", Value::Param("v_dd".into()))]);
    let vin = b.add(
        "el_vsource",
        "Vin",
        80.0,
        280.0,
        &[("wave", ch("Pulse")), ("v1", n(0.0)), ("v2", n(10.0)), ("rise", n(5e-9)), ("fall", n(5e-9)), ("width", n(5e-6)), ("period", n(1e-5))],
    );
    let rg = b.add("el_resistor", "Rgate", 240.0, 280.0, &[("r", n(20.0))]);
    let cg = b.add("el_capacitor", "Cgate", 240.0, 420.0, &[("c", n(1e-9))]);
    let rp = b.add("el_resistor", "Rpull", 240.0, 100.0, &[("r", Value::Param("r_pull".into()))]);
    let q1 = b.add(
        "el_mosfet",
        "Q1",
        420.0,
        220.0,
        &[
            ("preset", ch("Custom")),
            ("vth", n(2.5)),
            ("rds_on", n(0.25)),
            ("tc_r", n(0.006)),
            ("eon", n(0.002)),
            ("eoff", n(0.002)),
            ("err", n(0.0)),
            ("i_ref", n(1.0)),
            ("v_ref", n(10.0)),
            ("thermal", Value::Bool(true)),
            ("rth_jc", n(2.0)),
            ("tau1", n(1e-4)),
            ("tau2", n(5e-3)),
            ("r_ca", n(10.0)),
        ],
    );
    let cl = b.add("el_capacitor", "Cload", 600.0, 160.0, &[("c", n(50e-9))]);
    let gnd = b.add("el_ground", "GND", 420.0, 420.0, &[]);
    let pkg = b.add("th_mass", "Package", 420.0, 540.0, &[("mode", ch("Heat capacity")), ("c", n(2e-5)), ("T0", n(313.15))]);
    let conv = b.add("th_convection", "Cooling", 600.0, 540.0, &[("h", n(50.0)), ("area", n(1e-3))]);
    let amb = b.add("th_temperature", "Ambient", 780.0, 540.0, &[("T", f(FnSpec::Const { v: 313.15 }))]);

    b.con(vdd, "p", rp, "p");
    b.con(rp, "n", q1, "d");
    b.con(q1, "d", cl, "p");
    b.con(vin, "p", rg, "p");
    b.con(rg, "n", q1, "g");
    b.con(q1, "g", cg, "p");
    b.con(vdd, "n", gnd, "p");
    b.con(vin, "n", gnd, "p");
    b.con(cg, "n", gnd, "p");
    b.con(q1, "s", gnd, "p");
    b.con(cl, "n", gnd, "p");
    b.con(q1, "heat", pkg, "node");
    b.con(pkg, "node", conv, "surface");
    b.con(conv, "fluid", amb, "node");

    b.p.cases.cases = vec![Case { name: "Nominal".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "v_dd".into(), unit: "V".into(), description: "supply voltage".into(), values: vec![10.0] },
        CaseParam { name: "r_pull".into(), unit: "Ω".into(), description: "pull-up resistance".into(), values: vec![80.0] },
    ];
    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar { param: "v_dd".into(), kind: VarKind::Continuous { lo: 5.0, hi: 15.0, log_scale: false }, unit: "V".into(), initial: Some(10.0) },
            DesignVar { param: "r_pull".into(), kind: VarKind::Continuous { lo: 30.0, hi: 300.0, log_scale: false }, unit: "Ω".into(), initial: Some(80.0) },
        ],
        objectives: vec![
            Objective {
                name: "Delay deficit".into(),
                expr: "(0.5 * v_dd - mean(\"Cload.voltage\")) / v_dd".into(),
                goal: OptGoal::Minimize,
                weight: 1.0,
                unit: String::new(),
            },
            Objective {
                name: "Average power".into(),
                expr: "mean(\"Vdd.power delivered\")".into(),
                goal: OptGoal::Minimize,
                weight: 1.0,
                unit: "W".into(),
            },
        ],
        constraints: vec![Constraint {
            name: "Junction temp <= 95 C".into(),
            expr: "metric(\"Q1.peak junction temperature\")".into(),
            op: CmpOp::Le,
            limit: 95.0,
            tol: 0.0,
        }],
        settings: OptSettings {
            method: OptMethod::Nsga2,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 12,
            max_evals: 36,
            ..Default::default()
        },
    });
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.circuit.sw_points = 10.0;
    s.t_end = 3e-4;
    s.dt = 5e-7;
    s.out_dt = 5e-7;
    b.p
}

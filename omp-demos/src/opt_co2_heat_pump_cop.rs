#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};
use omp_core::opt::schema::{CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig, SurrogateKind, VarKind};

/// Transcritical CO2 (R-744) heat pump water heater: optimal gas cooler pressure (Static study).
/// Reference check: heating COP peaks at ~2.843 around p_gc ~ 100-103 bar (vs 2.74 at 80 bar, 2.76 at 120 bar).
pub fn build() -> Project {
    let mut b = B::new(
        "Transcritical CO2 heat pump - optimal gas cooler pressure",
        "Air-to-water transcritical R-744 (CO2) heat pump water heater in steady-state operation (7 cm³ rotary compressor at 3000 rpm, η_is = 0.7, counter-flow gas cooler UA = 1 kW/K heating 0.02 kg/s water from 15 °C, internal heat exchanger ε = 0.5, 7 °C outdoor air evaporator). Because CO2 rejects heat above the critical point (73.8 bar, 31.1 °C), the high pressure [p_gc] in [75e5, 130e5] Pa is optimized to maximize heating COP while delivering hot water ≥ 65 °C (338.15 K). Reference check: heating COP exhibits the classical transcritical peak of ≈ 2.84 at p_gc* ≈ 100–103 bar (compared to 2.74 at 80 bar and 2.76 at 120 bar).",
    );
    let comp = b.add(
        "ref_compressor",
        "Compressor",
        120.0,
        240.0,
        &[
            ("fluid", ch("R-744 (carbon dioxide)")),
            ("disp", n(7.0)),
            ("eta_is", n(0.7)),
            ("clearance", n(0.03)),
            ("n_poly", n(1.2)),
            ("eta_v_k", n(0.95)),
            ("f_loss", n(0.1)),
            ("eta_motor", n(0.9)),
            ("drive", ch("Speed over time")),
            ("rpm", f(FnSpec::Const { v: 3000.0 })),
        ],
    );
    let gc = b.add(
        "ref_condenser",
        "GasCooler",
        380.0,
        140.0,
        &[
            ("ua", n(1000.0)),
            ("ua1", n(1.0)),
            ("nseg", i(60)),
            ("vol", n(0.6)),
            ("flow", n(0.02)),
            ("cp", n(4180.0)),
            ("arrangement", ch("Counter flow")),
            ("T_in", f(FnSpec::Const { v: 288.15 })),
        ],
    );
    let ihx = b.add("ref_ihx", "InternalHX", 640.0, 240.0, &[("eps", n(0.5))]);
    let valve = b.add("ref_valve", "HighPressureValve", 900.0, 240.0, &[("mode", ch("High-pressure control (setpoint)")), ("p_set", Value::Param("p_gc".into()))]);
    let evap = b.add(
        "ref_evaporator",
        "Evaporator",
        640.0,
        420.0,
        &[("ua", n(450.0)), ("ua1", n(0.4)), ("vol", n(1.2)), ("flow", n(0.5)), ("cp", n(1006.0)), ("T_in", f(FnSpec::Const { v: 280.15 }))],
    );
    let acc = b.add("ref_accumulator", "Accumulator", 380.0, 420.0, &[]);
    b.con(comp, "out", gc, "in");
    b.con(gc, "out", ihx, "hot_in");
    b.con(ihx, "hot_out", valve, "in");
    b.con(valve, "out", evap, "in");
    b.con(evap, "out", acc, "in");
    b.con(acc, "out", ihx, "cold_in");
    b.con(ihx, "cold_out", comp, "in");

    b.p.cases.cases = vec![Case { name: "Nominal".into(), active: true }];
    b.p.cases.params = vec![CaseParam { name: "p_gc".into(), unit: "Pa".into(), description: "gas cooler (high) pressure setpoint".into(), values: vec![100e5] }];
    b.p.opt = Some(OptSetup {
        vars: vec![DesignVar {
            param: "p_gc".into(),
            kind: VarKind::Continuous { lo: 75e5, hi: 130e5, log_scale: false },
            unit: "Pa".into(),
            initial: Some(90e5),
        }],
        objectives: vec![Objective {
            name: "COP heating".into(),
            expr: "metric(\"Compressor.COP heating\")".into(),
            goal: OptGoal::Maximize,
            weight: 1.0,
            unit: "-".into(),
        }],
        constraints: vec![Constraint {
            name: "Hot water >= 65 C".into(),
            expr: "final(\"GasCooler.secondary outlet temperature\")".into(),
            op: CmpOp::Ge,
            limit: 338.15,
            tol: 0.0,
        }],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 8,
            max_evals: 20,
            surrogate: SurrogateConfig { kind: SurrogateKind::GpMatern52, ..Default::default() },
            ..Default::default()
        },
    });
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}

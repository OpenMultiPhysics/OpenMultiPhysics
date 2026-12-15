#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};
use omp_core::opt::schema::{
    CmpOp, Constraint, CorrelationSpec, Distribution, McOutputSpec, McSampler, McSettings, McSetup, SurrogateKind, UncertainVar,
};

/// Transcritical CO2 (R-744) heat pump water heater: correlated Monte Carlo COP & reliability UQ with PCE surrogate and Sobol indices (Static study).
/// Analytic / reference check:
/// - Carnot / Lorenz heating COP upper bound for 7 C (280.15 K) outdoor air heating tap water from 15 C (288.15 K) to ~81 C (354.15 K):
///   log-mean sink T_H,lm = (354.15 - 288.15) / ln(354.15 / 288.15) = 320.0 K (46.9 C), so
///   COP_Lorenz = T_H,lm / (T_H,lm - T_C) = 320.0 / 39.85 = 8.03 (outlet-sink Carnot COP = 354.15 / 74.0 = 4.79).
/// - Nominal operating point (T_amb = 280.15 K, eta_is = 0.70, UA_evap = 450 W/K, p_gc = 100 bar):
///   heating COP ~ 2.84 (second-law efficiency ~ 0.35), heating capacity ~ 5.5 kW, water outlet ~ 81 C.
pub fn build() -> Project {
    let mut b = B::new(
        "Transcritical CO2 heat pump - correlated Monte Carlo COP uncertainty",
        "Air-to-water transcritical R-744 (CO2) heat pump water heater in steady-state operation (7 cm³ rotary compressor at 3000 rpm, counter-flow gas cooler UA = 1 kW/K heating 0.02 kg/s water from 15 °C, internal heat exchanger ε = 0.5, fin-and-tube outdoor air evaporator, suction accumulator, and high-pressure control valve). A 256-sample Sobol Monte Carlo + PCE surrogate analysis (40 physics training runs) propagates correlated uncertainties in outdoor air temperature [t_amb] ~ TN(280.15, 3.5; 268.15, 292.15) K, compressor isentropic efficiency [eta_comp] ~ Beta(5, 5; 0.58, 0.82), evaporator conductance [ua_evap] ~ TN(450, 55; 280, 620) W/K, and gas cooler pressure setpoint [p_gc] ~ TN(100, 4.5; 86, 114) bar, with positive frosting correlation ρ(t_amb, ua_evap) = +0.40 (colder air degrades outdoor coil UA). Carnot / Lorenz upper bound: for 7 °C outdoor air heating water from 15 °C to ≈ 81 °C (log-mean sink 46.9 °C), COP_Lorenz = 320.0 / (320.0 − 280.15) = 8.03 (outlet Carnot COP = 4.79). Nominal cycle check: heating COP ≈ 2.84 (η_II ≈ 0.35), heating capacity ≈ 5.5 kW, water outlet ≈ 81 °C; UQ tracks heating COP (LSL = 2.50), heating capacity (LSL = 4500 W), and compressor discharge temperature (USL = 403.15 K / 130 °C) with Sobol sensitivity indices and reliability failure probability.",
    );

    let comp = b.add(
        "ref_compressor",
        "Compressor",
        120.0,
        240.0,
        &[
            ("fluid", ch("R-744 (carbon dioxide)")),
            ("disp", n(7.0)),
            ("eta_is", Value::Param("eta_comp".into())),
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
    let valve = b.add(
        "ref_valve",
        "HighPressureValve",
        900.0,
        240.0,
        &[("mode", ch("High-pressure control (setpoint)")), ("p_set", Value::Param("p_gc".into()))],
    );
    let evap = b.add(
        "ref_evaporator",
        "Evaporator",
        640.0,
        420.0,
        &[
            ("ua", Value::Param("ua_evap".into())),
            ("ua1", n(0.4)),
            ("vol", n(1.2)),
            ("flow", n(0.5)),
            ("cp", n(1006.0)),
            ("T_in", Value::Param("t_amb".into())),
        ],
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
    b.p.cases.params = vec![
        CaseParam { name: "t_amb".into(), unit: "K".into(), description: "outdoor air inlet temperature".into(), values: vec![280.15] },
        CaseParam { name: "eta_comp".into(), unit: "-".into(), description: "compressor isentropic efficiency".into(), values: vec![0.70] },
        CaseParam { name: "ua_evap".into(), unit: "W/K".into(), description: "evaporator overall conductance UA".into(), values: vec![450.0] },
        CaseParam { name: "p_gc".into(), unit: "Pa".into(), description: "gas cooler high-pressure setpoint".into(), values: vec![100e5] },
    ];

    b.p.mc = Some(McSetup {
        vars: vec![
            UncertainVar {
                param: "t_amb".into(),
                unit: "K".into(),
                dist: Distribution::TruncatedNormal { mean: 280.15, std: 3.5, lo: 268.15, hi: 292.15 },
            },
            UncertainVar {
                param: "eta_comp".into(),
                unit: "-".into(),
                dist: Distribution::Beta { alpha: 5.0, beta: 5.0, lo: 0.58, hi: 0.82 },
            },
            UncertainVar {
                param: "ua_evap".into(),
                unit: "W/K".into(),
                dist: Distribution::TruncatedNormal { mean: 450.0, std: 55.0, lo: 280.0, hi: 620.0 },
            },
            UncertainVar {
                param: "p_gc".into(),
                unit: "Pa".into(),
                dist: Distribution::TruncatedNormal { mean: 100e5, std: 4.5e5, lo: 86e5, hi: 114e5 },
            },
        ],
        correlations: CorrelationSpec { pairs: vec![("t_amb".into(), "ua_evap".into(), 0.40)] },
        outputs: vec![
            McOutputSpec {
                name: "Heating COP".into(),
                expr: "metric(\"Compressor.COP heating\")".into(),
                unit: "-".into(),
                lsl: Some(2.50),
                usl: None,
            },
            McOutputSpec {
                name: "Heating capacity".into(),
                expr: "metric(\"Compressor.heating capacity\")".into(),
                unit: "W".into(),
                lsl: Some(4500.0),
                usl: None,
            },
            McOutputSpec {
                name: "Discharge temperature".into(),
                expr: "final(\"Compressor.discharge temperature\")".into(),
                unit: "K".into(),
                lsl: None,
                usl: Some(403.15),
            },
        ],
        constraints: vec![
            Constraint {
                name: "Heating COP >= 2.50".into(),
                expr: "metric(\"Compressor.COP heating\")".into(),
                op: CmpOp::Ge,
                limit: 2.50,
                tol: 0.0,
            },
            Constraint {
                name: "Discharge temperature <= 403.15 K".into(),
                expr: "final(\"Compressor.discharge temperature\")".into(),
                op: CmpOp::Le,
                limit: 403.15,
                tol: 0.0,
            },
        ],
        settings: McSettings {
            sampler: McSampler::Sobol,
            n_samples: 256,
            seed: 42,
            use_surrogate: true,
            surrogate_train_samples: 40,
            surrogate_kind: SurrogateKind::Pce,
            compute_sobol: true,
            ..Default::default()
        },
    });

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}

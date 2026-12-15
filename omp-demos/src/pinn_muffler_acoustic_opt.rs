#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, Project, StudyKind, Value};
use omp_core::opt::schema::{
    CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig, SurrogateKind, VarKind,
};

/// Expansion chamber muffler tuning with a PINN surrogate: maximize 300 Hz transmission loss under a volume limit.
/// Analytic check: TL(f) = 10*log10(1 + 0.25*(m - 1/m)^2 * sin^2(2*pi*f*L/c)) with area ratio m = (d_ch/0.04)^2
/// and c ~ 346 m/s. Quarter-wave peak at 300 Hz gives L* = c / (4*300) ~ 0.288 m, and the 4.5 L volume limit
/// gives d_ch ~ 0.141 m (m ~ 12.4) and TL ~ 16 dB.
pub fn build() -> Project {
    let mut b = B::new(
        "Expansion chamber muffler tuning with a PINN surrogate",
        "Frequency-domain plane-wave acoustic tuning of a simple expansion chamber muffler (40 mm inlet and outlet pipes, 0.5 m each, anechoic source and open-end termination in 25 °C air) using MultiFidelity optimization with an MlpPinn surrogate. Design variables chamber length [l_ch] in [0.12, 0.50] m and diameter [d_ch] in [0.08, 0.16] m maximize transmission loss at 300 Hz subject to chamber volume ≤ 4.5 L. Analytic check: TL(f) = 10·log10(1 + ¼(m − 1/m)²·sin²(2πfL/c)) with m = (d_ch/0.04)² and c ≈ 346 m/s; the quarter-wave peak at 300 Hz gives L* = c/(4·300) ≈ 0.288 m and the volume cap gives d_ch ≈ 0.141 m, TL ≈ 16 dB.",
    );
    let src = b.add("gas_source", "Source", 100.0, 100.0, &[("q_amp", n(1e-4)), ("anechoic", Value::Bool(true))]);
    let inlet = b.add("gas_pipe", "Inlet", 280.0, 100.0, &[("length", n(0.5)), ("d_a", n(0.04)), ("d_b", n(0.04)), ("ncells", i(10)), ("losses", Value::Bool(true))]);
    let mu = b.add("gas_muffler", "Chamber", 460.0, 100.0, &[("length", Value::Param("l_ch".into())), ("d", Value::Param("d_ch".into())), ("dx", n(0.01))]);
    let outlet = b.add("gas_pipe", "Outlet", 640.0, 100.0, &[("length", n(0.5)), ("d_a", n(0.04)), ("d_b", n(0.04)), ("ncells", i(10)), ("losses", Value::Bool(true))]);
    let amb = b.add("gas_ambient", "Open end", 820.0, 100.0, &[("term", ch("Anechoic"))]);
    b.con(src, "node", inlet, "a");
    b.con(inlet, "b", mu, "in");
    b.con(mu, "out", outlet, "a");
    b.con(outlet, "b", amb, "node");
    b.add("gas_setup", "GasSetup", 460.0, 260.0, &[]);

    b.p.cases.cases = vec![Case { name: "Nominal".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "l_ch".into(), unit: "m".into(), description: "expansion chamber length".into(), values: vec![0.30] },
        CaseParam { name: "d_ch".into(), unit: "m".into(), description: "expansion chamber diameter".into(), values: vec![0.12] },
    ];
    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar { param: "l_ch".into(), kind: VarKind::Continuous { lo: 0.12, hi: 0.50, log_scale: false }, unit: "m".into(), initial: Some(0.30) },
            DesignVar { param: "d_ch".into(), kind: VarKind::Continuous { lo: 0.08, hi: 0.16, log_scale: false }, unit: "m".into(), initial: Some(0.12) },
        ],
        objectives: vec![Objective {
            name: "Transmission loss at 300 Hz".into(),
            expr: "spectrum_at(\"Source.transmission loss\", 300.0)".into(),
            goal: OptGoal::Maximize,
            weight: 1.0,
            unit: "dB".into(),
        }],
        constraints: vec![Constraint {
            name: "Chamber volume <= 4.5 L".into(),
            expr: "0.25 * pi * d_ch * d_ch * l_ch * 1000.0".into(),
            op: CmpOp::Le,
            limit: 4.5,
            tol: 0.0,
        }],
        settings: OptSettings {
            method: OptMethod::MultiFidelity,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 14,
            max_evals: 22,
            surrogate: SurrogateConfig { kind: SurrogateKind::MlpPinn, verify_top_k: 4, ..Default::default() },
            ..Default::default()
        },
    });
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.f_min = 50.0;
    s.f_max = 1000.0;
    s.n_freq = 191;
    s.freq_log = false;
    s.gravity = [0.0; 3];
    b.p
}

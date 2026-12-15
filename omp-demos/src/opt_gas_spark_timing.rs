#![allow(unused_imports)]
use super::engine_kit::{self as ek, Engine};
use super::*;
use omp_core::model::{Case, CaseParam, FnSpec, Project, Value};
use omp_core::opt::schema::{CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig, SurrogateKind, VarKind};

/// Spark advance and equivalence-ratio optimization on a single-cylinder SI engine at 3000 rpm WOT.
/// Reference check: at 20 deg BTDC and phi = 1.0, IMEP = 12.19 bar (knock integral 0.40, peak p = 64.0 bar).
/// Bayesian optimization raises IMEP to ~12.95 bar near adv ~ 26 deg BTDC, phi ~ 1.07 at the 80 bar limit.
pub fn build() -> Project {
    let mut b = B::new(
        "Spark timing and mixture optimization - MBT under knock and pressure limits",
        "Single-cylinder 0.5 L spark-ignition engine (86 × 86 mm, CR 11, CH4) at 3000 rpm and wide-open throttle. Bayesian optimization searches spark advance [adv] in [5, 45]° BTDC and equivalence ratio [phi] in [0.75, 1.2] to maximize net IMEP subject to knock integral ≤ 0.9 and peak cylinder pressure ≤ 80 bar. Reference check: nominal (20° BTDC, φ = 1.0) yields IMEP = 12.19 bar, p_max = 64.0 bar, knock integral = 0.40; slightly rich fueling (φ ≈ 1.07) and advanced timing (≈ 26° BTDC) maximize indicated work up to ≈ 12.95 bar right against the 80 bar structural pressure limit.",
    );
    let eng = Engine { bore: 0.086, stroke: 0.086, rod: 0.145, cr: 11.0, valves: [(0.032, 0.009), (0.028, 0.0085)], runner: (0.3, 0.036), primary: (0.45, 0.032), inj_rate: 4e-3, fuel: "CH4", burn_dur: 42.0 };
    let (thr, plen) = ek::intake(&mut b, 60.0, 300.0, 0.05, 1.5e-3);
    let ecu = ek::ecu(
        &mut b,
        520.0,
        80.0,
        thr,
        plen,
        FnSpec::Const { v: 100.0 },
        &[("adv_mode", ch("Constant")), ("advance", Value::Param("adv".into())), ("phi_target", Value::Param("phi".into())), ("closed_loop", Value::Bool(false)), ("dfco", Value::Bool(false))],
    );
    let (cyl, prim) = ek::cylinder(&mut b, &eng, 1, 0.0, 560.0, 300.0, plen, ecu, None);
    if let Some(c) = b.p.components.iter_mut().find(|c| c.id == cyl) {
        c.params.insert("rpm".into(), n(3000.0));
    }
    if let Some(c) = b.p.components.iter_mut().find(|c| c.name == "Injector1") {
        c.params.insert("film_x".into(), n(0.0));
    }
    ek::exhaust(&mut b, "", 1100.0, 300.0, &[prim], Some(ecu), 0.04, eng.fuel);

    b.p.cases.cases = vec![Case { name: "Nominal".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "adv".into(), unit: "deg BTDC".into(), description: "spark advance".into(), values: vec![20.0] },
        CaseParam { name: "phi".into(), unit: "-".into(), description: "target equivalence ratio".into(), values: vec![1.0] },
    ];
    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar { param: "adv".into(), kind: VarKind::Continuous { lo: 5.0, hi: 45.0, log_scale: false }, unit: "deg BTDC".into(), initial: Some(20.0) },
            DesignVar { param: "phi".into(), kind: VarKind::Continuous { lo: 0.75, hi: 1.2, log_scale: false }, unit: "-".into(), initial: Some(1.0) },
        ],
        objectives: vec![Objective {
            name: "IMEP".into(),
            expr: "metric(\"Cylinder1.IMEP (net, last cycle)\")".into(),
            goal: OptGoal::Maximize,
            weight: 1.0,
            unit: "bar".into(),
        }],
        constraints: vec![
            Constraint { name: "Knock limit".into(), expr: "metric(\"Cylinder1.knock integral (last combustion)\")".into(), op: CmpOp::Le, limit: 0.9, tol: 0.0 },
            Constraint { name: "Peak cylinder pressure".into(), expr: "metric(\"Cylinder1.peak pressure\")".into(), op: CmpOp::Le, limit: 80.0, tol: 0.0 },
        ],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 6,
            max_evals: 16,
            surrogate: SurrogateConfig { kind: SurrogateKind::GpMatern52, ..Default::default() },
            ..Default::default()
        },
    });
    ek::finish(&mut b, 0.25, 2e-4);
    b.p
}

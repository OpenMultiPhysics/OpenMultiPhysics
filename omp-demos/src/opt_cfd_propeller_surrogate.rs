#![allow(unused_imports)]
use super::*;
use omp_core::geom::{GeomDim, GeomOp, GeometryAsset, ParamNum};
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};
use omp_core::opt::schema::{CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig, SurrogateKind, VarKind};

/// Propeller blade and RPM optimization using Bayesian Optimization with a GP Matern-5/2 surrogate.
/// Reference check: at nominal 6000 rpm (D = 0.254 m, pitch = 0.114 m, chord = 0.025 m),
/// BET + `omp-lbm` yields thrust ~ 2.81 N, figure of merit FM ~ 0.66, and FW-H tonal OASPL ~ 58.5 dB.
pub fn build() -> Project {
    let mut b = B::new(
        "Propeller blade and RPM optimization - GP surrogate screening",
        "A 10 in two-blade propeller (D = 0.254 m) in a 3D `omp-lbm` actuator-disk lattice driven by a Chrono speed-controlled motor on a spring load cell. Bayesian optimization with a Matérn-5/2 Gaussian Process surrogate explores rotor speed [rpm] in [4000, 8000] rpm, geometric pitch [pitch] in [0.07, 0.18] m, and root chord [chord] in [0.015, 0.045] m to maximize static thrust and figure of merit subject to FW-H tonal OASPL ≤ 65 dB at 1 m. Reference check: nominal (6000 rpm, 0.114 m pitch, 0.025 m root chord) yields T ≈ 2.81 N, Q ≈ 0.0324 N·m, FM = T^1.5/(P·√(2ρA)) ≈ 0.66, and tonal OASPL ≈ 58.5 dB.",
    );
    let gnd = b.add("ground", "Ground", 80.0, 420.0, &[]);
    let stand = b.add("body", "Stand", 380.0, 260.0, &[("mass", n(0.6)), ("pos", v3(0.35, 0.0, 0.0))]);
    b.set_geom(stand, box_asset("Stand", [0.0; 3], [0.08, 0.06, 0.06], [0.0; 3]));
    let rail = b.add("prismatic", "Rail", 240.0, 420.0, &[("pos", v3(0.35, 0.0, 0.0)), ("axis", v3(1.0, 0.0, 0.0))]);
    let cell = b.add("tsda", "Load cell", 520.0, 420.0, &[("pa", v3(0.35, 0.0, 0.0)), ("pb", v3(0.45, 0.0, 0.0)), ("k", n(2.0e4)), ("c", n(150.0))]);
    let sh = b.add("shaft", "Prop shaft", 120.0, 100.0, &[("inertia", n(2.0e-4))]);
    let mot = b.add("motor_speed", "Motor", 120.0, 240.0, &[("speed", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.06, y1: 6000.0 * std::f64::consts::PI / 30.0 }))]);
    if let Some(c) = b.p.components.iter_mut().find(|c| c.id == mot) {
        c.fn_exprs.insert("speed.step.y1".into(), "rpm * pi / 30".into());
    }
    let dom = b.add(
        "cfd_domain",
        "Test cell",
        640.0,
        260.0,
        &[("dim", ch("3D (D3Q19)")), ("cells", i(192)), ("u_inf", f(FnSpec::Const { v: 0.0 })), ("u_ref", n(0.0))],
    );
    b.set_geom(dom, box_asset("Test cell", [-0.2, 0.0, 0.0], [1.6, 0.6, 0.6], [0.0; 3]));
    let prop = b.add(
        "cfd_rotor",
        "Prop",
        380.0,
        100.0,
        &[
            ("blades", i(2)),
            ("diameter", n(0.254)),
            ("pitch", Value::Param("pitch".into())),
            ("chord_root", Value::Param("chord".into())),
            ("chord_tip", Value::Param("0.5 * chord".into())),
            ("pos", v3(-0.05, 0.0, 0.0)),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("rpm_max", n(9000.0)),
            ("mic_dist", n(1.0)),
            ("mic_angle", n(100.0)),
            ("floor", Value::Bool(true)),
            ("floor_z", n(-1.0)),
        ],
    );
    let probe = b.add("cfd_probe", "Slipstream probe", 640.0, 100.0, &[("pos", v3(0.1, 0.0, 0.06))]);

    b.con(rail, "A", stand, "frame");
    b.con(rail, "B", gnd, "frame");
    b.con(cell, "A", stand, "frame");
    b.con(cell, "B", gnd, "frame");
    b.con(mot, "out", sh, "shaft");
    b.con(prop, "shaft", sh, "shaft");
    b.con(prop, "mount", stand, "frame");
    b.con(prop, "domain", dom, "objects");
    b.con(probe, "domain", dom, "objects");

    b.p.cases.cases = vec![Case { name: "Nominal".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "rpm".into(), unit: "rpm".into(), description: "rotor speed".into(), values: vec![6000.0] },
        CaseParam { name: "pitch".into(), unit: "m".into(), description: "geometric pitch".into(), values: vec![0.114] },
        CaseParam { name: "chord".into(), unit: "m".into(), description: "root chord".into(), values: vec![0.025] },
    ];
    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar { param: "rpm".into(), kind: VarKind::Continuous { lo: 4000.0, hi: 8000.0, log_scale: false }, unit: "rpm".into(), initial: Some(6000.0) },
            DesignVar { param: "pitch".into(), kind: VarKind::Continuous { lo: 0.07, hi: 0.18, log_scale: false }, unit: "m".into(), initial: Some(0.114) },
            DesignVar { param: "chord".into(), kind: VarKind::Continuous { lo: 0.015, hi: 0.045, log_scale: false }, unit: "m".into(), initial: Some(0.025) },
        ],
        objectives: vec![
            Objective { name: "Static thrust".into(), expr: "final(\"Prop.thrust\")".into(), goal: OptGoal::Maximize, weight: 1.0, unit: "N".into() },
            Objective { name: "Figure of merit".into(), expr: "final(\"Prop.figure of merit\")".into(), goal: OptGoal::Maximize, weight: 1.0, unit: "-".into() },
        ],
        constraints: vec![Constraint {
            name: "Tonal OASPL <= 65 dB".into(),
            expr: "final(\"Prop.tonal OASPL\")".into(),
            op: CmpOp::Le,
            limit: 65.0,
            tol: 0.0,
        }],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 8,
            max_evals: 20,
            surrogate: SurrogateConfig { kind: SurrogateKind::GpMatern52, verify_top_k: 5, ..Default::default() },
            ..Default::default()
        },
    });
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 0.3;
    s.dt = 1e-4;
    s.out_dt = 2e-3;
    b.p
}

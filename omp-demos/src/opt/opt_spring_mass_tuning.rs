use crate::prelude::*;
use omp_core::opt::schema::{CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig, SurrogateKind, VarKind};

/// Parametric stiffness and damping optimization of a 10 kg spring-mass oscillator.
/// Analytic check: target natural frequency f_n = 2.5 Hz gives k* = m*(2*pi*f_n)^2 = 2467.4 N/m,
/// and critical damping ratio zeta = 1/sqrt(2) gives c* = 2*zeta*sqrt(k* * m) = 222.14 N*s/m,
/// with step overshoot M_p = exp(-pi) = 4.32 % <= 5 % and 2 % settling time t_s ~ 0.27 s.
pub fn build() -> Project {
    let mut b = B::new(
        "Spring-mass tuning - natural frequency and critical damping",
        "A 10 kg mass on a vertical prismatic guide hangs on a spring-damper released from free length under gravity. Parametric optimization tunes spring stiffness [k] in [1000, 20000] N/m and damping [c] in [5, 250] N·s/m to minimize 2 % settling time and deviation from the target natural frequency f_n = 2.5 Hz while bounding step overshoot below 5 %. Analytic optimum: k* = m·(2π·f_n)² = 2467.4 N/m (static drop mg/k* = 39.8 mm) and ζ = 1/√2 ≈ 0.7071 → c* = 2ζ√(k*·m) = 222.14 N·s/m, yielding M_p = exp(−π) = 4.32 % and t_s ≈ 0.27 s.",
    );
    let gnd = b.add("ground", "Ground", 80.0, 280.0, &[]);
    let m = b.add("body", "Mass", 420.0, 140.0, &[("mass", Value::Param("m_mass".into())), ("pos", v3(0.0, 0.0, -0.5))]);
    b.set_geom(m, box_asset("Mass", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let sp = b.add(
        "tsda",
        "Suspension",
        250.0,
        140.0,
        &[("pa", v3(0.0, 0.0, 0.0)), ("pb", v3(0.0, 0.0, -0.5)), ("k", Value::Param("k".into())), ("c", Value::Param("c".into())), ("l0", n(0.5))],
    );
    let pr = b.add("prismatic", "Guide", 250.0, 280.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    b.con(sp, "A", gnd, "frame");
    b.con(sp, "B", m, "frame");
    b.con(pr, "A", m, "frame");
    b.con(pr, "B", gnd, "frame");

    b.p.cases.cases = vec![Case { name: "Nominal".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "k".into(), unit: "N/m".into(), description: "spring stiffness".into(), values: vec![2467.4] },
        CaseParam { name: "c".into(), unit: "N·s/m".into(), description: "viscous damping".into(), values: vec![222.14] },
        CaseParam { name: "m_mass".into(), unit: "kg".into(), description: "suspended mass (fixed; not a design variable)".into(), values: vec![10.0] },
    ];
    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar { param: "k".into(), kind: VarKind::Continuous { lo: 1000.0, hi: 20000.0, log_scale: false }, unit: "N/m".into(), initial: Some(2500.0) },
            DesignVar { param: "c".into(), kind: VarKind::Continuous { lo: 5.0, hi: 250.0, log_scale: false }, unit: "N·s/m".into(), initial: Some(150.0) },
        ],
        objectives: vec![Objective {
            name: "Settling + frequency error".into(),
            expr: "settling_time(\"Suspension.deflection\", m_mass * 9.81 / k, 0.02) + 0.5 * pow(sqrt(k / m_mass) / (2 * pi) - 2.5, 2)".into(),
            goal: OptGoal::Minimize,
            weight: 1.0,
            unit: String::new(),
        }],
        constraints: vec![Constraint {
            name: "Step overshoot <= 5%".into(),
            expr: "overshoot(\"Suspension.deflection\", m_mass * 9.81 / k)".into(),
            op: CmpOp::Le,
            limit: 0.05,
            tol: 0.0,
        }],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 8,
            max_evals: 24,
            surrogate: SurrogateConfig { kind: SurrogateKind::GpMatern52, ..Default::default() },
            ..Default::default()
        },
    });
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.5;
    s.dt = 2e-3;
    s.out_dt = 5e-3;
    b.p
}

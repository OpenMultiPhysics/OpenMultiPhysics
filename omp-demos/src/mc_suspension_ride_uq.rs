#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};
use omp_core::opt::schema::{
    CmpOp, Constraint, CorrelationSpec, Distribution, McOutputSpec, McSampler, McSettings, McSetup, SurrogateKind, UncertainVar,
};

/// Correlated 3D quarter-car suspension ride Monte Carlo uncertainty quantification with PCE surrogate and Sobol indices.
/// Analytic check at nominal (m_sprung = 350 kg, k_spring = 22000 N/m, c_damp = 2200 N*s/m, f_bump = 4500 N):
///   - Natural angular frequency: omega_n = sqrt(k / m) = sqrt(22000 / 350) = 7.928 rad/s (f_n = 1.262 Hz)
///   - Damping ratio: zeta = c / (2 * sqrt(k * m)) = 2200 / (2 * sqrt(22000 * 350)) = 0.3964
///   - Static sag under gravity (g = 9.81 m/s^2): delta_st = m * g / k = 0.1561 m (156.1 mm), balanced by preloaded l0 = 0.5 + m*g/k
///   - Half-sine road bump (4500 N peak, 0.20 s duration at t = 0.20..0.40 s): peak acceleration ~ 8.54 m/s^2,
///     peak height ~ 0.618 m (+118 mm excursion), peak-to-peak travel ~ 148 mm, RMS acceleration ~ 2.59 m/s^2.
pub fn build() -> Project {
    let mut b = B::new(
        "Quarter-car suspension ride UQ - correlated Monte Carlo and PCE surrogate",
        "A 3D quarter-car sprung mass constrained to vertical translation on a prismatic guide, supported by a preloaded spring-damper (l0 = 0.5 + m_sprung·g/k_spring maintains static ride height z = 0.5 m for every sample) and excited by a 0.20 s half-sine vertical road bump force at t = 0.20–0.40 s. A 128-sample Sobol Monte Carlo + Polynomial Chaos Expansion (PCE) surrogate analysis (trained on 36 physics runs) propagates correlated uncertainties in sprung payload mass [m_sprung] ~ Triangular(300, 350, 440) kg, spring stiffness [k_spring] ~ N(22000, 1100) N/m, damper rate [c_damp] ~ TN(2200, 260; 1400, 3000) N·s/m, and bump force [f_bump] ~ LogNormal(ln(4500), 0.15) N with correlations ρ(k_spring, c_damp) = +0.30 and ρ(m_sprung, f_bump) = +0.25. Analytic check at nominal (350 kg, 22 kN/m, 2.2 kN·s/m, 4.5 kN): ω_n = √(k/m) = 7.928 rad/s (f_n = 1.262 Hz), ζ = c/(2√(k·m)) = 0.3964, static sag m·g/k = 0.1561 m (156.1 mm), peak vertical acceleration ≈ 8.54 m/s², peak-to-peak suspension travel ≈ 148 mm, and RMS acceleration ≈ 2.59 m/s². Outputs evaluate capability (C_pk) and reliability P_f against 11 m/s² peak acceleration and 185 mm travel limits, with P5–P95 time-history envelopes and Sobol sensitivity indices.",
    );

    let gnd = b.add("ground", "Ground", 520.0, 280.0, &[]);
    let body = b.add(
        "body",
        "SprungMass",
        300.0,
        140.0,
        &[("mass", Value::Param("m_sprung".into())), ("pos", v3(0.0, 0.0, 0.5))],
    );
    b.set_geom(body, box_asset("SprungMass", [0.0; 3], [0.6, 0.5, 0.25], [0.0; 3]));

    let susp = b.add(
        "tsda",
        "Suspension",
        520.0,
        140.0,
        &[
            ("pa", v3(0.0, 0.0, 0.0)),
            ("pb", v3(0.0, 0.0, 0.5)),
            ("k", Value::Param("k_spring".into())),
            ("c", Value::Param("c_damp".into())),
            ("l0", Value::Param("0.5 + m_sprung * 9.81 / k_spring".into())),
        ],
    );
    let guide = b.add("prismatic", "Guide", 300.0, 280.0, &[("axis", v3(0.0, 0.0, 1.0))]);

    let bump = b.add(
        "force",
        "RoadBump",
        80.0,
        140.0,
        &[
            ("mode", ch("Components fx(t), fy(t), fz(t)")),
            ("fx", f(FnSpec::Const { v: 0.0 })),
            ("fy", f(FnSpec::Const { v: 0.0 })),
            (
                "fz",
                f(FnSpec::Table {
                    pts: vec![
                        [0.000, 0.0],
                        [0.200, 0.0],
                        [0.225, 0.3826834 * 4500.0],
                        [0.250, 0.7071068 * 4500.0],
                        [0.275, 0.9238795 * 4500.0],
                        [0.300, 4500.0],
                        [0.325, 0.9238795 * 4500.0],
                        [0.350, 0.7071068 * 4500.0],
                        [0.375, 0.3826834 * 4500.0],
                        [0.400, 0.0],
                        [2.500, 0.0],
                    ],
                }),
            ),
            ("point", v3(0.0, 0.0, 0.0)),
            ("local", Value::Bool(true)),
        ],
    );
    if let Some(c) = b.p.components.iter_mut().find(|c| c.id == bump) {
        c.fn_exprs.insert("fz.table.2.y".into(), "0.3826834 * f_bump".into());
        c.fn_exprs.insert("fz.table.3.y".into(), "0.7071068 * f_bump".into());
        c.fn_exprs.insert("fz.table.4.y".into(), "0.9238795 * f_bump".into());
        c.fn_exprs.insert("fz.table.5.y".into(), "f_bump".into());
        c.fn_exprs.insert("fz.table.6.y".into(), "0.9238795 * f_bump".into());
        c.fn_exprs.insert("fz.table.7.y".into(), "0.7071068 * f_bump".into());
        c.fn_exprs.insert("fz.table.8.y".into(), "0.3826834 * f_bump".into());
    }

    b.con(bump, "to", body, "frame");
    b.con(susp, "A", gnd, "frame");
    b.con(susp, "B", body, "frame");
    b.con(guide, "A", body, "frame");
    b.con(guide, "B", gnd, "frame");

    b.p.cases.cases = vec![Case { name: "Nominal".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "m_sprung".into(), unit: "kg".into(), description: "sprung corner mass (with payload)".into(), values: vec![350.0] },
        CaseParam { name: "k_spring".into(), unit: "N/m".into(), description: "suspension spring stiffness".into(), values: vec![22000.0] },
        CaseParam { name: "c_damp".into(), unit: "N·s/m".into(), description: "shock absorber damping coefficient".into(), values: vec![2200.0] },
        CaseParam { name: "f_bump".into(), unit: "N".into(), description: "half-sine road bump peak force".into(), values: vec![4500.0] },
    ];

    b.p.mc = Some(McSetup {
        vars: vec![
            UncertainVar {
                param: "m_sprung".into(),
                unit: "kg".into(),
                dist: Distribution::Triangular { lo: 300.0, mode: 350.0, hi: 440.0 },
            },
            UncertainVar {
                param: "k_spring".into(),
                unit: "N/m".into(),
                dist: Distribution::Normal { mean: 22000.0, std: 1100.0 },
            },
            UncertainVar {
                param: "c_damp".into(),
                unit: "N·s/m".into(),
                dist: Distribution::TruncatedNormal { mean: 2200.0, std: 260.0, lo: 1400.0, hi: 3000.0 },
            },
            UncertainVar {
                param: "f_bump".into(),
                unit: "N".into(),
                dist: Distribution::LogNormal { mu_ln: 4500.0_f64.ln(), sigma_ln: 0.15 },
            },
        ],
        correlations: CorrelationSpec {
            pairs: vec![("k_spring".into(), "c_damp".into(), 0.30), ("m_sprung".into(), "f_bump".into(), 0.25)],
        },
        outputs: vec![
            McOutputSpec {
                name: "Peak vertical acceleration".into(),
                expr: "max(\"SprungMass.acceleration z\")".into(),
                unit: "m/s²".into(),
                lsl: None,
                usl: Some(11.0),
            },
            McOutputSpec {
                name: "Suspension travel".into(),
                expr: "max(\"SprungMass.position z\") - min(\"SprungMass.position z\")".into(),
                unit: "m".into(),
                lsl: None,
                usl: Some(0.185),
            },
            McOutputSpec {
                name: "RMS vertical acceleration".into(),
                expr: "rms(\"SprungMass.acceleration z\")".into(),
                unit: "m/s²".into(),
                lsl: None,
                usl: Some(3.3),
            },
        ],
        constraints: vec![
            Constraint {
                name: "Peak acceleration <= 11 m/s²".into(),
                expr: "max(\"SprungMass.acceleration z\")".into(),
                op: CmpOp::Le,
                limit: 11.0,
                tol: 0.0,
            },
            Constraint {
                name: "Suspension travel <= 0.185 m".into(),
                expr: "max(\"SprungMass.position z\") - min(\"SprungMass.position z\")".into(),
                op: CmpOp::Le,
                limit: 0.185,
                tol: 0.0,
            },
        ],
        settings: McSettings {
            sampler: McSampler::Sobol,
            n_samples: 128,
            seed: 42,
            use_surrogate: true,
            surrogate_train_samples: 36,
            surrogate_kind: SurrogateKind::Pce,
            compute_sobol: true,
            tracked_channels: vec!["SprungMass.position z".into(), "SprungMass.acceleration z".into()],
            ..Default::default()
        },
    });

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 2.5;
    s.dt = 0.005;
    s.out_dt = 0.025;
    b.p
}

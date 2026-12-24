use super::mc_suspension_ride_uq::{road_asset, sprung_mass_asset};
use crate::prelude::*;
use omp_core::opt::schema::{CmpOp, Constraint, CorrelationSpec, Distribution, McOutputSpec, McSampler, McSettings, McSetup, SurrogateKind, UncertainVar};

/// Quarter-car suspension ride uncertainty quantification with a PINN surrogate and Sobol sensitivity indices.
/// Nominal check: sprung mass m_s = 250 kg, stiffness k_s = 25000 N/m, damping c_s = 1500 N*s/m give
/// natural frequency omega_n = sqrt(k_s / m_s) = 10 rad/s and damping ratio zeta = c_s / (2*sqrt(k_s*m_s)) = 0.30.
pub fn build() -> Project {
    let mut b = B::new(
        "Quarter-car suspension ride UQ with a PINN surrogate",
        "Correlated 512-sample Sobol Monte Carlo uncertainty quantification of a 3D quarter-car suspension traversing a 5 cm road bump (preloaded rest lengths l0 = 0.5 + m_s·g/k_s and 0.3 + (m_s + 30)·g/2e5 maintain static ride height for every sample). An MlpPinn surrogate trained on 36 physics runs propagates uncertainties in [m_s] ~ N(250, 20) kg, [k_s] ~ N(25000, 1500) N/m, and [c_s] ~ TN(1500, 180; 900, 2400) N·s/m with correlation ρ(k_s, c_s) = 0.35, computing Sobol indices, failure probability P(a_z > 12 m/s²), and P5–P95 ride envelopes. Nominal check: ω_n = √(k_s/m_s) = 10 rad/s and ζ = c_s/(2√(k_s·m_s)) = 0.30.",
    );
    let gnd = b.add("ground", "Ground", 80.0, 420.0, &[]);
    // The three parts only move vertically on their guides; the centre of mass stays at the body frame and the inertia
    // is that of a box, a disc and a plate, whatever shape is drawn.
    let part = |b: &mut B, name: &str, y: f32, m: Value, inertia: [f64; 3], z: f64| {
        let params = [
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", m),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(inertia[0], inertia[1], inertia[2])),
            ("pos", v3(0.0, 0.0, z)),
        ];
        b.add("body", name, 420.0, y, &params)
    };
    let body = part(&mut b, "SprungMass", 60.0, Value::Param("m_s".into()), [6.042, 6.042, 10.42], 0.8);
    b.set_geom(body, sprung_mass_asset());
    let wheel = part(&mut b, "Wheel", 220.0, n(30.0), [0.775, 1.35, 0.775], 0.3);
    import_step(&mut b, wheel, "wheel_and_tyre");
    let road = part(&mut b, "Road", 360.0, n(10.0), [0.3, 0.3, 0.6], -0.01);
    b.set_geom(road, road_asset());
    let susp = b.add(
        "tsda",
        "Suspension",
        600.0,
        140.0,
        &[
            ("pa", v3(0.0, 0.0, 0.8)),
            ("pb", v3(0.0, 0.0, 0.3)),
            ("k", Value::Param("k_s".into())),
            ("c", Value::Param("c_s".into())),
            ("l0", Value::Param("0.5 + m_s * 9.81 / k_s".into())),
        ],
    );
    let tire = b.add(
        "tsda",
        "TireSpring",
        600.0,
        300.0,
        &[
            ("pa", v3(0.0, 0.0, 0.3)),
            ("pb", v3(0.0, 0.0, 0.0)),
            ("k", n(2e5)),
            ("c", n(100.0)),
            ("l0", Value::Param("0.3 + (m_s + 30.0) * 9.81 / 2e5".into())),
        ],
    );
    let g1 = b.add("prismatic", "BodyGuide", 240.0, 60.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    let g2 = b.add("prismatic", "WheelGuide", 240.0, 220.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    let bump = b.add(
        "prescribed_motion",
        "Bump",
        240.0,
        360.0,
        &[("z", f(FnSpec::Table { pts: vec![[0.0, 0.0], [0.3, 0.0], [0.35, 0.05], [0.6, 0.05], [0.65, 0.0], [1.8, 0.0]] }))],
    );
    b.con(susp, "A", body, "frame");
    b.con(susp, "B", wheel, "frame");
    b.con(tire, "A", wheel, "frame");
    b.con(tire, "B", road, "frame");
    b.con(g1, "A", body, "frame");
    b.con(g1, "B", gnd, "frame");
    b.con(g2, "A", wheel, "frame");
    b.con(g2, "B", gnd, "frame");
    b.con(bump, "to", road, "frame");

    b.p.cases.cases = vec![Case::new("Nominal")];
    b.p.cases.params = vec![
        CaseParam { name: "m_s".into(), unit: "kg".into(), description: "sprung mass".into(), values: vec![250.0] },
        CaseParam { name: "k_s".into(), unit: "N/m".into(), description: "suspension stiffness".into(), values: vec![25000.0] },
        CaseParam { name: "c_s".into(), unit: "N·s/m".into(), description: "suspension damping".into(), values: vec![1500.0] },
    ];
    b.p.mc = Some(McSetup {
        vars: vec![
            UncertainVar { param: "m_s".into(), unit: "kg".into(), dist: Distribution::Normal { mean: 250.0, std: 20.0 } },
            UncertainVar { param: "k_s".into(), unit: "N/m".into(), dist: Distribution::Normal { mean: 25000.0, std: 1500.0 } },
            UncertainVar {
                param: "c_s".into(),
                unit: "N·s/m".into(),
                dist: Distribution::TruncatedNormal { mean: 1500.0, std: 180.0, lo: 900.0, hi: 2400.0 },
            },
        ],
        correlations: CorrelationSpec { pairs: vec![("k_s".into(), "c_s".into(), 0.35)] },
        outputs: vec![
            McOutputSpec {
                name: "Peak vertical acceleration".into(),
                expr: "max(\"SprungMass.acceleration z\")".into(),
                unit: "m/s²".into(),
                lsl: None,
                usl: Some(12.0),
            },
            McOutputSpec {
                name: "Peak sprung height".into(),
                expr: "max(\"SprungMass.position z\")".into(),
                unit: "m".into(),
                lsl: None,
                usl: Some(0.89),
            },
            McOutputSpec {
                name: "Suspension travel".into(),
                expr: "max(\"Suspension.length\") - min(\"Suspension.length\")".into(),
                unit: "m".into(),
                lsl: None,
                usl: Some(0.14),
            },
        ],
        constraints: vec![Constraint {
            name: "Peak acceleration <= 12 m/s^2".into(),
            expr: "max(\"SprungMass.acceleration z\")".into(),
            op: CmpOp::Le,
            limit: 12.0,
            tol: 0.0,
        }],
        settings: McSettings {
            sampler: McSampler::Sobol,
            n_samples: 512,
            seed: 42,
            use_surrogate: true,
            surrogate_train_samples: 36,
            surrogate_kind: SurrogateKind::MlpPinn,
            compute_sobol: true,
            tracked_channels: vec!["SprungMass.position z".into(), "SprungMass.acceleration z".into()],
            ..Default::default()
        },
    });
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.8;
    s.dt = 2e-3;
    s.out_dt = 5e-3;
    b.p
}

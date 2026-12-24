use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};
use omp_core::opt::schema::{CmpOp, Constraint, CorrelationSpec, Distribution, McOutputSpec, McSampler, McSettings, McSetup, SurrogateKind, UncertainVar};

/// Quarter of a car body: a floor plate with ballast slabs around the hollow strut tower, in which the top of the
/// spring sits. Drawn only: mass, centre of mass and inertia are given on the body.
pub(super) fn sprung_mass_asset() -> GeometryAsset {
    let bx = |z: f64, a: f64, h: f64| GeomOp::Box {
        center: pv3([0.0, 0.0, z]),
        size: pv3([a, a, h]),
        rot_deg: pv3([0.0; 3]),
    };
    let cyl =
        |z0: f64, z1: f64, r: f64| GeomOp::Cylinder { a: pv3([0.0, 0.0, z0]), b: pv3([0.0, 0.0, z1]), radius: pnum(r) };
    cad_csg(
        "SprungMass",
        vec![
            ("Floor plate", Union, bx(-0.065, 0.5, 0.03)),
            ("Ballast slab 1", Union, bx(-0.025, 0.46, 0.05)),
            ("Ballast slab 2", Union, bx(0.028, 0.4, 0.048)),
            ("Strut tower", Union, cyl(-0.08, 0.095, 0.085)),
            ("Spring seat", Subtract, cyl(-0.1, 0.0, 0.055)),
            ("Damper rod nut", Union, cyl(0.09, 0.115, 0.025)),
        ],
    )
}

/// Platen of the road shaker with its actuator rod.
pub(super) fn road_asset() -> GeometryAsset {
    let plate = GeomOp::Box { center: pv3([0.0; 3]), size: pv3([0.6, 0.6, 0.02]), rot_deg: pv3([0.0; 3]) };
    let rod =
        |z0: f64, z1: f64, r: f64| GeomOp::Cylinder { a: pv3([0.0, 0.0, z0]), b: pv3([0.0, 0.0, z1]), radius: pnum(r) };
    cad_union(
        "Road",
        vec![("Platen", plate), ("Boss", rod(-0.04, -0.005, 0.1)), ("Actuator rod", rod(-0.26, -0.03, 0.045))],
    )
}

/// Correlated 3D quarter-car suspension ride Monte Carlo uncertainty quantification with PCE surrogate and Sobol indices.
/// Two-mass quarter car: sprung mass on a spring-damper, unsprung wheel mass on a tire spring, road bump as a prescribed road
/// displacement (a half-sine of height h_bump over 0.20 s).
/// Analytic check at nominal (m_sprung = 350 kg, m_unsprung = 40 kg, k_spring = 22000 N/m, c_damp = 2200 N*s/m, tire k_t = 2e5 N/m,
/// c_t = 100 N*s/m, h_bump = 50 mm):
///   - Body mode: omega_n = sqrt(k / m) = sqrt(22000 / 350) = 7.928 rad/s (f_n = 1.262 Hz), zeta = c / (2 * sqrt(k * m)) = 0.3964;
///     wheel-hop mode omega_u = sqrt((k_t + k) / m_u) = 74.5 rad/s (11.9 Hz)
///   - Static sag under gravity (g = 9.81 m/s^2): suspension m * g / k = 0.1561 m, tire (m + m_u) * g / k_t = 0.0191 m; both springs are preloaded
///     (l0 = 0.5 + m*g/k and l0 = 0.3 + (m + m_u)*g/k_t) so the car starts in static equilibrium for every sample
///   - Half-sine road bump, 50 mm over t = 0.20..0.40 s (about 1.1 m long at 20 km/h): linear two-mass integration gives a peak sprung
///     acceleration of 5.8 m/s^2 (min -6.7 m/s^2), RMS acceleration 1.3 m/s^2 and a suspension travel (max - min of the length) of 75 mm;
///     the simulation gives 5.8 m/s^2 / -6.5 m/s^2, 1.28 m/s^2 and 73 mm
pub fn build() -> Project {
    let mut b = B::new(
        "Quarter-car suspension ride UQ - correlated Monte Carlo and PCE surrogate",
        "A 3D two-mass quarter car: a sprung mass [m_sprung] on a preloaded spring-damper (l0 = 0.5 + m_sprung·g/k_spring maintains the static ride height for every sample), an unsprung wheel mass (40 kg) on a tire spring (200 kN/m, 100 N·s/m, preloaded the same way) and a road body that is driven by a prescribed vertical displacement, a 0.20 s half-sine bump of height [h_bump] at t = 0.20–0.40 s (about 1.1 m long at 20 km/h). Both masses are constrained to vertical translation on prismatic guides. A 128-sample Sobol Monte Carlo + Polynomial Chaos Expansion (PCE) surrogate analysis (trained on 36 physics runs) propagates correlated uncertainties in sprung payload mass [m_sprung] ~ Triangular(300, 350, 440) kg, spring stiffness [k_spring] ~ N(22000, 1100) N/m, damper rate [c_damp] ~ TN(2200, 260; 1400, 3000) N·s/m, and bump height [h_bump] ~ LogNormal(ln(0.05), 0.15) m with correlations ρ(k_spring, c_damp) = +0.30 and ρ(m_sprung, h_bump) = +0.25. Analytic check at nominal (350 kg, 40 kg, 22 kN/m, 2.2 kN·s/m, 50 mm): body mode ω_n = √(k/m) = 7.928 rad/s (f_n = 1.262 Hz), ζ = c/(2√(k·m)) = 0.3964, wheel hop √((k_t + k)/m_u) = 74.5 rad/s (11.9 Hz), static sag m·g/k = 0.1561 m, and for the 50 mm bump a peak sprung acceleration ≈ 5.8 m/s² (linear two-mass integration 5.84 m/s², simulation 5.78 m/s²), RMS acceleration ≈ 1.3 m/s² and suspension travel ≈ 75 mm (simulation 73 mm). Outputs evaluate capability (C_pk) and reliability P_f against 8 m/s² peak acceleration, 1.8 m/s² RMS acceleration and 100 mm suspension travel limits, with P5–P95 time-history envelopes and Sobol sensitivity indices.",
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
    let body = part(&mut b, "SprungMass", 60.0, Value::Param("m_sprung".into()), [9.115, 12.32, 17.79], 0.8);
    b.set_geom(body, sprung_mass_asset());
    let wheel = part(&mut b, "Wheel", 220.0, n(40.0), [1.033, 1.8, 1.033], 0.3);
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
            ("k", Value::Param("k_spring".into())),
            ("c", Value::Param("c_damp".into())),
            ("l0", Value::Param("0.5 + m_sprung * 9.81 / k_spring".into())),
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
            ("l0", Value::Param("0.3 + (m_sprung + 40.0) * 9.81 / 2e5".into())),
        ],
    );
    let g1 = b.add("prismatic", "BodyGuide", 240.0, 60.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    let g2 = b.add("prismatic", "WheelGuide", 240.0, 220.0, &[("axis", v3(0.0, 0.0, 1.0))]);

    // road displacement: half-sine bump of height h_bump over 0.20 s at t = 0.20 .. 0.40 s
    let sine8: Vec<f64> = (0..=8).map(|i| (std::f64::consts::PI * i as f64 / 8.0).sin()).collect();
    let mut pts = vec![[0.000, 0.0]];
    for (i, sv) in sine8.iter().enumerate() {
        pts.push([0.2 + 0.025 * i as f64, 0.05 * sv]);
    }
    pts.push([2.500, 0.0]);
    let bump = b.add("prescribed_motion", "Bump", 240.0, 360.0, &[("z", f(FnSpec::Table { pts }))]);
    if let Some(c) = b.p.components.iter_mut().find(|c| c.id == bump) {
        // table point 0 is t = 0, points 1..=9 are the half-sine samples, point 10 is the end of the run
        for i in 1..=9usize {
            c.fn_exprs.insert(format!("z.table.{i}.y"), format!("{:.7} * h_bump", sine8[i - 1]));
        }
    }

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
        CaseParam { name: "m_sprung".into(), unit: "kg".into(), description: "sprung corner mass (with payload)".into(), values: vec![350.0] },
        CaseParam { name: "k_spring".into(), unit: "N/m".into(), description: "suspension spring stiffness".into(), values: vec![22000.0] },
        CaseParam { name: "c_damp".into(), unit: "N·s/m".into(), description: "shock absorber damping coefficient".into(), values: vec![2200.0] },
        CaseParam { name: "h_bump".into(), unit: "m".into(), description: "half-sine road bump height".into(), values: vec![0.05] },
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
                param: "h_bump".into(),
                unit: "m".into(),
                dist: Distribution::LogNormal { mu_ln: 0.05_f64.ln(), sigma_ln: 0.15 },
            },
        ],
        correlations: CorrelationSpec {
            pairs: vec![("k_spring".into(), "c_damp".into(), 0.30), ("m_sprung".into(), "h_bump".into(), 0.25)],
        },
        outputs: vec![
            McOutputSpec {
                name: "Peak vertical acceleration".into(),
                expr: "max(\"SprungMass.acceleration z\")".into(),
                unit: "m/s²".into(),
                lsl: None,
                usl: Some(8.0),
            },
            McOutputSpec {
                name: "Suspension travel".into(),
                expr: "max(\"Suspension.length\") - min(\"Suspension.length\")".into(),
                unit: "m".into(),
                lsl: None,
                usl: Some(0.10),
            },
            McOutputSpec {
                name: "RMS vertical acceleration".into(),
                expr: "rms(\"SprungMass.acceleration z\")".into(),
                unit: "m/s²".into(),
                lsl: None,
                usl: Some(1.8),
            },
        ],
        constraints: vec![
            Constraint {
                name: "Peak acceleration <= 8 m/s²".into(),
                expr: "max(\"SprungMass.acceleration z\")".into(),
                op: CmpOp::Le,
                limit: 8.0,
                tol: 0.0,
            },
            Constraint {
                name: "Suspension travel <= 0.10 m".into(),
                expr: "max(\"Suspension.length\") - min(\"Suspension.length\")".into(),
                op: CmpOp::Le,
                limit: 0.10,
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

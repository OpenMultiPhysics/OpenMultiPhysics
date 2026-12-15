#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};
use omp_core::opt::schema::{CmpOp, Constraint, CorrelationSpec, Distribution, McOutputSpec, McSampler, McSettings, McSetup, SurrogateKind, UncertainVar};

/// Structural FEA Monte Carlo reliability analysis of a clamped Euler-Bernoulli cantilever beam
/// with PCE surrogate and Sobol sensitivity indices.
///
/// Analytic check (L = 1.0 m, rectangular section b = wy = 40 mm, h = wz = 50 mm, E = 200 GPa,
/// tip load F = 750 N along -z, self-weight disabled):
///   I_y = b * h^3 / 12 = 0.040 * 0.050^3 / 12 = 4.1667e-7 m^4,
///   delta = F * L^3 / (3 * E * I_y) = 750 * 1^3 / (3 * 2.0e11 * 4.1667e-7) = 3.00 mm,
///   M_y = F * L = 750.0 N*m,
///   sigma_max = F * L * (h / 2) / I_y = 6 * F * L / (b * h^2) = 45.00 MPa.
///
/// First-order log-variance propagation for [e_mod] ~ N(200 GPa, 3% CoV),
/// [h_beam] ~ N(50 mm, 3% CoV), [f_tip] ~ LogNormal(ln(750 N), sigma_ln = 0.10):
///   CoV(delta) ~ sqrt(0.10^2 + 0.03^2 + (3*0.03)^2) ~ 13.8% (sigma_delta ~ 0.41 mm),
///   Sobol S_1(delta): f_tip ~ 0.53, h_beam ~ 0.43, e_mod ~ 0.05;
///   CoV(sigma_max) ~ sqrt(0.10^2 + (2*0.03)^2) ~ 11.7% (sigma_stress ~ 5.25 MPa),
///   Sobol S_1(sigma_max): f_tip ~ 0.74, h_beam ~ 0.26, e_mod = 0.00 (statically determinate);
///   P_f(delta > L/250 = 4.0 mm) ~ 2%, P_f(sigma_max > 60 MPa) ~ 0.7%.
pub fn build() -> Project {
    let mut b = B::new(
        "Cantilever beam reliability - FEA Monte Carlo and Sobol indices",
        "Clamped 1D Euler-Bernoulli steel cantilever beam (L = 1.0 m, rectangular section b = 40 mm × h = [h_beam], E = [e_mod], self-weight off) under a static vertical tip load [f_tip]. A 256-sample Sobol Monte Carlo + PCE surrogate analysis propagates material, manufacturing, and load uncertainties: [e_mod] ~ N(200, 6) GPa (3% CoV), [h_beam] ~ N(50, 1.5) mm (3% CoV), and [f_tip] ~ LogNormal(ln 750, 0.10) N (~10% CoV). Analytic check at nominal (I = b·h³/12 = 4.167×10⁻⁷ m⁴): tip deflection δ = F·L³/(3·E·I) = 3.00 mm (USL = L/250 = 4.00 mm), root bending moment |M_y| = F·L = 750 N·m, peak bending stress σ_max = F·L·(h/2)/I = 6·|M_y|/(b·h²) = 45.0 MPa (USL = 60.0 MPa allowable working stress). First-order Sobol variance shares: tip deflection is governed by load (S₁ ≈ 0.53) and section height (S₁ ≈ 0.43) with minor modulus contribution (S₁ ≈ 0.05), whereas bending stress is statically determinate and independent of E (S₁(f_tip) ≈ 0.74, S₁(h_beam) ≈ 0.26, S₁(e_mod) = 0).",
    );

    let beam = b.add(
        "fe_line",
        "Beam",
        320.0,
        200.0,
        &[
            ("element", ch("Euler beam")),
            ("section", ch("Rectangular")),
            ("wy", n(0.040)),
            ("wz", Value::Param("h_beam".into())),
            ("E", Value::Param("e_mod".into())),
            ("nu", n(0.3)),
            ("rho", n(7800.0)),
            ("beta", n(0.0)),
            ("gravity", Value::Bool(false)),
        ],
    );
    b.set_geom(beam, line_asset(vec![[0.0; 3], [1.0, 0.0, 0.0]], vec![], 0.1));
    b.fix(beam, "end A", 120.0, 200.0);

    let load = b.add("force", "TipLoad", 520.0, 200.0, &[("dir", Value::Param("0; 0; -f_tip".into()))]);
    b.con(load, "to", beam, "end B");

    b.p.cases.cases = vec![Case { name: "Nominal".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "e_mod".into(), unit: "Pa".into(), description: "Young's modulus".into(), values: vec![2.0e11] },
        CaseParam { name: "h_beam".into(), unit: "m".into(), description: "beam section height".into(), values: vec![0.050] },
        CaseParam { name: "f_tip".into(), unit: "N".into(), description: "vertical tip load".into(), values: vec![750.0] },
    ];

    b.p.mc = Some(McSetup {
        vars: vec![
            UncertainVar { param: "e_mod".into(), unit: "Pa".into(), dist: Distribution::Normal { mean: 2.0e11, std: 6.0e9 } },
            UncertainVar { param: "h_beam".into(), unit: "m".into(), dist: Distribution::Normal { mean: 0.050, std: 0.0015 } },
            UncertainVar { param: "f_tip".into(), unit: "N".into(), dist: Distribution::LogNormal { mu_ln: 750.0_f64.ln(), sigma_ln: 0.10 } },
        ],
        correlations: CorrelationSpec::default(),
        outputs: vec![
            McOutputSpec {
                name: "Tip deflection".into(),
                expr: "final(\"Beam.end B displacement |u|\")".into(),
                unit: "mm".into(),
                lsl: None,
                usl: Some(4.0),
            },
            McOutputSpec {
                name: "Peak bending stress".into(),
                expr: "6 * abs(final(\"Beam.section bending moment My (peak)\")) / (0.04 * h_beam * h_beam) / 1e6".into(),
                unit: "MPa".into(),
                lsl: None,
                usl: Some(60.0),
            },
            McOutputSpec {
                name: "Root bending moment".into(),
                expr: "abs(final(\"Beam.section bending moment My (peak)\"))".into(),
                unit: "N·m".into(),
                lsl: None,
                usl: Some(1000.0),
            },
        ],
        constraints: vec![
            Constraint {
                name: "Tip deflection <= L/250 (4 mm)".into(),
                expr: "final(\"Beam.end B displacement |u|\")".into(),
                op: CmpOp::Le,
                limit: 0.004,
                tol: 0.0,
            },
            Constraint {
                name: "Peak bending stress <= 60 MPa".into(),
                expr: "6 * abs(final(\"Beam.section bending moment My (peak)\")) / (0.04 * h_beam * h_beam) / 1e6".into(),
                op: CmpOp::Le,
                limit: 60.0,
                tol: 0.0,
            },
        ],
        settings: McSettings {
            sampler: McSampler::Sobol,
            n_samples: 256,
            seed: 42,
            use_surrogate: true,
            surrogate_train_samples: 36,
            surrogate_kind: SurrogateKind::Pce,
            compute_sobol: true,
            ..Default::default()
        },
    });

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = false;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}

#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};
use omp_core::opt::schema::{CmpOp, Constraint, CorrelationSpec, Distribution, McOutputSpec, McSampler, McSettings, McSetup, SurrogateKind, UncertainVar};

/// Structural reliability of a clamped Euler-Bernoulli cantilever: FORM / SORM / ISPUD on a linear (strength) and a mildly curved
/// (serviceability) limit state, with exact references.
///
/// Nominal values (L = 1 m, b = 40 mm, h = 50 mm, E = 200 GPa, F = 750 N): I = b h^3 / 12 = 4.1667e-7 m^4,
/// tip deflection delta = F L^3 / (3 E I) = 3.00 mm, bending stress sigma = 6 F L / (b h^2) = 45 MPa.
///
/// Random variables (independent normals): F ~ N(750, 112.5) N (15 % CoV), sigma_y ~ N(75, 7.5) MPa (10 %),
/// E ~ N(200, 10) GPa (5 %), h ~ N(50, 2.5) mm (5 %).
///
/// Limit state 0 (strength, linear in F and sigma_y; the stress uses the nominal section, h = 50 mm):
///   G = 0.06 F - sigma_y  [MPa],  mu_G = 45 - 75 = -30,  sigma_G^2 = (0.06 * 112.5)^2 + 7.5^2 = 101.81
///   -> beta = 30 / 10.090 = 2.9732 exactly, Pf = Phi(-beta) = 1.474e-3 (FORM is exact), alpha^2: sigma_y 0.553, F 0.447.
///
/// Limit state 1 (serviceability, delta <= 5 mm): delta = 4 F L^3 / (E b h^3) is a product of power laws, so G = delta - 5 mm
/// is curved in the standard-normal space. FORM beta = 2.389 (Pf 8.44e-3), exact Pf by numerical integration 8.24e-3; SORM (Tvedt) reproduces it to ~0.1 %. Importance: F 0.34, h 0.60, E 0.06.
pub fn build() -> Project {
    let mut b = B::new(
        "Cantilever reliability - FORM / SORM / ISPUD",
        "Clamped 1D Euler-Bernoulli cantilever (L = 1 m, b = 40 mm, h = [h_beam], E = [e_mod], tip load [f_tip]) with four independent normal uncertainties: [f_tip] ~ N(750, 112.5) N, [sigma_y] ~ N(75, 7.5) MPa, [e_mod] ~ N(200, 10) GPa, [h_beam] ~ N(50, 2.5) mm. Run the reliability tool (run_reliability: methods form, sorm, ispud, importance_sampling, directional, subset) on constraint 0 (strength, G = 6·F·L/(b·h²) - σ_y, linear in F and σ_y) and constraint 1 (tip deflection <= 5 mm, curved). Strength: G is normal with μ_G = -30 MPa and σ_G = 10.09 MPa, so FORM is exact: β = 2.9732, Pf = Φ(-β) = 1.474e-3, importance σ_y 0.553 / F 0.447, and ISPUD returns it with zero variance. Deflection (nominal δ = F·L³/(3·E·I) = 3.00 mm): FORM β = 2.389 (Pf 8.44e-3), SORM Tvedt Pf = 8.24e-3 against the exact 8.238e-3 from direct integration; a crude Monte Carlo needs ~10⁵ FE solves for 1 % accuracy of this tail, FORM + SORM need ~100.",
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
        CaseParam { name: "f_tip".into(), unit: "N".into(), description: "vertical tip load".into(), values: vec![750.0] },
        CaseParam { name: "sigma_y".into(), unit: "MPa".into(), description: "yield strength (enters the limit state only)".into(), values: vec![75.0] },
        CaseParam { name: "e_mod".into(), unit: "Pa".into(), description: "Young's modulus".into(), values: vec![2.0e11] },
        CaseParam { name: "h_beam".into(), unit: "m".into(), description: "beam section height".into(), values: vec![0.050] },
    ];

    // A `<=` constraint is violated when `expr - limit > 0`; the reliability limit state is `G = limit - expr` (failure at G <= 0), so the
    // strength expression is written as 'load minus resistance' against the limit 0.
    let stress = "6 * abs(final(\"Beam.section bending moment My (peak)\")) / (0.04 * 0.05 * 0.05) / 1e6 - sigma_y";
    b.p.mc = Some(McSetup {
        vars: vec![
            UncertainVar { param: "f_tip".into(), unit: "N".into(), dist: Distribution::Normal { mean: 750.0, std: 112.5 } },
            UncertainVar { param: "sigma_y".into(), unit: "MPa".into(), dist: Distribution::Normal { mean: 75.0, std: 7.5 } },
            UncertainVar { param: "e_mod".into(), unit: "Pa".into(), dist: Distribution::Normal { mean: 2.0e11, std: 1.0e10 } },
            UncertainVar { param: "h_beam".into(), unit: "m".into(), dist: Distribution::Normal { mean: 0.050, std: 0.0025 } },
        ],
        correlations: CorrelationSpec::default(),
        outputs: vec![
            McOutputSpec { name: "Strength margin G".into(), expr: stress.into(), unit: "MPa".into(), lsl: None, usl: Some(0.0) },
            McOutputSpec {
                name: "Tip deflection".into(),
                expr: "1000 * final(\"Beam.end B displacement |u|\")".into(),
                unit: "mm".into(),
                lsl: None,
                usl: Some(5.0),
            },
        ],
        constraints: vec![
            Constraint { name: "Strength: stress - sigma_y <= 0 (linear)".into(), expr: stress.into(), op: CmpOp::Le, limit: 0.0, tol: 0.0 },
            Constraint {
                name: "Serviceability: tip deflection <= 5 mm (curved)".into(),
                expr: "final(\"Beam.end B displacement |u|\")".into(),
                op: CmpOp::Le,
                limit: 0.005,
                tol: 0.0,
            },
        ],
        settings: McSettings {
            sampler: McSampler::Sobol,
            n_samples: 256,
            seed: 42,
            use_surrogate: true,
            surrogate_train_samples: 60,
            surrogate_kind: SurrogateKind::Pce,
            compute_sobol: false,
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

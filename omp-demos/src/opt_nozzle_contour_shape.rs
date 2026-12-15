#![allow(unused_imports)]
use super::*;
use omp_core::gas::nozzle::{CHEM_EQ, SRC_BUILTIN};
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};
use omp_core::opt::schema::{CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig, SurrogateKind, VarKind};

/// Quasi-1D H2/O2 bell nozzle optimization at sea level: expansion ratio and throat radius.
/// Analytic check: ideal sea-level Isp peaks when exit pressure matches ambient (p_e = p_b = 101.325 kPa),
/// improving sea-level Isp from 325.7 s (over-expanded eps = 40, r_t = 25 mm) to ~404 s near r_t ~ 20.7 mm (p_c ~ 9.9 MPa) and eps ~ 8.8.
pub fn build() -> Project {
    let mut b = B::new(
        "Rocket nozzle expansion ratio optimization at sea level",
        "Gaseous H2/O2 (O/F = 6, 5.824 kg/s) combustor feeding a quasi-1D Rao parabolic bell nozzle with shifting-equilibrium Cantera chemistry at sea-level back pressure (101.325 kPa). Bayesian optimization varies expansion ratio [eps] = A_e/A_t in [4, 30] and throat radius [r_t] in [0.020, 0.035] m to maximize sea-level specific impulse while bounding chamber pressure ≤ 10 MPa and avoiding Summerfield flow separation (p_e ≥ 0.4·p_b). Analytic check (Sutton & Biblarz): thrust coefficient C_F peaks near ideal expansion p_e ≈ p_b, and smaller throat radius raises chamber pressure p_c = ṁ·c*/(π·r_t²) up to the 10 MPa limit (r_t* ≈ 20.7 mm, ε* ≈ 8.8), raising sea-level Isp from 325.7 s (ε = 40, r_t = 25 mm) to ≈ 404 s.",
    );
    b.add(
        "gas_setup",
        "GasSetup",
        120.0,
        340.0,
        &[("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")), ("species_out", Value::Text("H2O, OH, H, O, H2, O2".into()))],
    );
    let cmb = b.add(
        "gas_combustor",
        "Chamber",
        120.0,
        160.0,
        &[
            ("v", n(2.0e-3)),
            ("fuel_in", Value::Text("H2:2.646, O2:1".into())),
            ("fuel_flow", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.005, y1: 5.824 })),
            ("fuel_T", n(300.0)),
            ("chem", ch("Equilibrium (fast chemistry)")),
            ("ignite", n(0.0)),
            ("p0", n(101325.0)),
            ("T0", n(300.0)),
            ("comp", ch("Mole fractions")),
            ("x", Value::Text("N2:1".into())),
        ],
    );
    let noz = b.add(
        "gas_rocket_nozzle",
        "Nozzle",
        400.0,
        160.0,
        &[
            ("geom_src", ch(SRC_BUILTIN)),
            ("r_t", Value::Param("r_t".into())),
            ("eps", Value::Param("eps".into())),
            ("chem", ch(CHEM_EQ)),
            ("ncells", i(100)),
            ("p0", n(101325.0)),
            ("T0", n(300.0)),
            ("comp", ch("Mole fractions")),
            ("x", Value::Text("N2:1".into())),
            ("steady", Value::Bool(true)),
            ("kinetic", Value::Bool(false)),
        ],
    );
    let amb = b.add("gas_ambient", "BackPressure", 680.0, 160.0, &[("p", Value::Param("pb".into())), ("T", f(FnSpec::Const { v: 300.0 }))]);
    b.con(cmb, "out", noz, "in");
    b.con(noz, "out", amb, "node");

    b.p.cases.cases = vec![Case { name: "Sea level (1 atm)".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "pb".into(), unit: "Pa".into(), description: "back pressure (ambient)".into(), values: vec![101325.0] },
        CaseParam { name: "eps".into(), unit: "-".into(), description: "expansion ratio Ae/At".into(), values: vec![10.0] },
        CaseParam { name: "r_t".into(), unit: "m".into(), description: "throat radius".into(), values: vec![0.025] },
    ];
    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar { param: "eps".into(), kind: VarKind::Continuous { lo: 4.0, hi: 30.0, log_scale: false }, unit: "-".into(), initial: Some(12.0) },
            DesignVar { param: "r_t".into(), kind: VarKind::Continuous { lo: 0.020, hi: 0.035, log_scale: false }, unit: "m".into(), initial: Some(0.025) },
        ],
        objectives: vec![Objective {
            name: "Isp (sea level)".into(),
            expr: "metric(\"Nozzle (shifting equilibrium).specific impulse (back pressure)\")".into(),
            goal: OptGoal::Maximize,
            weight: 1.0,
            unit: "s".into(),
        }],
        constraints: vec![
            Constraint { name: "Chamber pressure <= 10 MPa".into(), expr: "metric(\"Nozzle.chamber pressure (final, transient)\")".into(), op: CmpOp::Le, limit: 10e6, tol: 0.0 },
            Constraint { name: "Summerfield separation margin (pe >= 0.4 pb)".into(), expr: "metric(\"Nozzle (shifting equilibrium).exit pressure (shock-free)\")".into(), op: CmpOp::Ge, limit: 40530.0, tol: 0.0 },
        ],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 8,
            max_evals: 20,
            surrogate: SurrogateConfig { kind: SurrogateKind::GpMatern52, ..Default::default() },
            ..Default::default()
        },
    });
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.008;
    s.dt = 1e-5;
    s.out_dt = 2e-4;
    b.p
}

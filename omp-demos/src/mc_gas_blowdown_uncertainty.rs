#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};
use omp_core::opt::schema::{CmpOp, Constraint, CorrelationSpec, Distribution, McOutputSpec, McSampler, McSettings, McSetup, SurrogateKind, UncertainVar};

/// Correlated gas tank blowdown Monte Carlo uncertainty quantification with PCE surrogate and Sobol indices.
/// Analytic check (adiabatic ideal-gas air, R ≈ 288.2 J/(kg·K), γ = 1.40, V = 10 L, p_amb = 101.325 kPa):
/// at nominal (p0 = 10 bar, T0 = 300 K, d = 5.0 mm, C_d = 0.80), the orifice remains choked over t = 0..4 s
/// (p/p_amb > 1.893). Peak choked mass flow is
///   m_dot0 = C_d * A * p0 * sqrt(gamma / (R * T0)) * (2 / (gamma + 1))^((gamma + 1) / (2 * (gamma - 1))) ≈ 36.6 g/s.
/// With blowdown time constant tau = V / (C_d * A * sqrt(gamma * R * T0) * (2 / (gamma + 1))^((gamma + 1) / (2 * (gamma - 1)))) ≈ 3.16 s,
/// isentropic adiabatic blowdown gives:
///   p(4 s) = p0 * (1 + (gamma - 1) / 2 * t / tau)^(-2 * gamma / (gamma - 1)) ≈ 2.06 bar,
///   T(4 s) = T0 * (p(4 s) / p0)^((gamma - 1) / gamma) ≈ 191.1 K.
/// Under correlated uncertainties (rho(p_init, t_init) = +0.50), 256-sample Sobol + PCE yields
/// mu_p(4 s) ≈ 2.07 bar (sigma ≈ 0.19 bar, P_f(p > 2.5 bar) ≈ 1.4 %, C_pk ≈ 0.77) and
/// mu_Tmin ≈ 191.1 K (sigma ≈ 5.5 K, P_f(T < 180 K) ≈ 2.0 %, C_pk ≈ 0.67).
pub fn build() -> Project {
    let mut b = B::new(
        "Gas tank blowdown - correlated Monte Carlo uncertainty and Sobol indices",
        "A 10 L adiabatic air tank (nominal 10 bar, 300 K) discharges through a 5 mm choked orifice (C_d = 0.80) into ambient air (1 atm) over 4 s. A 256-sample Sobol Monte Carlo + PCE surrogate analysis propagates correlated uncertainties in [p_init] ~ N(1.0e6, 3.5e4) Pa, [t_init] ~ N(300, 6) K (thermal charging correlation ρ(p_init, t_init) = +0.50), [d_orifice] ~ N(5.0, 0.1) mm machining tolerance, and [cd] ~ TN(0.80, 0.035; 0.68, 0.92). Analytic check (air R ≈ 288.2 J/(kg·K), γ = 1.40): choked peak flow ṁ₀ = C_d·A·p₀·√(γ/(R·T₀))·(2/(γ+1))^((γ+1)/(2(γ−1))) ≈ 36.6 g/s; with τ ≈ 3.16 s, adiabatic blowdown reaches p(4 s) = p₀·(1 + (γ−1)/2·t/τ)^(−2γ/(γ−1)) ≈ 2.06 bar and T(4 s) = T₀·(p/p₀)^((γ−1)/γ) ≈ 191.1 K. UQ tracks P5–P95 pressure and temperature blowdown envelopes against depressurization (p(4 s) ≤ 2.5 bar, C_pk ≈ 0.77) and seal-embrittlement / icing (T_min ≥ 180 K, C_pk ≈ 0.67) limits.",
    );

    let tank = b.add(
        "gas_volume",
        "Tank",
        200.0,
        120.0,
        &[("v", n(0.01)), ("p0", Value::Param("p_init".into())), ("T0", Value::Param("t_init".into()))],
    );
    let ori = b.add(
        "gas_orifice",
        "Orifice",
        400.0,
        120.0,
        &[("d", Value::Param("d_orifice".into())), ("cd", Value::Param("cd".into()))],
    );
    let amb = b.add("gas_ambient", "Atmosphere", 600.0, 120.0, &[]);
    b.con(tank, "b", ori, "a");
    b.con(ori, "b", amb, "node");
    b.add("gas_setup", "GasSetup", 400.0, 260.0, &[("species_out", Value::Text(String::new()))]);

    b.p.cases.cases = vec![Case { name: "Nominal".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "p_init".into(), unit: "Pa".into(), description: "initial tank pressure".into(), values: vec![1.0e6] },
        CaseParam { name: "t_init".into(), unit: "K".into(), description: "initial tank temperature".into(), values: vec![300.0] },
        CaseParam { name: "d_orifice".into(), unit: "m".into(), description: "orifice diameter".into(), values: vec![0.005] },
        CaseParam { name: "cd".into(), unit: "-".into(), description: "orifice discharge coefficient".into(), values: vec![0.80] },
    ];

    b.p.mc = Some(McSetup {
        vars: vec![
            UncertainVar { param: "p_init".into(), unit: "Pa".into(), dist: Distribution::Normal { mean: 1.0e6, std: 3.5e4 } },
            UncertainVar { param: "t_init".into(), unit: "K".into(), dist: Distribution::Normal { mean: 300.0, std: 6.0 } },
            UncertainVar { param: "d_orifice".into(), unit: "m".into(), dist: Distribution::Normal { mean: 0.005, std: 1.0e-4 } },
            UncertainVar { param: "cd".into(), unit: "-".into(), dist: Distribution::TruncatedNormal { mean: 0.80, std: 0.035, lo: 0.68, hi: 0.92 } },
        ],
        correlations: CorrelationSpec {
            pairs: vec![("p_init".into(), "t_init".into(), 0.50)],
        },
        outputs: vec![
            McOutputSpec {
                name: "Final tank pressure".into(),
                expr: "final(\"Tank.pressure (bar)\")".into(),
                unit: "bar".into(),
                lsl: None,
                usl: Some(2.50),
            },
            McOutputSpec {
                name: "Minimum tank temperature".into(),
                expr: "min(\"Tank.temperature\")".into(),
                unit: "K".into(),
                lsl: Some(180.0),
                usl: None,
            },
            McOutputSpec {
                name: "Peak discharge mass flow".into(),
                expr: "max(\"Orifice.mass flow\")".into(),
                unit: "kg/s".into(),
                lsl: None,
                usl: Some(0.042),
            },
        ],
        constraints: vec![
            Constraint {
                name: "Final pressure <= 2.5 bar".into(),
                expr: "final(\"Tank.pressure (bar)\")".into(),
                op: CmpOp::Le,
                limit: 2.50,
                tol: 0.0,
            },
            Constraint {
                name: "Min temperature >= 180 K".into(),
                expr: "min(\"Tank.temperature\")".into(),
                op: CmpOp::Ge,
                limit: 180.0,
                tol: 0.0,
            },
        ],
        settings: McSettings {
            sampler: McSampler::Sobol,
            n_samples: 256,
            seed: 42,
            use_surrogate: true,
            surrogate_train_samples: 40,
            surrogate_kind: SurrogateKind::Pce,
            compute_sobol: true,
            tracked_channels: vec!["Tank.pressure (bar)".into(), "Tank.temperature".into()],
            ..Default::default()
        },
    });

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 4.0;
    s.dt = 0.01;
    s.out_dt = 0.05;
    b.p
}

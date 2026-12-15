#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};
use omp_core::opt::schema::{CmpOp, Constraint, CorrelationSpec, Distribution, McOutputSpec, McSampler, McSettings, McSetup, SurrogateKind, UncertainVar};

/// Correlated electro-thermal Monte Carlo tolerance stack-up with PCE surrogate and Sobol indices.
/// Analytic check: at nominal (V_sup = 24 V, R_s = 2 Ohm, R_L0 = 10 Ohm, h = 25 W/(m^2*K), A = 0.025 m^2, T_amb = 25 C),
/// steady R_L(T) = 12.18 Ohm, V_L = 20.62 V, P_L = 34.9 W, T_ss = 80.8 C.
/// 256-sample Sobol + PCE yields P_f ~ 1.95 %, C_pk(T) ~ 0.76, with h_conv dominating T variance (S_1 ~ 0.67).
pub fn build() -> Project {
    let mut b = B::new(
        "Electro-thermal tolerance stack-up - correlated Monte Carlo and Sobol indices",
        "Electro-thermal voltage-divider load circuit (24 V supply, 2 Ω series resistor, 10 Ω load resistor with α = +0.0039 /K, 100 µF filter capacitor) coupled to a 10 J/K thermal mass cooled by convection (A = 0.025 m²) to ambient air. A 256-sample Sobol Monte Carlo + PCE surrogate analysis propagates correlated uncertainties in [r_load] ~ N(10, 0.5) Ω, [v_sup] ~ N(24, 0.8) V, [h_conv] ~ TN(25, 3.5; 12, 40) W/(m²·K), and [t_amb] ~ N(298.15, 4.0) K (ρ(v_sup, t_amb) = +0.35, ρ(h_conv, t_amb) = −0.30). Analytic check: nominal settles at V_L = 20.62 V, P_L = 34.9 W, T = 80.8 °C; 256-sample UQ yields μ_T ≈ 81.7 °C (σ_T ≈ 10.2 °C), P_f(T > 105 °C) ≈ 1.95 % (β ≈ 2.06), C_pk ≈ 0.76, with Sobol S₁(h_conv) ≈ 0.67 for temperature and S₁(v_sup) ≈ 0.96 for voltage.",
    );
    let vsup = b.add("el_vsource", "Vsup", 60.0, 140.0, &[("wave", ch("DC")), ("dc", Value::Param("v_sup".into()))]);
    let rser = b.add("el_resistor", "Rseries", 220.0, 140.0, &[("r", n(2.0))]);
    let rload = b.add("el_resistor", "Rload", 380.0, 140.0, &[("r", Value::Param("r_load".into())), ("alpha_r", n(0.0039))]);
    let cfilt = b.add("el_capacitor", "Cfilt", 520.0, 140.0, &[("c", n(100e-6))]);
    let gnd = b.add("el_ground", "GND", 280.0, 260.0, &[]);

    let lmass = b.add("th_mass", "LoadMass", 380.0, 360.0, &[("mode", ch("Heat capacity")), ("c", n(10.0)), ("T0", Value::Param("t_amb".into()))]);
    let conv = b.add("th_convection", "AirCooling", 540.0, 360.0, &[("h", Value::Param("h_conv".into())), ("area", n(0.025))]);
    let amb = b.add("th_temperature", "Ambient", 700.0, 360.0, &[("T", f(FnSpec::Const { v: 298.15 }))]);
    if let Some(c) = b.p.components.iter_mut().find(|c| c.id == amb) {
        c.fn_exprs.insert("T.const.v".into(), "t_amb".into());
    }

    b.con(vsup, "p", rser, "p");
    b.con(rser, "n", rload, "p");
    b.con(rload, "p", cfilt, "p");
    b.con(vsup, "n", gnd, "p");
    b.con(rload, "n", gnd, "p");
    b.con(cfilt, "n", gnd, "p");
    b.con(rload, "heat", lmass, "node");
    b.con(lmass, "node", conv, "surface");
    b.con(conv, "fluid", amb, "node");

    b.p.cases.cases = vec![Case { name: "Nominal".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "r_load".into(), unit: "Ω".into(), description: "load resistance at 25 C".into(), values: vec![10.0] },
        CaseParam { name: "v_sup".into(), unit: "V".into(), description: "supply voltage".into(), values: vec![24.0] },
        CaseParam { name: "h_conv".into(), unit: "W/(m²·K)".into(), description: "convective heat transfer coefficient".into(), values: vec![25.0] },
        CaseParam { name: "t_amb".into(), unit: "K".into(), description: "ambient temperature".into(), values: vec![298.15] },
    ];
    b.p.mc = Some(McSetup {
        vars: vec![
            UncertainVar { param: "r_load".into(), unit: "Ω".into(), dist: Distribution::Normal { mean: 10.0, std: 0.5 } },
            UncertainVar { param: "v_sup".into(), unit: "V".into(), dist: Distribution::Normal { mean: 24.0, std: 0.8 } },
            UncertainVar { param: "h_conv".into(), unit: "W/(m²·K)".into(), dist: Distribution::TruncatedNormal { mean: 25.0, std: 3.5, lo: 12.0, hi: 40.0 } },
            UncertainVar { param: "t_amb".into(), unit: "K".into(), dist: Distribution::Normal { mean: 298.15, std: 4.0 } },
        ],
        correlations: CorrelationSpec {
            pairs: vec![("v_sup".into(), "t_amb".into(), 0.35), ("h_conv".into(), "t_amb".into(), -0.3)],
        },
        outputs: vec![
            McOutputSpec { name: "Load temperature".into(), expr: "final(\"LoadMass.temperature (°C)\")".into(), unit: "°C".into(), lsl: None, usl: Some(105.0) },
            McOutputSpec { name: "Load voltage".into(), expr: "final(\"Rload.voltage\")".into(), unit: "V".into(), lsl: Some(18.0), usl: Some(22.0) },
            McOutputSpec { name: "Load power".into(), expr: "final(\"Rload.power\")".into(), unit: "W".into(), lsl: Some(30.0), usl: Some(50.0) },
        ],
        constraints: vec![Constraint {
            name: "Max temperature <= 105 C".into(),
            expr: "max(\"LoadMass.temperature (°C)\")".into(),
            op: CmpOp::Le,
            limit: 105.0,
            tol: 0.0,
        }],
        settings: McSettings {
            sampler: McSampler::Sobol,
            n_samples: 256,
            seed: 42,
            use_surrogate: true,
            surrogate_train_samples: 48,
            surrogate_kind: SurrogateKind::Pce,
            compute_sobol: true,
            tracked_channels: vec!["LoadMass.temperature (°C)".into()],
            ..Default::default()
        },
    });
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 120.0;
    s.dt = 2.0;
    s.out_dt = 10.0;
    b.p
}

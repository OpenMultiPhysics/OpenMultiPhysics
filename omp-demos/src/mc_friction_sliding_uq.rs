//! Monte Carlo uncertainty quantification of a rigid block sliding to rest with Coulomb friction.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ContactMethod, LinearSolver, Project, StudyKind, Value};
use omp_core::opt::schema::{
    CmpOp, Constraint, CorrelationSpec, Distribution, McOutputSpec, McSampler, McSettings, McSetup, SurrogateKind,
    UncertainVar,
};

// Physical parameters (SI):
// Wide low-aspect-ratio 2.0 kg rigid block (0.30 x 0.30 x 0.10 m, half-height 0.05 m -> aspect ratio 6 >> mu,
// slides flat without tipping) launched horizontally along +X at speed [v0] over a flat horizontal floor
// with Coulomb friction [mu] (non-smooth NSC contact with APGD solver, e = 0, g = 9.81 m/s^2).
// Independent uncertain inputs (kept in the low-slip NSC Coulomb regime mu*v0 < 0.30):
//   v0 ~ TruncatedNormal(mean = 0.80 m/s, std = 0.08 m/s; lo = 0.56, hi = 1.04 m/s)  (+-3 sigma)
//   mu ~ Uniform(lo = 0.20, hi = 0.32) [-]
const MASS: f64 = 2.0;
const HALF_H: f64 = 0.05;
const V0_NOM: f64 = 0.80;
const V0_STD: f64 = 0.08;
const V0_LO: f64 = 0.56;
const V0_HI: f64 = 1.04;
const MU_LO: f64 = 0.20;
const MU_HI: f64 = 0.32;
const MU_NOM: f64 = 0.5 * (MU_LO + MU_HI); // 0.26
const G: f64 = 9.81;

/// Monte Carlo UQ of a sliding rigid block stopping under Coulomb friction (`McSetup` + PCE surrogate).
///
/// Analytic work-energy and probabilistic reference (g = 9.81 m/s^2):
/// - Exact Coulomb stopping distance for any sample `(v0, mu)`:
///     s(v0, mu) = v0^2 / (2 * mu * g),   t_stop = v0 / (mu * g).
/// - Nominal (`v0 = 0.80 m/s`, `mu = 0.26`):
///     s_nom = 0.64 / (2 * 0.26 * 9.81) = 0.1255 m,   t_stop_nom = 0.314 s.
/// - Exact closed-form ensemble moments for independent `v0 ~ TN(0.80, 0.08; 0.56, 1.04)` and
///   `mu ~ Uniform(0.20, 0.32)`:
///     E[1 / mu] = ln(0.32 / 0.20) / (0.32 - 0.20) = 3.91670 (exceeds 1 / E[mu] = 3.84615 by +1.83%
///     by Jensen's inequality),
///     E[v0^2] = 0.80^2 + 0.9733 * 0.08^2 = 0.64623 m^2/s^2,
///     E[s] = E[v0^2] * E[1 / mu] / (2 * g) = 0.1290 m,
///     Std[s] ~ 0.031 m,
///     Sobol first-order indices: S_v0 ~ 0.67, S_mu ~ 0.32.
/// - Worst-case sample (`v0 = 1.04 m/s`, `mu = 0.20`): `t_stop_max = 0.530 s < t_end = 0.80 s`, so every
///   ensemble sample comes to complete rest before `t_end`.
pub fn build() -> Project {
    let s_nom = V0_NOM * V0_NOM / (2.0 * MU_NOM * G);
    let t_stop_nom = V0_NOM / (MU_NOM * G);
    let e_inv_mu = (MU_HI / MU_LO).ln() / (MU_HI - MU_LO);
    // Exact variance factor for a symmetric +-3 sigma truncated normal: 1 - 2*3*phi(3)/(2*Phi(3)-1) = 0.9733
    let e_v0_sq = V0_NOM * V0_NOM + 0.9733 * V0_STD * V0_STD;
    let e_s_exact = e_v0_sq * e_inv_mu / (2.0 * G);
    let s_limit = 0.19;

    let mut b = B::new(
        "Sliding block friction UQ - Monte Carlo stopping distance",
        &format!(
            "A {MASS:.1} kg rigid block (0.30 × 0.30 × 0.10 m) launches horizontally along +X at initial \
             speed [v0] over a flat horizontal floor with Coulomb friction [mu] (non-smooth NSC contact \
             with APGD solver, restitution e = 0). A 128-sample Sobol Monte Carlo + Polynomial Chaos \
             Expansion (PCE) surrogate study (trained on 32 physics runs) propagates independent \
             uncertainties in launch speed [v0] ~ TN({V0_NOM:.2}, {V0_STD:.2}; {V0_LO:.2}, {V0_HI:.2}) m/s \
             and friction coefficient [mu] ~ Uniform({MU_LO:.2}, {MU_HI:.2}). Analytic work-energy check \
             (g = {G:.2} m/s²): exact stopping distance is s = v0²/(2·μ·g) and stopping time is \
             t_stop = v0/(μ·g). At nominal (v0 = {V0_NOM:.2} m/s, μ = {MU_NOM:.2}), s_nom = {s_nom:.4} m \
             and t_stop = {t_stop_nom:.3} s. Across the ensemble, Jensen's inequality gives \
             E[1/μ] = ln(0.32/0.20)/0.12 = {e_inv_mu:.4} (vs. 1/0.26 = 3.8462), yielding exact Coulomb mean \
             stopping distance E[s] = E[v0²]·E[1/μ]/(2g) = {e_s_exact:.4} m, standard deviation ≈ 0.031 m, \
             and Sobol variance shares S_v0 ≈ 0.67, S_mu ≈ 0.32. Reliability and capability are evaluated \
             against a {s_limit:.2} m runout limit (nominal stop time {t_stop_nom:.3} s < t_end = 0.50 s). \
             Plot Block | position x and Block | velocity x."
        ),
    );

    b.note(
        60.0,
        20.0,
        "Coulomb sliding block Monte Carlo UQ (v0 ~ TN(0.80, 0.08), mu ~ U(0.20, 0.32)): nominal s = v0²/(2μg) = 0.1255 m, ensemble mean E[s] = 0.1290 m.",
    );

    // Compact flat horizontal floor covering x in [-0.30, +0.90] m (nominal stop 0.1255 m, worst-case 0.276 m)
    let floor = b.add(
        "floor",
        "Floor",
        300.0,
        320.0,
        &[
            ("friction", Value::Param("mu".into())),
            ("restitution", n(0.0)),
            ("young", n(2.0e7)),
        ],
    );
    b.set_geom(floor, box_asset("Floor", [0.30, 0.0, -0.05], [1.20, 0.80, 0.10], [0.0; 3]));

    // Sliding 2 kg rigid block resting flat on z = 0
    let block = b.add(
        "body",
        "Block",
        300.0,
        140.0,
        &[
            ("mass", n(MASS)),
            ("pos", v3(0.0, 0.0, HALF_H)),
            ("vel", Value::Param("v0; 0; 0".into())),
            ("collide", yes()),
            ("friction", Value::Param("mu".into())),
            ("restitution", n(0.0)),
            ("young", n(2.0e7)),
        ],
    );
    b.set_geom(block, box_asset("Block", [0.0; 3], [0.30, 0.30, 2.0 * HALF_H], [0.0; 3]));
    b.p.comp_mut(block).unwrap().material = Some("brass_c360".into());

    b.add("energy_probe", "Energy", 560.0, 320.0, &[]);

    // ------------------------------------------------------------------ Case & Monte Carlo UQ setup
    b.p.cases.cases = vec![Case { name: "Nominal".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "v0".into(), unit: "m/s".into(), description: "initial horizontal sliding speed".into(), values: vec![V0_NOM] },
        CaseParam { name: "mu".into(), unit: "-".into(), description: "Coulomb sliding friction coefficient".into(), values: vec![MU_NOM] },
    ];

    b.p.mc = Some(McSetup {
        vars: vec![
            UncertainVar {
                param: "v0".into(),
                unit: "m/s".into(),
                dist: Distribution::TruncatedNormal { mean: V0_NOM, std: V0_STD, lo: V0_LO, hi: V0_HI },
            },
            UncertainVar {
                param: "mu".into(),
                unit: "-".into(),
                dist: Distribution::Uniform { lo: MU_LO, hi: MU_HI },
            },
        ],
        correlations: CorrelationSpec { pairs: vec![] },
        outputs: vec![
            McOutputSpec {
                name: "Stopping distance".into(),
                expr: "final(\"Block.position x\")".into(),
                unit: "m".into(),
                lsl: None,
                usl: Some(s_limit),
            },
            McOutputSpec {
                name: "Peak horizontal speed".into(),
                expr: "max(\"Block.velocity x\")".into(),
                unit: "m/s".into(),
                lsl: None,
                usl: None,
            },
            McOutputSpec {
                name: "Residual speed at t_end".into(),
                expr: "final(\"Block.velocity x\")".into(),
                unit: "m/s".into(),
                lsl: None,
                usl: Some(0.05),
            },
        ],
        constraints: vec![Constraint {
            name: "Stopping distance <= 0.19 m".into(),
            expr: "final(\"Block.position x\")".into(),
            op: CmpOp::Le,
            limit: s_limit,
            tol: 0.0,
        }],
        settings: McSettings {
            sampler: McSampler::Sobol,
            n_samples: 128,
            seed: 42,
            use_surrogate: true,
            surrogate_train_samples: 32,
            surrogate_kind: SurrogateKind::Pce,
            compute_sobol: true,
            tracked_channels: vec!["Block.position x".into(), "Block.velocity x".into()],
            ..Default::default()
        },
    });

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.contact_method = ContactMethod::Nsc;
    s.solver = Some(LinearSolver::Apgd);
    s.max_iters = 200;
    s.gravity = [0.0, 0.0, -G];
    s.t_end = 0.50;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}

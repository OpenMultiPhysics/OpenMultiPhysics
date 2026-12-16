//! Serde data schema for parametric optimization, uncertainty quantification (Monte Carlo),
//! surrogates, and design-space archives.

use crate::opt::onnx_npu::InferenceBackend;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Kind and domain bounds of an optimization design variable.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum VarKind {
    Continuous {
        lo: f64,
        hi: f64,
        #[serde(default)]
        log_scale: bool,
    },
    Integer {
        lo: i64,
        hi: i64,
    },
    Discrete(Vec<f64>),
}

impl Default for VarKind {
    fn default() -> Self {
        VarKind::Continuous { lo: 0.0, hi: 1.0, log_scale: false }
    }
}

/// Optimization design variable bound to a `CaseParam` or component/geometry parameter.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DesignVar {
    pub param: String,
    #[serde(default)]
    pub kind: VarKind,
    #[serde(default)]
    pub unit: String,
    #[serde(default)]
    pub initial: Option<f64>,
}

/// Marginal probability distribution for an uncertain input parameter.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Distribution {
    Normal { mean: f64, std: f64 },
    TruncatedNormal { mean: f64, std: f64, lo: f64, hi: f64 },
    LogNormal { mu_ln: f64, sigma_ln: f64 },
    Uniform { lo: f64, hi: f64 },
    Triangular { lo: f64, mode: f64, hi: f64 },
    Weibull { shape: f64, scale: f64 },
    Beta { alpha: f64, beta: f64, lo: f64, hi: f64 },
    Empirical { values: Vec<f64>, weights: Vec<f64> },
}

impl Default for Distribution {
    fn default() -> Self {
        Distribution::Uniform { lo: 0.0, hi: 1.0 }
    }
}

/// Uncertain input variable for Monte Carlo / Robust Design Optimization.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UncertainVar {
    pub param: String,
    #[serde(default)]
    pub unit: String,
    #[serde(default)]
    pub dist: Distribution,
}

/// Sparse upper-triangular pairwise Gaussian-copula (normal-score) correlation specification
/// `(var_a, var_b, rho)` in `[-1, 1]`. For Normal marginals `rho` equals Pearson `r`; for general
/// continuous marginals it equals the latent normal-score correlation (Spearman `rho_S = (6/pi)*asin(rho/2)`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CorrelationSpec {
    #[serde(default)]
    pub pairs: Vec<(String, String, f64)>,
}

/// Target direction for an optimization objective.
#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize, Deserialize)]
pub enum OptGoal {
    #[default]
    Minimize,
    Maximize,
    Target(f64),
}

/// Scalar objective evaluated via a `MeasurementExpr`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Objective {
    pub name: String,
    pub expr: String,
    #[serde(default)]
    pub goal: OptGoal,
    #[serde(default = "default_one")]
    pub weight: f64,
    #[serde(default)]
    pub unit: String,
}

impl Default for Objective {
    fn default() -> Self {
        Objective {
            name: String::new(),
            expr: String::new(),
            goal: OptGoal::Minimize,
            weight: 1.0,
            unit: String::new(),
        }
    }
}

/// Inequality or equality comparison operator for a constraint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CmpOp {
    #[default]
    Le,
    Ge,
    Eq,
}

/// Constraint evaluated via a `MeasurementExpr`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Constraint {
    pub name: String,
    pub expr: String,
    #[serde(default)]
    pub op: CmpOp,
    #[serde(default)]
    pub limit: f64,
    #[serde(default)]
    pub tol: f64,
}

/// Optimization solver family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum OptMethod {
    #[default]
    Auto,
    BayesianOpt,
    CmaEs,
    Nsga2,
    Bobyqa,
    NelderMead,
    LbfgsB,
    MultiFidelity,
}

/// Gradient usage mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum GradMode {
    #[default]
    Auto,
    On,
    Off,
}

/// Design of Experiments sampler family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DoeSampler {
    #[default]
    MaximinLhs,
    Sobol,
    Halton,
    Ccd,
}

/// Surrogate model family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SurrogateKind {
    #[default]
    GpMatern52,
    Pce,
    Rbf,
    MlpPinn,
    ExternalOnnx,
}

/// Surrogate configuration for optimization and screening.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurrogateConfig {
    #[serde(default)]
    pub kind: SurrogateKind,
    #[serde(default = "default_pce_degree")]
    pub pce_degree: usize,
    #[serde(default = "default_one")]
    pub pinn_pde_weight: f64,
    #[serde(default = "default_one")]
    pub pinn_bc_weight: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub onnx_path: Option<PathBuf>,
    #[serde(default = "default_verify_top_k")]
    pub verify_top_k: usize,
    #[serde(default)]
    pub inference_backend: InferenceBackend,
}

impl Default for SurrogateConfig {
    fn default() -> Self {
        SurrogateConfig {
            kind: SurrogateKind::GpMatern52,
            pce_degree: default_pce_degree(),
            pinn_pde_weight: 1.0,
            pinn_bc_weight: 1.0,
            onnx_path: None,
            verify_top_k: default_verify_top_k(),
            inference_backend: InferenceBackend::Auto,
        }
    }
}

/// Solver and budget settings for optimization / DOE.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OptSettings {
    #[serde(default)]
    pub method: OptMethod,
    #[serde(default)]
    pub doe_sampler: DoeSampler,
    #[serde(default = "default_doe_samples")]
    pub doe_samples: usize,
    #[serde(default = "default_max_evals")]
    pub max_evals: usize,
    #[serde(default)]
    pub batch_size: usize,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default = "default_max_wall_s")]
    pub max_wall_s: f64,
    #[serde(default)]
    pub use_gradients: GradMode,
    #[serde(default)]
    pub surrogate: SurrogateConfig,
    #[serde(default)]
    pub rdo_sigma_weight: f64,
    #[serde(default = "default_rdo_samples")]
    pub rdo_samples: usize,
    /// When `true`, Bayesian Optimization uses synchronous batches and deterministic ordering
    /// instead of asynchronous completion-order evaluation.
    #[serde(default)]
    pub deterministic: bool,
}

impl Default for OptSettings {
    fn default() -> Self {
        OptSettings {
            method: OptMethod::Auto,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: default_doe_samples(),
            max_evals: default_max_evals(),
            batch_size: 0,
            seed: default_seed(),
            max_wall_s: default_max_wall_s(),
            use_gradients: GradMode::Auto,
            surrogate: SurrogateConfig::default(),
            rdo_sigma_weight: 0.0,
            rdo_samples: default_rdo_samples(),
            deterministic: false,
        }
    }
}

/// Complete parametric optimization setup stored on `Project::opt`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OptSetup {
    #[serde(default)]
    pub vars: Vec<DesignVar>,
    #[serde(default)]
    pub objectives: Vec<Objective>,
    #[serde(default)]
    pub constraints: Vec<Constraint>,
    #[serde(default)]
    pub settings: OptSettings,
}

/// Monte Carlo sampling strategy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum McSampler {
    Plain,
    Lhs,
    #[default]
    Sobol,
}

/// Monte Carlo UQ execution settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct McSettings {
    #[serde(default)]
    pub sampler: McSampler,
    #[serde(default = "default_mc_samples")]
    pub n_samples: usize,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default)]
    pub use_surrogate: bool,
    #[serde(default = "default_surrogate_train_samples")]
    pub surrogate_train_samples: usize,
    #[serde(default = "default_mc_surrogate_kind")]
    pub surrogate_kind: SurrogateKind,
    #[serde(default = "default_true")]
    pub compute_sobol: bool,
    #[serde(default)]
    pub tracked_channels: Vec<String>,
    #[serde(default = "default_max_wall_s")]
    pub max_wall_s: f64,
}

impl Default for McSettings {
    fn default() -> Self {
        McSettings {
            sampler: McSampler::Sobol,
            n_samples: default_mc_samples(),
            seed: default_seed(),
            use_surrogate: false,
            surrogate_train_samples: default_surrogate_train_samples(),
            surrogate_kind: SurrogateKind::Pce,
            compute_sobol: true,
            tracked_channels: vec![],
            max_wall_s: default_max_wall_s(),
        }
    }
}

/// Output KPI specification for Monte Carlo UQ, with optional specification limits.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct McOutputSpec {
    pub name: String,
    pub expr: String,
    #[serde(default)]
    pub unit: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lsl: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usl: Option<f64>,
}

/// Complete Monte Carlo UQ setup stored on `Project::mc`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct McSetup {
    #[serde(default)]
    pub vars: Vec<UncertainVar>,
    #[serde(default)]
    pub correlations: CorrelationSpec,
    #[serde(default)]
    pub outputs: Vec<McOutputSpec>,
    #[serde(default)]
    pub constraints: Vec<Constraint>,
    #[serde(default)]
    pub settings: McSettings,
}

/// Status of a single candidate evaluation.
#[derive(Clone, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum EvalStatus {
    #[default]
    Pending,
    Running,
    Ok,
    Failed(String),
}

/// Evaluated (or surrogate-screened) design candidate.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    pub id: usize,
    #[serde(default, deserialize_with = "nan_vec")]
    pub params: Vec<f64>,
    #[serde(default, deserialize_with = "nan_vec")]
    pub objectives: Vec<f64>,
    #[serde(default, deserialize_with = "nan_vec")]
    pub constraints: Vec<f64>,
    #[serde(default)]
    pub feasible: bool,
    #[serde(default, deserialize_with = "nan_f64")]
    pub max_violation: f64,
    #[serde(default)]
    pub status: EvalStatus,
    #[serde(default)]
    pub verified: bool,
    #[serde(default, deserialize_with = "nan_f64")]
    pub wall_time: f64,
    #[serde(default, deserialize_with = "nan_vec")]
    pub pred_std: Vec<f64>,
}

/// Leave-One-Out validation diagnostics for a surrogate model.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SurrogateDiagnostics {
    pub output_name: String,
    #[serde(default)]
    pub kind: SurrogateKind,
    #[serde(default, deserialize_with = "nan_f64")]
    pub q2_loo: f64,
    #[serde(default, deserialize_with = "nan_f64")]
    pub nrmse: f64,
    #[serde(default)]
    pub n_train: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
}

/// Traceability entry in the optimization/engineering design log.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DesignLogEntry {
    pub timestamp: String,
    pub stage: String,
    pub summary: String,
    #[serde(default)]
    pub verified: bool,
}

/// Compact archive of an optimization / DOE run.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OptimizationResult {
    #[serde(default)]
    pub var_names: Vec<String>,
    #[serde(default)]
    pub var_units: Vec<String>,
    #[serde(default)]
    pub obj_names: Vec<String>,
    #[serde(default)]
    pub obj_units: Vec<String>,
    #[serde(default)]
    pub con_names: Vec<String>,
    #[serde(default)]
    pub method_used: String,
    #[serde(default)]
    pub candidates: Vec<Candidate>,
    #[serde(default)]
    pub pareto_indices: Vec<usize>,
    #[serde(default)]
    pub best_index: Option<usize>,
    /// `(eval_id, best_feasible_scalar_objective)` convergence trace.
    #[serde(default, deserialize_with = "nan_conv")]
    pub convergence: Vec<(usize, f64)>,
    #[serde(default)]
    pub surrogate_diag: Vec<SurrogateDiagnostics>,
    #[serde(default, deserialize_with = "nan_f64")]
    pub wall_time: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stopped_reason: Option<String>,
    #[serde(default)]
    pub log: Vec<DesignLogEntry>,
    /// Case index in `Project::cases` this optimization ran on (0 for single-case runs).
    #[serde(default)]
    pub case: usize,
    /// Display name of the `Project::cases` case this optimization ran on.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub case_name: String,
    /// Additional per-case optimization results bundled for `.ompr` archive persistence.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub peer_cases: Vec<OptimizationResult>,
}

/// Per-input sensitivity indices for a Monte Carlo output KPI.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VarSensitivity {
    pub var_name: String,
    #[serde(default, deserialize_with = "nan_f64")]
    pub sobol_first: f64,
    #[serde(default, deserialize_with = "nan_f64")]
    pub sobol_total: f64,
    #[serde(default, deserialize_with = "nan_f64")]
    pub pearson_r: f64,
    #[serde(default, deserialize_with = "nan_f64")]
    pub spearman_rho: f64,
    #[serde(default, deserialize_with = "nan_f64")]
    pub prcc: f64,
}

/// Summary statistics, capability indices, histogram, and sensitivities for one MC KPI.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct KpiStats {
    pub name: String,
    #[serde(default)]
    pub unit: String,
    #[serde(default)]
    pub n: usize,
    #[serde(default, deserialize_with = "nan_f64")]
    pub mean: f64,
    #[serde(default, deserialize_with = "nan_f64")]
    pub std: f64,
    #[serde(default, deserialize_with = "nan_f64")]
    pub skewness: f64,
    #[serde(default, deserialize_with = "nan_f64")]
    pub excess_kurtosis: f64,
    #[serde(default, deserialize_with = "nan_f64")]
    pub min: f64,
    #[serde(default, deserialize_with = "nan_f64")]
    pub max: f64,
    #[serde(default, deserialize_with = "nan_f64")]
    pub p1: f64,
    #[serde(default, deserialize_with = "nan_f64")]
    pub p5: f64,
    #[serde(default, deserialize_with = "nan_f64")]
    pub p25: f64,
    #[serde(default, deserialize_with = "nan_f64")]
    pub p50: f64,
    #[serde(default, deserialize_with = "nan_f64")]
    pub p75: f64,
    #[serde(default, deserialize_with = "nan_f64")]
    pub p95: f64,
    #[serde(default, deserialize_with = "nan_f64")]
    pub p99: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lsl: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usl: Option<f64>,
    /// Overall process performance index `Pp = (USL - LSL) / (6 * std)` (uses overall sample `std`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cp: Option<f64>,
    /// Overall one-sided process performance index `Ppk` (uses overall sample `std`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpk: Option<f64>,
    #[serde(default, deserialize_with = "nan_vec")]
    pub hist_edges: Vec<f64>,
    #[serde(default)]
    pub hist_counts: Vec<usize>,
    #[serde(default)]
    pub sensitivities: Vec<VarSensitivity>,
}

/// Streaming percentile-band envelope for a tracked time-series or spectrum channel.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PercentileBand {
    pub channel: String,
    #[serde(default)]
    pub unit: String,
    #[serde(default, deserialize_with = "nan_vec")]
    pub grid: Vec<f64>,
    #[serde(default, deserialize_with = "nan_vec")]
    pub p5: Vec<f64>,
    #[serde(default, deserialize_with = "nan_vec")]
    pub p25: Vec<f64>,
    #[serde(default, deserialize_with = "nan_vec")]
    pub p50: Vec<f64>,
    #[serde(default, deserialize_with = "nan_vec")]
    pub p75: Vec<f64>,
    #[serde(default, deserialize_with = "nan_vec")]
    pub p95: Vec<f64>,
}

/// Compact archive of a Monte Carlo UQ run.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MonteCarloResult {
    #[serde(default)]
    pub var_names: Vec<String>,
    #[serde(default, deserialize_with = "nan_vecs")]
    pub samples_x: Vec<Vec<f64>>,
    #[serde(default)]
    pub output_names: Vec<String>,
    #[serde(default, deserialize_with = "nan_vecs")]
    pub samples_y: Vec<Vec<f64>>,
    #[serde(default)]
    pub stats: Vec<KpiStats>,
    #[serde(default)]
    pub n_feasible: usize,
    #[serde(default)]
    pub n_failed: usize,
    #[serde(default, deserialize_with = "nan_f64")]
    pub pf: f64,
    #[serde(default, deserialize_with = "nan_pair_f64")]
    pub pf_ci95: [f64; 2],
    #[serde(default, deserialize_with = "nan_f64")]
    pub reliability_beta: f64,
    /// Pessimistic failure probability `(n_infeasible + n_failed) / n_evaluated` when `n_failed > 0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pf_pessimistic: Option<f64>,
    #[serde(default)]
    pub bands: Vec<PercentileBand>,
    #[serde(default)]
    pub surrogate_diag: Vec<SurrogateDiagnostics>,
    #[serde(default, deserialize_with = "nan_f64")]
    pub wall_time: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stopped_reason: Option<String>,
    /// Case index in `Project::cases` this Monte Carlo study ran on (0 for single-case runs).
    #[serde(default)]
    pub case: usize,
    /// Display name of the `Project::cases` case this Monte Carlo study ran on.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub case_name: String,
    /// Additional per-case Monte Carlo results bundled for `.ompr` archive persistence.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub peer_cases: Vec<MonteCarloResult>,
}

/// Structural-reliability algorithm selected by [`ReliabilitySettings::method`]. The FORM design
/// point is always searched first (cheap, and the sampling methods need it); `Sorm` adds the
/// second-order corrections, the other kinds add a sampling stage that refines `P_f`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReliabilityMethod {
    /// First-order reliability only (iHL-RF design point, `P_f = Phi(-beta)`).
    Form,
    /// FORM followed by SORM (Breitung, Hohenbichler-Rackwitz, Tvedt) from the limit-state curvatures.
    #[default]
    Sorm,
    /// Design-point line sampling along the FORM direction (Harbitz 1986 ISPUD).
    Ispud,
    /// Importance sampling with a Gaussian density centered at the design point.
    ImportanceSampling,
    /// Directional simulation (Ditlevsen & Bjerager 1988).
    Directional,
    /// Subset simulation (Au & Beck 2001) with modified Metropolis chains.
    Subset,
    /// Crude Monte Carlo reference with a Clopper-Pearson confidence interval.
    MonteCarlo,
}

/// Settings of a structural-reliability analysis (`run_reliability`). The uncertain inputs,
/// correlations and limit states come from [`McSetup`]: limit state `k` is `G(x) = -margin_k(x)`
/// where `margin_k` is the constraint margin of `McSetup::constraints[k]` (`> 0` violated), so
/// failure is `G <= 0` and `P_f = P(margin_k >= 0)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReliabilitySettings {
    /// Index into `McSetup::constraints` of the limit state.
    #[serde(default)]
    pub constraint: usize,
    #[serde(default)]
    pub method: ReliabilityMethod,
    /// Treat `McSetup::correlations` as physical Pearson correlations and solve the Nataf
    /// integral equation (`true`), or as normal-score (Gaussian copula) correlations (`false`).
    #[serde(default = "default_true")]
    pub nataf: bool,
    /// Samples (or lines / directions / samples per level) of the sampling methods.
    #[serde(default = "default_rel_samples")]
    pub n_samples: usize,
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Central-difference step of the limit-state gradient in standard-normal space.
    #[serde(default = "default_rel_fd_step")]
    pub fd_step: f64,
    /// Central-difference step of the limit-state Hessian (SORM) in standard-normal space.
    #[serde(default = "default_rel_hess_step")]
    pub hessian_step: f64,
    #[serde(default = "default_rel_max_iter")]
    pub max_iter: usize,
    /// Use the improved HL-RF line search (Zhang & Der Kiureghian 1995) instead of plain HL-RF.
    #[serde(default = "default_true")]
    pub improved_hlrf: bool,
    #[serde(default = "default_max_wall_s")]
    pub max_wall_s: f64,
}

impl Default for ReliabilitySettings {
    fn default() -> Self {
        ReliabilitySettings {
            constraint: 0,
            method: ReliabilityMethod::Sorm,
            nataf: true,
            n_samples: default_rel_samples(),
            seed: default_seed(),
            fd_step: default_rel_fd_step(),
            hessian_step: default_rel_hess_step(),
            max_iter: default_rel_max_iter(),
            improved_hlrf: true,
            max_wall_s: default_max_wall_s(),
        }
    }
}

fn default_rel_samples() -> usize {
    1000
}
fn default_rel_fd_step() -> f64 {
    1e-3
}
fn default_rel_hess_step() -> f64 {
    2e-2
}
fn default_rel_max_iter() -> usize {
    50
}

fn default_one() -> f64 {
    1.0
}
fn default_pce_degree() -> usize {
    3
}
fn default_verify_top_k() -> usize {
    5
}
fn default_doe_samples() -> usize {
    16
}
fn default_max_evals() -> usize {
    80
}
fn default_seed() -> u64 {
    42
}
fn default_max_wall_s() -> f64 {
    600.0
}
fn default_rdo_samples() -> usize {
    16
}
fn default_mc_samples() -> usize {
    256
}
fn default_surrogate_train_samples() -> usize {
    64
}
fn default_true() -> bool {
    true
}
fn default_mc_surrogate_kind() -> SurrogateKind {
    SurrogateKind::Pce
}

fn nan_f64<'de, D: serde::Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
    Ok(Option::<f64>::deserialize(d)?.unwrap_or(f64::NAN))
}
fn nan_vec<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
    Ok(Vec::<Option<f64>>::deserialize(d)?.into_iter().map(|v| v.unwrap_or(f64::NAN)).collect())
}
fn nan_vecs<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<Vec<f64>>, D::Error> {
    Ok(Vec::<Vec<Option<f64>>>::deserialize(d)?
        .into_iter()
        .map(|row| row.into_iter().map(|v| v.unwrap_or(f64::NAN)).collect())
        .collect())
}
fn nan_pair_f64<'de, D: serde::Deserializer<'de>>(d: D) -> Result<[f64; 2], D::Error> {
    let [a, b] = <[Option<f64>; 2]>::deserialize(d)?;
    Ok([a.unwrap_or(f64::NAN), b.unwrap_or(f64::NAN)])
}
fn nan_conv<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<(usize, f64)>, D::Error> {
    Ok(Vec::<(usize, Option<f64>)>::deserialize(d)?.into_iter().map(|(id, v)| (id, v.unwrap_or(f64::NAN))).collect())
}

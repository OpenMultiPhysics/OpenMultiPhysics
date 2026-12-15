//! Unified Cascaded AI/Surrogate + Hybrid Adjoint Topology Optimization Orchestrator
//! (`omp::topopt::orchestrator`).
//!
//! Connects any [`TopOptPhysics`] multi-stage evaluator to OpenMultiPhysics's pure-Rust
//! optimization and UQ stack (`crate::opt::{samplers, gp, bo, nsga2, cmaes, lbfgsb, surrogate,
//! copula, mc}`) via a three-tier feasibility-first architecture:
//!
//! * **Tier 1 — Feasibility-Cascaded Global Exploration:**
//!   1. Evaluates `physics.baseline()` first (when provided) to anchor the reference marker and
//!      initial convergence baseline.
//!   2. Runs rejection-augmented scrambled Sobol DOE (`SobolSeq`) through the cost-ordered
//!      evaluation cascade: violating any `gate == true` stage immediately short-circuits later
//!      expensive physics solves while retaining exact continuous Stage-0 constraint margins for
//!      constraint GP learning.
//!   3. Dispatches parallel batches (`crate::opt::opt_par_install` + `rayon`) via:
//!      - [`TopOptSearchMethod::CascadeBoEhvi`]: ARD Matérn-5/2 [`GaussianProcess`] surrogates
//!        with Batch **cEHVI** ($M = 2$) or Phase-I/II **cEI** ($M = 1$) using Kriging Believer +
//!        fixed-radius local penalization ([`crate::opt::bo::suggest_batch`]).
//!      - [`TopOptSearchMethod::SurrogateNsga2`]: Surrogate-accelerated [`Nsga2Solver`] using
//!        [`RbfSurrogate`] / [`GaussianProcess`] screening for high-dimensional ($d > 20$) or
//!        many-objective ($M > 2$) studies.
//!      - [`TopOptSearchMethod::CascadeCmaEs`]: Active $(\mu/\mu_w, \lambda)$-[`CmaEsState`] with
//!        Deb constrained ranking and IPOP restarts.
//!      - [`TopOptSearchMethod::HybridBoThenAdjoint`]: Tier-1 global BO/NSGA-II followed by Tier-2
//!        local gradient polish.
//! * **Tier 2 — Local Gradient / Adjoint Polish:**
//!   Refines the best feasible (or Pareto-knee) design in `[0, 1]^d` via Augmented Lagrangian
//!   [`slsqp_penalty_split`], consuming exact sensitivities from [`StageOutcome::objective_grads`]
//!   and [`StageOutcome::constraint_grads`] when provided and falling back cleanly to centered /
//!   forward finite differences otherwise.
//! * **Tier 3 — Manufacturing Tolerance UQ:**
//!   Evaluates `uq_samples` Latin Hypercube Gaussian perturbations around the winning design
//!   $\boldsymbol{\theta}^* + \boldsymbol{\sigma} \odot \mathbf{z}$ ($\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$)
//!   to compute empirical feasibility rate $P_{\text{feas}}$, Hasofer–Lind reliability index
//!   $\beta = \Phi^{-1}(P_{\text{feas}})$, objective mean / std / 95th percentile, and worst-case
//!   95th-percentile constraint margin.
//!
//! # References
//! - M. Emmerich, K. Yang, A. Deutz, H. Wang, C. M. Fonseca, "A multicriteria generalization of
//!   Bayesian global optimization", in *Advances in Stochastic and Deterministic Global
//!   Optimization*, Springer, 2016.
//! - S. Ament, S. Daulton, D. Eriksson, M. Balandat, E. Bakshy, "Unexpected improvements to
//!   expected improvement for Bayesian optimization", *NeurIPS*, 2023.
//! - K. Deb, A. Pratap, S. Agarwal, T. Meyarivan, "A fast and elitist multiobjective genetic
//!   algorithm: NSGA-II", *IEEE Trans. Evol. Comput.* 6(2):182–197, 2002.
//! - N. Hansen, "The CMA evolution strategy: A tutorial", arXiv:1604.00772, 2016.
//! - R. H. Byrd, P. Lu, J. Nocedal, C. Zhu, "A limited memory algorithm for bound constrained
//!   optimization", *SIAM J. Sci. Comput.* 16(5):1190–1208, 1995.

use std::any::Any;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Deserializer, Serialize};

use crate::opt::bo::{cei_log, ehvi_2d, log_ei, log_prob_feasible, suggest_batch};
use crate::opt::cmaes::CmaEsState;
use crate::opt::copula::norm_inv_cdf;
use crate::opt::gp::{GaussianProcess, MeanKind};
use crate::opt::lbfgsb::{LbfgsbConfig, slsqp_penalty_split};
use crate::opt::mc::quantile_sorted;
use crate::opt::nsga2::{
    Individual, Nsga2Solver, assign_crowding_distance, fast_nondominated_sort,
};
use crate::opt::opt_par_install;
use crate::opt::samplers::{DomainCodec, SobolSeq, maximin_lhs};
use crate::opt::schema::{DesignVar, VarKind};
use crate::opt::surrogate::{RbfKernel, RbfSurrogate};
use crate::topopt::{
    ConstraintMargin, EvalStageSpec, TopOptMode, TopOptPhysics, TopologySnapshot,
};

// =================================================================================================
// Public Configuration & Result Types
// =================================================================================================

/// Global / hybrid search algorithm selected by [`TopOptStudyConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum TopOptSearchMethod {
    /// Automatically dispatches `CascadeBoEhvi` / `HybridBoThenAdjoint` for `d <= 20, M <= 2`,
    /// `SurrogateNsga2` for `d > 20` or `M > 2`, and `CascadeCmaEs` for high-D single-objective.
    #[default]
    Auto,
    /// Feasibility-cascaded Batch cEHVI / cEI Bayesian Optimization (`opt::gp` + `opt::bo`).
    CascadeBoEhvi,
    /// Multi-objective NSGA-II accelerated by GP/RBF surrogate screening (`opt::nsga2`).
    SurrogateNsga2,
    /// Feasibility-cascaded active CMA-ES with Deb constrained ranking (`opt::cmaes`).
    CascadeCmaEs,
    /// Tier-1 global BO / Surrogate-NSGA-II followed by Tier-2 `slsqp_penalty` local polish.
    HybridBoThenAdjoint,
}

/// Configuration for [`run_topopt_study`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TopOptStudyConfig {
    pub mode: TopOptMode,
    pub method: TopOptSearchMethod,
    /// Maximum number of outer global-search evaluations (excluding optional Tier-2 polish & Tier-3 UQ).
    pub max_evals: usize,
    /// Number of initial scrambled Sobol DOE samples.
    pub init_doe: usize,
    /// Number of candidates evaluated in parallel per batch.
    pub batch_size: usize,
    /// Deterministic PRNG / QMC seed.
    pub seed: u64,
    /// When `true`, short-circuits later stages if Stage 0 (`gate == true`) is infeasible.
    pub enable_stage0_rejection: bool,
    /// Enable Tier-2 local gradient/adjoint polish on the best feasible / Pareto-knee design.
    pub polish_best: bool,
    /// Maximum evaluation budget for Tier-2 local polish.
    pub polish_max_evals: usize,
    /// Enable Tier-3 manufacturing tolerance UQ around the winning design.
    pub run_tolerance_uq: bool,
    /// Number of LHS Gaussian tolerance perturbation samples in Tier-3 UQ.
    pub uq_samples: usize,
    /// Relative 1-sigma manufacturing tolerance perturbation per parameter (e.g. `0.02` = 2%).
    pub uq_rel_sigma: f64,
    /// Retain [`TopologySnapshot`]s on every candidate for UI morphing playback.
    pub store_snapshots: bool,
}

impl Default for TopOptStudyConfig {
    fn default() -> Self {
        Self {
            mode: TopOptMode::ImplicitMmv,
            method: TopOptSearchMethod::Auto,
            max_evals: 48,
            init_doe: 16,
            batch_size: 4,
            seed: 42,
            enable_stage0_rejection: true,
            polish_best: false,
            polish_max_evals: 24,
            run_tolerance_uq: false,
            uq_samples: 24,
            uq_rel_sigma: 0.02,
            store_snapshots: true,
        }
    }
}

/// Deserializes `Vec<f64>` treating JSON `null` (produced by serializing `f64::NAN` for
/// skipped cascade stages) as `f64::NAN`.
fn deserialize_vec_f64_allow_null<'de, D>(deserializer: D) -> Result<Vec<f64>, D::Error>
where
    D: Deserializer<'de>,
{
    let raw: Vec<Option<f64>> = Vec::deserialize(deserializer)?;
    Ok(raw.into_iter().map(|v| v.unwrap_or(f64::NAN)).collect())
}

/// Complete record of one evaluated topology candidate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TopOptCandidate {
    pub id: usize,
    pub theta: Vec<f64>,
    /// Physical objective values aligned with `physics.objective_specs()`.
    /// Any objective skipped because an earlier gated stage failed or errored is stored as `f64::NAN`
    /// so logs, plots, and JSON summaries never mistake surrogate penalty fallbacks for real physics.
    #[serde(deserialize_with = "deserialize_vec_f64_allow_null")]
    pub objectives: Vec<f64>,
    pub constraints: Vec<ConstraintMargin>,
    pub feasible: bool,
    /// Maximum signed constraint violation (`<= 0` when feasible, `> 0` when violated).
    pub max_violation: f64,
    /// Highest stage index (`0..n_stages`) reached before completion or gate short-circuit.
    pub highest_stage_reached: usize,
    pub metrics: BTreeMap<String, f64>,
    pub elapsed_ms: f64,
    pub snapshot: Option<TopologySnapshot>,
}

impl TopOptCandidate {
    /// Returns the stage evaluation error message if any cascade stage returned `Err(...)`.
    pub fn stage_error(&self) -> Option<&str> {
        self.constraints.iter().find_map(|c| {
            if c.name.starts_with("stage_") && c.name.ends_with("_eval_error") {
                Some(c.unit.as_str())
            } else {
                None
            }
        })
    }
}

/// Tier-3 manufacturing tolerance uncertainty quantification report around the winning design.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToleranceUqReport {
    pub n_samples: usize,
    /// Number of perturbed LHS samples that survived all cascade gates and produced finite values
    /// for every objective (may be smaller than `n_samples` under Stage-0 gate rejection; objective
    /// moments `obj_mean`/`obj_std`/`obj_p95` are conditional on surviving evaluations).
    #[serde(default)]
    pub n_obj_samples: usize,
    /// Per-objective count of perturbed samples that produced a finite objective evaluation,
    /// aligned with `obj_mean` / `obj_std` / `obj_p95`.
    #[serde(default)]
    pub obj_sample_counts: Vec<usize>,
    /// Empirical fraction of perturbed samples satisfying all constraints in `[0, 1]`.
    pub feasible_rate: f64,
    /// Normal reliability index $\beta = \Phi^{-1}(P_{\text{feas}})$ (Laplace-clamped at `0`/`1`).
    pub reliability_beta: f64,
    pub obj_mean: Vec<f64>,
    pub obj_std: Vec<f64>,
    pub obj_p95: Vec<f64>,
    pub worst_constraint: String,
    pub worst_p95_violation: f64,
}

/// Full outcome archive returned by [`run_topopt_study`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TopOptStudyResult {
    pub problem_name: String,
    pub objective_specs: Vec<(String, bool, String)>,
    pub var_names: Vec<String>,
    pub baseline_candidate: Option<TopOptCandidate>,
    pub candidates: Vec<TopOptCandidate>,
    /// Indices into `candidates` forming the feasible non-dominated Pareto front (sorted by obj0).
    pub pareto_indices: Vec<usize>,
    /// Index into `candidates` of the winning feasible design (minimum obj0 or Pareto knee).
    pub best_feasible_index: Option<usize>,
    /// Monotonic best-feasible primary objective history `(eval_number_1based, physical_obj0)`.
    pub convergence_best_obj0: Vec<(usize, f64)>,
    pub stage_eval_counts: Vec<usize>,
    pub stage_pass_counts: Vec<usize>,
    pub rebuild_success_count: usize,
    pub total_evals: usize,
    pub total_elapsed_ms: f64,
    pub uq_report: Option<ToleranceUqReport>,
}

impl TopOptStudyResult {
    /// Collects `(candidate_id, stage_error_summary)` for every candidate whose stage returned `Err`.
    pub fn stage_errors(&self) -> Vec<(usize, String)> {
        self.candidates
            .iter()
            .filter_map(|c| {
                c.constraints.iter().find_map(|con| {
                    if con.name.starts_with("stage_") && con.name.ends_with("_eval_error") {
                        Some((c.id, format!("{}: {}", con.name, con.unit)))
                    } else {
                        None
                    }
                })
            })
            .collect()
    }
}

// =================================================================================================
// Internal Cascade Evaluation & Tracking Helpers
// =================================================================================================

struct RawCascadeEval {
    u: Vec<f64>,
    theta: Vec<f64>,
    /// `Some(val)` for objectives actually emitted by executed stages; `None` if short-circuited.
    raw_objectives: Vec<Option<f64>>,
    /// Optional exact gradients in physical `theta` coordinates keyed by objective index.
    obj_grads_phys: Vec<Option<Vec<f64>>>,
    constraints: Vec<ConstraintMargin>,
    /// Optional exact constraint gradients aligned with `constraints` in physical `theta`.
    con_grads_phys: Vec<Option<Vec<f64>>>,
    metrics: BTreeMap<String, f64>,
    snapshot: Option<TopologySnapshot>,
    stages_run: Vec<bool>,
    stages_passed: Vec<bool>,
    highest_stage_reached: usize,
    feasible: bool,
    max_violation: f64,
    rebuild_ok: bool,
    elapsed_ms: f64,
}

/// Merges a later cascade stage's [`TopologySnapshot`] into an earlier stage's snapshot so that
/// Stage-0 geometry contours and 3D meshes are preserved while later physics fields (stress, |B|,
/// temperature, velocity) are promoted or accumulated into `overlay_fields`.
fn merge_stage_snapshot(mut base: TopologySnapshot, next: TopologySnapshot) -> TopologySnapshot {
    if !next.contours.is_empty() {
        base.contours = next.contours;
    }
    if next.mesh_3d.is_some() {
        base.mesh_3d = next.mesh_3d;
    }
    if !next.annotations_2d.is_empty() {
        base.annotations_2d = next.annotations_2d;
    }
    if next.extrusion_thickness_m.is_some() {
        base.extrusion_thickness_m = next.extrusion_thickness_m;
    }
    if next.cad_assembly_id.is_some() {
        base.cad_assembly_id = next.cad_assembly_id;
    }
    if next.volume_field_3d.is_some() {
        base.volume_field_3d = next.volume_field_3d;
    }
    if !next.annotations_3d.is_empty() {
        base.annotations_3d = next.annotations_3d;
    }
    for (k, v) in next.summary_metrics {
        base.summary_metrics.insert(k, v);
    }

    let next_has_grid =
        next.grid_nx > 0 && next.grid_ny > 0 && next.primary_field.len() == next.grid_nx * next.grid_ny;
    let same_grid = next_has_grid && base.grid_nx == next.grid_nx && base.grid_ny == next.grid_ny;

    if next_has_grid {
        if same_grid {
            // Preserve the previous stage's primary scalar field as an overlay so all physics
            // layers (e.g. rotor SDF, von Mises stress, |B|) remain selectable in the viewer.
            if !base.primary_label.is_empty()
                && base.primary_field.len() == base.grid_nx * base.grid_ny
            {
                let prev_label = base.primary_label.clone();
                let prev_field = std::mem::take(&mut base.primary_field);
                base.overlay_fields.entry(prev_label).or_insert(prev_field);
            }
            for (k, v) in next.overlay_fields {
                if v.len() == next.grid_nx * next.grid_ny {
                    base.overlay_fields.insert(k, v);
                }
            }
        } else {
            base.overlay_fields = next.overlay_fields;
            base.grid_nx = next.grid_nx;
            base.grid_ny = next.grid_ny;
            base.bbox_2d = next.bbox_2d;
        }
        base.primary_field = next.primary_field;
        base.primary_label = next.primary_label;
    } else if base.grid_nx > 0 && base.grid_ny > 0 {
        for (k, v) in next.overlay_fields {
            if v.len() == base.grid_nx * base.grid_ny {
                base.overlay_fields.insert(k, v);
            }
        }
    }
    base
}

/// Evaluates one candidate `u in [0, 1]^d` sequentially across the cost-ordered cascade stages.
#[allow(clippy::too_many_arguments)]
fn eval_cascade_one(
    physics: &dyn TopOptPhysics,
    stages: &[EvalStageSpec],
    obj_specs: &[(String, bool, String)],
    codec: &DomainCodec,
    u: &[f64],
    need_grads: bool,
    enable_stage0_rejection: bool,
    store_snapshots: bool,
    cancel: &AtomicBool,
) -> RawCascadeEval {
    let t0 = Instant::now();
    let theta = codec.decode(u);
    let n_stages = stages.len();
    let n_obj = obj_specs.len();

    let mut raw_objectives = vec![None; n_obj];
    let mut obj_grads_phys = vec![None; n_obj];
    let mut constraints = Vec::new();
    let mut con_grads_phys = Vec::new();
    let mut metrics = BTreeMap::new();
    let mut snapshot: Option<TopologySnapshot> = None;
    let mut stages_run = vec![false; n_stages];
    let mut stages_passed = vec![false; n_stages];
    let mut highest_stage_reached = 0usize;
    let mut all_feasible = true;
    let mut max_viol = f64::NEG_INFINITY;
    let mut rebuild_ok = false;

    let mut state: Box<dyn Any + Send> = Box::new(());

    for (s_idx, spec) in stages.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            all_feasible = false;
            break;
        }
        stages_run[s_idx] = true;
        highest_stage_reached = s_idx;

        match physics.eval_stage(s_idx, &theta, need_grads, &mut state, cancel) {
            Ok(outcome) => {
                if s_idx == 0 {
                    rebuild_ok = outcome
                        .metrics
                        .get("exact_build")
                        .copied()
                        .unwrap_or(1.0)
                        >= 0.5;
                }
                for (k, (obj_name, _, _)) in obj_specs.iter().enumerate() {
                    if let Some(&val) = outcome.objectives.get(obj_name)
                        && val.is_finite()
                    {
                        raw_objectives[k] = Some(val);
                    }
                    if let Some(g) = outcome.objective_grads.get(obj_name)
                        && g.len() == theta.len()
                        && g.iter().all(|v| v.is_finite())
                    {
                        obj_grads_phys[k] = Some(g.clone());
                    }
                }
                let stage_feas = outcome.is_feasible();
                stages_passed[s_idx] = stage_feas;
                if !stage_feas {
                    all_feasible = false;
                }
                for (ci, c) in outcome.constraints.iter().enumerate() {
                    if c.violation > max_viol {
                        max_viol = c.violation;
                    }
                    let cg = outcome
                        .constraint_grads
                        .get(ci)
                        .and_then(|opt| opt.as_ref())
                        .filter(|g| g.len() == theta.len() && g.iter().all(|v| v.is_finite()))
                        .cloned();
                    con_grads_phys.push(cg);
                }
                constraints.extend(outcome.constraints);
                metrics.extend(outcome.metrics);
                if store_snapshots {
                    if let Some(next_snap) = outcome.snapshot {
                        snapshot = Some(match snapshot {
                            Some(prev_snap) => merge_stage_snapshot(prev_snap, next_snap),
                            None => next_snap,
                        });
                    }
                }

                let should_gate = spec.gate && (s_idx > 0 || enable_stage0_rejection);
                if should_gate && !stage_feas {
                    break;
                }
            }
            Err(err_msg) => {
                stages_passed[s_idx] = false;
                all_feasible = false;
                let diag = if err_msg.trim().is_empty() {
                    "unknown stage evaluation error".to_string()
                } else {
                    err_msg
                };
                let fail_c = ConstraintMargin::le(
                    format!("stage_{s_idx}_eval_error"),
                    1.0,
                    0.0,
                    diag,
                );
                max_viol = max_viol.max(1.0);
                constraints.push(fail_c);
                con_grads_phys.push(None);
                break;
            }
        }
    }

    if !max_viol.is_finite() {
        max_viol = 0.0;
    }

    // Must have all objective values finite to be considered genuinely feasible
    if raw_objectives.iter().any(|o| o.is_none()) {
        all_feasible = false;
    }

    RawCascadeEval {
        u: u.to_vec(),
        theta,
        raw_objectives,
        obj_grads_phys,
        constraints,
        con_grads_phys,
        metrics,
        snapshot,
        stages_run,
        stages_passed,
        highest_stage_reached,
        feasible: all_feasible,
        max_violation: max_viol,
        rebuild_ok,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
    }
}

/// Converts raw physical objective value to minimization sign.
#[inline]
fn to_min_sign(raw: f64, minimize: bool) -> f64 {
    if minimize { raw } else { -raw }
}

/// Mutable archive accumulating evaluated candidates, exact-vs-fallback objective masks,
/// stage counters, and GP hyperparameter warm-starts.
struct StudyArchive {
    obj_specs: Vec<(String, bool, String)>,
    n_stages: usize,
    candidates: Vec<TopOptCandidate>,
    /// Unit coordinates `[0, 1]^d` aligned with `candidates`.
    unit_xs: Vec<Vec<f64>>,
    /// Per-candidate mask indicating whether objective `k` was genuinely evaluated (not skipped).
    obj_observed: Vec<Vec<bool>>,
    /// Finite minimization-space objective vectors used internally by surrogates & optimizers
    /// (real values for evaluated objectives; continuous violation-scaled fallback for skipped ones).
    surrogate_obj_min: Vec<Vec<f64>>,
    stage_eval_counts: Vec<usize>,
    stage_pass_counts: Vec<usize>,
    rebuild_success_count: usize,
    /// Running min/max observed minimization-space values per objective for continuous fallback scaling.
    obs_min: Vec<f64>,
    obs_max: Vec<f64>,
    warm_obj_thetas: Vec<Option<Vec<f64>>>,
    warm_con_thetas: BTreeMap<String, Vec<f64>>,
}

impl StudyArchive {
    fn new(obj_specs: Vec<(String, bool, String)>, n_stages: usize) -> Self {
        let n_obj = obj_specs.len();
        Self {
            obj_specs,
            n_stages,
            candidates: Vec::new(),
            unit_xs: Vec::new(),
            obj_observed: Vec::new(),
            surrogate_obj_min: Vec::new(),
            stage_eval_counts: vec![0; n_stages],
            stage_pass_counts: vec![0; n_stages],
            rebuild_success_count: 0,
            obs_min: vec![f64::INFINITY; n_obj],
            obs_max: vec![f64::NEG_INFINITY; n_obj],
            warm_obj_thetas: vec![None; n_obj],
            warm_con_thetas: BTreeMap::new(),
        }
    }

    fn n_obj(&self) -> usize {
        self.obj_specs.len()
    }

    fn len(&self) -> usize {
        self.candidates.len()
    }

    /// Commits a [`RawCascadeEval`] into the archive, assigning continuous violation-scaled
    /// surrogate-safe fallback values for any skipped later-stage objectives.
    fn commit(
        &mut self,
        raw: RawCascadeEval,
        on_progress: Option<&(dyn Fn(&TopOptCandidate) + Sync)>,
    ) -> usize {
        let n_obj = self.n_obj();
        for s in 0..self.n_stages {
            if raw.stages_run.get(s).copied().unwrap_or(false) {
                self.stage_eval_counts[s] += 1;
            }
            if raw.stages_passed.get(s).copied().unwrap_or(false) {
                self.stage_pass_counts[s] += 1;
            }
        }
        if raw.rebuild_ok {
            self.rebuild_success_count += 1;
        }

        // First update observed objective bounds for objectives genuinely returned
        let mut observed = vec![false; n_obj];
        for k in 0..n_obj {
            if let Some(val) = raw.raw_objectives[k] {
                let vmin = to_min_sign(val, self.obj_specs[k].1);
                if vmin.is_finite() {
                    observed[k] = true;
                    self.obs_min[k] = self.obs_min[k].min(vmin);
                    self.obs_max[k] = self.obs_max[k].max(vmin);
                }
            }
        }

        // Store exact evaluated physical values on `TopOptCandidate::objectives` (`f64::NAN` if
        // skipped by a stage gate or error), while storing finite continuous violation-scaled
        // minimization-space fallbacks internally in `surrogate_obj_min` for BO / NSGA-II / CMA-ES.
        let viol_scale = raw.max_violation.max(0.0);
        let smooth_pen = 1.0 + (1.0 + viol_scale).ln();
        let mut objectives = Vec::with_capacity(n_obj);
        let mut surr_min = Vec::with_capacity(n_obj);
        for k in 0..n_obj {
            match raw.raw_objectives[k] {
                Some(v) if v.is_finite() => {
                    objectives.push(v);
                    surr_min.push(to_min_sign(v, self.obj_specs[k].1));
                }
                _ => {
                    objectives.push(f64::NAN);
                    let (worst_min, span) = if self.obs_max[k].is_finite() && self.obs_min[k].is_finite() {
                        let sp = (self.obs_max[k] - self.obs_min[k])
                            .max(self.obs_max[k].abs() * 0.1)
                            .max(1.0);
                        (self.obs_max[k], sp)
                    } else {
                        (10.0, 10.0)
                    };
                    surr_min.push(worst_min + span * smooth_pen);
                }
            }
        }

        let id = self.candidates.len();
        let cand = TopOptCandidate {
            id,
            theta: raw.theta,
            objectives,
            constraints: raw.constraints,
            feasible: raw.feasible,
            max_violation: raw.max_violation,
            highest_stage_reached: raw.highest_stage_reached,
            metrics: raw.metrics,
            elapsed_ms: raw.elapsed_ms,
            snapshot: raw.snapshot,
        };
        if let Some(cb) = on_progress {
            cb(&cand);
        }
        self.candidates.push(cand);
        self.unit_xs.push(raw.u);
        self.obj_observed.push(observed);
        self.surrogate_obj_min.push(surr_min);
        id
    }

    /// Minimization-space objective vector for candidate `idx` (finite surrogate-safe values).
    fn obj_min_vec(&self, idx: usize) -> Vec<f64> {
        self.surrogate_obj_min[idx].clone()
    }

    /// All distinct constraint names observed across the archive in deterministic sorted order.
    fn constraint_names(&self) -> Vec<String> {
        let mut set = BTreeSet::new();
        for c in &self.candidates {
            for con in &c.constraints {
                set.insert(con.name.clone());
            }
        }
        set.into_iter().collect()
    }

    /// Computes indices of all feasible non-dominated candidates sorted by ascending `obj0_min`.
    fn pareto_indices(&self) -> Vec<usize> {
        let feas_ids: Vec<usize> = self
            .candidates
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.feasible.then_some(i))
            .collect();
        if feas_ids.is_empty() {
            return Vec::new();
        }
        let n_obj = self.n_obj();
        let mins: Vec<Vec<f64>> = feas_ids.iter().map(|&i| self.obj_min_vec(i)).collect();
        let mut nd = Vec::new();
        for (a_pos, &a_id) in feas_ids.iter().enumerate() {
            let mut dominated = false;
            for (b_pos, _) in feas_ids.iter().enumerate() {
                if a_pos == b_pos {
                    continue;
                }
                let mut all_le = true;
                let mut any_lt = false;
                for m in 0..n_obj {
                    if mins[b_pos][m] > mins[a_pos][m] {
                        all_le = false;
                        break;
                    }
                    if mins[b_pos][m] < mins[a_pos][m] {
                        any_lt = true;
                    }
                }
                if all_le && any_lt {
                    dominated = true;
                    break;
                }
            }
            if !dominated {
                nd.push((a_id, mins[a_pos][0]));
            }
        }
        nd.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        nd.into_iter().map(|(id, _)| id).collect()
    }

    /// Selects the winning feasible candidate index (minimum `obj0_min` for 1 objective, or
    /// utopia-normalized knee point of the feasible Pareto frontier for `M >= 2`).
    fn best_feasible_index(&self, pareto: &[usize]) -> Option<usize> {
        if pareto.is_empty() {
            return None;
        }
        let n_obj = self.n_obj();
        if n_obj <= 1 || pareto.len() == 1 {
            return Some(pareto[0]);
        }
        let pts: Vec<Vec<f64>> = pareto.iter().map(|&i| self.obj_min_vec(i)).collect();
        let mut lo = vec![f64::INFINITY; n_obj];
        let mut hi = vec![f64::NEG_INFINITY; n_obj];
        for p in &pts {
            for m in 0..n_obj {
                lo[m] = lo[m].min(p[m]);
                hi[m] = hi[m].max(p[m]);
            }
        }
        let mut best_id = pareto[0];
        let mut best_dist = f64::INFINITY;
        for (idx_p, &cand_id) in pareto.iter().enumerate() {
            let mut d2 = 0.0;
            for m in 0..n_obj {
                let span = (hi[m] - lo[m]).max(1e-12);
                let z = (pts[idx_p][m] - lo[m]) / span;
                d2 += z * z;
            }
            if d2 < best_dist {
                best_dist = d2;
                best_id = cand_id;
            }
        }
        Some(best_id)
    }

    /// Fallback seed candidate when no feasible design exists yet: smallest `max_violation`.
    fn least_violating_index(&self) -> Option<usize> {
        self.candidates
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.max_violation.total_cmp(&b.1.max_violation))
            .map(|(i, _)| i)
    }

    /// Builds monotonic best-feasible primary objective convergence trace `(eval_1based, phys_obj0)`.
    fn convergence_trace(&self) -> Vec<(usize, f64)> {
        if self.candidates.is_empty() || self.n_obj() == 0 {
            return Vec::new();
        }
        let minimize0 = self.obj_specs[0].1;
        let mut trace = Vec::new();
        let mut best_min = f64::INFINITY;
        let mut best_phys = f64::NAN;
        for (i, c) in self.candidates.iter().enumerate() {
            if c.feasible {
                let vmin = to_min_sign(c.objectives[0], minimize0);
                if vmin < best_min {
                    best_min = vmin;
                    best_phys = c.objectives[0];
                    trace.push((i + 1, best_phys));
                }
            }
        }
        if let Some(&(last_eval, _)) = trace.last()
            && last_eval < self.candidates.len()
        {
            trace.push((self.candidates.len(), best_phys));
        }
        trace
    }

    /// Fits ARD Matérn-5/2 GPs to each objective (using genuinely evaluated samples when enough
    /// exist so penalty cliffs do not distort kernel lengthscales) and each observed constraint
    /// in parallel inside [`opt_par_install`].
    fn fit_bo_gps(
        &mut self,
        d: usize,
        seed: u64,
    ) -> (Vec<GaussianProcess>, Vec<GaussianProcess>) {
        struct GpFitTask {
            is_obj: bool,
            obj_idx: usize,
            con_name: String,
            xs: Vec<Vec<f64>>,
            ys: Vec<f64>,
            mk: MeanKind,
            n_restarts: usize,
            seed: u64,
            warm: Option<Vec<f64>>,
        }

        let n_obj = self.n_obj();
        let n_restarts = if self.len() <= 48 { 3 } else { 2 };
        let con_names = self.constraint_names();
        let mut tasks = Vec::with_capacity(n_obj + con_names.len());

        for k in 0..n_obj {
            let mut xs = Vec::new();
            let mut ys = Vec::new();
            for i in 0..self.len() {
                if self.obj_observed[i][k] {
                    xs.push(self.unit_xs[i].clone());
                    ys.push(self.surrogate_obj_min[i][k]);
                }
            }
            if xs.len() < (d + 1).min(4) {
                xs.clear();
                ys.clear();
                for i in 0..self.len() {
                    let v = self.surrogate_obj_min[i][k];
                    if v.is_finite() {
                        xs.push(self.unit_xs[i].clone());
                        ys.push(v);
                    }
                }
            }
            if xs.len() >= 2 {
                let mk = if xs.len() >= d + 4 {
                    MeanKind::Universal
                } else {
                    MeanKind::Ordinary
                };
                tasks.push(GpFitTask {
                    is_obj: true,
                    obj_idx: k,
                    con_name: String::new(),
                    xs,
                    ys,
                    mk,
                    n_restarts,
                    seed: seed.wrapping_add(101 * (k as u64 + 1)),
                    warm: self.warm_obj_thetas[k].clone(),
                });
            }
        }

        for (ci, cname) in con_names.into_iter().enumerate() {
            let mut xs = Vec::new();
            let mut ys = Vec::new();
            for i in 0..self.len() {
                if let Some(cm) = self.candidates[i].constraints.iter().find(|c| c.name == cname)
                    && cm.violation.is_finite()
                {
                    xs.push(self.unit_xs[i].clone());
                    ys.push(cm.violation);
                }
            }
            if xs.len() >= 3 {
                let mk = if xs.len() >= d + 4 {
                    MeanKind::Universal
                } else {
                    MeanKind::Ordinary
                };
                let warm = self.warm_con_thetas.get(&cname).cloned();
                tasks.push(GpFitTask {
                    is_obj: false,
                    obj_idx: 0,
                    con_name: cname,
                    xs,
                    ys,
                    mk,
                    n_restarts: 2,
                    seed: seed.wrapping_add(1_009 * (ci as u64 + 1)),
                    warm,
                });
            }
        }

        let run_task = |task: GpFitTask| -> (bool, usize, String, Option<GaussianProcess>) {
            let gp = GaussianProcess::fit_warm(
                &task.xs,
                &task.ys,
                task.mk,
                task.n_restarts,
                task.seed,
                task.warm.as_deref(),
            )
            .ok();
            (task.is_obj, task.obj_idx, task.con_name, gp)
        };

        let fitted: Vec<(bool, usize, String, Option<GaussianProcess>)> = if tasks.len() <= 1 {
            tasks.into_iter().map(run_task).collect()
        } else {
            opt_par_install(|| tasks.into_par_iter().map(run_task).collect())
        };

        let mut obj_gps = Vec::with_capacity(n_obj);
        let mut con_gps = Vec::new();
        for (is_obj, obj_idx, con_name, gp_opt) in fitted {
            if let Some(gp) = gp_opt {
                if is_obj {
                    self.warm_obj_thetas[obj_idx] = Some(gp.theta());
                    obj_gps.push(gp);
                } else {
                    self.warm_con_thetas.insert(con_name, gp.theta());
                    con_gps.push(gp);
                }
            }
        }

        (obj_gps, con_gps)
    }

    /// Reference point for hypervolume / EHVI computation strictly dominating every Pareto point.
    fn compute_ref_pt(&self, pareto: &[usize]) -> Vec<f64> {
        let n_obj = self.n_obj();
        let mut ref_pt = Vec::with_capacity(n_obj);
        for m in 0..n_obj {
            let mut p_min = f64::INFINITY;
            let mut p_max = f64::NEG_INFINITY;
            for &id in pareto {
                let v = to_min_sign(self.candidates[id].objectives[m], self.obj_specs[m].1);
                p_min = p_min.min(v);
                p_max = p_max.max(v);
            }
            if !p_max.is_finite() {
                // Fall back to observed values if no feasible point exists yet
                p_min = self.obs_min[m];
                p_max = self.obs_max[m];
            }
            if !p_max.is_finite() {
                ref_pt.push(1.0);
            } else {
                let span = (p_max - p_min).max(p_max.abs() * 0.15).max(1e-3);
                ref_pt.push(p_max + 0.20 * span);
            }
        }
        ref_pt
    }
}

/// Builds a lightweight [`TopOptCandidate`] view for live progress reporting from worker threads
/// without mutating [`StudyArchive`].
fn build_progress_candidate(id: usize, raw: &RawCascadeEval) -> TopOptCandidate {
    let objectives: Vec<f64> = raw
        .raw_objectives
        .iter()
        .map(|o| match o {
            Some(v) if v.is_finite() => *v,
            _ => f64::NAN,
        })
        .collect();
    TopOptCandidate {
        id,
        theta: raw.theta.clone(),
        objectives,
        constraints: raw.constraints.clone(),
        feasible: raw.feasible,
        max_violation: raw.max_violation,
        highest_stage_reached: raw.highest_stage_reached,
        metrics: raw.metrics.clone(),
        elapsed_ms: raw.elapsed_ms,
        snapshot: raw.snapshot.clone(),
    }
}

/// Evaluates a batch of unit-space points `u_batch` in parallel across the bounded optimizer pool,
/// honoring `cancel` before starting each evaluation, tracking completion count via an
/// [`AtomicUsize`], optionally streaming live `on_progress` updates, and collecting indexed
/// results sorted by input index to preserve deterministic archive ordering.
#[allow(clippy::too_many_arguments)]
fn eval_batch_parallel_with_progress(
    physics: &dyn TopOptPhysics,
    stages: &[EvalStageSpec],
    obj_specs: &[(String, bool, String)],
    codec: &DomainCodec,
    u_batch: &[Vec<f64>],
    enable_stage0_rejection: bool,
    store_snapshots: bool,
    cancel: &AtomicBool,
    on_progress: Option<&(dyn Fn(&TopOptCandidate) + Sync)>,
    base_id: usize,
) -> Vec<RawCascadeEval> {
    if u_batch.is_empty() || cancel.load(Ordering::Relaxed) {
        return Vec::new();
    }
    if u_batch.len() == 1 {
        let raw = eval_cascade_one(
            physics,
            stages,
            obj_specs,
            codec,
            &u_batch[0],
            false,
            enable_stage0_rejection,
            store_snapshots,
            cancel,
        );
        if let Some(cb) = on_progress {
            let cand = build_progress_candidate(base_id, &raw);
            cb(&cand);
        }
        return vec![raw];
    }
    let completed = AtomicUsize::new(0);
    let mut indexed: Vec<(usize, RawCascadeEval)> = opt_par_install(|| {
        u_batch
            .par_iter()
            .enumerate()
            .filter_map(|(idx, u)| {
                if cancel.load(Ordering::Relaxed) {
                    return None;
                }
                let raw = eval_cascade_one(
                    physics,
                    stages,
                    obj_specs,
                    codec,
                    u,
                    false,
                    enable_stage0_rejection,
                    store_snapshots,
                    cancel,
                );
                let done = completed.fetch_add(1, Ordering::Relaxed);
                if let Some(cb) = on_progress {
                    let cand = build_progress_candidate(base_id + done, &raw);
                    cb(&cand);
                }
                Some((idx, raw))
            })
            .collect()
    });
    indexed.sort_by_key(|(idx, _)| *idx);
    indexed.into_iter().map(|(_, raw)| raw).collect()
}

/// Evaluates a batch of unit-space points `u_batch` in parallel across the bounded optimizer pool.
#[allow(clippy::too_many_arguments)]
fn eval_batch_parallel(
    physics: &dyn TopOptPhysics,
    stages: &[EvalStageSpec],
    obj_specs: &[(String, bool, String)],
    codec: &DomainCodec,
    u_batch: &[Vec<f64>],
    enable_stage0_rejection: bool,
    store_snapshots: bool,
    cancel: &AtomicBool,
) -> Vec<RawCascadeEval> {
    eval_batch_parallel_with_progress(
        physics,
        stages,
        obj_specs,
        codec,
        u_batch,
        enable_stage0_rejection,
        store_snapshots,
        cancel,
        None,
        0,
    )
}

#[inline]
fn min_dist_to_set(u: &[f64], existing: &[Vec<f64>]) -> f64 {
    let mut best = f64::INFINITY;
    for ex in existing {
        let d2: f64 = u.iter().zip(ex.iter()).map(|(a, b)| (a - b).powi(2)).sum();
        if d2 < best {
            best = d2;
        }
    }
    best.sqrt()
}

// =================================================================================================
// Tier-1 Search Engines: Cascade BO (cEHVI / cEI), Surrogate NSGA-II, Cascade CMA-ES
// =================================================================================================

/// Runs Batch cEHVI / cEI Bayesian Optimization using `opt::gp` + `opt::bo`.
#[allow(clippy::too_many_arguments)]
fn run_cascade_bo_loop(
    physics: &dyn TopOptPhysics,
    stages: &[EvalStageSpec],
    codec: &DomainCodec,
    cfg: &TopOptStudyConfig,
    archive: &mut StudyArchive,
    sobol_fallback: &mut SobolSeq,
    cancel: &AtomicBool,
    on_progress: Option<&(dyn Fn(&TopOptCandidate) + Sync)>,
) {
    let d = codec.dim();
    let n_obj = archive.n_obj();
    let batch_size = cfg.batch_size.max(1);
    let mut iter = 0usize;

    while archive.len() < cfg.max_evals && !cancel.load(Ordering::Relaxed) {
        iter += 1;
        let rem = cfg.max_evals - archive.len();
        let cur_batch = batch_size.min(rem);
        let iter_seed = cfg.seed.wrapping_add((iter as u64) * 7919);

        let (obj_gps, con_gps) = archive.fit_bo_gps(d, iter_seed);

        let proposed: Vec<Vec<f64>> = if obj_gps.len() == n_obj && n_obj >= 1 {
            let pareto_ids = archive.pareto_indices();
            let pareto_min: Vec<Vec<f64>> =
                pareto_ids.iter().map(|&i| archive.obj_min_vec(i)).collect();
            let ref_pt = archive.compute_ref_pt(&pareto_ids);
            let f_best_feas = pareto_min.first().map(|v| v[0]);

            // For 1-2 objectives with direct acquisition diagnostics, delegate batch selection
            // (Kriging Believer + local penalization) to `omp::opt::bo::suggest_batch`.
            let mut picks = suggest_batch(
                &obj_gps,
                &con_gps,
                f_best_feas,
                &pareto_min,
                &ref_pt,
                &[],
                cur_batch,
                d,
                archive.len(),
                iter_seed,
            );

            // Guard against exact duplicates or empty return using Sobol + feasibility-weighted
            // cEI / cEHVI ranking (log-space sum avoids underflow when P_feas or EHVI is tiny).
            if picks.len() < cur_batch {
                let pool = sobol_fallback.draw(128);
                let p2: Vec<(f64, f64)> = if n_obj == 2 {
                    pareto_min.iter().map(|p| (p[0], p[1])).collect()
                } else {
                    Vec::new()
                };
                let mut scored: Vec<(usize, f64)> = pool
                    .iter()
                    .enumerate()
                    .map(|(idx, pt)| {
                        let score = if n_obj == 1 {
                            cei_log(&obj_gps[0], &con_gps, pt, f_best_feas)
                        } else if f_best_feas.is_none() && !con_gps.is_empty() {
                            // Phase-I feasibility search when no feasible design exists yet.
                            cei_log(&obj_gps[0], &con_gps, pt, None)
                        } else if n_obj == 2 {
                            let lpf = log_prob_feasible(&con_gps, pt);
                            let (m0, s0) = obj_gps[0].predict(pt);
                            let (m1, s1) = obj_gps[1].predict(pt);
                            let hv_imp = ehvi_2d(&p2, (ref_pt[0], ref_pt[1]), (m0, m1), (s0, s1));
                            hv_imp.max(1e-300).ln() + lpf
                        } else {
                            let lpf = log_prob_feasible(&con_gps, pt);
                            let (m0, s0) = obj_gps[0].predict(pt);
                            log_ei(m0, s0, f_best_feas.unwrap_or(ref_pt[0])) + lpf
                        };
                        (idx, score)
                    })
                    .collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                for (idx, _) in scored {
                    if picks.len() >= cur_batch {
                        break;
                    }
                    let pt = &pool[idx];
                    if min_dist_to_set(pt, &archive.unit_xs) > 1e-4
                        && min_dist_to_set(pt, &picks) > 1e-4
                    {
                        picks.push(pt.clone());
                    }
                }
            }
            picks
        } else if !con_gps.is_empty() {
            // Objective GPs not yet ready (e.g. all DOE failed Stage 0): Phase-I feasibility search
            let pool = sobol_fallback.draw((128 * d.min(4)).clamp(128, 512));
            let mut scored: Vec<(usize, f64)> = pool
                .iter()
                .enumerate()
                .map(|(i, pt)| {
                    let score: f64 = con_gps
                        .iter()
                        .map(|cg| {
                            let (mu, s) = cg.predict(pt);
                            let z = -mu / s.max(1e-9);
                            crate::opt::copula::log_norm_cdf(z) - 1e-3 * mu.max(0.0)
                        })
                        .sum();
                    (i, score)
                })
                .collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut picks = Vec::with_capacity(cur_batch);
            for (idx, _) in scored {
                if picks.len() >= cur_batch {
                    break;
                }
                if min_dist_to_set(&pool[idx], &picks) > 0.05 {
                    picks.push(pool[idx].clone());
                }
            }
            picks
        } else {
            sobol_fallback.draw(cur_batch)
        };

        let mut clean_batch = Vec::with_capacity(cur_batch);
        for mut u in proposed.into_iter().take(cur_batch) {
            for v in &mut u {
                *v = v.clamp(0.0, 1.0);
            }
            if min_dist_to_set(&u, &archive.unit_xs) < 1e-7
                || min_dist_to_set(&u, &clean_batch) < 1e-7
            {
                u = sobol_fallback.next_point();
            }
            clean_batch.push(u);
        }
        while clean_batch.len() < cur_batch {
            clean_batch.push(sobol_fallback.next_point());
        }

        let results = eval_batch_parallel(
            physics,
            stages,
            &archive.obj_specs,
            codec,
            &clean_batch,
            cfg.enable_stage0_rejection,
            cfg.store_snapshots,
            cancel,
        );
        for raw in results {
            archive.commit(raw, on_progress);
        }
    }
}

/// Surrogate predictor wrapper allowing seamless RBF / GP screening inside [`run_surrogate_nsga2_loop`].
enum FastSurrogate {
    Gp(GaussianProcess),
    Rbf(RbfSurrogate),
}

impl FastSurrogate {
    fn predict_mean(&self, x: &[f64]) -> f64 {
        match self {
            FastSurrogate::Gp(g) => g.predict(x).0,
            FastSurrogate::Rbf(r) => r.predict(x),
        }
    }
}

/// Runs Surrogate-Assisted NSGA-II for high-dimensional (`d > 20`) or many-objective (`M > 2`) problems.
#[allow(clippy::too_many_arguments)]
fn run_surrogate_nsga2_loop(
    physics: &dyn TopOptPhysics,
    stages: &[EvalStageSpec],
    codec: &DomainCodec,
    cfg: &TopOptStudyConfig,
    archive: &mut StudyArchive,
    sobol_fallback: &mut SobolSeq,
    cancel: &AtomicBool,
    on_progress: Option<&(dyn Fn(&TopOptCandidate) + Sync)>,
) {
    let d = codec.dim();
    let n_obj = archive.n_obj();
    let batch_size = cfg.batch_size.max(1);
    let mut generation = 0usize;

    while archive.len() < cfg.max_evals && !cancel.load(Ordering::Relaxed) {
        generation += 1;
        let rem = cfg.max_evals - archive.len();
        let cur_batch = batch_size.min(rem);
        let gen_seed = cfg.seed.wrapping_add((generation as u64) * 104_729);

        // Fit fast surrogates (GP when d <= 16 && n <= 80, else Thin-Plate-Spline RBF) in parallel
        // across all objectives and constraints inside `opt_par_install`.
        let use_gp = d <= 16 && archive.len() <= 80;
        let con_names = archive.constraint_names();
        struct NsgaSurrTask {
            is_obj: bool,
            xs: Vec<Vec<f64>>,
            ys: Vec<f64>,
            seed: u64,
        }
        let mut surr_tasks = Vec::with_capacity(n_obj + con_names.len());
        for k in 0..n_obj {
            let mut xs = Vec::new();
            let mut ys = Vec::new();
            for i in 0..archive.len() {
                if archive.obj_observed[i][k] {
                    xs.push(archive.unit_xs[i].clone());
                    ys.push(archive.surrogate_obj_min[i][k]);
                }
            }
            if xs.len() < 4 {
                xs = archive.unit_xs.clone();
                ys = (0..archive.len())
                    .map(|i| archive.surrogate_obj_min[i][k])
                    .collect();
            }
            if xs.len() >= 3 {
                surr_tasks.push(NsgaSurrTask {
                    is_obj: true,
                    xs,
                    ys,
                    seed: gen_seed.wrapping_add(k as u64),
                });
            }
        }
        for (ci, cname) in con_names.iter().enumerate() {
            let mut xs = Vec::new();
            let mut ys = Vec::new();
            for i in 0..archive.len() {
                if let Some(cm) = archive.candidates[i].constraints.iter().find(|c| &c.name == cname)
                    && cm.violation.is_finite()
                {
                    xs.push(archive.unit_xs[i].clone());
                    ys.push(cm.violation);
                }
            }
            if xs.len() >= 4 {
                surr_tasks.push(NsgaSurrTask {
                    is_obj: false,
                    xs,
                    ys,
                    seed: gen_seed.wrapping_add(500 + ci as u64),
                });
            }
        }

        let fit_one = |task: NsgaSurrTask| -> (bool, Option<FastSurrogate>) {
            let fitted = if use_gp {
                GaussianProcess::fit(&task.xs, &task.ys, MeanKind::Ordinary, 1, task.seed)
                    .map(FastSurrogate::Gp)
                    .or_else(|_| {
                        RbfSurrogate::fit(&task.xs, &task.ys, RbfKernel::ThinPlateSpline)
                            .map(FastSurrogate::Rbf)
                    })
            } else {
                RbfSurrogate::fit(&task.xs, &task.ys, RbfKernel::ThinPlateSpline)
                    .map(FastSurrogate::Rbf)
            };
            (task.is_obj, fitted.ok())
        };

        let fitted_surrs: Vec<(bool, Option<FastSurrogate>)> = if surr_tasks.len() <= 1 {
            surr_tasks.into_iter().map(fit_one).collect()
        } else {
            opt_par_install(|| surr_tasks.into_par_iter().map(fit_one).collect())
        };

        let mut obj_surrs: Vec<FastSurrogate> = Vec::with_capacity(n_obj);
        let mut con_surrs: Vec<FastSurrogate> = Vec::with_capacity(con_names.len());
        for (is_obj, surr_opt) in fitted_surrs {
            if let Some(s) = surr_opt {
                if is_obj {
                    obj_surrs.push(s);
                } else {
                    con_surrs.push(s);
                }
            }
        }

        let mut picks = Vec::with_capacity(cur_batch);
        if obj_surrs.len() == n_obj {
            // Run inner NSGA-II evolution on the cheap surrogates
            let pop_size = (4 * cur_batch).clamp(24, 48);
            let mut nsga = Nsga2Solver::new(d, pop_size, gen_seed);
            for _sg in 0..14 {
                let xs = nsga.ask();
                let mut objs = Vec::with_capacity(xs.len());
                let mut cons = Vec::with_capacity(xs.len());
                for pt in &xs {
                    let o: Vec<f64> = obj_surrs.iter().map(|s| s.predict_mean(pt)).collect();
                    let c: Vec<f64> = con_surrs.iter().map(|s| s.predict_mean(pt)).collect();
                    objs.push(o);
                    cons.push(c);
                }
                nsga.tell(objs, cons);
            }
            let mut pop: Vec<Individual> = nsga.population().to_vec();
            let fronts = fast_nondominated_sort(&mut pop);
            for front in fronts {
                assign_crowding_distance(&mut pop, &front);
                let mut sorted_f = front;
                sorted_f.sort_by(|&a, &b| pop[b].crowding.total_cmp(&pop[a].crowding));
                for idx in sorted_f {
                    if picks.len() >= cur_batch {
                        break;
                    }
                    let cand_x = &pop[idx].x;
                    if min_dist_to_set(cand_x, &archive.unit_xs) > 1e-3
                        && min_dist_to_set(cand_x, &picks) > 1e-3
                    {
                        picks.push(cand_x.clone());
                    }
                }
                if picks.len() >= cur_batch {
                    break;
                }
            }
        }

        while picks.len() < cur_batch {
            picks.push(sobol_fallback.next_point());
        }

        let results = eval_batch_parallel(
            physics,
            stages,
            &archive.obj_specs,
            codec,
            &picks,
            cfg.enable_stage0_rejection,
            cfg.store_snapshots,
            cancel,
        );
        for raw in results {
            archive.commit(raw, on_progress);
        }
    }
}

/// Runs feasibility-cascaded active CMA-ES (`opt::cmaes::CmaEsState`).
#[allow(clippy::too_many_arguments)]
fn run_cascade_cmaes_loop(
    physics: &dyn TopOptPhysics,
    stages: &[EvalStageSpec],
    codec: &DomainCodec,
    cfg: &TopOptStudyConfig,
    archive: &mut StudyArchive,
    cancel: &AtomicBool,
    on_progress: Option<&(dyn Fn(&TopOptCandidate) + Sync)>,
) {
    let d = codec.dim();
    let n_obj = archive.n_obj();
    let pareto = archive.pareto_indices();
    let start_idx = archive
        .best_feasible_index(&pareto)
        .or_else(|| archive.least_violating_index());
    let x0 = start_idx.map(|i| archive.unit_xs[i].as_slice());
    let pop_override = Some(cfg.batch_size.max(4));
    let mut cma = CmaEsState::new(d, x0, 0.25, pop_override, cfg.seed ^ 0xC4A3_5001);
    let mut generation = 0u64;

    while archive.len() < cfg.max_evals && !cancel.load(Ordering::Relaxed) {
        generation += 1;
        let xs = cma.ask();
        let rem = cfg.max_evals - archive.len();
        let take_n = xs.len().min(rem);
        let batch = &xs[..take_n];

        let results = eval_batch_parallel(
            physics,
            stages,
            &archive.obj_specs,
            codec,
            batch,
            cfg.enable_stage0_rejection,
            cfg.store_snapshots,
            cancel,
        );

        let mut f_vals = Vec::with_capacity(xs.len());
        let mut con_vals = Vec::with_capacity(xs.len());
        for raw in results {
            let id = archive.commit(raw, on_progress);
            let obj_m = archive.obj_min_vec(id);
            let scalar_f = if n_obj <= 1 {
                obj_m.first().copied().unwrap_or(0.0)
            } else {
                // Normalized scalarization across objectives for multi-objective CMA-ES
                let mut sum = 0.0;
                for m in 0..n_obj {
                    let lo = if archive.obs_min[m].is_finite() { archive.obs_min[m] } else { 0.0 };
                    let hi = if archive.obs_max[m].is_finite() { archive.obs_max[m] } else { 1.0 };
                    let sp = (hi - lo).max(1e-9);
                    sum += (obj_m[m] - lo) / sp;
                }
                sum / n_obj as f64
            };
            f_vals.push(scalar_f);
            let cv: Vec<f64> = archive.candidates[id]
                .constraints
                .iter()
                .map(|c| c.violation)
                .collect();
            con_vals.push(cv);
        }
        // Only tell CMA-ES when the full generation completed
        if take_n == xs.len() && f_vals.len() == xs.len() {
            cma.tell(&f_vals, &con_vals);
            if cma.should_restart() && archive.len() + cma.lambda <= cfg.max_evals {
                cma.restart_ipop(generation * 31);
            }
        }
    }
}

// =================================================================================================
// Tier-2 Local Adjoint / Gradient Polish (`slsqp_penalty_split`)
// =================================================================================================

struct PolishContext<'a> {
    physics: &'a dyn TopOptPhysics,
    stages: &'a [EvalStageSpec],
    codec: &'a DomainCodec,
    cfg: &'a TopOptStudyConfig,
    archive: &'a mut StudyArchive,
    cancel: &'a AtomicBool,
    on_progress: Option<&'a (dyn Fn(&TopOptCandidate) + Sync)>,
    con_names: Vec<String>,
    obj_lo: Vec<f64>,
    obj_span: Vec<f64>,
    var_spans: Vec<f64>,
    evals_used: usize,
    budget: usize,
}

struct PolishEval {
    f: f64,
    g: Vec<f64>,
    exact_df: Option<Vec<f64>>,
    exact_dg: Option<Vec<Vec<f64>>>,
    /// Whether Stage 0 passed (`true` if single-stage or Stage 0 feasible).
    stage0_passed: bool,
    /// Whether every declared objective was genuinely observed (not penalty-substituted).
    all_objs_observed: bool,
}

/// Detects whether a finite-difference perturbation crossed a discrete Stage-0 or later stage-gate
/// cliff relative to the base point (e.g. Stage 0 failed on `x + eps * e_j` while `x` passed).
#[inline]
fn hit_gate_cliff(base: &PolishEval, pert: &PolishEval) -> bool {
    (base.stage0_passed && !pert.stage0_passed)
        || (base.all_objs_observed && !pert.all_objs_observed)
}

#[inline]
fn nan_fg(d: usize, m_con: usize) -> (f64, Vec<f64>, Vec<f64>, Vec<Vec<f64>>) {
    (
        f64::NAN,
        vec![f64::NAN; d],
        vec![f64::NAN; m_con],
        vec![vec![f64::NAN; d]; m_con],
    )
}

impl<'a> PolishContext<'a> {
    fn scalarize_min(&self, obj_min: &[f64]) -> f64 {
        let n_obj = self.archive.n_obj();
        if n_obj == 0 {
            return 0.0;
        }
        if n_obj == 1 {
            return obj_min[0];
        }
        let mut s = 0.0;
        for m in 0..n_obj {
            s += (obj_min[m] - self.obj_lo[m]) / self.obj_span[m];
        }
        s / n_obj as f64
    }

    fn extract_con_vec(&self, constraints: &[ConstraintMargin], max_viol: f64) -> Vec<f64> {
        self.con_names
            .iter()
            .map(|name| {
                constraints
                    .iter()
                    .find(|c| &c.name == name)
                    .map(|c| c.violation)
                    .unwrap_or_else(|| max_viol.max(0.0))
            })
            .collect()
    }

    /// Commits a [`RawCascadeEval`] into the main archive and extracts scalarized objective,
    /// constraints, optional exact sensitivities, and stage-gate survival indicators.
    fn commit_raw(&mut self, raw: RawCascadeEval, need_grads: bool) -> PolishEval {
        let d = self.codec.dim();
        let n_obj = self.archive.n_obj();
        let stage0_passed = raw.stages_passed.first().copied().unwrap_or(true);
        let all_objs_observed = raw.raw_objectives.iter().all(|o| o.is_some());

        let exact_df = if need_grads
            && (0..n_obj).all(|m| raw.obj_grads_phys[m].is_some())
        {
            let mut g_u = vec![0.0f64; d];
            if n_obj == 1 {
                let sign = if self.archive.obj_specs[0].1 { 1.0 } else { -1.0 };
                let gp = raw.obj_grads_phys[0].as_ref().unwrap();
                for j in 0..d {
                    g_u[j] = sign * gp[j] * self.var_spans[j];
                }
            } else {
                for m in 0..n_obj {
                    let sign = if self.archive.obj_specs[m].1 { 1.0 } else { -1.0 };
                    let scale = sign / (self.obj_span[m] * n_obj as f64);
                    let gp = raw.obj_grads_phys[m].as_ref().unwrap();
                    for j in 0..d {
                        g_u[j] += scale * gp[j] * self.var_spans[j];
                    }
                }
            }
            Some(g_u)
        } else {
            None
        };

        let exact_dg = if need_grads && !self.con_names.is_empty() {
            let mut jac = Vec::with_capacity(self.con_names.len());
            let mut all_ok = true;
            for cname in &self.con_names {
                if let Some((ci, _)) = raw
                    .constraints
                    .iter()
                    .enumerate()
                    .find(|(_, c)| &c.name == cname)
                    && let Some(ref gp) = raw.con_grads_phys[ci]
                {
                    let gu: Vec<f64> = (0..d).map(|j| gp[j] * self.var_spans[j]).collect();
                    jac.push(gu);
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok { Some(jac) } else { None }
        } else if need_grads {
            Some(Vec::new())
        } else {
            None
        };

        let id = self.archive.commit(raw, self.on_progress);
        let f = self.scalarize_min(&self.archive.surrogate_obj_min[id]);
        let cand = &self.archive.candidates[id];
        let g = self.extract_con_vec(&cand.constraints, cand.max_violation);
        PolishEval {
            f,
            g,
            exact_df,
            exact_dg,
            stage0_passed,
            all_objs_observed,
        }
    }

    /// Evaluates one point inside Tier-2 polish, committing it to the main archive.
    fn eval_point(&mut self, u: &[f64], need_grads: bool) -> PolishEval {
        self.evals_used += 1;
        let raw = eval_cascade_one(
            self.physics,
            self.stages,
            &self.archive.obj_specs,
            self.codec,
            u,
            need_grads,
            self.cfg.enable_stage0_rejection,
            self.cfg.store_snapshots,
            self.cancel,
        );
        self.commit_raw(raw, need_grads)
    }

    /// Evaluates a finite-difference perturbation batch in parallel via [`eval_batch_parallel`]
    /// and commits results to the main archive in deterministic input order.
    fn eval_batch(&mut self, pts: &[Vec<f64>]) -> Vec<PolishEval> {
        if pts.is_empty() {
            return Vec::new();
        }
        let raws = eval_batch_parallel(
            self.physics,
            self.stages,
            &self.archive.obj_specs,
            self.codec,
            pts,
            self.cfg.enable_stage0_rejection,
            self.cfg.store_snapshots,
            self.cancel,
        );
        self.evals_used += raws.len();
        raws.into_iter().map(|raw| self.commit_raw(raw, false)).collect()
    }
}

/// Runs Tier-2 local gradient/adjoint polish on the best feasible (or Pareto-knee) candidate.
#[allow(clippy::too_many_arguments)]
fn run_local_polish(
    physics: &dyn TopOptPhysics,
    stages: &[EvalStageSpec],
    codec: &DomainCodec,
    bounds: &[(String, f64, f64)],
    cfg: &TopOptStudyConfig,
    archive: &mut StudyArchive,
    cancel: &AtomicBool,
    on_progress: Option<&(dyn Fn(&TopOptCandidate) + Sync)>,
) {
    if cfg.polish_max_evals == 0 || cancel.load(Ordering::Relaxed) {
        return;
    }
    let pareto = archive.pareto_indices();
    let Some(seed_idx) = archive
        .best_feasible_index(&pareto)
        .or_else(|| archive.least_violating_index())
    else {
        return;
    };

    let d = codec.dim();
    let n_obj = archive.n_obj();
    let x0 = archive.unit_xs[seed_idx].clone();
    let con_names = archive.constraint_names();
    let var_spans: Vec<f64> = bounds.iter().map(|&(_, lo, hi)| (hi - lo).max(1e-12)).collect();

    let mut obj_lo = vec![0.0; n_obj];
    let mut obj_span = vec![1.0; n_obj];
    for m in 0..n_obj {
        if archive.obs_min[m].is_finite() && archive.obs_max[m].is_finite() {
            obj_lo[m] = archive.obs_min[m];
            obj_span[m] = (archive.obs_max[m] - archive.obs_min[m])
                .max(archive.obs_max[m].abs() * 0.1)
                .max(1e-6);
        }
    }

    let use_centered_fd = cfg.polish_max_evals >= 4 * d;
    let ctx = RefCell::new(PolishContext {
        physics,
        stages,
        codec,
        cfg,
        archive,
        cancel,
        on_progress,
        con_names: con_names.clone(),
        obj_lo,
        obj_span,
        var_spans,
        evals_used: 0,
        budget: cfg.polish_max_evals,
    });

    let lo = vec![0.0; d];
    let hi = vec![1.0; d];
    let inner_cfg = LbfgsbConfig {
        max_iter: 12,
        m: 6,
        gtol: 1e-5,
        ftol: 1e-7,
        max_evals: cfg.polish_max_evals.max(2),
    };

    let mut eval_f = |pt: &[f64]| -> (f64, Vec<f64>) {
        let mut c = ctx.borrow_mut();
        if c.evals_used >= c.budget || c.cancel.load(Ordering::Relaxed) {
            return (f64::NAN, vec![f64::NAN; c.con_names.len()]);
        }
        let res = c.eval_point(pt, false);
        (res.f, res.g)
    };

    let mut eval_fg = |pt: &[f64]| -> (f64, Vec<f64>, Vec<f64>, Vec<Vec<f64>>) {
        let mut c = ctx.borrow_mut();
        let m_con = c.con_names.len();
        if c.evals_used >= c.budget || c.cancel.load(Ordering::Relaxed) {
            return nan_fg(d, m_con);
        }
        let mut base = c.eval_point(pt, true);
        if !base.f.is_finite() || c.cancel.load(Ordering::Relaxed) {
            return nan_fg(d, m_con);
        }
        if let (Some(df), Some(dg)) = (base.exact_df.take(), base.exact_dg.take()) {
            return (base.f, df, base.g, dg);
        }

        // Parallel finite-difference fallback respecting `polish_max_evals`.
        // If remaining budget cannot cover all `d` coordinates, abort cleanly with NaN so
        // `minimize_box_core` never steps along a corrupted half-zero gradient.
        let eps = 1e-3;
        let rem = c.budget.saturating_sub(c.evals_used);
        if rem < d || c.cancel.load(Ordering::Relaxed) {
            return nan_fg(d, m_con);
        }

        let mut df = vec![0.0; d];
        let mut dg = vec![vec![0.0; d]; m_con];
        let mut resolved = vec![false; d];
        // Coordinates whose primary perturbation crossed a Stage-0/stage gate cliff:
        // `(coord_idx, primary_step_sign, both_sides_already_tried)`.
        let mut cliff_coords: Vec<(usize, f64, bool)> = Vec::new();

        if use_centered_fd && rem >= 2 * d {
            let mut batch_pts: Vec<Vec<f64>> = Vec::with_capacity(2 * d);
            let mut plus_slot: Vec<Option<(usize, f64)>> = vec![None; d];
            let mut minus_slot: Vec<Option<(usize, f64)>> = vec![None; d];
            for j in 0..d {
                let orig = pt[j];
                let xp = (orig + eps).min(1.0);
                let xm = (orig - eps).max(0.0);
                if xp - orig > 1e-12 {
                    let mut w = pt.to_vec();
                    w[j] = xp;
                    plus_slot[j] = Some((batch_pts.len(), xp - orig));
                    batch_pts.push(w);
                }
                if orig - xm > 1e-12 {
                    let mut w = pt.to_vec();
                    w[j] = xm;
                    minus_slot[j] = Some((batch_pts.len(), xm - orig));
                    batch_pts.push(w);
                }
            }
            let evals = c.eval_batch(&batch_pts);
            if evals.len() != batch_pts.len() || c.cancel.load(Ordering::Relaxed) {
                return nan_fg(d, m_con);
            }
            for j in 0..d {
                let p_ok = plus_slot[j].and_then(|(idx, step)| {
                    (!hit_gate_cliff(&base, &evals[idx])).then_some((&evals[idx], step))
                });
                let m_ok = minus_slot[j].and_then(|(idx, step)| {
                    (!hit_gate_cliff(&base, &evals[idx])).then_some((&evals[idx], step))
                });
                match (p_ok, m_ok) {
                    (Some((ep, sp)), Some((em, sm))) => {
                        let inv = 1.0 / (sp - sm);
                        df[j] = (ep.f - em.f) * inv;
                        for m in 0..m_con {
                            dg[m][j] = (ep.g[m] - em.g[m]) * inv;
                        }
                        resolved[j] = true;
                    }
                    (Some((ep, sp)), None) => {
                        df[j] = (ep.f - base.f) / sp;
                        for m in 0..m_con {
                            dg[m][j] = (ep.g[m] - base.g[m]) / sp;
                        }
                        resolved[j] = true;
                    }
                    (None, Some((em, sm))) => {
                        df[j] = (em.f - base.f) / sm;
                        for m in 0..m_con {
                            dg[m][j] = (em.g[m] - base.g[m]) / sm;
                        }
                        resolved[j] = true;
                    }
                    (None, None) => {
                        if plus_slot[j].is_none() && minus_slot[j].is_none() {
                            resolved[j] = true;
                        } else {
                            let dir = if plus_slot[j].is_some() { 1.0 } else { -1.0 };
                            cliff_coords.push((j, dir, true));
                        }
                    }
                }
            }
        } else {
            let mut batch_pts: Vec<Vec<f64>> = Vec::with_capacity(d);
            let mut slots: Vec<Option<(usize, f64)>> = vec![None; d];
            for j in 0..d {
                let orig = pt[j];
                let x_try = if orig + eps <= 1.0 {
                    orig + eps
                } else {
                    (orig - eps).max(0.0)
                };
                let step = x_try - orig;
                if step.abs() > 1e-12 {
                    let mut w = pt.to_vec();
                    w[j] = x_try;
                    slots[j] = Some((batch_pts.len(), step));
                    batch_pts.push(w);
                } else {
                    resolved[j] = true;
                }
            }
            let evals = c.eval_batch(&batch_pts);
            if evals.len() != batch_pts.len() || c.cancel.load(Ordering::Relaxed) {
                return nan_fg(d, m_con);
            }
            for j in 0..d {
                if let Some((idx, step)) = slots[j] {
                    if !hit_gate_cliff(&base, &evals[idx]) {
                        df[j] = (evals[idx].f - base.f) / step;
                        for m in 0..m_con {
                            dg[m][j] = (evals[idx].g[m] - base.g[m]) / step;
                        }
                        resolved[j] = true;
                    } else {
                        cliff_coords.push((j, step.signum(), false));
                    }
                }
            }
        }

        // Stage-0 gate cliff recovery Pass 1: try the opposite-direction step `x - dir * eps * e_j`
        // for one-sided FD coordinates that crossed a gate boundary.
        if !cliff_coords.is_empty() {
            let mut opp_pts: Vec<Vec<f64>> = Vec::new();
            let mut opp_meta: Vec<(usize, f64)> = Vec::new();
            for &(j, dir, tried_both) in &cliff_coords {
                if tried_both {
                    continue;
                }
                let orig = pt[j];
                let x_opp = (orig - dir * eps).clamp(0.0, 1.0);
                let step = x_opp - orig;
                if step.abs() > 1e-12 {
                    let mut w = pt.to_vec();
                    w[j] = x_opp;
                    opp_meta.push((j, step));
                    opp_pts.push(w);
                }
            }
            if !opp_pts.is_empty() {
                if c.budget.saturating_sub(c.evals_used) < opp_pts.len()
                    || c.cancel.load(Ordering::Relaxed)
                {
                    return nan_fg(d, m_con);
                }
                let opp_evals = c.eval_batch(&opp_pts);
                if opp_evals.len() != opp_pts.len() || c.cancel.load(Ordering::Relaxed) {
                    return nan_fg(d, m_con);
                }
                for ((j, step), ev) in opp_meta.into_iter().zip(opp_evals.iter()) {
                    if !hit_gate_cliff(&base, ev) {
                        df[j] = (ev.f - base.f) / step;
                        for m in 0..m_con {
                            dg[m][j] = (ev.g[m] - base.g[m]) / step;
                        }
                        resolved[j] = true;
                    }
                }
            }

            // Stage-0 gate cliff recovery Pass 2: try a shrunken `0.25 * eps` step inside the
            // feasible region for any coordinate that still crossed a gate boundary on both sides.
            let rem_coords: Vec<(usize, f64)> = cliff_coords
                .iter()
                .filter(|&&(j, _, _)| !resolved[j])
                .map(|&(j, dir, _)| (j, dir))
                .collect();
            if !rem_coords.is_empty() {
                let eps_small = 0.25 * eps;
                let avail = c.budget.saturating_sub(c.evals_used);
                let try_both_small = avail >= 2 * rem_coords.len();
                let mut small_pts: Vec<Vec<f64>> = Vec::new();
                let mut small_meta: Vec<(usize, f64)> = Vec::new();
                for &(j, dir) in &rem_coords {
                    let orig = pt[j];
                    let x_opp = (orig - dir * eps_small).clamp(0.0, 1.0);
                    let x_same = (orig + dir * eps_small).clamp(0.0, 1.0);
                    let s_opp = x_opp - orig;
                    let s_same = x_same - orig;
                    if try_both_small {
                        if s_opp.abs() > 1e-12 {
                            let mut w = pt.to_vec();
                            w[j] = x_opp;
                            small_meta.push((j, s_opp));
                            small_pts.push(w);
                        }
                        if s_same.abs() > 1e-12 {
                            let mut w = pt.to_vec();
                            w[j] = x_same;
                            small_meta.push((j, s_same));
                            small_pts.push(w);
                        }
                    } else {
                        let (x_pick, s_pick) = if s_opp.abs() > 1e-12 {
                            (x_opp, s_opp)
                        } else {
                            (x_same, s_same)
                        };
                        if s_pick.abs() > 1e-12 {
                            let mut w = pt.to_vec();
                            w[j] = x_pick;
                            small_meta.push((j, s_pick));
                            small_pts.push(w);
                        }
                    }
                }
                if !small_pts.is_empty() {
                    if c.budget.saturating_sub(c.evals_used) < small_pts.len()
                        || c.cancel.load(Ordering::Relaxed)
                    {
                        return nan_fg(d, m_con);
                    }
                    let small_evals = c.eval_batch(&small_pts);
                    if small_evals.len() != small_pts.len() || c.cancel.load(Ordering::Relaxed) {
                        return nan_fg(d, m_con);
                    }
                    for &(j, _) in &rem_coords {
                        let ok_probes: Vec<(f64, &PolishEval)> = small_meta
                            .iter()
                            .zip(small_evals.iter())
                            .filter(|&(&(cj, _), ev)| cj == j && !hit_gate_cliff(&base, ev))
                            .map(|(&(_, step), ev)| (step, ev))
                            .collect();
                        if ok_probes.len() == 2 && (ok_probes[0].0 - ok_probes[1].0).abs() > 1e-12 {
                            let (s0, e0) = ok_probes[0];
                            let (s1, e1) = ok_probes[1];
                            let inv = 1.0 / (s0 - s1);
                            df[j] = (e0.f - e1.f) * inv;
                            for m in 0..m_con {
                                dg[m][j] = (e0.g[m] - e1.g[m]) * inv;
                            }
                        } else if let Some(&(step, ev)) = ok_probes.first() {
                            df[j] = (ev.f - base.f) / step;
                            for m in 0..m_con {
                                dg[m][j] = (ev.g[m] - base.g[m]) / step;
                            }
                        }
                        // If even +/-0.25*eps crosses a Stage-0 cliff, keep df[j] = 0, dg[m][j] = 0
                        // rather than injecting an artificial 1e6 penalty-cliff gradient spike.
                        resolved[j] = true;
                    }
                } else {
                    for &(j, _) in &rem_coords {
                        resolved[j] = true;
                    }
                }
            }
        }

        if resolved.iter().any(|&ok| !ok) {
            return nan_fg(d, m_con);
        }
        (base.f, df, base.g, dg)
    };

    let _ = slsqp_penalty_split(&x0, &lo, &hi, 3, &inner_cfg, &mut eval_f, &mut eval_fg);
}

// =================================================================================================
// Tier-3 Manufacturing Tolerance Uncertainty Quantification
// =================================================================================================

/// Runs `cfg.uq_samples` Gaussian LHS tolerance perturbations around `center_theta` to estimate
/// manufacturing yield (`feasible_rate`), reliability index $\beta$, objective percentiles, and
/// worst p95 constraint margin.
fn run_tolerance_uq(
    physics: &dyn TopOptPhysics,
    stages: &[EvalStageSpec],
    obj_specs: &[(String, bool, String)],
    codec: &DomainCodec,
    bounds: &[(String, f64, f64)],
    center_theta: &[f64],
    cfg: &TopOptStudyConfig,
    cancel: &AtomicBool,
) -> ToleranceUqReport {
    let n = cfg.uq_samples.max(1);
    let d = bounds.len();
    let rel_sig = cfg.uq_rel_sigma.abs();

    let lhs_unit = maximin_lhs(n, d, cfg.seed ^ 0x5551_A7B3);
    let mut u_samples = Vec::with_capacity(n);
    for row in &lhs_unit {
        let mut phys = Vec::with_capacity(d);
        for j in 0..d {
            let (_, lo, hi) = bounds[j];
            let span = (hi - lo).max(1e-12);
            let sigma_j = rel_sig * center_theta[j].abs().max(0.05 * span);
            let u_clamped = row[j].clamp(1e-6, 1.0 - 1e-6);
            let z = norm_inv_cdf(u_clamped);
            phys.push((center_theta[j] + sigma_j * z).clamp(lo, hi));
        }
        u_samples.push(codec.encode(&phys));
    }

    let raw_results = eval_batch_parallel(
        physics,
        stages,
        obj_specs,
        codec,
        &u_samples,
        cfg.enable_stage0_rejection,
        false,
        cancel,
    );

    let n_done = raw_results.len().max(1);
    let n_feas = raw_results.iter().filter(|r| r.feasible).count();
    let n_obj_samples = raw_results
        .iter()
        .filter(|r| {
            !r.raw_objectives.is_empty()
                && r.raw_objectives
                    .iter()
                    .all(|o| matches!(o, Some(v) if v.is_finite()))
        })
        .count();
    let feasible_rate = n_feas as f64 / n_done as f64;
    let p_for_beta = if n_feas == 0 {
        0.5 / (n_done as f64 + 1.0)
    } else if n_feas == n_done {
        1.0 - 0.5 / (n_done as f64 + 1.0)
    } else {
        feasible_rate
    };
    let reliability_beta = norm_inv_cdf(p_for_beta);

    let n_obj = obj_specs.len();
    let mut obj_sample_counts = Vec::with_capacity(n_obj);
    let mut obj_mean = Vec::with_capacity(n_obj);
    let mut obj_std = Vec::with_capacity(n_obj);
    let mut obj_p95 = Vec::with_capacity(n_obj);
    for m in 0..n_obj {
        let mut vals: Vec<f64> = raw_results
            .iter()
            .filter_map(|r| r.raw_objectives[m])
            .filter(|v| v.is_finite())
            .collect();
        obj_sample_counts.push(vals.len());
        if vals.is_empty() {
            obj_mean.push(f64::NAN);
            obj_std.push(0.0);
            obj_p95.push(f64::NAN);
        } else {
            vals.sort_by(|a, b| a.total_cmp(b));
            let mean = vals.iter().sum::<f64>() / vals.len() as f64;
            let var = if vals.len() > 1 {
                vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (vals.len() - 1) as f64
            } else {
                0.0
            };
            let p95 = if obj_specs[m].1 {
                quantile_sorted(&vals, 0.95)
            } else {
                // For maximization objectives, worst 5% tail is the 5th percentile
                quantile_sorted(&vals, 0.05)
            };
            obj_mean.push(mean);
            obj_std.push(var.sqrt());
            obj_p95.push(p95);
        }
    }

    let mut con_viols: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for r in &raw_results {
        for c in &r.constraints {
            if c.violation.is_finite() {
                con_viols.entry(c.name.clone()).or_default().push(c.violation);
            }
        }
    }
    let mut worst_constraint = String::new();
    let mut worst_p95_violation = f64::NEG_INFINITY;
    for (name, mut vs) in con_viols {
        if vs.is_empty() {
            continue;
        }
        vs.sort_by(|a, b| a.total_cmp(b));
        let p95 = quantile_sorted(&vs, 0.95);
        if p95 > worst_p95_violation {
            worst_p95_violation = p95;
            worst_constraint = name;
        }
    }
    if !worst_p95_violation.is_finite() {
        worst_p95_violation = 0.0;
    }

    ToleranceUqReport {
        n_samples: raw_results.len(),
        n_obj_samples,
        obj_sample_counts,
        feasible_rate,
        reliability_beta,
        obj_mean,
        obj_std,
        obj_p95,
        worst_constraint,
        worst_p95_violation,
    }
}

// =================================================================================================
// Public Orchestrator Entry Point
// =================================================================================================

/// Executes a complete feasibility-cascaded topology optimization study on `physics`.
///
/// 1. Evaluates `physics.baseline()` (if supplied) as Candidate #0.
/// 2. Runs rejection-augmented scrambled Sobol DOE in parallel batches, short-circuiting
///    expensive later stages whenever a gated earlier stage is infeasible while preserving exact
///    continuous constraint margins for surrogate learning.
/// 3. Runs Tier-1 global optimization (`CascadeBoEhvi`, `SurrogateNsga2`, or `CascadeCmaEs`).
/// 4. Optionally runs Tier-2 local gradient/adjoint polish (`slsqp_penalty_split`).
/// 5. Optionally runs Tier-3 manufacturing tolerance UQ around the winning design.
pub fn run_topopt_study(
    physics: &dyn TopOptPhysics,
    cfg: &TopOptStudyConfig,
    cancel: &AtomicBool,
    on_progress: Option<&(dyn Fn(&TopOptCandidate) + Sync)>,
) -> Result<TopOptStudyResult, String> {
    let t_start = Instant::now();
    let stages = physics.stages();
    if stages.is_empty() {
        return Err(format!("TopOptPhysics '{}' defines zero stages", physics.name()));
    }
    let obj_specs = physics.objective_specs();
    if obj_specs.is_empty() {
        return Err(format!(
            "TopOptPhysics '{}' defines zero objectives",
            physics.name()
        ));
    }
    let bounds = physics.var_bounds();
    if bounds.is_empty() {
        return Err(format!(
            "TopOptPhysics '{}' defines zero design variables",
            physics.name()
        ));
    }

    let d = bounds.len();
    let n_obj = obj_specs.len();
    let var_names: Vec<String> = bounds.iter().map(|(n, _, _)| n.clone()).collect();
    let design_vars: Vec<DesignVar> = bounds
        .iter()
        .map(|(name, lo, hi)| DesignVar {
            param: name.clone(),
            kind: VarKind::Continuous {
                lo: *lo,
                hi: *hi,
                log_scale: false,
            },
            unit: String::new(),
            initial: None,
        })
        .collect();
    let codec = DomainCodec::new(design_vars)?;

    let mut archive = StudyArchive::new(obj_specs.clone(), stages.len());
    let mut baseline_candidate: Option<TopOptCandidate> = None;

    // 1. Evaluate baseline design first (if supplied)
    if let Some(base_theta) = physics.baseline()
        && !cancel.load(Ordering::Relaxed)
    {
        if base_theta.len() != d {
            return Err(format!(
                "baseline length {} != variable count {d}",
                base_theta.len()
            ));
        }
        let u_base = codec.encode(&base_theta);
        let raw = eval_cascade_one(
            physics,
            &stages,
            &obj_specs,
            &codec,
            &u_base,
            false,
            cfg.enable_stage0_rejection,
            cfg.store_snapshots,
            cancel,
        );
        let id = archive.commit(raw, on_progress);
        baseline_candidate = Some(archive.candidates[id].clone());
    }

    // 2. Rejection-augmented scrambled Sobol DOE: dispatch all remaining DOE candidates in a
    //    single parallel batch so fast Stage-0 rejections never idle behind slow later-stage
    //    stragglers, while indexed collection preserves deterministic archive ordering.
    let mut sobol = SobolSeq::new(d, true, cfg.seed);
    let target_doe = cfg.init_doe.min(cfg.max_evals);
    let batch_size = cfg.batch_size.max(1);

    let remaining_doe = target_doe.saturating_sub(archive.len());
    if remaining_doe > 0 && !cancel.load(Ordering::Relaxed) {
        let doe_batch = sobol.draw(remaining_doe);
        let base_id = archive.len();
        let results = eval_batch_parallel_with_progress(
            physics,
            &stages,
            &obj_specs,
            &codec,
            &doe_batch,
            cfg.enable_stage0_rejection,
            cfg.store_snapshots,
            cancel,
            on_progress,
            base_id,
        );
        for raw in results {
            archive.commit(raw, None);
        }
    }

    // If Stage-0 rejection filtered almost every DOE point before Stage 1, invest a few extra
    // cheap Sobol probes (bounded by max_evals) so Stage 1+ objective GPs have real training points.
    if cfg.enable_stage0_rejection && stages.len() >= 2 {
        let min_stage1 = 4usize.min(target_doe);
        let extra_cap = (target_doe + cfg.init_doe).min(cfg.max_evals);
        while archive.stage_eval_counts[1] < min_stage1
            && archive.len() < extra_cap
            && !cancel.load(Ordering::Relaxed)
        {
            let cur = batch_size.min(extra_cap - archive.len());
            let batch = sobol.draw(cur);
            let results = eval_batch_parallel(
                physics,
                &stages,
                &obj_specs,
                &codec,
                &batch,
                cfg.enable_stage0_rejection,
                cfg.store_snapshots,
                cancel,
            );
            for raw in results {
                archive.commit(raw, on_progress);
            }
        }
    }

    // 3. Resolve effective search method and execute Tier-1 global search
    let effective_method = match cfg.method {
        TopOptSearchMethod::Auto => {
            if d <= 20 && n_obj <= 2 {
                if cfg.polish_best {
                    TopOptSearchMethod::HybridBoThenAdjoint
                } else {
                    TopOptSearchMethod::CascadeBoEhvi
                }
            } else if n_obj >= 2 {
                TopOptSearchMethod::SurrogateNsga2
            } else {
                TopOptSearchMethod::CascadeCmaEs
            }
        }
        other => other,
    };

    if archive.len() < cfg.max_evals && !cancel.load(Ordering::Relaxed) {
        match effective_method {
            TopOptSearchMethod::CascadeBoEhvi => {
                run_cascade_bo_loop(
                    physics,
                    &stages,
                    &codec,
                    cfg,
                    &mut archive,
                    &mut sobol,
                    cancel,
                    on_progress,
                );
            }
            TopOptSearchMethod::SurrogateNsga2 => {
                run_surrogate_nsga2_loop(
                    physics,
                    &stages,
                    &codec,
                    cfg,
                    &mut archive,
                    &mut sobol,
                    cancel,
                    on_progress,
                );
            }
            TopOptSearchMethod::CascadeCmaEs => {
                run_cascade_cmaes_loop(
                    physics,
                    &stages,
                    &codec,
                    cfg,
                    &mut archive,
                    cancel,
                    on_progress,
                );
            }
            TopOptSearchMethod::HybridBoThenAdjoint => {
                if d <= 20 && n_obj <= 2 {
                    run_cascade_bo_loop(
                        physics,
                        &stages,
                        &codec,
                        cfg,
                        &mut archive,
                        &mut sobol,
                        cancel,
                        on_progress,
                    );
                } else {
                    run_surrogate_nsga2_loop(
                        physics,
                        &stages,
                        &codec,
                        cfg,
                        &mut archive,
                        &mut sobol,
                        cancel,
                        on_progress,
                    );
                }
            }
            TopOptSearchMethod::Auto => unreachable!(),
        }
    }

    // 4. Optional Tier-2 local adjoint / gradient polish
    let do_polish = cfg.polish_best || matches!(effective_method, TopOptSearchMethod::HybridBoThenAdjoint);
    if do_polish && cfg.polish_max_evals > 0 && !cancel.load(Ordering::Relaxed) {
        run_local_polish(
            physics,
            &stages,
            &codec,
            &bounds,
            cfg,
            &mut archive,
            cancel,
            on_progress,
        );
    }

    // 5. Final Pareto frontier, winning design, and convergence history
    let pareto_indices = archive.pareto_indices();
    let best_feasible_index = archive.best_feasible_index(&pareto_indices);
    let convergence_best_obj0 = archive.convergence_trace();

    // 6. Optional Tier-3 manufacturing tolerance UQ around winning design
    let uq_report = if cfg.run_tolerance_uq && cfg.uq_samples > 0 && !cancel.load(Ordering::Relaxed)
    {
        best_feasible_index
            .or_else(|| archive.least_violating_index())
            .map(|win_idx| {
                let win_theta = archive.candidates[win_idx].theta.clone();
                run_tolerance_uq(
                    physics,
                    &stages,
                    &obj_specs,
                    &codec,
                    &bounds,
                    &win_theta,
                    cfg,
                    cancel,
                )
            })
    } else {
        None
    };

    let total_evals = archive.len();
    Ok(TopOptStudyResult {
        problem_name: physics.name().to_string(),
        objective_specs: obj_specs,
        var_names,
        baseline_candidate,
        candidates: archive.candidates,
        pareto_indices,
        best_feasible_index,
        convergence_best_obj0,
        stage_eval_counts: archive.stage_eval_counts,
        stage_pass_counts: archive.stage_pass_counts,
        rebuild_success_count: archive.rebuild_success_count,
        total_evals,
        total_elapsed_ms: t_start.elapsed().as_secs_f64() * 1e3,
        uq_report,
    })
}

// =================================================================================================
// Unit Tests
// =================================================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topopt::StageOutcome;

    /// Analytic 2-objective constrained 2-stage cascade benchmark:
    /// - Variables: `x0, x1 in [0.0, 2.0]`
    /// - Stage 0 (cheap DFM gate): `x0 + x1 >= 1.35` (rejects ~23% infeasible lower-left triangle)
    ///   and emits `mass = x0 + x1`.
    /// - Stage 1 (physics solve): emits `compliance = 1.0 / (x0 + 0.3) + 1.0 / (x1 + 0.3)` and
    ///   stress constraint `x0^2 + x1^2 >= 1.20`.
    /// - Asymmetric baseline `(1.9, 0.7)` is feasible (`mass = 2.6`, `compliance ≈ 1.4545`),
    ///   strictly dominated by symmetric Pareto designs near `(1.2, 1.2)` (`mass = 2.4`,
    ///   `compliance ≈ 1.3333`).
    struct AnalyticCascadeProblem;

    impl TopOptPhysics for AnalyticCascadeProblem {
        fn name(&self) -> &str {
            "Analytic 2-Objective Constrained Cascade"
        }

        fn stages(&self) -> Vec<EvalStageSpec> {
            vec![
                EvalStageSpec {
                    name: "Stage 0 DFM Gate".to_string(),
                    nominal_ms: 0.1,
                    gate: true,
                },
                EvalStageSpec {
                    name: "Stage 1 Physics".to_string(),
                    nominal_ms: 5.0,
                    gate: true,
                },
            ]
        }

        fn objective_specs(&self) -> Vec<(String, bool, String)> {
            vec![
                ("mass".to_string(), true, "kg".to_string()),
                ("compliance".to_string(), true, "J".to_string()),
            ]
        }

        fn var_bounds(&self) -> Vec<(String, f64, f64)> {
            vec![
                ("x0".to_string(), 0.0, 2.0),
                ("x1".to_string(), 0.0, 2.0),
            ]
        }

        fn baseline(&self) -> Option<Vec<f64>> {
            Some(vec![1.9, 0.7])
        }

        fn eval_stage(
            &self,
            stage_idx: usize,
            theta: &[f64],
            need_grads: bool,
            _state: &mut Box<dyn Any + Send>,
            _cancel: &AtomicBool,
        ) -> Result<StageOutcome, String> {
            let (x0, x1) = (theta[0], theta[1]);
            match stage_idx {
                0 => {
                    let mass = x0 + x1;
                    let mut objectives = BTreeMap::new();
                    objectives.insert("mass".to_string(), mass);
                    let mut objective_grads = BTreeMap::new();
                    if need_grads {
                        objective_grads.insert("mass".to_string(), vec![1.0, 1.0]);
                    }
                    let c0 = ConstraintMargin::ge("min_sum", x0 + x1, 1.35, "m");
                    let cg0 = if need_grads {
                        vec![Some(vec![-1.0, -1.0])]
                    } else {
                        Vec::new()
                    };
                    let mut metrics = BTreeMap::new();
                    metrics.insert("exact_build".to_string(), 1.0);
                    Ok(StageOutcome {
                        objectives,
                        objective_grads,
                        constraints: vec![c0],
                        constraint_grads: cg0,
                        metrics,
                        snapshot: None,
                        elapsed_ms: 0.05,
                    })
                }
                1 => {
                    let comp = 1.0 / (x0 + 0.3) + 1.0 / (x1 + 0.3);
                    let mut objectives = BTreeMap::new();
                    objectives.insert("compliance".to_string(), comp);
                    let mut objective_grads = BTreeMap::new();
                    if need_grads {
                        objective_grads.insert(
                            "compliance".to_string(),
                            vec![-1.0 / (x0 + 0.3).powi(2), -1.0 / (x1 + 0.3).powi(2)],
                        );
                    }
                    let r2 = x0 * x0 + x1 * x1;
                    let c1 = ConstraintMargin::ge("min_radius_sq", r2, 1.20, "m^2");
                    let cg1 = if need_grads {
                        vec![Some(vec![-2.0 * x0, -2.0 * x1])]
                    } else {
                        Vec::new()
                    };
                    Ok(StageOutcome {
                        objectives,
                        objective_grads,
                        constraints: vec![c1],
                        constraint_grads: cg1,
                        metrics: BTreeMap::new(),
                        snapshot: None,
                        elapsed_ms: 0.2,
                    })
                }
                _ => Err("invalid stage".into()),
            }
        }
    }

    #[test]
    fn cascade_bo_short_circuits_beats_baseline_and_runs_uq() {
        let prob = AnalyticCascadeProblem;
        let cfg = TopOptStudyConfig {
            mode: TopOptMode::ImplicitMmv,
            method: TopOptSearchMethod::HybridBoThenAdjoint,
            max_evals: 32,
            init_doe: 14,
            batch_size: 4,
            seed: 2026,
            enable_stage0_rejection: true,
            polish_best: true,
            polish_max_evals: 12,
            run_tolerance_uq: true,
            uq_samples: 32,
            uq_rel_sigma: 0.03,
            store_snapshots: false,
        };
        let cancel = AtomicBool::new(false);
        let res = run_topopt_study(&prob, &cfg, &cancel, None)
            .expect("cascade BO study should succeed");

        // 1. Stage 0 short-circuiting must skip Stage 1 for DFM-infeasible points
        assert!(
            res.stage_eval_counts[1] < res.stage_eval_counts[0],
            "expected Stage 0 gate to short-circuit Stage 1: counts = {:?}",
            res.stage_eval_counts
        );
        assert_eq!(res.rebuild_success_count, res.total_evals);

        // 2. Baseline recorded and Pareto frontier discovered beating baseline
        let base = res.baseline_candidate.as_ref().expect("baseline candidate expected");
        assert!(base.feasible);
        assert!(
            res.pareto_indices.len() >= 3,
            "expected multi-point Pareto front, got {}",
            res.pareto_indices.len()
        );
        let best_idx = res.best_feasible_index.expect("best feasible index expected");
        let best = &res.candidates[best_idx];
        assert!(best.feasible);
        let any_dominates_base = res.pareto_indices.iter().any(|&idx| {
            let c = &res.candidates[idx];
            c.objectives[0] < base.objectives[0] && c.objectives[1] < base.objectives[1]
        });
        assert!(
            any_dominates_base,
            "expected Pareto design strictly dominating baseline ({:?})",
            base.objectives
        );

        // 3. Monotonic non-increasing convergence history for minimizing obj0
        assert!(!res.convergence_best_obj0.is_empty());
        for w in res.convergence_best_obj0.windows(2) {
            assert!(
                w[1].1 <= w[0].1 + 1e-12 && w[1].0 > w[0].0,
                "convergence trace must be monotonic: {:?}",
                res.convergence_best_obj0
            );
        }

        // 4. Tier-3 Tolerance UQ report accuracy
        let uq = res.uq_report.as_ref().expect("UQ report expected");
        assert_eq!(uq.n_samples, 32);
        assert!(uq.n_obj_samples <= uq.n_samples);
        assert_eq!(uq.obj_sample_counts.len(), 2);
        assert_eq!(uq.obj_sample_counts[0], uq.n_samples);
        assert_eq!(uq.obj_sample_counts[1], uq.n_obj_samples);
        assert!((0.0..=1.0).contains(&uq.feasible_rate));
        assert!(uq.reliability_beta.is_finite());
        assert_eq!(uq.obj_mean.len(), 2);
        assert!(uq.obj_mean[0].is_finite() && uq.obj_std[0] >= 0.0);
        assert!(uq.obj_p95[0] >= uq.obj_mean[0] - 1e-9);
        assert!(!uq.worst_constraint.is_empty());
        assert!(uq.worst_p95_violation.is_finite());
    }

    /// Analytic 2-stage problem WITHOUT exact gradients where the baseline sits immediately next
    /// to a Stage-0 gate boundary (`x0 <= 0.5004`), so forward FD `x0 + 1e-3` triggers Stage-0
    /// rejection while backward FD `x0 - 1e-3` stays inside the feasible region.
    struct Stage0CliffFdProblem;

    impl TopOptPhysics for Stage0CliffFdProblem {
        fn name(&self) -> &str {
            "Stage0 Cliff FD Polish Benchmark"
        }

        fn stages(&self) -> Vec<EvalStageSpec> {
            vec![
                EvalStageSpec {
                    name: "Stage 0 Gate".to_string(),
                    nominal_ms: 0.1,
                    gate: true,
                },
                EvalStageSpec {
                    name: "Stage 1 Physics".to_string(),
                    nominal_ms: 1.0,
                    gate: true,
                },
            ]
        }

        fn objective_specs(&self) -> Vec<(String, bool, String)> {
            vec![("loss".to_string(), true, "-".to_string())]
        }

        fn var_bounds(&self) -> Vec<(String, f64, f64)> {
            vec![
                ("x0".to_string(), 0.0, 1.0),
                ("x1".to_string(), 0.0, 1.0),
            ]
        }

        fn baseline(&self) -> Option<Vec<f64>> {
            Some(vec![0.5000, 0.8000])
        }

        fn eval_stage(
            &self,
            stage_idx: usize,
            theta: &[f64],
            _need_grads: bool,
            _state: &mut Box<dyn Any + Send>,
            _cancel: &AtomicBool,
        ) -> Result<StageOutcome, String> {
            let (x0, x1) = (theta[0], theta[1]);
            match stage_idx {
                0 => {
                    // Forward step x0 + 1e-3 = 0.501 violates x0 <= 0.5004 and skips Stage 1.
                    let c0 = ConstraintMargin::le("x0_upper_gate", x0, 0.5004, "-");
                    Ok(StageOutcome {
                        objectives: BTreeMap::new(),
                        objective_grads: BTreeMap::new(),
                        constraints: vec![c0],
                        constraint_grads: Vec::new(),
                        metrics: BTreeMap::new(),
                        snapshot: None,
                        elapsed_ms: 0.05,
                    })
                }
                1 => {
                    // Smooth bowl minimized at (0.30, 0.30) strictly inside the feasible region.
                    let loss = (x0 - 0.30).powi(2) + (x1 - 0.30).powi(2);
                    let mut objectives = BTreeMap::new();
                    objectives.insert("loss".to_string(), loss);
                    Ok(StageOutcome {
                        objectives,
                        objective_grads: BTreeMap::new(),
                        constraints: Vec::new(),
                        constraint_grads: Vec::new(),
                        metrics: BTreeMap::new(),
                        snapshot: None,
                        elapsed_ms: 0.2,
                    })
                }
                _ => Err("invalid stage".into()),
            }
        }
    }

    #[test]
    fn fd_polish_handles_stage0_cliff_and_budget_cutoff_cleanly() {
        let prob = Stage0CliffFdProblem;
        let cfg = TopOptStudyConfig {
            mode: TopOptMode::ImplicitMmv,
            method: TopOptSearchMethod::HybridBoThenAdjoint,
            max_evals: 1, // baseline only, then polish directly from the Stage-0 boundary
            init_doe: 1,
            batch_size: 4,
            seed: 7,
            enable_stage0_rejection: true,
            polish_best: true,
            polish_max_evals: 15,
            run_tolerance_uq: false,
            uq_samples: 0,
            uq_rel_sigma: 0.02,
            store_snapshots: false,
        };
        let cancel = AtomicBool::new(false);
        let res = run_topopt_study(&prob, &cfg, &cancel, None)
            .expect("FD polish near Stage-0 gate cliff should succeed");
        let base = res.baseline_candidate.as_ref().expect("baseline expected");
        assert!(base.feasible);
        let best_idx = res.best_feasible_index.expect("feasible polished design expected");
        let best = &res.candidates[best_idx];
        assert!(
            best.objectives[0] < base.objectives[0],
            "expected FD polish to improve objective from {} -> {}",
            base.objectives[0],
            best.objectives[0]
        );
        // Budget cap must not be exceeded by polish (1 baseline + at most 15 polish evals).
        assert!(
            res.total_evals <= 1 + cfg.polish_max_evals,
            "polish exceeded budget: total_evals = {}",
            res.total_evals
        );

        // Tight one-sided FD budget (`7 < 4*d`) exercises Pass-1 backward cliff recovery and
        // clean NaN abort on mid-polish budget cutoff without corrupting the L-BFGS-B step.
        let tight_cfg = TopOptStudyConfig {
            polish_max_evals: 7,
            ..cfg
        };
        let tight_res = run_topopt_study(&prob, &tight_cfg, &cancel, None)
            .expect("tight-budget FD polish should abort cleanly");
        let tight_best_idx = tight_res
            .best_feasible_index
            .expect("feasible design expected under tight FD budget");
        let tight_best = &tight_res.candidates[tight_best_idx];
        assert!(
            tight_best.objectives[0] < base.objectives[0],
            "expected one-sided FD cliff recovery to improve objective from {} -> {}",
            base.objectives[0],
            tight_best.objectives[0]
        );
        assert!(
            tight_res.total_evals <= 1 + tight_cfg.polish_max_evals,
            "tight polish exceeded budget: total_evals = {}",
            tight_res.total_evals
        );
    }
}

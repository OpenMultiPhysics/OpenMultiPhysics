//! High-level orchestration for Design of Experiments (`run_doe`), parametric optimization
//! (`run_optimization`), Monte Carlo uncertainty quantification (`run_monte_carlo`), and
//! pure-function benchmark entry points (`optimize_fn`, `sample_copula`, `sobol_saltelli`).

use crate::model::Project;
use crate::opt::ad::GradProvider;
use crate::opt::adjoint_dispatch::{self, AdjointEvalError, AdjointEvaluator};
use crate::opt::bo::{self, log_ei};
use crate::opt::cmaes::CmaEsState;
use crate::opt::copula::{mean as dist_mean, norm_cdf, GaussianCopula};
pub use crate::opt::gp::{GaussianProcess, MeanKind};
use crate::opt::kpi::{
    eval_constraint_margin, eval_objective_raw, objective_to_min, parse_measurement, MeasNode,
};
use crate::opt::lbfgsb::{
    minimize_box, minimize_box_split, slsqp_penalty, slsqp_penalty_split, LbfgsbConfig,
};
use crate::opt::local::{bobyqa, nelder_mead_box};
use crate::opt::mc::{
    compute_kpi_stats, rdo_score, reliability_stats, sample_correlated, sample_unit,
    saltelli_sobol_indices, saltelli_unit_matrices, McSurrogate, PercentileBandAccumulator,
};
use crate::opt::nsga2::{fast_nondominated_sort, Individual, Nsga2Solver};
pub use crate::opt::pce::Pce;
pub use crate::opt::pinn::{Activation, ConservationSpec, MlpPinn, PdeResidual, PinnConfig};
use crate::opt::samplers::{sample_doe, DomainCodec, SobolSeq};
use crate::opt::schema::{
    Candidate, Constraint, CorrelationSpec, DesignLogEntry, EvalStatus, GradMode, KpiStats,
    McSampler, McSetup, MonteCarloResult, Objective, OptGoal, OptMethod, OptSetup,
    OptimizationResult, SurrogateDiagnostics, UncertainVar, VarKind,
};
pub use crate::opt::surrogate::{
    screen_surrogate, CoKriging, RbfKernel, RbfSurrogate, SurrogateModel, SurrogateTarget,
};
use crate::run::{
    eval_worker_count, run_eval_async_map_selected, run_eval_batch_map_selected, CaseResult,
    EvalMode, EvalRequest, STOPPED,
};
use rayon::prelude::*;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Live progress messages emitted during DOE or optimization runs.
#[derive(Clone, Debug)]
pub enum OptMsg {
    /// Emitted when a multi-case run starts optimizing a specific case.
    CaseStarted {
        case: usize,
        case_name: String,
        case_pos: usize,
        case_total: usize,
    },
    Progress {
        done: usize,
        total: usize,
        best: Option<f64>,
        stage: String,
    },
    CandidateDone(Box<Candidate>),
    /// Emitted when one case finishes during a multi-case optimization / DOE run.
    CaseDone(Box<OptimizationResult>),
    Done(Box<OptimizationResult>),
}

/// Live progress messages emitted during Monte Carlo UQ runs.
#[derive(Clone, Debug)]
pub enum McMsg {
    /// Emitted when a multi-case Monte Carlo run starts a specific case.
    CaseStarted {
        case: usize,
        case_name: String,
        case_pos: usize,
        case_total: usize,
    },
    Progress {
        done: usize,
        total: usize,
        stage: String,
    },
    /// Emitted when one case finishes during a multi-case Monte Carlo run.
    CaseDone(Box<MonteCarloResult>),
    Done(Box<MonteCarloResult>),
}

fn send_opt(tx: Option<&Sender<OptMsg>>, msg: OptMsg) {
    if let Some(t) = tx {
        let _ = t.send(msg);
    }
}

fn send_mc(tx: Option<&Sender<McMsg>>, msg: McMsg) {
    if let Some(t) = tx {
        let _ = t.send(msg);
    }
}

pub(crate) fn scalarize_min(objectives: &[Objective], raw_objs: &[f64]) -> f64 {
    objectives
        .iter()
        .zip(raw_objs.iter())
        .map(|(o, &raw)| o.weight * objective_to_min(o.goal, raw))
        .sum()
}

fn objs_to_min(objectives: &[Objective], raw_objs: &[f64]) -> Vec<f64> {
    objectives
        .iter()
        .zip(raw_objs.iter())
        .map(|(o, &raw)| objective_to_min(o.goal, raw))
        .collect()
}

pub fn eval_case_kpis(
    id: usize,
    phys: Vec<f64>,
    overrides: &[(String, f64)],
    res: &CaseResult,
    objectives: &[Objective],
    constraints: &[Constraint],
) -> Candidate {
    if let Some(err) = &res.error {
        return Candidate {
            id,
            params: phys,
            objectives: vec![f64::NAN; objectives.len()],
            constraints: vec![f64::NAN; constraints.len()],
            feasible: false,
            max_violation: f64::INFINITY,
            status: EvalStatus::Failed(err.clone()),
            verified: false,
            wall_time: res.wall_time,
            pred_std: Vec::new(),
        };
    }

    let mut raw_objs = Vec::with_capacity(objectives.len());
    for obj in objectives {
        match eval_objective_raw(obj, res, overrides) {
            Ok(v) if v.is_finite() => raw_objs.push(v),
            Ok(_) => {
                return Candidate {
                    id,
                    params: phys,
                    objectives: vec![f64::NAN; objectives.len()],
                    constraints: vec![f64::NAN; constraints.len()],
                    feasible: false,
                    max_violation: f64::INFINITY,
                    status: EvalStatus::Failed(format!(
                        "objective '{}' evaluated non-finite",
                        obj.name
                    )),
                    verified: false,
                    wall_time: res.wall_time,
                    pred_std: Vec::new(),
                };
            }
            Err(e) => {
                return Candidate {
                    id,
                    params: phys,
                    objectives: vec![f64::NAN; objectives.len()],
                    constraints: vec![f64::NAN; constraints.len()],
                    feasible: false,
                    max_violation: f64::INFINITY,
                    status: EvalStatus::Failed(e),
                    verified: false,
                    wall_time: res.wall_time,
                    pred_std: Vec::new(),
                };
            }
        }
    }

    let mut con_vals = Vec::with_capacity(constraints.len());
    for con in constraints {
        match eval_constraint_margin(con, res, overrides) {
            Ok(v) if v.is_finite() => con_vals.push(v),
            Ok(_) => {
                return Candidate {
                    id,
                    params: phys,
                    objectives: raw_objs,
                    constraints: vec![f64::NAN; constraints.len()],
                    feasible: false,
                    max_violation: f64::INFINITY,
                    status: EvalStatus::Failed(format!(
                        "constraint '{}' evaluated non-finite",
                        con.name
                    )),
                    verified: false,
                    wall_time: res.wall_time,
                    pred_std: Vec::new(),
                };
            }
            Err(e) => {
                return Candidate {
                    id,
                    params: phys,
                    objectives: raw_objs,
                    constraints: vec![f64::NAN; constraints.len()],
                    feasible: false,
                    max_violation: f64::INFINITY,
                    status: EvalStatus::Failed(e),
                    verified: false,
                    wall_time: res.wall_time,
                    pred_std: Vec::new(),
                };
            }
        }
    }

    let max_violation = con_vals.iter().fold(0.0f64, |m, &g| m.max(g));
    let feasible = con_vals.iter().all(|&g| g <= 0.0);
    Candidate {
        id,
        params: phys,
        objectives: raw_objs,
        constraints: con_vals,
        feasible,
        max_violation,
        status: EvalStatus::Ok,
        verified: true,
        wall_time: res.wall_time,
        pred_std: Vec::new(),
    }
}

/// Builds a clean infeasible [`Candidate`] when parametric CAD regeneration fails (invalid B-rep)
/// or an interference guard rejects a candidate, allowing optimization to continue without aborting.
fn infeasible_cad_candidate(
    id: usize,
    phys: Vec<f64>,
    n_obj: usize,
    n_con: usize,
    max_violation: f64,
    wall_time: f64,
    reason: String,
) -> Candidate {
    Candidate {
        id,
        params: phys,
        objectives: vec![f64::NAN; n_obj],
        constraints: vec![max_violation; n_con],
        feasible: false,
        max_violation,
        status: EvalStatus::Failed(reason),
        verified: false,
        wall_time,
        pred_std: Vec::new(),
    }
}

fn cad_interference_guard_enabled(setup: &OptSetup) -> bool {
    let has_explicit_inter_con = setup.constraints.iter().any(|c| {
        c.expr.contains("cad_interference_volume") || c.expr.contains("cad_min_clearance")
    });
    if has_explicit_inter_con {
        return false;
    }
    std::env::var("OMP_CAD_INTERFERENCE_GUARD").is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes"
        )
    })
}

/// Runs fast cached CAD assembly regeneration (`sync_assemblies_for_case`) for a candidate's
/// overrides before physics solve; returns `Some(infeasible_candidate)` if B-rep regeneration
/// fails or the interference guard rejects the candidate.
fn cad_preflight_candidate(
    project: &Project,
    setup: &OptSetup,
    id: usize,
    phys: &[f64],
    overrides: &[(String, f64)],
) -> Option<Candidate> {
    if project.assemblies.is_empty() {
        return None;
    }
    let t_pf = Instant::now();
    let mut trial = project.clone();
    trial.cases = trial.cases.with_overrides(0, overrides);
    match crate::geom::cad_bridge::sync_assemblies_for_case(&mut trial, 0) {
        Ok(rep) => {
            if rep.interference_count > 0 && cad_interference_guard_enabled(setup) {
                Some(infeasible_cad_candidate(
                    id,
                    phys.to_vec(),
                    setup.objectives.len(),
                    setup.constraints.len(),
                    rep.interference_count as f64,
                    t_pf.elapsed().as_secs_f64(),
                    format!(
                        "CAD interference guard rejected candidate ({} clashing pair(s))",
                        rep.interference_count
                    ),
                ))
            } else {
                None
            }
        }
        Err(msg) => Some(infeasible_cad_candidate(
            id,
            phys.to_vec(),
            setup.objectives.len(),
            setup.constraints.len(),
            f64::INFINITY,
            t_pf.elapsed().as_secs_f64(),
            format!("CAD regeneration failed: {msg}"),
        )),
    }
}

pub(crate) fn convert_to_case_unit(project: &Project, param: &str, src_unit: &str, val: f64) -> f64 {
    let from = src_unit.trim();
    if from.is_empty() {
        return val;
    }
    let Ok(uf) = crate::units::parse_unit(from) else {
        return val;
    };
    let dst = project
        .cases
        .params
        .iter()
        .find(|p| p.name == param)
        .map(|p| p.unit.trim())
        .filter(|u| !u.is_empty());
    if let Some(to) = dst
        && let Ok(ut) = crate::units::parse_unit(to)
        && uf.dim == ut.dim
        && ut.factor != 0.0
    {
        return (val * uf.factor + uf.offset - ut.offset) / ut.factor;
    }
    if dst.is_none() {
        return val * uf.factor + uf.offset;
    }
    val
}

pub(crate) fn design_overrides(project: &Project, codec: &DomainCodec, phys: &[f64]) -> Vec<(String, f64)> {
    codec
        .vars()
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let raw = phys.get(i).copied().unwrap_or(0.0);
            let converted = convert_to_case_unit(project, &v.param, &v.unit, raw);
            (v.param.clone(), converted)
        })
        .collect()
}

pub(crate) fn uncertain_overrides(
    project: &Project,
    vars: &[UncertainVar],
    phys: &[f64],
) -> Vec<(String, f64)> {
    vars.iter()
        .enumerate()
        .map(|(i, v)| {
            let raw = phys.get(i).copied().unwrap_or(0.0);
            let converted = convert_to_case_unit(project, &v.param, &v.unit, raw);
            (v.param.clone(), converted)
        })
        .collect()
}

type EvalKey = Vec<(String, u64)>;

fn norm_bits(v: f64) -> u64 {
    (if v == 0.0 { 0.0 } else { v }).to_bits()
}

fn overrides_cache_key(ov: &[(String, f64)]) -> EvalKey {
    ov.iter().map(|(k, v)| (k.clone(), norm_bits(*v))).collect()
}

fn phys_cache_key(phys: &[f64]) -> Vec<u64> {
    phys.iter().map(|&v| norm_bits(v)).collect()
}

fn collect_node_channels(node: &MeasNode, out: &mut Vec<String>) -> bool {
    match node {
        MeasNode::Num(_) | MeasNode::Const(_) | MeasNode::Str(_) | MeasNode::Var(_) => true,
        MeasNode::Neg(a) | MeasNode::Unit(a, ..) => collect_node_channels(a, out),
        MeasNode::Bin(_, a, b) => collect_node_channels(a, out) && collect_node_channels(b, out),
        MeasNode::Call(f, args) => match f.as_str() {
            // Scans joint travel channels across all limited joints -> fall back to full sampling.
            "workcell_joint_margin" => false,
            "metric" => {
                for a in args {
                    if let MeasNode::Str(s) = a
                        && s.to_ascii_lowercase().contains("workcell_joint_margin")
                    {
                        return false;
                    }
                }
                true
            }
            "min" | "max" if args.len() == 1 => match &args[0] {
                MeasNode::Str(s) => {
                    out.push(s.clone());
                    true
                }
                _ => false,
            },
            "final" | "initial" | "integral" | "mean" | "rms" | "thd" | "peak_freq"
            | "peak_amp" | "settling_time" | "overshoot" | "at_time" | "user_kpi" => {
                let Some(MeasNode::Str(s)) = args.first() else {
                    return false;
                };
                out.push(s.clone());
                args[1..].iter().all(|a| collect_node_channels(a, out))
            }
            _ => args.iter().all(|a| collect_node_channels(a, out)),
        },
    }
}

/// Extracts the exact channel query names referenced by optimization / Monte Carlo expressions
/// and `tracked_channels` so transient `EvalMode::KpiOnly` runs evaluate only required channels.
///
/// Returns `None` (falling back safely to full channel recording) if any expression fails to
/// parse, uses a wildcard / joint-scan KPI, or if the project has life monitors / vehicles /
/// localization post-processors.
fn collect_required_channels(
    project: &Project,
    exprs: &[&str],
    tracked: &[String],
) -> Option<Arc<Vec<String>>> {
    if project.study.kind != crate::model::StudyKind::Transient
        || project.study.auto_stop_periodic
        || !project.study.save_checkpoint_file.trim().is_empty()
    {
        return None;
    }
    if project.components.iter().any(|c| {
        c.kind.starts_with("ctl_life_")
            || crate::vehicle::is_vehicle(&c.kind)
            || c.kind == crate::robotics::localize::CTL_LIDAR_LOCALIZE
    }) {
        return None;
    }
    let mut names: Vec<String> = Vec::new();
    for &expr in exprs {
        let node = parse_measurement(expr).ok()?;
        if !collect_node_channels(&node, &mut names) {
            return None;
        }
    }
    for t in tracked {
        let trimmed = t.trim();
        if !trimmed.is_empty() {
            names.push(trimmed.to_string());
        }
    }
    let mut dedup: Vec<String> = Vec::with_capacity(names.len());
    for n in names {
        if !dedup.iter().any(|e| e.eq_ignore_ascii_case(&n)) {
            dedup.push(n);
        }
    }
    Some(Arc::new(dedup))
}

fn opt_required_channels(project: &Project, setup: &OptSetup) -> Option<Arc<Vec<String>>> {
    let mut exprs: Vec<&str> = Vec::with_capacity(setup.objectives.len() + setup.constraints.len());
    for o in &setup.objectives {
        exprs.push(o.expr.as_str());
    }
    for c in &setup.constraints {
        exprs.push(c.expr.as_str());
    }
    collect_required_channels(project, &exprs, &[])
}

fn mc_required_channels(project: &Project, setup: &McSetup) -> Option<Arc<Vec<String>>> {
    let mut exprs: Vec<&str> = Vec::with_capacity(setup.outputs.len() + setup.constraints.len());
    for o in &setup.outputs {
        exprs.push(o.expr.as_str());
    }
    for c in &setup.constraints {
        exprs.push(c.expr.as_str());
    }
    collect_required_channels(project, &exprs, &setup.settings.tracked_channels)
}

fn is_stopped_res(res: &CaseResult) -> bool {
    res.error.as_deref() == Some(STOPPED)
}

struct SeenObjRange {
    min_f: f64,
    max_f: f64,
    any: bool,
}

impl SeenObjRange {
    fn new() -> Self {
        Self { min_f: f64::INFINITY, max_f: f64::NEG_INFINITY, any: false }
    }

    fn observe(&mut self, f: f64) {
        if f.is_finite() {
            self.min_f = self.min_f.min(f);
            self.max_f = self.max_f.max(f);
            self.any = true;
        }
    }

    fn impute_fail_f(&self) -> f64 {
        if self.any {
            let span = (self.max_f - self.min_f).max(0.0);
            let margin = 0.5 * span.max(self.max_f.abs() * 0.1).max(1.0);
            self.max_f + margin
        } else {
            1e6
        }
    }
}

fn with_wall_watchdog<R>(
    caller_cancel: &AtomicBool,
    max_wall_s: f64,
    t0: Instant,
    body: impl FnOnce(&AtomicBool, &AtomicBool) -> R,
) -> R {
    let local_cancel = Arc::new(AtomicBool::new(caller_cancel.load(Ordering::Relaxed)));
    let timed_out = Arc::new(AtomicBool::new(false));
    if max_wall_s <= 0.0 {
        timed_out.store(true, Ordering::Relaxed);
        local_cancel.store(true, Ordering::Relaxed);
    }
    let stop_sig = Arc::new((Mutex::new(false), Condvar::new()));
    struct DoneGuard<'a>(&'a (Mutex<bool>, Condvar));
    impl Drop for DoneGuard<'_> {
        fn drop(&mut self) {
            let mut g = self.0.0.lock().unwrap_or_else(|e| e.into_inner());
            *g = true;
            self.0.1.notify_all();
        }
    }
    std::thread::scope(|s| {
        let _guard = DoneGuard(&stop_sig);
        let lc = &local_cancel;
        let to = &timed_out;
        let sig = &stop_sig;
        let _ = std::thread::Builder::new()
            .name("omp-opt-watchdog".into())
            .spawn_scoped(s, move || {
                let mut guard = sig.0.lock().unwrap_or_else(|e| e.into_inner());
                while !*guard {
                    if caller_cancel.load(Ordering::Relaxed) {
                        lc.store(true, Ordering::Relaxed);
                        break;
                    }
                    let elapsed = t0.elapsed().as_secs_f64();
                    if max_wall_s <= 0.0 || (max_wall_s.is_finite() && elapsed >= max_wall_s) {
                        to.store(true, Ordering::Relaxed);
                        lc.store(true, Ordering::Relaxed);
                        break;
                    }
                    let wait_dur = if max_wall_s.is_finite() {
                        Duration::from_secs_f64((max_wall_s - elapsed).clamp(0.001, 0.025))
                    } else {
                        Duration::from_millis(25)
                    };
                    let (next, _) =
                        sig.1.wait_timeout(guard, wait_dur).unwrap_or_else(|e| e.into_inner());
                    guard = next;
                }
            });
        body(&local_cancel, &timed_out)
    })
}

struct RdoSetup {
    means_case_unit: Vec<f64>,
    unc_overrides: Vec<Vec<(String, f64)>>,
    sigma_weight: f64,
}

struct RdoSampleOutcome {
    ok: bool,
    objectives: Vec<f64>,
    constraints: Vec<f64>,
    wall_time: f64,
}

fn merge_rdo_overrides(
    base_ov: &[(String, f64)],
    unc_ov: &[(String, f64)],
    means_case_unit: &[f64],
) -> Vec<(String, f64)> {
    let mut ov = base_ov.to_vec();
    for (i, (name, unc_val)) in unc_ov.iter().enumerate() {
        let unc_mean = means_case_unit.get(i).copied().unwrap_or(0.0);
        if let Some(slot) = ov.iter_mut().find(|(p, _)| p == name) {
            slot.1 += *unc_val - unc_mean;
        } else {
            ov.push((name.clone(), *unc_val));
        }
    }
    ov
}

fn aggregate_rdo_chunk(
    id: usize,
    phys: Vec<f64>,
    chunk: &[Option<RdoSampleOutcome>],
    objectives: &[Objective],
    constraints: &[Constraint],
    sigma_weight: f64,
) -> Candidate {
    let mut obj_samples = vec![Vec::new(); objectives.len()];
    let mut con_samples = vec![Vec::new(); constraints.len()];
    let mut total_wall = 0.0;
    let mut n_ok = 0usize;
    for sample_opt in chunk {
        if let Some(sample) = sample_opt {
            total_wall += sample.wall_time;
            if sample.ok {
                n_ok += 1;
                for (m, &v) in sample.objectives.iter().enumerate() {
                    obj_samples[m].push(v);
                }
                for (m, &v) in sample.constraints.iter().enumerate() {
                    con_samples[m].push(v);
                }
            }
        }
    }
    let n_total = chunk.len();
    if n_ok == 0 || n_ok < n_total {
        let msg = if n_ok == 0 {
            "all RDO perturbed evaluations failed".to_string()
        } else {
            format!("RDO partial failure: only {n_ok}/{n_total} perturbations succeeded")
        };
        return Candidate {
            id,
            params: phys,
            objectives: vec![f64::NAN; objectives.len()],
            constraints: vec![f64::NAN; constraints.len()],
            feasible: false,
            max_violation: f64::INFINITY,
            status: EvalStatus::Failed(msg),
            verified: false,
            wall_time: total_wall,
            pred_std: Vec::new(),
        };
    }

    let mut rob_objs = Vec::with_capacity(objectives.len());
    for (m, obj) in objectives.iter().enumerate() {
        let vals_min: Vec<f64> = obj_samples[m]
            .iter()
            .map(|&raw| objective_to_min(obj.goal, raw))
            .collect();
        let score_min = rdo_score(&vals_min, sigma_weight);
        // Convert back to raw representation so downstream `objective_to_min` recovers `score_min`
        let display = match obj.goal {
            OptGoal::Maximize => -score_min,
            OptGoal::Target(t) => t + score_min,
            OptGoal::Minimize => score_min,
        };
        rob_objs.push(display);
    }
    let mut rob_cons = Vec::with_capacity(constraints.len());
    for m in 0..constraints.len() {
        rob_cons.push(rdo_score(&con_samples[m], sigma_weight));
    }
    let max_violation = rob_cons.iter().fold(0.0f64, |m, &g| m.max(g));
    let feasible = rob_cons.iter().all(|&g| g <= 0.0);
    Candidate {
        id,
        params: phys,
        objectives: rob_objs,
        constraints: rob_cons,
        feasible,
        max_violation,
        status: EvalStatus::Ok,
        verified: true,
        wall_time: total_wall,
        pred_std: Vec::new(),
    }
}

/// Rebuilds `pareto_indices`, `best_index`, and `convergence` on `res` from its `candidates`
/// and `setup`.
pub fn rebuild_opt_summary(res: &mut OptimizationResult, setup: &OptSetup) {
    let ok: Vec<usize> = res
        .candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| matches!(c.status, EvalStatus::Ok))
        .map(|(i, _)| i)
        .collect();
    let feas: Vec<usize> = ok
        .iter()
        .copied()
        .filter(|&i| res.candidates[i].feasible)
        .collect();
    let pool = if !feas.is_empty() { &feas } else { &ok };

    res.pareto_indices = if pool.is_empty() || setup.objectives.is_empty() {
        Vec::new()
    } else {
        let mut inds: Vec<Individual> = pool
            .iter()
            .map(|&i| {
                Individual::new(
                    res.candidates[i].params.clone(),
                    objs_to_min(&setup.objectives, &res.candidates[i].objectives),
                    res.candidates[i].constraints.clone(),
                )
            })
            .collect();
        let fronts = fast_nondominated_sort(&mut inds);
        let mut out: Vec<usize> = fronts
            .into_iter()
            .next()
            .unwrap_or_default()
            .into_iter()
            .map(|idx| pool[idx])
            .collect();
        out.sort_by(|&a, &b| {
            let sa = scalarize_min(&setup.objectives, &res.candidates[a].objectives);
            let sb = scalarize_min(&setup.objectives, &res.candidates[b].objectives);
            sa.total_cmp(&sb)
        });
        out
    };

    res.best_index = if !feas.is_empty() {
        feas.iter()
            .copied()
            .min_by(|&a, &b| {
                let sa = scalarize_min(&setup.objectives, &res.candidates[a].objectives);
                let sb = scalarize_min(&setup.objectives, &res.candidates[b].objectives);
                sa.total_cmp(&sb)
            })
    } else {
        ok.iter().copied().min_by(|&a, &b| {
            let va: f64 = res.candidates[a].constraints.iter().map(|&g| g.max(0.0)).sum();
            let vb: f64 = res.candidates[b].constraints.iter().map(|&g| g.max(0.0)).sum();
            va.total_cmp(&vb).then_with(|| {
                let sa = scalarize_min(&setup.objectives, &res.candidates[a].objectives);
                let sb = scalarize_min(&setup.objectives, &res.candidates[b].objectives);
                sa.total_cmp(&sb)
            })
        })
    };

    res.convergence.clear();
    let mut best_so_far = f64::INFINITY;
    for c in &res.candidates {
        if matches!(c.status, EvalStatus::Ok) && c.feasible {
            let s = scalarize_min(&setup.objectives, &c.objectives);
            if s < best_so_far {
                best_so_far = s;
                res.convergence.push((c.id, best_so_far));
            }
        }
    }
}

fn finalize_opt_result(
    codec: &DomainCodec,
    setup: &OptSetup,
    method_used: String,
    candidates: Vec<Candidate>,
    surrogate_diag: Vec<SurrogateDiagnostics>,
    wall_time: f64,
    stopped_reason: Option<String>,
    log: Vec<DesignLogEntry>,
) -> OptimizationResult {
    let mut res = OptimizationResult {
        var_names: codec.vars().iter().map(|v| v.param.clone()).collect(),
        var_units: codec.vars().iter().map(|v| v.unit.clone()).collect(),
        obj_names: setup.objectives.iter().map(|o| o.name.clone()).collect(),
        obj_units: setup.objectives.iter().map(|o| o.unit.clone()).collect(),
        con_names: setup.constraints.iter().map(|c| c.name.clone()).collect(),
        method_used,
        candidates,
        pareto_indices: Vec::new(),
        best_index: None,
        convergence: Vec::new(),
        surrogate_diag,
        wall_time,
        stopped_reason,
        log,
        case: 0,
        case_name: String::new(),
        peer_cases: Vec::new(),
    };
    rebuild_opt_summary(&mut res, setup);
    res
}

/// Result of a study still running, from the candidates evaluated so far (for live views): names,
/// units, best candidate, Pareto front and convergence trace as the finished result has them. The
/// candidates are ordered by id, since parallel evaluations finish out of order.
pub fn partial_opt_result(
    setup: &OptSetup,
    method: &str,
    mut candidates: Vec<Candidate>,
    wall_time: f64,
) -> Result<OptimizationResult, String> {
    let codec = DomainCodec::new(setup.vars.clone())?;
    candidates.sort_by_key(|c| c.id);
    Ok(finalize_opt_result(&codec, setup, method.into(), candidates, Vec::new(), wall_time, None, Vec::new()))
}

/// Returns a single-case copy of `project` whose Case 0 holds all numeric and choice parameter
/// values of `case_idx` (with `active = true`), so single-case DOE / optimization / Monte Carlo
/// routines operate cleanly on any selected case.
pub fn project_for_case(project: &Project, case_idx: usize) -> Project {
    let mut p = project.clone();
    p.cases = project.cases.with_overrides(case_idx, &[]);
    if let Some(c) = p.cases.cases.first_mut() {
        c.active = true;
    }
    p
}

fn case_label(project: &Project, case_idx: usize) -> String {
    project
        .cases
        .cases
        .get(case_idx)
        .map(|c| c.name.clone())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| format!("Case {}", case_idx + 1))
}

/// Runs DOE across all specified `cases` (or `[0]` if empty), tagging each result with its case
/// index and name and streaming live progress / per-case completion on `tx`.
pub fn run_doe_cases(
    project: &Project,
    cases: &[usize],
    cancel: &AtomicBool,
    tx: Option<&Sender<OptMsg>>,
) -> Result<Vec<OptimizationResult>, String> {
    let setup = project
        .opt
        .as_ref()
        .ok_or_else(|| "project has no optimization/DOE setup".to_string())?;
    let list: Vec<usize> = if cases.is_empty() { vec![0] } else { cases.to_vec() };
    let total_cases = list.len();
    let mut out = Vec::with_capacity(total_cases);
    for (pos, &ci) in list.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let cname = case_label(project, ci);
        send_opt(
            tx,
            OptMsg::CaseStarted {
                case: ci,
                case_name: cname.clone(),
                case_pos: pos,
                case_total: total_cases,
            },
        );
        let case_proj = project_for_case(project, ci);
        let (itx, irx) = std::sync::mpsc::channel::<OptMsg>();
        let cname_f = cname.clone();
        let fwd = std::thread::scope(|s| {
            let h = s.spawn(move || {
                while let Ok(msg) = irx.recv() {
                    match msg {
                        OptMsg::Progress { done, total, best, stage } => {
                            let label = if total_cases > 1 {
                                format!("[{}/{}: {}] {}", pos + 1, total_cases, cname_f, stage)
                            } else {
                                stage
                            };
                            send_opt(tx, OptMsg::Progress { done, total, best, stage: label });
                        }
                        OptMsg::CandidateDone(c) => send_opt(tx, OptMsg::CandidateDone(c)),
                        OptMsg::Done(_) | OptMsg::CaseStarted { .. } | OptMsg::CaseDone(_) => {}
                    }
                }
            });
            let r = run_doe_with_setup(&case_proj, setup, cancel, Some(&itx));
            drop(itx);
            let _ = h.join();
            r
        });
        let mut res = fwd?;
        res.case = ci;
        res.case_name = cname;
        send_opt(tx, OptMsg::CaseDone(Box::new(res.clone())));
        out.push(res);
    }
    if let Some(mut primary) = out.first().cloned() {
        if out.len() > 1 {
            primary.peer_cases = out[1..].to_vec();
        }
        send_opt(tx, OptMsg::Done(Box::new(primary)));
    }
    Ok(out)
}

/// Runs parametric optimization across all specified `cases` (or `[0]` if empty), tagging each
/// result with its case index and name and streaming live progress / per-case completion on `tx`.
pub fn run_optimization_cases(
    project: &Project,
    cases: &[usize],
    cancel: &AtomicBool,
    tx: Option<&Sender<OptMsg>>,
) -> Result<Vec<OptimizationResult>, String> {
    let setup = project
        .opt
        .as_ref()
        .ok_or_else(|| "project has no optimization setup".to_string())?;
    let list: Vec<usize> = if cases.is_empty() { vec![0] } else { cases.to_vec() };
    let total_cases = list.len();
    let mut out = Vec::with_capacity(total_cases);
    for (pos, &ci) in list.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let cname = case_label(project, ci);
        send_opt(
            tx,
            OptMsg::CaseStarted {
                case: ci,
                case_name: cname.clone(),
                case_pos: pos,
                case_total: total_cases,
            },
        );
        let case_proj = project_for_case(project, ci);
        let (itx, irx) = std::sync::mpsc::channel::<OptMsg>();
        let cname_f = cname.clone();
        let fwd = std::thread::scope(|s| {
            let h = s.spawn(move || {
                while let Ok(msg) = irx.recv() {
                    match msg {
                        OptMsg::Progress { done, total, best, stage } => {
                            let label = if total_cases > 1 {
                                format!("[{}/{}: {}] {}", pos + 1, total_cases, cname_f, stage)
                            } else {
                                stage
                            };
                            send_opt(tx, OptMsg::Progress { done, total, best, stage: label });
                        }
                        OptMsg::CandidateDone(c) => send_opt(tx, OptMsg::CandidateDone(c)),
                        OptMsg::Done(_) | OptMsg::CaseStarted { .. } | OptMsg::CaseDone(_) => {}
                    }
                }
            });
            let r = run_optimization_with_setup(&case_proj, setup, cancel, Some(&itx));
            drop(itx);
            let _ = h.join();
            r
        });
        let mut res = fwd?;
        res.case = ci;
        res.case_name = cname;
        send_opt(tx, OptMsg::CaseDone(Box::new(res.clone())));
        out.push(res);
    }
    if let Some(mut primary) = out.first().cloned() {
        if out.len() > 1 {
            primary.peer_cases = out[1..].to_vec();
        }
        send_opt(tx, OptMsg::Done(Box::new(primary)));
    }
    Ok(out)
}

/// Runs Monte Carlo UQ across all specified `cases` (or `[0]` if empty), tagging each result with
/// its case index and name and streaming live progress / per-case completion on `tx`.
pub fn run_monte_carlo_cases(
    project: &Project,
    cases: &[usize],
    cancel: &AtomicBool,
    tx: Option<&Sender<McMsg>>,
) -> Result<Vec<MonteCarloResult>, String> {
    let setup = project
        .mc
        .as_ref()
        .ok_or_else(|| "project has no Monte Carlo setup".to_string())?;
    let list: Vec<usize> = if cases.is_empty() { vec![0] } else { cases.to_vec() };
    let total_cases = list.len();
    let mut out = Vec::with_capacity(total_cases);
    for (pos, &ci) in list.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let cname = case_label(project, ci);
        send_mc(
            tx,
            McMsg::CaseStarted {
                case: ci,
                case_name: cname.clone(),
                case_pos: pos,
                case_total: total_cases,
            },
        );
        let case_proj = project_for_case(project, ci);
        let (itx, irx) = std::sync::mpsc::channel::<McMsg>();
        let cname_f = cname.clone();
        let fwd = std::thread::scope(|s| {
            let h = s.spawn(move || {
                while let Ok(msg) = irx.recv() {
                    match msg {
                        McMsg::Progress { done, total, stage } => {
                            let label = if total_cases > 1 {
                                format!("[{}/{}: {}] {}", pos + 1, total_cases, cname_f, stage)
                            } else {
                                stage
                            };
                            send_mc(tx, McMsg::Progress { done, total, stage: label });
                        }
                        McMsg::Done(_) | McMsg::CaseStarted { .. } | McMsg::CaseDone(_) => {}
                    }
                }
            });
            let r = run_monte_carlo_with_setup(&case_proj, setup, cancel, Some(&itx));
            drop(itx);
            let _ = h.join();
            r
        });
        let mut res = fwd?;
        res.case = ci;
        res.case_name = cname;
        send_mc(tx, McMsg::CaseDone(Box::new(res.clone())));
        out.push(res);
    }
    if let Some(mut primary) = out.first().cloned() {
        if out.len() > 1 {
            primary.peer_cases = out[1..].to_vec();
        }
        send_mc(tx, McMsg::Done(Box::new(primary)));
    }
    Ok(out)
}

/// Runs a Design of Experiments (DOE) study reading `project.opt`.
pub fn run_doe(
    project: &Project,
    cancel: &AtomicBool,
    tx: Option<&Sender<OptMsg>>,
) -> Result<OptimizationResult, String> {
    let setup = project
        .opt
        .as_ref()
        .ok_or_else(|| "project has no optimization/DOE setup".to_string())?;
    run_doe_with_setup(project, setup, cancel, tx)
}

/// Runs a Design of Experiments (DOE) study using an explicit [`OptSetup`].
pub fn run_doe_with_setup(
    project: &Project,
    setup: &OptSetup,
    cancel: &AtomicBool,
    tx: Option<&Sender<OptMsg>>,
) -> Result<OptimizationResult, String> {
    let t0 = Instant::now();
    let codec = DomainCodec::new(setup.vars.clone())?;
    let d = codec.dim();
    if d == 0 {
        return Err("DOE requires at least one design variable".into());
    }
    let n = setup
        .settings
        .doe_samples
        .max(1)
        .min(setup.settings.max_evals.max(1));
    let units = sample_doe(setup.settings.doe_sampler, n, d, setup.settings.seed);
    let total = units.len();

    let mut log = Vec::new();
    if project.cases.cases.len() > 1 {
        log.push(DesignLogEntry {
            timestamp: format!("{:.2}s", t0.elapsed().as_secs_f64()),
            stage: "Setup".into(),
            summary: format!(
                "Project defines {} cases; DOE overrides and evaluates Case 0 only",
                project.cases.cases.len()
            ),
            verified: true,
        });
    }

    let (candidates, stopped_reason) = with_wall_watchdog(
        cancel,
        setup.settings.max_wall_s,
        t0,
        |local_cancel, timed_out| {
            let mut phys_list = Vec::with_capacity(total);
            let mut reqs = Vec::with_capacity(total);
            for (k, u) in units.iter().enumerate() {
                let phys = codec.decode(u);
                let ov = design_overrides(project, &codec, &phys);
                phys_list.push(phys);
                reqs.push(EvalRequest {
                    id: k,
                    overrides: ov,
                    mode: EvalMode::KpiOnly,
                });
            }

            let mut candidates = Vec::with_capacity(total);
            let mut best_scalar = None::<f64>;
            let objectives = &setup.objectives;
            let constraints = &setup.constraints;
            let selected_channels = opt_required_channels(project, setup);

            if !local_cancel.load(Ordering::Relaxed) {
                run_eval_async_map_selected(
                    project,
                    None,
                    selected_channels,
                    local_cancel,
                    reqs,
                    |req, out| {
                        if is_stopped_res(&out.result) {
                            return None;
                        }
                        Some(eval_case_kpis(
                            out.id,
                            phys_list[req.id].clone(),
                            &req.overrides,
                            &out.result,
                            objectives,
                            constraints,
                        ))
                    },
                    |maybe_cand| {
                        if let Some(cand) = maybe_cand {
                            if matches!(cand.status, EvalStatus::Ok) && cand.feasible {
                                let s = scalarize_min(objectives, &cand.objectives);
                                best_scalar = Some(best_scalar.map_or(s, |b| b.min(s)));
                            }
                            send_opt(tx, OptMsg::CandidateDone(Box::new(cand.clone())));
                            candidates.push(cand);
                            send_opt(
                                tx,
                                OptMsg::Progress {
                                    done: candidates.len(),
                                    total,
                                    best: best_scalar,
                                    stage: "DOE".into(),
                                },
                            );
                        }
                        Vec::new()
                    },
                );
            }
            candidates.sort_by_key(|c| c.id);
            let reason = if cancel.load(Ordering::Relaxed) {
                Some("cancelled".into())
            } else if timed_out.load(Ordering::Relaxed)
                || (candidates.len() < total
                    && t0.elapsed().as_secs_f64() >= setup.settings.max_wall_s)
            {
                Some("max_wall_s reached".into())
            } else {
                None
            };
            (candidates, reason)
        },
    );

    log.push(DesignLogEntry {
        timestamp: format!("{:.2}s", t0.elapsed().as_secs_f64()),
        stage: "DOE".into(),
        summary: format!(
            "Evaluated {} samples with {:?}",
            candidates.len(),
            setup.settings.doe_sampler
        ),
        verified: true,
    });
    let res = finalize_opt_result(
        &codec,
        setup,
        format!("DOE ({:?})", setup.settings.doe_sampler),
        candidates,
        Vec::new(),
        t0.elapsed().as_secs_f64(),
        stopped_reason,
        log,
    );
    send_opt(tx, OptMsg::Done(Box::new(res.clone())));
    Ok(res)
}

fn resolve_opt_method(setup: &OptSetup, codec: &DomainCodec) -> OptMethod {
    if setup.settings.method != OptMethod::Auto {
        return setup.settings.method;
    }
    let d = codec.dim();
    let max_evals = setup.settings.max_evals;
    if setup.objectives.len() > 1 {
        if max_evals <= 96 && d <= 8 && codec.all_continuous() {
            OptMethod::BayesianOpt
        } else {
            OptMethod::Nsga2
        }
    } else if setup.settings.use_gradients == GradMode::On && codec.all_continuous() {
        OptMethod::LbfgsB
    } else if max_evals <= 150 && d <= 15 && codec.all_continuous() {
        OptMethod::BayesianOpt
    } else if d <= 6 && codec.all_continuous() && setup.constraints.is_empty() && max_evals <= 250
    {
        OptMethod::Bobyqa
    } else {
        OptMethod::CmaEs
    }
}

struct BatchEvalCtx<'a> {
    project: &'a Project,
    codec: &'a DomainCodec,
    setup: &'a OptSetup,
    rdo: Option<&'a RdoSetup>,
    selected_channels: Option<Arc<Vec<String>>>,
    cancel: &'a AtomicBool,
    tx: Option<&'a Sender<OptMsg>>,
    t0: Instant,
}

#[derive(Default)]
struct OptEvalState {
    cache: HashMap<EvalKey, Candidate>,
    next_id: usize,
    rdo_sims: usize,
}

fn eval_batch_units(
    ctx: &BatchEvalCtx<'_>,
    state: &mut OptEvalState,
    units: &[Vec<f64>],
) -> Vec<(Vec<f64>, Candidate)> {
    if units.is_empty()
        || ctx.cancel.load(Ordering::Relaxed)
        || ctx.t0.elapsed().as_secs_f64() >= ctx.setup.settings.max_wall_s
    {
        return Vec::new();
    }

    enum SlotKind {
        Cached(Candidate),
        Unique { u_idx: usize },
        BatchDup { id: usize, u_idx: usize },
    }

    let mut slots = Vec::with_capacity(units.len());
    let mut batch_seen: HashMap<EvalKey, usize> = HashMap::new();
    let mut unique_phys: Vec<Vec<f64>> = Vec::new();
    let mut unique_ov: Vec<Vec<(String, f64)>> = Vec::new();
    let mut unique_keys: Vec<EvalKey> = Vec::new();
    let mut unique_ids: Vec<usize> = Vec::new();

    for u in units {
        let id = state.next_id;
        state.next_id += 1;
        let phys = ctx.codec.decode(u);
        let ov = design_overrides(ctx.project, ctx.codec, &phys);
        let key = overrides_cache_key(&ov);
        if let Some(cached) = state.cache.get(&key) {
            let mut hit = cached.clone();
            hit.id = id;
            hit.wall_time = 0.0;
            slots.push(SlotKind::Cached(hit));
        } else if let Some(&u_idx) = batch_seen.get(&key) {
            slots.push(SlotKind::BatchDup { id, u_idx });
        } else {
            let u_idx = unique_keys.len();
            batch_seen.insert(key.clone(), u_idx);
            unique_keys.push(key);
            unique_phys.push(phys);
            unique_ov.push(ov);
            unique_ids.push(id);
            slots.push(SlotKind::Unique { u_idx });
        }
    }

    let objectives = &ctx.setup.objectives;
    let constraints = &ctx.setup.constraints;

    let unique_cands: Vec<Option<Candidate>> = if unique_keys.is_empty() {
        Vec::new()
    } else if let Some(rdo) = ctx.rdo {
        let m_rdo = rdo.unc_overrides.len();
        let mut reqs = Vec::with_capacity(unique_keys.len() * m_rdo);
        for u_idx in 0..unique_keys.len() {
            for k in 0..m_rdo {
                let ov = merge_rdo_overrides(
                    &unique_ov[u_idx],
                    &rdo.unc_overrides[k],
                    &rdo.means_case_unit,
                );
                reqs.push(EvalRequest {
                    id: u_idx * m_rdo + k,
                    overrides: ov,
                    mode: EvalMode::KpiOnly,
                });
            }
        }
        let flat_samples: Vec<Option<RdoSampleOutcome>> = run_eval_batch_map_selected(
            ctx.project,
            &reqs,
            ctx.selected_channels.clone(),
            ctx.cancel,
            None,
            |_, req, out| {
                if is_stopped_res(&out.result) {
                    return None;
                }
                let c = eval_case_kpis(
                    out.id,
                    Vec::new(),
                    &req.overrides,
                    &out.result,
                    objectives,
                    constraints,
                );
                Some(RdoSampleOutcome {
                    ok: matches!(c.status, EvalStatus::Ok),
                    objectives: c.objectives,
                    constraints: c.constraints,
                    wall_time: c.wall_time,
                })
            },
        );
        state.rdo_sims += flat_samples.iter().filter(|s| s.is_some()).count();
        let mut agg = Vec::with_capacity(unique_keys.len());
        for (u_idx, chunk) in flat_samples.chunks(m_rdo).enumerate() {
            if chunk.len() < m_rdo || chunk.iter().any(|s| s.is_none()) {
                agg.push(None);
            } else {
                agg.push(Some(aggregate_rdo_chunk(
                    unique_ids[u_idx],
                    unique_phys[u_idx].clone(),
                    chunk,
                    objectives,
                    constraints,
                    rdo.sigma_weight,
                )));
            }
        }
        agg
    } else {
        // Pre-check parametric CAD regeneration & interference guard per unique candidate so
        // invalid B-rep or clashing designs return clean infeasible candidates without aborting
        // optimization or wasting solver runtime.
        let mut out_cands: Vec<Option<Candidate>> = vec![None; unique_keys.len()];
        let mut active_indices: Vec<usize> = Vec::with_capacity(unique_keys.len());
        let mut reqs: Vec<EvalRequest> = Vec::with_capacity(unique_keys.len());
        for u_idx in 0..unique_keys.len() {
            if let Some(infeas) = cad_preflight_candidate(
                ctx.project,
                ctx.setup,
                unique_ids[u_idx],
                &unique_phys[u_idx],
                &unique_ov[u_idx],
            ) {
                out_cands[u_idx] = Some(infeas);
            } else {
                active_indices.push(u_idx);
                reqs.push(EvalRequest {
                    id: unique_ids[u_idx],
                    overrides: unique_ov[u_idx].clone(),
                    mode: EvalMode::KpiOnly,
                });
            }
        }
        if !reqs.is_empty() {
            let phys_ref = &unique_phys;
            let active_ref = &active_indices;
            let solved = run_eval_batch_map_selected(
                ctx.project,
                &reqs,
                ctx.selected_channels.clone(),
                ctx.cancel,
                None,
                |k, req, out| {
                if is_stopped_res(&out.result) {
                    return None;
                }
                let u_idx = active_ref[k];
                Some(eval_case_kpis(
                    out.id,
                    phys_ref[u_idx].clone(),
                    &req.overrides,
                    &out.result,
                    objectives,
                    constraints,
                ))
            });
            for (k, cand_opt) in solved.into_iter().enumerate() {
                out_cands[active_indices[k]] = cand_opt;
            }
        }
        out_cands
    };

    for (u_idx, maybe_cand) in unique_cands.iter().enumerate() {
        if let Some(cand) = maybe_cand {
            state.cache.insert(unique_keys[u_idx].clone(), cand.clone());
        }
    }

    let mut out = Vec::with_capacity(units.len());
    for (k, slot) in slots.into_iter().enumerate() {
        let cand_opt = match slot {
            SlotKind::Cached(c) => Some(c),
            SlotKind::Unique { u_idx } => unique_cands[u_idx].clone(),
            SlotKind::BatchDup { id, u_idx } => unique_cands[u_idx].clone().map(|mut c| {
                c.id = id;
                c.wall_time = 0.0;
                c
            }),
        };
        if let Some(cand) = cand_opt {
            send_opt(ctx.tx, OptMsg::CandidateDone(Box::new(cand.clone())));
            out.push((units[k].clone(), cand));
        }
    }
    out
}

/// Runs parametric optimization reading `project.opt`.
pub fn run_optimization(
    project: &Project,
    cancel: &AtomicBool,
    tx: Option<&Sender<OptMsg>>,
) -> Result<OptimizationResult, String> {
    let setup = project
        .opt
        .as_ref()
        .ok_or_else(|| "project has no optimization setup".to_string())?;
    run_optimization_with_setup(project, setup, cancel, tx)
}

struct BoGpFit {
    obj_gps: Vec<GaussianProcess>,
    con_gps: Vec<(usize, GaussianProcess)>,
    fail_gp: Option<GaussianProcess>,
    f_best: Option<f64>,
    best_prog: Option<f64>,
    p_pts: Vec<Vec<f64>>,
    ref_pt: Vec<f64>,
}

fn bo_compute_incumbent_and_ref(
    setup: &OptSetup,
    candidates: &[Candidate],
) -> (Option<f64>, Option<f64>, Vec<Vec<f64>>, Vec<f64>) {
    let k_obj = setup.objectives.len();
    let mut f_best = None::<f64>;
    let mut best_prog = None::<f64>;
    let mut p_pts: Vec<Vec<f64>> = Vec::new();
    let mut max_vals = vec![f64::NEG_INFINITY; k_obj];
    let mut min_vals = vec![f64::INFINITY; k_obj];
    for c in candidates {
        if matches!(c.status, EvalStatus::Ok) {
            let mo = objs_to_min(&setup.objectives, &c.objectives);
            for j in 0..k_obj {
                max_vals[j] = max_vals[j].max(mo[j]);
                min_vals[j] = min_vals[j].min(mo[j]);
            }
            if c.feasible {
                let sc_prog = scalarize_min(&setup.objectives, &c.objectives);
                best_prog = Some(best_prog.map_or(sc_prog, |b| b.min(sc_prog)));
                let sc_bo = if k_obj == 1 { mo[0] } else { sc_prog };
                f_best = Some(f_best.map_or(sc_bo, |b| b.min(sc_bo)));
                p_pts.push(mo);
            }
        }
    }
    let ref_pt: Vec<f64> = (0..k_obj)
        .map(|j| {
            if !max_vals[j].is_finite() || !min_vals[j].is_finite() {
                1.0
            } else {
                let margin = (max_vals[j] - min_vals[j])
                    .max(max_vals[j].abs() * 1e-3)
                    .max(1e-9);
                max_vals[j] + 0.1 * margin
            }
        })
        .collect();
    (f_best, best_prog, p_pts, ref_pt)
}

#[allow(clippy::too_many_arguments)]
fn fit_bo_gps(
    setup: &OptSetup,
    train_u: &[Vec<f64>],
    train_objs: &[Vec<f64>],
    train_cons: &[Vec<f64>],
    fail_u: &[Vec<f64>],
    candidates: &[Candidate],
    o_restarts: usize,
    c_restarts: usize,
    prev: Option<&BoGpFit>,
) -> BoGpFit {
    let seed = setup.settings.seed;
    let warm_o: Vec<Option<Vec<f64>>> = prev
        .map(|p| p.obj_gps.iter().map(|g| Some(g.theta())).collect())
        .unwrap_or_default();
    let mut warm_c: Vec<Option<Vec<f64>>> = vec![None; setup.constraints.len()];
    if let Some(p) = prev {
        for (m, g) in &p.con_gps {
            if *m < warm_c.len() {
                warm_c[*m] = Some(g.theta());
            }
        }
    }
    let warm_f: Option<Vec<f64>> = prev.and_then(|p| p.fail_gp.as_ref().map(|g| g.theta()));

    let (ogps_res, (cgps_res, fail_gp)) = crate::opt::opt_par_install(|| {
        rayon::join(
            || {
                (0..train_objs.len())
                    .into_par_iter()
                    .map(|m| {
                        let wt = warm_o.get(m).and_then(|w| w.as_deref());
                        GaussianProcess::fit_warm(
                            train_u,
                            &train_objs[m],
                            MeanKind::Universal,
                            o_restarts,
                            seed ^ (m as u64 + 1),
                            wt,
                        )
                    })
                    .collect::<Vec<_>>()
            },
            || {
                rayon::join(
                    || {
                        (0..train_cons.len())
                            .into_par_iter()
                            .map(|m| {
                                let wt = warm_c.get(m).and_then(|w| w.as_deref());
                                GaussianProcess::fit_warm(
                                    train_u,
                                    &train_cons[m],
                                    MeanKind::Ordinary,
                                    c_restarts,
                                    seed ^ ((m + 100) as u64),
                                    wt,
                                )
                            })
                            .collect::<Vec<_>>()
                    },
                    || {
                        if fail_u.is_empty() {
                            None
                        } else {
                            let mut cls_x = Vec::with_capacity(train_u.len() + fail_u.len());
                            cls_x.extend_from_slice(train_u);
                            cls_x.extend_from_slice(fail_u);
                            let mut cls_y = vec![-1.0; train_u.len()];
                            cls_y.resize(train_u.len() + fail_u.len(), 1.0);
                            GaussianProcess::fit_warm(
                                &cls_x,
                                &cls_y,
                                MeanKind::Ordinary,
                                c_restarts,
                                seed ^ 0xFA11,
                                warm_f.as_deref(),
                            )
                            .ok()
                        }
                    },
                )
            },
        )
    });

    let obj_gps: Vec<GaussianProcess> = ogps_res.into_iter().filter_map(Result::ok).collect();
    let con_gps: Vec<(usize, GaussianProcess)> = cgps_res
        .into_iter()
        .enumerate()
        .filter_map(|(m, r)| r.ok().map(|g| (m, g)))
        .collect();
    let (f_best, best_prog, p_pts, ref_pt) = bo_compute_incumbent_and_ref(setup, candidates);
    BoGpFit {
        obj_gps,
        con_gps,
        fail_gp,
        f_best,
        best_prog,
        p_pts,
        ref_pt,
    }
}

fn combined_con_gps(
    con_gps: &[(usize, GaussianProcess)],
    fail_gp: Option<&GaussianProcess>,
) -> Vec<GaussianProcess> {
    let mut out: Vec<GaussianProcess> = con_gps.iter().map(|(_, g)| g.clone()).collect();
    if let Some(fg) = fail_gp {
        out.push(fg.clone());
    }
    out
}

fn update_bo_gps_believer(
    bo: &mut BoGpFit,
    setup: &OptSetup,
    u: &[f64],
    cand: &Candidate,
    is_new_ok: bool,
    is_new_fail: bool,
) {
    if is_new_ok {
        let min_o = objs_to_min(&setup.objectives, &cand.objectives);
        for (m, gp) in bo.obj_gps.iter_mut().enumerate() {
            if let Ok(next_gp) = gp.update_believer(u, min_o[m]) {
                *gp = next_gp;
            }
        }
        for (m, gp) in &mut bo.con_gps {
            if let Some(&val) = cand.constraints.get(*m)
                && let Ok(next_gp) = gp.update_believer(u, val)
            {
                *gp = next_gp;
            }
        }
        if let Some(fg) = bo.fail_gp.as_mut()
            && let Ok(next_gp) = fg.update_believer(u, -1.0)
        {
            *fg = next_gp;
        }
    } else if is_new_fail
        && let Some(fg) = bo.fail_gp.as_mut()
        && let Ok(next_gp) = fg.update_believer(u, 1.0)
    {
        *fg = next_gp;
    }
}

fn cma_min_std_from_codec(codec: &DomainCodec) -> Vec<f64> {
    codec
        .vars()
        .iter()
        .map(|v| match &v.kind {
            VarKind::Integer { lo, hi } => 0.2 / (*hi - *lo + 1).max(1) as f64,
            VarKind::Discrete(vals) => 0.2 / vals.len().max(1) as f64,
            VarKind::Continuous { .. } => 0.0,
        })
        .collect()
}

/// Runs parametric optimization using an explicit [`OptSetup`].
pub fn run_optimization_with_setup(
    project: &Project,
    setup: &OptSetup,
    cancel: &AtomicBool,
    tx: Option<&Sender<OptMsg>>,
) -> Result<OptimizationResult, String> {
    let t0 = Instant::now();
    let codec = DomainCodec::new(setup.vars.clone())?;
    let d = codec.dim();
    if d == 0 {
        return Err("optimization requires at least one design variable".into());
    }
    if setup.objectives.is_empty() {
        return Err("optimization requires at least one objective".into());
    }
    let max_evals = setup.settings.max_evals.max(1);
    let method = resolve_opt_method(setup, &codec);
    let mut log: Vec<DesignLogEntry> = Vec::new();

    if project.cases.cases.len() > 1 {
        log.push(DesignLogEntry {
            timestamp: format!("{:.2}s", t0.elapsed().as_secs_f64()),
            stage: "Setup".into(),
            summary: format!(
                "Project defines {} cases; optimization overrides and evaluates Case 0 only",
                project.cases.cases.len()
            ),
            verified: true,
        });
    }

    // Optional RDO perturbation setup
    let rdo_setup: Option<RdoSetup> = if setup.settings.rdo_sigma_weight > 0.0 {
        if let Some(mc) = &project.mc
            && !mc.vars.is_empty()
        {
            let (cop, _) = GaussianCopula::new(&mc.vars, &mc.correlations)?;
            let n_rdo = setup.settings.rdo_samples.max(4);
            let rdo_u =
                sample_unit(McSampler::Sobol, n_rdo, cop.dim(), setup.settings.seed ^ 0x5244_4f);
            let means_case_unit: Vec<f64> = mc
                .vars
                .iter()
                .map(|v| {
                    convert_to_case_unit(
                        project,
                        &v.param,
                        &v.unit,
                        dist_mean(&v.dist),
                    )
                })
                .collect();
            let unc_overrides: Vec<Vec<(String, f64)>> = rdo_u
                .iter()
                .map(|ru| {
                    let unc_phys = cop.to_physical_from_unit(ru);
                    uncertain_overrides(project, &mc.vars, &unc_phys)
                })
                .collect();
            Some(RdoSetup {
                means_case_unit,
                unc_overrides,
                sigma_weight: setup.settings.rdo_sigma_weight,
            })
        } else {
            log.push(DesignLogEntry {
                timestamp: format!("{:.2}s", t0.elapsed().as_secs_f64()),
                stage: "RDO Warning".into(),
                summary: "rdo_sigma_weight > 0 but project.mc is missing or has no uncertain variables; running deterministic optimization".into(),
                verified: true,
            });
            None
        }
    } else {
        None
    };
    let use_rdo = rdo_setup.is_some();

    struct LbfgsbGradDiag {
        adjoint_domain: Option<&'static str>,
        adjoint_evals: usize,
        fd_evals: usize,
        fallback_reason: Option<String>,
    }

    let (adjoint_ev, initial_fallback): (Option<AdjointEvaluator>, Option<String>) =
        if matches!(method, OptMethod::LbfgsB) {
            match adjoint_dispatch::try_prepare_adjoint(project, setup, &codec, use_rdo) {
                Ok(ev) => (Some(ev), None),
                Err(reason) => (None, Some(reason)),
            }
        } else {
            (None, None)
        };
    let adjoint_domain_label = adjoint_ev.as_ref().map(|ev| ev.domain_label());

    let (candidates, surrogate_diag, rdo_sims, stopped_reason, lbfgsb_diag) = with_wall_watchdog(
        cancel,
        setup.settings.max_wall_s,
        t0,
        |local_cancel, timed_out| {
            let mut candidates: Vec<Candidate> = Vec::new();
            let mut surrogate_diag: Vec<SurrogateDiagnostics> = Vec::new();
            let mut eval_state = OptEvalState::default();
            let mut lbfgsb_diag: Option<LbfgsbGradDiag> = None;

            let selected_channels = opt_required_channels(project, setup);
            let batch_ctx = BatchEvalCtx {
                project,
                codec: &codec,
                setup,
                rdo: rdo_setup.as_ref(),
                selected_channels: selected_channels.clone(),
                cancel: local_cancel,
                tx,
                t0,
            };

            match method {
                OptMethod::Auto => unreachable!(),
                OptMethod::BayesianOpt | OptMethod::MultiFidelity => {
                    let n_doe = setup
                        .settings
                        .doe_samples
                        .max(2 * d + 2)
                        .min(max_evals.saturating_sub(1).max(1));
                    let mut doe_u =
                        sample_doe(setup.settings.doe_sampler, n_doe, d, setup.settings.seed);
                    if let Some(u0) = codec.initial_unit()
                        && !doe_u.is_empty()
                    {
                        doe_u[0] = u0;
                    }
                    let doe_u: Vec<Vec<f64>> =
                        doe_u.into_iter().map(|u| codec.snap_unit(&u)).collect();
                    let doe_res = eval_batch_units(&batch_ctx, &mut eval_state, &doe_u);

                    let mut train_u: Vec<Vec<f64>> = Vec::new();
                    let mut train_objs: Vec<Vec<f64>> = vec![Vec::new(); setup.objectives.len()];
                    let mut train_cons: Vec<Vec<f64>> = vec![Vec::new(); setup.constraints.len()];
                    let mut fail_u: Vec<Vec<f64>> = Vec::new();
                    let mut seen_train_keys: HashSet<EvalKey> = HashSet::new();

                    let record_sample = |u: &[f64],
                                         cand: &Candidate,
                                         train_u: &mut Vec<Vec<f64>>,
                                         train_objs: &mut [Vec<f64>],
                                         train_cons: &mut [Vec<f64>],
                                         fail_u: &mut Vec<Vec<f64>>,
                                         seen_keys: &mut HashSet<EvalKey>|
                     -> (bool, bool, bool) {
                        let u_snap = codec.snap_unit(u);
                        let ov = design_overrides(project, &codec, &cand.params);
                        let key = overrides_cache_key(&ov);
                        if !seen_keys.insert(key) {
                            return (false, false, false);
                        }
                        if matches!(cand.status, EvalStatus::Ok) {
                            train_u.push(u_snap);
                            let min_o = objs_to_min(&setup.objectives, &cand.objectives);
                            for (m, val) in min_o.into_iter().enumerate() {
                                train_objs[m].push(val);
                            }
                            for (m, &val) in cand.constraints.iter().enumerate() {
                                train_cons[m].push(val);
                            }
                            (true, false, false)
                        } else {
                            let first = fail_u.is_empty();
                            fail_u.push(u_snap);
                            (false, true, first)
                        }
                    };

                    for (u, cand) in doe_res {
                        record_sample(
                            &u,
                            &cand,
                            &mut train_u,
                            &mut train_objs,
                            &mut train_cons,
                            &mut fail_u,
                            &mut seen_train_keys,
                        );
                        candidates.push(cand);
                    }
                    log.push(DesignLogEntry {
                        timestamp: format!("{:.2}s", t0.elapsed().as_secs_f64()),
                        stage: "DOE".into(),
                        summary: format!("Initial {} samples complete", candidates.len()),
                        verified: true,
                    });

                    if method == OptMethod::MultiFidelity
                        && candidates.len() < max_evals
                        && !local_cancel.load(Ordering::Relaxed)
                        && t0.elapsed().as_secs_f64() < setup.settings.max_wall_s
                        && train_u.len() >= 2
                    {
                        let k_obj = setup.objectives.len();
                        let k_con = setup.constraints.len();
                        let (obj_res, con_res) = crate::opt::opt_par_install(|| {
                            rayon::join(
                                || {
                                    (0..k_obj)
                                        .into_par_iter()
                                        .map(|m| {
                                            SurrogateModel::fit_from_candidates(
                                                setup.settings.surrogate.kind,
                                                &candidates,
                                                &codec,
                                                SurrogateTarget::Objective(m),
                                                &setup.settings.surrogate,
                                                setup.settings.seed ^ (m as u64 + 1),
                                            )
                                        })
                                        .collect::<Vec<_>>()
                                },
                                || {
                                    (0..k_con)
                                        .into_par_iter()
                                        .map(|m| {
                                            SurrogateModel::fit_from_candidates(
                                                setup.settings.surrogate.kind,
                                                &candidates,
                                                &codec,
                                                SurrogateTarget::Constraint(m),
                                                &setup.settings.surrogate,
                                                setup.settings.seed ^ ((m + 100) as u64),
                                            )
                                        })
                                        .collect::<Vec<_>>()
                                },
                            )
                        });
                        let obj_surrs: Vec<SurrogateModel> =
                            obj_res.into_iter().filter_map(Result::ok).collect();
                        let con_surrs: Vec<SurrogateModel> =
                            con_res.into_iter().filter_map(Result::ok).collect();

                        if obj_surrs.len() == k_obj && con_surrs.len() == k_con {
                            for (m, s) in obj_surrs.iter().enumerate() {
                                surrogate_diag.push(s.diagnostics(&setup.objectives[m].name));
                            }
                            for (m, s) in con_surrs.iter().enumerate() {
                                surrogate_diag.push(s.diagnostics(&setup.constraints[m].name));
                            }
                            let verify_k = setup
                                .settings
                                .surrogate
                                .verify_top_k
                                .max(1)
                                .min(max_evals - candidates.len());
                            let screened = screen_surrogate(
                                &codec,
                                &obj_surrs,
                                &con_surrs,
                                &setup.objectives,
                                &setup.constraints,
                                (256 * d).clamp(256, 2048),
                                verify_k,
                                setup.settings.seed,
                            );
                            let screen_u: Vec<Vec<f64>> = screened
                                .iter()
                                .map(|c| codec.snap_unit(&codec.encode(&c.params)))
                                .collect();
                            if !screen_u.is_empty() {
                                let verified_batch =
                                    eval_batch_units(&batch_ctx, &mut eval_state, &screen_u);
                                let n_ver = verified_batch.len();
                                for (u, cand) in verified_batch {
                                    record_sample(
                                        &u,
                                        &cand,
                                        &mut train_u,
                                        &mut train_objs,
                                        &mut train_cons,
                                        &mut fail_u,
                                        &mut seen_train_keys,
                                    );
                                    candidates.push(cand);
                                }
                                log.push(DesignLogEntry {
                                    timestamp: format!("{:.2}s", t0.elapsed().as_secs_f64()),
                                    stage: "Coarse-to-Fine Screening".into(),
                                    summary: format!(
                                        "Screened {:?} surrogate and verified {} candidates",
                                        setup.settings.surrogate.kind, n_ver
                                    ),
                                    verified: true,
                                });
                            }
                        } else {
                            log.push(DesignLogEntry {
                                timestamp: format!("{:.2}s", t0.elapsed().as_secs_f64()),
                                stage: "Coarse-to-Fine Screening".into(),
                                summary: format!(
                                    "Skipped {:?} surrogate screening: fitted {}/{} objective and {}/{} constraint surrogates",
                                    setup.settings.surrogate.kind,
                                    obj_surrs.len(),
                                    k_obj,
                                    con_surrs.len(),
                                    k_con,
                                ),
                                verified: false,
                            });
                        }
                    }

                    if candidates.len() < max_evals
                        && !local_cancel.load(Ordering::Relaxed)
                        && t0.elapsed().as_secs_f64() < setup.settings.max_wall_s
                        && train_u.len() >= 2
                    {
                        let workers = if setup.settings.batch_size > 0 {
                            setup.settings.batch_size
                        } else {
                            eval_worker_count(project, max_evals - candidates.len()).max(1)
                        };

                        let mut bo_fit = fit_bo_gps(
                            setup,
                            &train_u,
                            &train_objs,
                            &train_cons,
                            &fail_u,
                            &candidates,
                            3,
                            2,
                            None,
                        );

                        if !use_rdo
                            && !setup.settings.deterministic
                            && bo_fit.obj_gps.len() == setup.objectives.len()
                        {
                            let refit_every = workers.max(1).min(4);
                            let mut since_refit = 0usize;
                            let objectives = &setup.objectives;
                            let constraints = &setup.constraints;

                            while candidates.len() < max_evals
                                && !local_cancel.load(Ordering::Relaxed)
                                && t0.elapsed().as_secs_f64() < setup.settings.max_wall_s
                                && bo_fit.obj_gps.len() == setup.objectives.len()
                            {
                                let rem = max_evals - candidates.len();
                                let init_batch = workers.min(rem);
                                let suggest_cons =
                                    combined_con_gps(&bo_fit.con_gps, bo_fit.fail_gp.as_ref());
                                let init_picks = bo::suggest_batch(
                                    &bo_fit.obj_gps,
                                    &suggest_cons,
                                    bo_fit.f_best,
                                    &bo_fit.p_pts,
                                    &bo_fit.ref_pt,
                                    &[],
                                    init_batch,
                                    d,
                                    candidates.len(),
                                    setup.settings.seed,
                                );
                                if init_picks.is_empty() {
                                    break;
                                }
                                let mut pending_map: BTreeMap<usize, (Vec<f64>, EvalKey)> =
                                    BTreeMap::new();
                                let mut init_reqs = Vec::with_capacity(init_picks.len());
                                let mut any_hit = false;
                                for raw_u in init_picks {
                                    if candidates.len() + init_reqs.len() >= max_evals {
                                        break;
                                    }
                                    let u = codec.snap_unit(&raw_u);
                                    let ov = design_overrides(project, &codec, &codec.decode(&u));
                                    let key = overrides_cache_key(&ov);
                                    if let Some(cached) = eval_state.cache.get(&key) {
                                        let hit_id = eval_state.next_id;
                                        eval_state.next_id += 1;
                                        let mut hit = cached.clone();
                                        hit.id = hit_id;
                                        hit.wall_time = 0.0;
                                        send_opt(tx, OptMsg::CandidateDone(Box::new(hit.clone())));
                                        candidates.push(hit);
                                        any_hit = true;
                                        continue;
                                    }
                                    if pending_map.values().any(|(_, pk)| *pk == key) {
                                        continue;
                                    }
                                    let id = eval_state.next_id;
                                    eval_state.next_id += 1;
                                    pending_map.insert(id, (u, key));
                                    init_reqs.push(EvalRequest {
                                        id,
                                        overrides: ov,
                                        mode: EvalMode::KpiOnly,
                                    });
                                }
                                if any_hit {
                                    send_opt(
                                        tx,
                                        OptMsg::Progress {
                                            done: candidates.len(),
                                            total: max_evals,
                                            best: bo_fit.best_prog,
                                            stage: "BO".into(),
                                        },
                                    );
                                }
                                if init_reqs.is_empty() {
                                    if !any_hit {
                                        break;
                                    }
                                    continue;
                                }
                                let mut issued = candidates.len() + init_reqs.len();

                                run_eval_async_map_selected(
                                    project,
                                    Some(workers),
                                    selected_channels.clone(),
                                    local_cancel,
                                    init_reqs,
                                    |req, out| {
                                        if is_stopped_res(&out.result) {
                                            return (req.id, None);
                                        }
                                        (
                                            req.id,
                                            Some(eval_case_kpis(
                                                out.id,
                                                Vec::new(),
                                                &req.overrides,
                                                &out.result,
                                                objectives,
                                                constraints,
                                            )),
                                        )
                                    },
                                    |(id, maybe_cand)| {
                                        let Some((u, key)) = pending_map.remove(&id) else {
                                            return Vec::new();
                                        };
                                        let Some(mut cand) = maybe_cand else {
                                            return Vec::new();
                                        };
                                        cand.params = codec.decode(&u);
                                        eval_state.cache.insert(key, cand.clone());
                                        let (is_new_ok, is_new_fail, had_first_fail) =
                                            record_sample(
                                                &u,
                                                &cand,
                                                &mut train_u,
                                                &mut train_objs,
                                                &mut train_cons,
                                                &mut fail_u,
                                                &mut seen_train_keys,
                                            );
                                        send_opt(tx, OptMsg::CandidateDone(Box::new(cand.clone())));
                                        candidates.push(cand);
                                        (
                                            bo_fit.f_best,
                                            bo_fit.best_prog,
                                            bo_fit.p_pts,
                                            bo_fit.ref_pt,
                                        ) = bo_compute_incumbent_and_ref(setup, &candidates);
                                        send_opt(
                                            tx,
                                            OptMsg::Progress {
                                                done: candidates.len(),
                                                total: max_evals,
                                                best: bo_fit.best_prog,
                                                stage: "BO".into(),
                                            },
                                        );

                                        if issued >= max_evals
                                            || local_cancel.load(Ordering::Relaxed)
                                            || t0.elapsed().as_secs_f64()
                                                >= setup.settings.max_wall_s
                                            || bo_fit.obj_gps.len() != objectives.len()
                                        {
                                            return Vec::new();
                                        }

                                        since_refit += 1;
                                        if since_refit >= refit_every || had_first_fail {
                                            bo_fit = fit_bo_gps(
                                                setup,
                                                &train_u,
                                                &train_objs,
                                                &train_cons,
                                                &fail_u,
                                                &candidates,
                                                2,
                                                2,
                                                Some(&bo_fit),
                                            );
                                            since_refit = 0;
                                        } else if let Some(last_cand) = candidates.last() {
                                            update_bo_gps_believer(
                                                &mut bo_fit,
                                                setup,
                                                &u,
                                                last_cand,
                                                is_new_ok,
                                                is_new_fail,
                                            );
                                        }
                                        if bo_fit.obj_gps.len() != objectives.len() {
                                            return Vec::new();
                                        }

                                        let mut next_reqs = Vec::new();
                                        let mut hits_here = 0usize;
                                        while issued < max_evals && hits_here < 8 {
                                            let pending_u: Vec<Vec<f64>> = pending_map
                                                .values()
                                                .map(|(pu, _)| pu.clone())
                                                .collect();
                                            let suggest_cons = combined_con_gps(
                                                &bo_fit.con_gps,
                                                bo_fit.fail_gp.as_ref(),
                                            );
                                            let next_u = bo::suggest_batch(
                                                &bo_fit.obj_gps,
                                                &suggest_cons,
                                                bo_fit.f_best,
                                                &bo_fit.p_pts,
                                                &bo_fit.ref_pt,
                                                &pending_u,
                                                1,
                                                d,
                                                issued,
                                                setup.settings.seed ^ (hits_here as u64),
                                            );
                                            let Some(raw_pick) = next_u.into_iter().next() else {
                                                break;
                                            };
                                            let u_pick = codec.snap_unit(&raw_pick);
                                            let next_ov = design_overrides(
                                                project,
                                                &codec,
                                                &codec.decode(&u_pick),
                                            );
                                            let next_key = overrides_cache_key(&next_ov);
                                            if let Some(cached) = eval_state.cache.get(&next_key) {
                                                let hit_id = eval_state.next_id;
                                                eval_state.next_id += 1;
                                                issued += 1;
                                                hits_here += 1;
                                                let mut hit = cached.clone();
                                                hit.id = hit_id;
                                                hit.wall_time = 0.0;
                                                send_opt(
                                                    tx,
                                                    OptMsg::CandidateDone(Box::new(hit.clone())),
                                                );
                                                candidates.push(hit);
                                                send_opt(
                                                    tx,
                                                    OptMsg::Progress {
                                                        done: candidates.len(),
                                                        total: max_evals,
                                                        best: bo_fit.best_prog,
                                                        stage: "BO".into(),
                                                    },
                                                );
                                                continue;
                                            }
                                            if pending_map.values().any(|(_, pk)| *pk == next_key) {
                                                break;
                                            }
                                            let req_id = eval_state.next_id;
                                            eval_state.next_id += 1;
                                            issued += 1;
                                            pending_map.insert(req_id, (u_pick, next_key));
                                            next_reqs.push(EvalRequest {
                                                id: req_id,
                                                overrides: next_ov,
                                                mode: EvalMode::KpiOnly,
                                            });
                                            break;
                                        }
                                        next_reqs
                                    },
                                );
                            }

                            // One final GP refit after drain for exact LOO surrogate_diag
                            if train_u.len() >= 2
                                && !local_cancel.load(Ordering::Relaxed)
                                && t0.elapsed().as_secs_f64() < setup.settings.max_wall_s
                            {
                                bo_fit = fit_bo_gps(
                                    setup,
                                    &train_u,
                                    &train_objs,
                                    &train_cons,
                                    &fail_u,
                                    &candidates,
                                    2,
                                    2,
                                    Some(&bo_fit),
                                );
                            }
                        } else {
                            // RDO / deterministic synchronous batch fallback
                            let stage_name = if use_rdo { "BO-RDO" } else { "BO" };
                            while candidates.len() < max_evals
                                && !local_cancel.load(Ordering::Relaxed)
                                && t0.elapsed().as_secs_f64() < setup.settings.max_wall_s
                            {
                                if bo_fit.obj_gps.len() != setup.objectives.len() {
                                    break;
                                }
                                let b = workers.min(max_evals - candidates.len());
                                let suggest_cons =
                                    combined_con_gps(&bo_fit.con_gps, bo_fit.fail_gp.as_ref());
                                let raw_picks = bo::suggest_batch(
                                    &bo_fit.obj_gps,
                                    &suggest_cons,
                                    bo_fit.f_best,
                                    &bo_fit.p_pts,
                                    &bo_fit.ref_pt,
                                    &[],
                                    b,
                                    d,
                                    candidates.len(),
                                    setup.settings.seed,
                                );
                                if raw_picks.is_empty() {
                                    break;
                                }
                                let picks: Vec<Vec<f64>> =
                                    raw_picks.into_iter().map(|u| codec.snap_unit(&u)).collect();
                                for (u, cand) in
                                    eval_batch_units(&batch_ctx, &mut eval_state, &picks)
                                {
                                    record_sample(
                                        &u,
                                        &cand,
                                        &mut train_u,
                                        &mut train_objs,
                                        &mut train_cons,
                                        &mut fail_u,
                                        &mut seen_train_keys,
                                    );
                                    candidates.push(cand);
                                }
                                if train_u.len() >= 2 {
                                    bo_fit = fit_bo_gps(
                                        setup,
                                        &train_u,
                                        &train_objs,
                                        &train_cons,
                                        &fail_u,
                                        &candidates,
                                        2,
                                        2,
                                        Some(&bo_fit),
                                    );
                                }
                                send_opt(
                                    tx,
                                    OptMsg::Progress {
                                        done: candidates.len(),
                                        total: max_evals,
                                        best: bo_fit.best_prog,
                                        stage: stage_name.into(),
                                    },
                                );
                            }
                        }

                        for (m, gp) in bo_fit.obj_gps.iter().enumerate() {
                            surrogate_diag.push(gp.loo_diagnostics(&setup.objectives[m].name));
                        }
                        for (m, gp) in &bo_fit.con_gps {
                            surrogate_diag.push(gp.loo_diagnostics(&setup.constraints[*m].name));
                        }
                        log.push(DesignLogEntry {
                            timestamp: format!("{:.2}s", t0.elapsed().as_secs_f64()),
                            stage: "BO".into(),
                            summary: format!(
                                "Completed {} evaluations; GP surrogate diagnostics recorded",
                                candidates.len()
                            ),
                            verified: true,
                        });
                    }
                }

                OptMethod::CmaEs => {
                    let x0 = codec.initial_unit();
                    let pop_opt = if setup.settings.batch_size > 0 {
                        Some(setup.settings.batch_size)
                    } else {
                        None
                    };
                    let mut state =
                        CmaEsState::new(d, x0.as_deref(), 0.3, pop_opt, setup.settings.seed);
                    state.set_min_std(cma_min_std_from_codec(&codec));
                    while candidates.len() < max_evals
                        && !local_cancel.load(Ordering::Relaxed)
                        && t0.elapsed().as_secs_f64() < setup.settings.max_wall_s
                    {
                        let mut batch = state.ask();
                        let rem = max_evals - candidates.len();
                        if batch.len() > rem {
                            batch.truncate(rem);
                        }
                        let res = eval_batch_units(&batch_ctx, &mut eval_state, &batch);
                        let mut f_vals = Vec::with_capacity(res.len());
                        let mut c_vals = Vec::with_capacity(res.len());
                        let mut best_feas = None::<f64>;
                        for (_, cand) in res {
                            if matches!(cand.status, EvalStatus::Ok) {
                                let s = scalarize_min(&setup.objectives, &cand.objectives);
                                if cand.feasible {
                                    best_feas = Some(best_feas.map_or(s, |b| b.min(s)));
                                }
                                f_vals.push(s);
                                c_vals.push(cand.constraints.clone());
                            } else {
                                f_vals.push(f64::NAN);
                                c_vals.push(vec![1e6; setup.constraints.len()]);
                            }
                            candidates.push(cand);
                        }
                        if f_vals.len() == state.lambda {
                            state.tell(&f_vals, &c_vals);
                            if state.should_restart() && candidates.len() + 8 < max_evals {
                                state.restart_ipop(candidates.len() as u64);
                            }
                        }
                        send_opt(
                            tx,
                            OptMsg::Progress {
                                done: candidates.len(),
                                total: max_evals,
                                best: best_feas,
                                stage: "CMA-ES".into(),
                            },
                        );
                    }
                }

                OptMethod::Nsga2 => {
                    let pop_size = if setup.settings.batch_size >= 8 {
                        setup.settings.batch_size
                    } else {
                        (6 * d).clamp(32, 64).min(max_evals)
                    };
                    let mut solver = Nsga2Solver::new(d, pop_size, setup.settings.seed);
                    while candidates.len() < max_evals
                        && !local_cancel.load(Ordering::Relaxed)
                        && t0.elapsed().as_secs_f64() < setup.settings.max_wall_s
                    {
                        let mut batch = solver.ask();
                        let rem = max_evals - candidates.len();
                        if batch.len() > rem {
                            batch.truncate(rem);
                        }
                        let res = eval_batch_units(&batch_ctx, &mut eval_state, &batch);
                        let mut objs = Vec::with_capacity(res.len());
                        let mut cons = Vec::with_capacity(res.len());
                        for (_, cand) in res {
                            if matches!(cand.status, EvalStatus::Ok) {
                                objs.push(objs_to_min(&setup.objectives, &cand.objectives));
                                cons.push(cand.constraints.clone());
                            } else {
                                objs.push(vec![1e30; setup.objectives.len()]);
                                cons.push(vec![1e6; setup.constraints.len()]);
                            }
                            candidates.push(cand);
                        }
                        if objs.len() == batch.len() && !objs.is_empty() {
                            solver.tell(objs, cons);
                        }
                        send_opt(
                            tx,
                            OptMsg::Progress {
                                done: candidates.len(),
                                total: max_evals,
                                best: None,
                                stage: "NSGA-II".into(),
                            },
                        );
                    }
                }

                OptMethod::Bobyqa | OptMethod::NelderMead => {
                    let u0 = codec.initial_unit().unwrap_or_else(|| vec![0.5; d]);
                    let lo = vec![0.0; d];
                    let hi = vec![1.0; d];
                    let mut seen = SeenObjRange::new();
                    let mut s0: Option<f64> = None;
                    let mut best_feas: Option<f64> = None;
                    let mut eval_scalar = |u: &[f64]| -> f64 {
                        if candidates.len() >= max_evals
                            || local_cancel.load(Ordering::Relaxed)
                            || t0.elapsed().as_secs_f64() >= setup.settings.max_wall_s
                        {
                            return seen.impute_fail_f();
                        }
                        let mut res =
                            eval_batch_units(&batch_ctx, &mut eval_state, &[u.to_vec()]);
                        let Some((_, cand)) = res.pop() else {
                            return seen.impute_fail_f();
                        };
                        let val = if matches!(cand.status, EvalStatus::Ok) {
                            let s = scalarize_min(&setup.objectives, &cand.objectives);
                            seen.observe(s);
                            let f_scale = (*s0.get_or_insert(s)).abs().max(1.0);
                            if cand.feasible {
                                best_feas = Some(best_feas.map_or(s, |b| b.min(s)));
                            }
                            let viol1: f64 = cand.constraints.iter().map(|&g| g.max(0.0)).sum();
                            let viol2: f64 =
                                cand.constraints.iter().map(|&g| g.max(0.0).powi(2)).sum();
                            s + 1e2 * f_scale * viol1 + 1e4 * f_scale * viol2
                        } else {
                            seen.impute_fail_f()
                        };
                        candidates.push(cand);
                        send_opt(
                            tx,
                            OptMsg::Progress {
                                done: candidates.len(),
                                total: max_evals,
                                best: best_feas,
                                stage: format!("{method:?}"),
                            },
                        );
                        val
                    };
                    if method == OptMethod::Bobyqa {
                        let _ = bobyqa(&u0, &lo, &hi, max_evals, 0.15, 1e-6, &mut eval_scalar);
                    } else {
                        let _ =
                            nelder_mead_box(&u0, &lo, &hi, max_evals, 1e-6, &mut eval_scalar);
                    }
                }

                OptMethod::LbfgsB => {
                    let u0 = codec.initial_unit().unwrap_or_else(|| vec![0.5; d]);
                    let lo = vec![0.0; d];
                    let hi = vec![1.0; d];
                    let fd_step = 1e-3f64;
                    let k_con = setup.constraints.len();
                    let cfg = LbfgsbConfig {
                        max_iter: 100,
                        m: 8,
                        gtol: 1e-6,
                        ftol: 1e-10,
                        max_evals,
                    };
                    struct LbfgsbRunState {
                        candidates: Vec<Candidate>,
                        eval_state: OptEvalState,
                        seen: SeenObjRange,
                        fg_cache: HashMap<EvalKey, (f64, Vec<f64>, Vec<f64>, Vec<Vec<f64>>)>,
                        adjoint_active: bool,
                        adjoint_evals: usize,
                        fd_evals: usize,
                        fallback_reason: Option<String>,
                    }
                    let shared = RefCell::new(LbfgsbRunState {
                        candidates: std::mem::take(&mut candidates),
                        eval_state: std::mem::take(&mut eval_state),
                        seen: SeenObjRange::new(),
                        fg_cache: HashMap::new(),
                        adjoint_active: adjoint_ev.is_some(),
                        adjoint_evals: 0,
                        fd_evals: 0,
                        fallback_reason: initial_fallback.clone(),
                    });

                    let emit_progress = |candidates: &[Candidate]| {
                        let best_feas = candidates
                            .iter()
                            .filter(|c| matches!(c.status, EvalStatus::Ok) && c.feasible)
                            .map(|c| scalarize_min(&setup.objectives, &c.objectives))
                            .reduce(f64::min);
                        send_opt(
                            tx,
                            OptMsg::Progress {
                                done: candidates.len(),
                                total: max_evals,
                                best: best_feas,
                                stage: "L-BFGS-B".into(),
                            },
                        );
                    };

                    let mut eval_f = |u: &[f64]| -> (f64, Vec<f64>) {
                        let mut st = shared.borrow_mut();
                        if st.candidates.len() >= max_evals
                            || local_cancel.load(Ordering::Relaxed)
                            || t0.elapsed().as_secs_f64() >= setup.settings.max_wall_s
                        {
                            return (f64::NAN, vec![f64::NAN; k_con]);
                        }
                        if st.adjoint_active
                            && let Some(ev) = adjoint_ev.as_ref()
                        {
                            let ov = design_overrides(project, &codec, &codec.decode(u));
                            let key = overrides_cache_key(&ov);
                            if let Some(cached) = st.eval_state.cache.get(&key).cloned() {
                                let mut hit = cached;
                                hit.id = st.eval_state.next_id;
                                st.eval_state.next_id += 1;
                                hit.wall_time = 0.0;
                                send_opt(tx, OptMsg::CandidateDone(Box::new(hit.clone())));
                                let out = if matches!(hit.status, EvalStatus::Ok) {
                                    let s = scalarize_min(&setup.objectives, &hit.objectives);
                                    st.seen.observe(s);
                                    (s, hit.constraints.clone())
                                } else {
                                    (st.seen.impute_fail_f(), vec![1e6; k_con])
                                };
                                st.candidates.push(hit);
                                emit_progress(&st.candidates);
                                return out;
                            }
                            match ev.evaluate(u, false) {
                                Ok(mut out_ev) => {
                                    out_ev.candidate.id = st.eval_state.next_id;
                                    st.eval_state.next_id += 1;
                                    st.seen.observe(out_ev.f_scalar);
                                    st.eval_state
                                        .cache
                                        .insert(key, out_ev.candidate.clone());
                                    send_opt(
                                        tx,
                                        OptMsg::CandidateDone(Box::new(out_ev.candidate.clone())),
                                    );
                                    let res_pair =
                                        (out_ev.f_scalar, out_ev.candidate.constraints.clone());
                                    st.candidates.push(out_ev.candidate);
                                    emit_progress(&st.candidates);
                                    return res_pair;
                                }
                                Err(AdjointEvalError::Failed(msg)) => {
                                    let fail_cand = Candidate {
                                        id: st.eval_state.next_id,
                                        params: codec.decode(u),
                                        objectives: vec![0.0; setup.objectives.len()],
                                        constraints: vec![1e6; k_con],
                                        feasible: false,
                                        max_violation: 1e6,
                                        status: EvalStatus::Failed(msg),
                                        verified: true,
                                        wall_time: 0.0,
                                        pred_std: vec![],
                                    };
                                    st.eval_state.next_id += 1;
                                    st.eval_state.cache.insert(key, fail_cand.clone());
                                    send_opt(
                                        tx,
                                        OptMsg::CandidateDone(Box::new(fail_cand.clone())),
                                    );
                                    st.candidates.push(fail_cand);
                                    emit_progress(&st.candidates);
                                    return (st.seen.impute_fail_f(), vec![1e6; k_con]);
                                }
                                Err(AdjointEvalError::Unsupported(reason)) => {
                                    st.adjoint_active = false;
                                    if st.fallback_reason.is_none() {
                                        st.fallback_reason = Some(reason);
                                    }
                                }
                            }
                        }
                        let mut res =
                            eval_batch_units(&batch_ctx, &mut st.eval_state, &[u.to_vec()]);
                        let Some((_, cand)) = res.pop() else {
                            return (f64::NAN, vec![f64::NAN; k_con]);
                        };
                        let out = if matches!(cand.status, EvalStatus::Ok) {
                            let s = scalarize_min(&setup.objectives, &cand.objectives);
                            st.seen.observe(s);
                            (s, cand.constraints.clone())
                        } else {
                            (st.seen.impute_fail_f(), vec![1e6; k_con])
                        };
                        st.candidates.push(cand);
                        emit_progress(&st.candidates);
                        out
                    };

                    let mut eval_fg = |u: &[f64]| -> (f64, Vec<f64>, Vec<f64>, Vec<Vec<f64>>) {
                        let mut st = shared.borrow_mut();
                        if st.candidates.len() >= max_evals
                            || local_cancel.load(Ordering::Relaxed)
                            || t0.elapsed().as_secs_f64() >= setup.settings.max_wall_s
                        {
                            return (
                                f64::NAN,
                                vec![f64::NAN; d],
                                vec![f64::NAN; k_con],
                                vec![vec![f64::NAN; d]; k_con],
                            );
                        }
                        let base_ov = design_overrides(project, &codec, &codec.decode(u));
                        let base_key = overrides_cache_key(&base_ov);
                        if let Some(hit) = st.fg_cache.get(&base_key).cloned() {
                            return hit;
                        }

                        if st.adjoint_active
                            && let Some(ev) = adjoint_ev.as_ref()
                        {
                            let already_cached = st.eval_state.cache.contains_key(&base_key);
                            match ev.evaluate(u, true) {
                                Ok(mut out_ev) => {
                                    if !already_cached {
                                        out_ev.candidate.id = st.eval_state.next_id;
                                        st.eval_state.next_id += 1;
                                        st.seen.observe(out_ev.f_scalar);
                                        st.eval_state
                                            .cache
                                            .insert(base_key.clone(), out_ev.candidate.clone());
                                        send_opt(
                                            tx,
                                            OptMsg::CandidateDone(Box::new(
                                                out_ev.candidate.clone(),
                                            )),
                                        );
                                        st.candidates.push(out_ev.candidate.clone());
                                    }
                                    st.adjoint_evals += 1;
                                    let res_tuple = (
                                        out_ev.f_scalar,
                                        out_ev.grad_f_u,
                                        out_ev.candidate.constraints,
                                        out_ev.jac_cons_u,
                                    );
                                    st.fg_cache.insert(base_key, res_tuple.clone());
                                    emit_progress(&st.candidates);
                                    return res_tuple;
                                }
                                Err(AdjointEvalError::Failed(msg)) => {
                                    if !already_cached {
                                        let fail_cand = Candidate {
                                            id: st.eval_state.next_id,
                                            params: codec.decode(u),
                                            objectives: vec![0.0; setup.objectives.len()],
                                            constraints: vec![1e6; k_con],
                                            feasible: false,
                                            max_violation: 1e6,
                                            status: EvalStatus::Failed(msg),
                                            verified: true,
                                            wall_time: 0.0,
                                            pred_std: vec![],
                                        };
                                        st.eval_state.next_id += 1;
                                        st.eval_state
                                            .cache
                                            .insert(base_key, fail_cand.clone());
                                        send_opt(
                                            tx,
                                            OptMsg::CandidateDone(Box::new(fail_cand.clone())),
                                        );
                                        st.candidates.push(fail_cand);
                                    }
                                    emit_progress(&st.candidates);
                                    return (
                                        st.seen.impute_fail_f(),
                                        vec![0.0; d],
                                        vec![1e6; k_con],
                                        vec![vec![0.0; d]; k_con],
                                    );
                                }
                                Err(AdjointEvalError::Unsupported(reason)) => {
                                    st.adjoint_active = false;
                                    if st.fallback_reason.is_none() {
                                        st.fallback_reason = Some(reason);
                                    }
                                }
                            }
                        }

                        // Finite-difference fallback (centered on interior points, one-sided at boundaries or low budget)
                        let c0 = if let Some(cached) = st.eval_state.cache.get(&base_key) {
                            cached.clone()
                        } else {
                            let mut res0 =
                                eval_batch_units(&batch_ctx, &mut st.eval_state, &[u.to_vec()]);
                            let Some((_, c)) = res0.pop() else {
                                return (
                                    f64::NAN,
                                    vec![f64::NAN; d],
                                    vec![f64::NAN; k_con],
                                    vec![vec![f64::NAN; d]; k_con],
                                );
                            };
                            if matches!(c.status, EvalStatus::Ok) {
                                st.seen
                                    .observe(scalarize_min(&setup.objectives, &c.objectives));
                            }
                            st.candidates.push(c.clone());
                            c
                        };

                        if !matches!(c0.status, EvalStatus::Ok) {
                            emit_progress(&st.candidates);
                            return (
                                st.seen.impute_fail_f(),
                                vec![0.0; d],
                                vec![1e6; k_con],
                                vec![vec![0.0; d]; k_con],
                            );
                        }

                        let f0 = scalarize_min(&setup.objectives, &c0.objectives);
                        let g0 = c0.constraints.clone();
                        let rem = max_evals.saturating_sub(st.candidates.len());
                        enum FdSlot {
                            Centered {
                                j: usize,
                                p_idx: usize,
                                m_idx: usize,
                            },
                            OneSided {
                                j: usize,
                                idx: usize,
                            },
                        }
                        let mut pts: Vec<Vec<f64>> = Vec::with_capacity((2 * d).min(rem));
                        let mut fd_slots: Vec<FdSlot> = Vec::with_capacity(d);
                        for j in 0..d {
                            let left = rem.saturating_sub(pts.len());
                            if left == 0 {
                                break;
                            }
                            if left >= 2 && u[j] > 1e-6 && u[j] < 1.0 - 1e-6 {
                                let h = fd_step.min(u[j]).min(1.0 - u[j]);
                                if h > 1e-12 {
                                    let mut pp = u.to_vec();
                                    let mut pm = u.to_vec();
                                    pp[j] = (u[j] + h).clamp(0.0, 1.0);
                                    pm[j] = (u[j] - h).clamp(0.0, 1.0);
                                    if pp[j] - pm[j] > 1e-12 {
                                        let p_idx = pts.len();
                                        pts.push(pp);
                                        let m_idx = pts.len();
                                        pts.push(pm);
                                        fd_slots.push(FdSlot::Centered { j, p_idx, m_idx });
                                        continue;
                                    }
                                }
                            }
                            let mut p = u.to_vec();
                            let h = if p[j] + fd_step <= 1.0 {
                                fd_step
                            } else {
                                -fd_step
                            };
                            p[j] = (p[j] + h).clamp(0.0, 1.0);
                            if (p[j] - u[j]).abs() > 1e-12 {
                                let idx = pts.len();
                                pts.push(p);
                                fd_slots.push(FdSlot::OneSided { j, idx });
                            }
                        }

                        let mut gf = vec![0.0; d];
                        let mut jg = vec![vec![0.0; d]; k_con];
                        if !pts.is_empty() {
                            let res = eval_batch_units(&batch_ctx, &mut st.eval_state, &pts);
                            let mut by_slot: Vec<Option<Candidate>> = vec![None; pts.len()];
                            for (u_ret, cj) in res {
                                if let Some(pos) = pts
                                    .iter()
                                    .enumerate()
                                    .position(|(i, p)| by_slot[i].is_none() && *p == u_ret)
                                {
                                    by_slot[pos] = Some(cj.clone());
                                }
                                st.candidates.push(cj);
                            }
                            for slot in fd_slots {
                                match slot {
                                    FdSlot::Centered { j, p_idx, m_idx } => {
                                        let cp = by_slot[p_idx].as_ref();
                                        let cm = by_slot[m_idx].as_ref();
                                        match (
                                            cp.filter(|c| matches!(c.status, EvalStatus::Ok)),
                                            cm.filter(|c| matches!(c.status, EvalStatus::Ok)),
                                        ) {
                                            (Some(cp), Some(cm)) => {
                                                let fp = scalarize_min(&setup.objectives, &cp.objectives);
                                                let fm = scalarize_min(&setup.objectives, &cm.objectives);
                                                st.seen.observe(fp);
                                                st.seen.observe(fm);
                                                let denom = pts[p_idx][j] - pts[m_idx][j];
                                                gf[j] = (fp - fm) / denom;
                                                for m in 0..k_con {
                                                    jg[m][j] =
                                                        (cp.constraints[m] - cm.constraints[m]) / denom;
                                                }
                                            }
                                            (Some(cp), None) => {
                                                let fp = scalarize_min(&setup.objectives, &cp.objectives);
                                                st.seen.observe(fp);
                                                let dx = pts[p_idx][j] - u[j];
                                                gf[j] = (fp - f0) / dx;
                                                for m in 0..k_con {
                                                    jg[m][j] = (cp.constraints[m] - g0[m]) / dx;
                                                }
                                            }
                                            (None, Some(cm)) => {
                                                let fm = scalarize_min(&setup.objectives, &cm.objectives);
                                                st.seen.observe(fm);
                                                let dx = pts[m_idx][j] - u[j];
                                                gf[j] = (fm - f0) / dx;
                                                for m in 0..k_con {
                                                    jg[m][j] = (cm.constraints[m] - g0[m]) / dx;
                                                }
                                            }
                                            (None, None) => {}
                                        }
                                    }
                                    FdSlot::OneSided { j, idx } => {
                                        if let Some(cj) =
                                            by_slot[idx].as_ref().filter(|c| matches!(c.status, EvalStatus::Ok))
                                        {
                                            let fj = scalarize_min(&setup.objectives, &cj.objectives);
                                            st.seen.observe(fj);
                                            let dx = pts[idx][j] - u[j];
                                            gf[j] = (fj - f0) / dx;
                                            for m in 0..k_con {
                                                jg[m][j] = (cj.constraints[m] - g0[m]) / dx;
                                            }
                                        }
                                    }
                                }
                            }
                            st.fd_evals += 1;
                        } else {
                            st.fd_evals += 1;
                        }
                        let res_tuple = (f0, gf, g0, jg);
                        st.fg_cache.insert(base_key, res_tuple.clone());
                        emit_progress(&st.candidates);
                        res_tuple
                    };

                    if k_con == 0 {
                        let _ = minimize_box_split(
                            &u0,
                            &lo,
                            &hi,
                            &cfg,
                            &mut |u| eval_f(u).0,
                            &mut |u| {
                                let (f, gf, _, _) = eval_fg(u);
                                (f, gf)
                            },
                        );
                    } else {
                        let _ =
                            slsqp_penalty_split(&u0, &lo, &hi, 6, &cfg, &mut eval_f, &mut eval_fg);
                    }
                    let unpacked = shared.into_inner();
                    candidates = unpacked.candidates;
                    eval_state = unpacked.eval_state;
                    lbfgsb_diag = Some(LbfgsbGradDiag {
                        adjoint_domain: adjoint_domain_label,
                        adjoint_evals: unpacked.adjoint_evals,
                        fd_evals: unpacked.fd_evals,
                        fallback_reason: unpacked.fallback_reason,
                    });
                }
            }

            let stopped_reason = if cancel.load(Ordering::Relaxed) {
                Some("cancelled".into())
            } else if timed_out.load(Ordering::Relaxed)
                || (candidates.len() < max_evals
                    && t0.elapsed().as_secs_f64() >= setup.settings.max_wall_s)
            {
                Some("max_wall_s reached".into())
            } else {
                None
            };
            (candidates, surrogate_diag, eval_state.rdo_sims, stopped_reason, lbfgsb_diag)
        },
    );

    let method_used = if let Some(ref rdo) = rdo_setup {
        let n_rdo = rdo.unc_overrides.len();
        log.push(DesignLogEntry {
            timestamp: format!("{:.2}s", t0.elapsed().as_secs_f64()),
            stage: "RDO".into(),
            summary: format!(
                "Robust optimization ({n_rdo}x perturbations per candidate, weight = {}): {} candidate(s) ({rdo_sims} solver runs)",
                rdo.sigma_weight,
                candidates.len(),
            ),
            verified: true,
        });
        format!("{method:?} (RDO {n_rdo}x, {rdo_sims} sims)")
    } else if let Some(diag) = lbfgsb_diag {
        let ts = format!("{:.2}s", t0.elapsed().as_secs_f64());
        if diag.adjoint_evals > 0 && diag.fd_evals == 0 {
            let dom = diag.adjoint_domain.unwrap_or("Tier-A");
            log.push(DesignLogEntry {
                timestamp: ts,
                stage: "L-BFGS-B".into(),
                summary: format!(
                    "Exact Tier-A discrete adjoint gradients used ({dom}): {} gradient evaluation(s)",
                    diag.adjoint_evals
                ),
                verified: true,
            });
            format!("LbfgsB (Adjoint: {dom})")
        } else if diag.adjoint_evals > 0 && diag.fd_evals > 0 {
            let dom = diag.adjoint_domain.unwrap_or("Tier-A");
            log.push(DesignLogEntry {
                timestamp: ts,
                stage: "L-BFGS-B".into(),
                summary: format!(
                    "Tier-A discrete adjoint gradients ({dom}: {} eval(s)) fell back to centered FD ({} eval(s)): {}",
                    diag.adjoint_evals,
                    diag.fd_evals,
                    diag.fallback_reason.as_deref().unwrap_or("runtime unsupported construct"),
                ),
                verified: true,
            });
            format!("LbfgsB (Adjoint: {dom} + FD fallback)")
        } else {
            log.push(DesignLogEntry {
                timestamp: ts,
                stage: "L-BFGS-B".into(),
                summary: format!(
                    "Centered finite-difference gradients used (fd_step = 1e-3, {} evaluation(s)); {}",
                    diag.fd_evals,
                    diag.fallback_reason.as_deref().unwrap_or("adjoint not active"),
                ),
                verified: true,
            });
            "LbfgsB (FD)".into()
        }
    } else {
        format!("{method:?}")
    };

    let res = finalize_opt_result(
        &codec,
        setup,
        method_used,
        candidates,
        surrogate_diag,
        t0.elapsed().as_secs_f64(),
        stopped_reason,
        log,
    );
    send_opt(tx, OptMsg::Done(Box::new(res.clone())));
    Ok(res)
}

/// Runs Monte Carlo uncertainty quantification reading `project.mc`.
pub fn run_monte_carlo(
    project: &Project,
    cancel: &AtomicBool,
    tx: Option<&Sender<McMsg>>,
) -> Result<MonteCarloResult, String> {
    let setup = project
        .mc
        .as_ref()
        .ok_or_else(|| "project has no Monte Carlo setup".to_string())?;
    run_monte_carlo_with_setup(project, setup, cancel, tx)
}

fn matches_band_query(comp: &str, name: &str, query: &str) -> bool {
    let q = query.trim();
    if q.is_empty() {
        return false;
    }
    let dot = format!("{comp}.{name}");
    let slash = format!("{comp} / {name}");
    dot.eq_ignore_ascii_case(q) || slash.eq_ignore_ascii_case(q) || name.eq_ignore_ascii_case(q)
}

fn strip_case_result_for_bands(mut res: CaseResult, tracked: &[String]) -> Option<CaseResult> {
    if tracked.is_empty() {
        return None;
    }
    let mut keep_ch = vec![false; res.channels.len()];
    let mut keep_sp = vec![false; res.spectra.len()];
    for q in tracked {
        if let Some(idx) = res
            .channels
            .iter()
            .position(|ch| matches_band_query(&ch.comp, &ch.name, q))
        {
            keep_ch[idx] = true;
        } else if let Some(idx) = res
            .spectra
            .iter()
            .position(|sp| matches_band_query(&sp.comp, &sp.name, q))
        {
            keep_sp[idx] = true;
        }
    }
    let any_ch = keep_ch.iter().any(|&b| b);
    let any_sp = keep_sp.iter().any(|&b| b);
    if !any_ch && !any_sp {
        return None;
    }
    let mut new_channels = Vec::new();
    let mut new_data = Vec::new();
    for ((keep, ch), d) in keep_ch
        .into_iter()
        .zip(res.channels.into_iter())
        .zip(res.data.into_iter())
    {
        if keep {
            new_channels.push(ch);
            new_data.push(d);
        }
    }
    res.channels = new_channels;
    res.data = new_data;
    if !any_ch {
        res.time.clear();
    }
    res.spectra = keep_sp
        .into_iter()
        .zip(res.spectra.into_iter())
        .filter_map(|(k, sp)| k.then_some(sp))
        .collect();
    res.frames.clear();
    res.modes.clear();
    res.visuals.clear();
    res.arrows.clear();
    res.fields.clear();
    res.metrics.clear();
    res.log.clear();
    res.harmonics.clear();
    res.flow = None;
    res.flow_frames.clear();
    res.audio.clear();
    res.curves.clear();
    res.pathways.clear();
    res.circ = None;
    res.mech = None;
    res.therm = None;
    res.vehicles.clear();
    res.cfd = None;
    res.nozzle_fields.clear();
    Some(res)
}

/// Runs Monte Carlo uncertainty quantification using an explicit [`McSetup`].
pub fn run_monte_carlo_with_setup(
    project: &Project,
    setup: &McSetup,
    cancel: &AtomicBool,
    tx: Option<&Sender<McMsg>>,
) -> Result<MonteCarloResult, String> {
    let t0 = Instant::now();
    let (copula, corr_warn) = GaussianCopula::new(&setup.vars, &setup.correlations)?;
    let d = copula.dim();
    let is_correlated =
        (0..d).any(|i| (0..i).any(|j| copula.corr_matrix[(i, j)].abs() > 1e-12));
    let n_samples = setup.settings.n_samples.max(1);

    let out_objs: Vec<Objective> = setup
        .outputs
        .iter()
        .map(|spec| Objective {
            name: spec.name.clone(),
            expr: spec.expr.clone(),
            goal: OptGoal::Minimize,
            weight: 1.0,
            unit: spec.unit.clone(),
        })
        .collect();

    struct McWorkerOut {
        idx: usize,
        stopped: bool,
        ok: bool,
        is_feas: bool,
        row_y: Vec<f64>,
        row_c: Vec<f64>,
        band_res: Option<CaseResult>,
    }

    let (
        samples_x,
        samples_y,
        n_feasible,
        n_failed,
        n_evaluated,
        band_accums,
        mut surrogate_diag,
        sobol_per_output,
        stopped_reason,
    ) = with_wall_watchdog(
        cancel,
        setup.settings.max_wall_s,
        t0,
        |local_cancel, timed_out| {
            let mut stopped_reason: Option<String> = None;
            let mut band_accums: Vec<PercentileBandAccumulator> = setup
                .settings
                .tracked_channels
                .iter()
                .map(|ch| PercentileBandAccumulator::new(ch.clone()))
                .collect();

            let selected_channels = mc_required_channels(project, setup);
            let eval_mc_batch = |xs: &[Vec<f64>],
                                 band_accums: &mut [PercentileBandAccumulator],
                                 stage: &str|
             -> (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<bool>, usize, usize) {
                let total = xs.len();
                let reqs: Vec<EvalRequest> = xs
                    .iter()
                    .enumerate()
                    .map(|(k, x)| EvalRequest {
                        id: k,
                        overrides: uncertain_overrides(project, &setup.vars, x),
                        mode: EvalMode::KpiOnly,
                    })
                    .collect();

                let mut slots: Vec<Option<McWorkerOut>> = (0..total).map(|_| None).collect();
                let mut done_count = 0usize;
                let objs_ref = &out_objs;
                let cons_ref = &setup.constraints;
                let tracked_ref = &setup.settings.tracked_channels;

                if !local_cancel.load(Ordering::Relaxed) && !reqs.is_empty() {
                    run_eval_async_map_selected(
                        project,
                        None,
                        selected_channels.clone(),
                        local_cancel,
                        reqs,
                        |req, out| {
                            if is_stopped_res(&out.result) {
                                return McWorkerOut {
                                    idx: req.id,
                                    stopped: true,
                                    ok: false,
                                    is_feas: false,
                                    row_y: Vec::new(),
                                    row_c: Vec::new(),
                                    band_res: None,
                                };
                            }
                            if out.result.error.is_some() {
                                return McWorkerOut {
                                    idx: req.id,
                                    stopped: false,
                                    ok: false,
                                    is_feas: false,
                                    row_y: vec![f64::NAN; objs_ref.len()],
                                    row_c: vec![f64::NAN; cons_ref.len()],
                                    band_res: None,
                                };
                            }
                            let mut ok = true;
                            let mut row_y = Vec::with_capacity(objs_ref.len());
                            for obj in objs_ref {
                                match eval_objective_raw(obj, &out.result, &req.overrides) {
                                    Ok(v) if v.is_finite() => row_y.push(v),
                                    _ => {
                                        ok = false;
                                        row_y.push(f64::NAN);
                                    }
                                }
                            }
                            let mut row_c = Vec::with_capacity(cons_ref.len());
                            let mut is_feas = ok;
                            for con in cons_ref {
                                match eval_constraint_margin(con, &out.result, &req.overrides) {
                                    Ok(v) if v.is_finite() => {
                                        if v > 0.0 {
                                            is_feas = false;
                                        }
                                        row_c.push(v);
                                    }
                                    _ => {
                                        ok = false;
                                        is_feas = false;
                                        row_c.push(f64::NAN);
                                    }
                                }
                            }
                            let band_res = if ok {
                                strip_case_result_for_bands(out.result, tracked_ref)
                            } else {
                                None
                            };
                            McWorkerOut {
                                idx: req.id,
                                stopped: false,
                                ok,
                                is_feas,
                                row_y,
                                row_c,
                                band_res,
                            }
                        },
                        |item| {
                            if !item.stopped {
                                done_count += 1;
                                send_mc(
                                    tx,
                                    McMsg::Progress {
                                        done: done_count,
                                        total,
                                        stage: stage.to_string(),
                                    },
                                );
                            }
                            let idx = item.idx;
                            if idx < slots.len() {
                                slots[idx] = Some(item);
                            }
                            Vec::new()
                        },
                    );
                }

                let mut kept_x = Vec::with_capacity(total);
                let mut ys = vec![Vec::new(); setup.outputs.len()];
                let mut cons = vec![Vec::new(); setup.constraints.len()];
                let mut feas_vec = Vec::with_capacity(total);
                let mut n_failed = 0usize;
                for (idx, slot) in slots.into_iter().enumerate() {
                    let Some(item) = slot else { continue };
                    if item.stopped {
                        continue;
                    }
                    kept_x.push(xs[idx].clone());
                    for (m, v) in item.row_y.into_iter().enumerate() {
                        ys[m].push(v);
                    }
                    for (m, v) in item.row_c.into_iter().enumerate() {
                        cons[m].push(v);
                    }
                    feas_vec.push(item.is_feas);
                    if !item.ok {
                        n_failed += 1;
                    } else if let Some(band_res) = item.band_res {
                        for acc in band_accums.iter_mut() {
                            acc.push(&band_res);
                        }
                    }
                }
                let n_eval = kept_x.len();
                (kept_x, ys, cons, feas_vec, n_failed, n_eval)
            };

            let mut surrogate_diag = Vec::new();
            let samples_x: Vec<Vec<f64>>;
            let samples_y: Vec<Vec<f64>>;
            let n_feasible: usize;
            let n_failed: usize;
            let n_evaluated: usize;
            let mut sobol_per_output: Vec<Option<Vec<(f64, f64)>>> =
                vec![None; setup.outputs.len()];

            if setup.settings.use_surrogate {
                let n_train = setup
                    .settings
                    .surrogate_train_samples
                    .max(2 * d + 2);
                let x_train = sample_correlated(
                    &copula,
                    setup.settings.sampler,
                    n_train,
                    setup.settings.seed,
                );
                let (x_train_kept, y_train, c_train, feas_train, train_fail, n_eval_train) =
                    eval_mc_batch(&x_train, &mut band_accums, "MC surrogate training");

                let valid_idx: Vec<usize> = (0..n_eval_train)
                    .filter(|&i| {
                        y_train.iter().all(|col| col[i].is_finite())
                            && c_train.iter().all(|col| col[i].is_finite())
                    })
                    .collect();
                let cancelled = cancel.load(Ordering::Relaxed);
                let timed_out_now =
                    timed_out.load(Ordering::Relaxed)
                        || t0.elapsed().as_secs_f64() >= setup.settings.max_wall_s;
                if cancelled || timed_out_now || valid_idx.len() < 2 {
                    stopped_reason = Some(if cancelled {
                        "cancelled".into()
                    } else if timed_out_now {
                        "max_wall_s reached".into()
                    } else {
                        "too few valid training samples for surrogate".into()
                    });
                    samples_x = x_train_kept;
                    samples_y = y_train;
                    n_feasible = feas_train.iter().filter(|&&f| f).count();
                    n_failed = train_fail;
                    n_evaluated = n_eval_train;
                } else {
                    let vx: Vec<Vec<f64>> =
                        valid_idx.iter().map(|&i| x_train_kept[i].clone()).collect();
                    let (out_res, con_res) = crate::opt::opt_par_install(|| {
                        rayon::join(
                            || {
                                setup
                                    .outputs
                                    .par_iter()
                                    .enumerate()
                                    .map(|(m, spec)| {
                                        let vy: Vec<f64> =
                                            valid_idx.iter().map(|&i| y_train[m][i]).collect();
                                        McSurrogate::fit(
                                            setup.settings.surrogate_kind,
                                            &vx,
                                            &vy,
                                            &setup.vars,
                                            &copula,
                                            3,
                                            setup.settings.seed ^ (m as u64 + 1),
                                            &spec.name,
                                        )
                                    })
                                    .collect::<Vec<_>>()
                            },
                            || {
                                setup
                                    .constraints
                                    .par_iter()
                                    .enumerate()
                                    .map(|(m, con)| {
                                        let vc: Vec<f64> =
                                            valid_idx.iter().map(|&i| c_train[m][i]).collect();
                                        McSurrogate::fit(
                                            setup.settings.surrogate_kind,
                                            &vx,
                                            &vc,
                                            &setup.vars,
                                            &copula,
                                            3,
                                            setup.settings.seed ^ ((m + 100) as u64),
                                            &con.name,
                                        )
                                    })
                                    .collect::<Vec<_>>()
                            },
                        )
                    });

                    let mut fit_err: Option<(String, String)> = None;
                    let mut out_surrs = Vec::with_capacity(setup.outputs.len());
                    for (m, r) in out_res.into_iter().enumerate() {
                        match r {
                            Ok((surr, mut diag)) => {
                                if is_correlated
                                    && setup.settings.compute_sobol
                                    && !matches!(surr, McSurrogate::Pce(_))
                                {
                                    let msg = "Correlated inputs: Saltelli Sobol indices reflect Cholesky-ordered latent components";
                                    diag.warning = Some(match diag.warning.take() {
                                        Some(w) => format!("{w}; {msg}"),
                                        None => msg.into(),
                                    });
                                }
                                if let Some(cw) = &corr_warn {
                                    diag.warning = Some(match diag.warning.take() {
                                        Some(w) => format!("{w}; {cw}"),
                                        None => cw.clone(),
                                    });
                                }
                                surrogate_diag.push(diag);
                                out_surrs.push(surr);
                            }
                            Err(e) => {
                                fit_err.get_or_insert_with(|| (setup.outputs[m].name.clone(), e));
                            }
                        }
                    }

                    let mut con_surrs = Vec::with_capacity(setup.constraints.len());
                    for (m, r) in con_res.into_iter().enumerate() {
                        match r {
                            Ok((surr, diag)) => {
                                surrogate_diag.push(diag);
                                con_surrs.push(surr);
                            }
                            Err(e) => {
                                fit_err
                                    .get_or_insert_with(|| (setup.constraints[m].name.clone(), e));
                            }
                        }
                    }

                    if let Some((failed_name, err_msg)) = fit_err {
                        let warn_txt = format!(
                            "surrogate fit failed ({failed_name}): {err_msg}; falling back to training samples"
                        );
                        surrogate_diag.push(SurrogateDiagnostics {
                            output_name: failed_name.clone(),
                            kind: setup.settings.surrogate_kind,
                            q2_loo: f64::NAN,
                            nrmse: f64::NAN,
                            n_train: valid_idx.len(),
                            warning: Some(warn_txt.clone()),
                        });
                        stopped_reason = Some(format!("surrogate fit failed ({failed_name}): {err_msg}"));
                        samples_x = x_train_kept;
                        samples_y = y_train;
                        n_feasible = feas_train.iter().filter(|&&f| f).count();
                        n_failed = train_fail;
                        n_evaluated = n_eval_train;
                    } else {
                        // Evaluate n_samples on surrogate
                        samples_x = sample_correlated(
                            &copula,
                            setup.settings.sampler,
                            n_samples,
                            setup.settings.seed ^ 0x4d43_5355,
                        );
                        let mut sy = vec![Vec::with_capacity(n_samples); setup.outputs.len()];
                        let mut nf = 0usize;
                        for x in &samples_x {
                            for (m, s) in out_surrs.iter().enumerate() {
                                sy[m].push(s.predict(x));
                            }
                            if con_surrs.iter().all(|cs| cs.predict(x) <= 0.0) {
                                nf += 1;
                            }
                        }
                        samples_y = sy;
                        n_feasible = nf;
                        n_failed = 0;
                        n_evaluated = samples_x.len();

                        if setup.settings.compute_sobol {
                            for (m, surr) in out_surrs.iter().enumerate() {
                                sobol_per_output[m] = Some(match surr {
                                    McSurrogate::Pce(pce) => pce.sobol_indices(),
                                    _ => {
                                        let nb = (n_samples / (d + 2)).clamp(64, 512);
                                        let mats = saltelli_unit_matrices(
                                            d,
                                            nb,
                                            setup.settings.seed ^ 0x534f_424f,
                                        );
                                        let y_sal: Vec<f64> = mats
                                            .iter()
                                            .map(|u| {
                                                surr.predict(&copula.to_physical_from_unit(u))
                                            })
                                            .collect();
                                        saltelli_sobol_indices(d, nb, &y_sal)
                                    }
                                });
                            }
                        }
                    }
                }
            } else {
                let raw_x = sample_correlated(
                    &copula,
                    setup.settings.sampler,
                    n_samples,
                    setup.settings.seed,
                );
                let (kept_x, sy, _, feas_vec, nf, n_eval) =
                    eval_mc_batch(&raw_x, &mut band_accums, "MC simulation");
                samples_x = kept_x;
                samples_y = sy;
                n_feasible = feas_vec.iter().filter(|&&f| f).count();
                n_failed = nf;
                n_evaluated = n_eval;

                if setup.settings.compute_sobol {
                    let sobol_fits: Vec<Option<(Vec<(f64, f64)>, SurrogateDiagnostics)>> =
                        crate::opt::opt_par_install(|| {
                            setup
                                .outputs
                                .par_iter()
                                .enumerate()
                                .map(|(m, spec)| {
                                    let valid_pairs: Vec<(Vec<f64>, f64)> = samples_x
                                        .iter()
                                        .zip(samples_y[m].iter())
                                        .filter(|(_, y)| y.is_finite())
                                        .map(|(x, &y)| (x.clone(), y))
                                        .collect();
                                    if valid_pairs.len() >= d + 2 {
                                        let vx: Vec<Vec<f64>> =
                                            valid_pairs.iter().map(|(x, _)| x.clone()).collect();
                                        let vy: Vec<f64> =
                                            valid_pairs.iter().map(|(_, y)| *y).collect();
                                        Pce::fit(&vx, &vy, Some(&setup.vars), Some(&copula), 3, 1.0)
                                            .ok()
                                            .map(|pce| {
                                                (pce.sobol_indices(), pce.loo_diagnostics(&spec.name))
                                            })
                                    } else {
                                        None
                                    }
                                })
                                .collect()
                        });
                    for (m, fit_opt) in sobol_fits.into_iter().enumerate() {
                        if let Some((sobol, diag)) = fit_opt {
                            sobol_per_output[m] = Some(sobol);
                            surrogate_diag.push(diag);
                        }
                    }
                }
            }

            if cancel.load(Ordering::Relaxed) {
                stopped_reason = Some("cancelled".into());
            } else if timed_out.load(Ordering::Relaxed)
                || (n_evaluated < n_samples
                    && t0.elapsed().as_secs_f64() >= setup.settings.max_wall_s)
            {
                stopped_reason = Some("max_wall_s reached".into());
            }

            (
                samples_x,
                samples_y,
                n_feasible,
                n_failed,
                n_evaluated,
                band_accums,
                surrogate_diag,
                sobol_per_output,
                stopped_reason,
            )
        },
    );

    if let Some(cw) = corr_warn {
        if let Some(first) = surrogate_diag.first_mut() {
            if first
                .warning
                .as_deref()
                .is_none_or(|w| !w.contains(&cw))
            {
                first.warning = Some(match first.warning.take() {
                    Some(w) => format!("{w}; {cw}"),
                    None => cw,
                });
            }
        } else {
            surrogate_diag.push(SurrogateDiagnostics {
                output_name: "Correlation".into(),
                warning: Some(cw),
                ..Default::default()
            });
        }
    }

    let n_valid = n_evaluated.saturating_sub(n_failed);
    let n_infeasible = n_valid.saturating_sub(n_feasible);
    let (pf, pf_ci95, reliability_beta) = reliability_stats(n_infeasible, n_valid);
    let pf_pessimistic = if n_failed > 0 && n_evaluated > 0 {
        Some((n_infeasible + n_failed) as f64 / n_evaluated as f64)
    } else {
        None
    };

    let stats: Vec<KpiStats> = setup
        .outputs
        .iter()
        .enumerate()
        .map(|(m, spec)| {
            compute_kpi_stats(
                spec,
                &samples_x[..n_evaluated],
                &samples_y[m][..n_evaluated],
                &copula.var_names,
                sobol_per_output[m].as_deref(),
            )
        })
        .collect();

    let bands = band_accums
        .into_iter()
        .filter_map(|acc| acc.finish())
        .collect();

    let res = MonteCarloResult {
        var_names: copula.var_names.clone(),
        samples_x,
        output_names: setup.outputs.iter().map(|o| o.name.clone()).collect(),
        samples_y,
        stats,
        n_feasible,
        n_failed,
        pf,
        pf_ci95,
        reliability_beta,
        pf_pessimistic,
        bands,
        surrogate_diag,
        wall_time: t0.elapsed().as_secs_f64(),
        stopped_reason,
        case: 0,
        case_name: project
            .cases
            .cases
            .first()
            .map(|c| c.name.clone())
            .unwrap_or_default(),
        peer_cases: Vec::new(),
    };
    send_mc(tx, McMsg::Done(Box::new(res.clone())));
    Ok(res)
}

// -----------------------------------------------------------------------------------------
// Pure-function benchmark / analytic test entry points
// -----------------------------------------------------------------------------------------

fn eval_fn_candidate(
    id: usize,
    phys: Vec<f64>,
    eval: &mut dyn FnMut(&[f64]) -> Result<(Vec<f64>, Vec<f64>), String>,
    objectives: &[Objective],
    constraints: &[Constraint],
) -> Candidate {
    match eval(&phys) {
        Ok((objs, cons)) => {
            if objs.len() != objectives.len()
                || cons.len() != constraints.len()
                || objs.iter().any(|v| !v.is_finite())
                || cons.iter().any(|v| !v.is_finite())
            {
                Candidate {
                    id,
                    params: phys,
                    objectives: vec![f64::NAN; objectives.len()],
                    constraints: vec![f64::NAN; constraints.len()],
                    feasible: false,
                    max_violation: f64::INFINITY,
                    status: EvalStatus::Failed(
                        "non-finite or mismatched objective/constraint output".into(),
                    ),
                    verified: false,
                    wall_time: 0.0,
                    pred_std: Vec::new(),
                }
            } else {
                let max_violation = cons.iter().fold(0.0f64, |m, &g| m.max(g));
                let feasible = cons.iter().all(|&g| g <= 0.0);
                Candidate {
                    id,
                    params: phys,
                    objectives: objs,
                    constraints: cons,
                    feasible,
                    max_violation,
                    status: EvalStatus::Ok,
                    verified: true,
                    wall_time: 0.0,
                    pred_std: Vec::new(),
                }
            }
        }
        Err(e) => Candidate {
            id,
            params: phys,
            objectives: vec![f64::NAN; objectives.len()],
            constraints: vec![f64::NAN; constraints.len()],
            feasible: false,
            max_violation: f64::INFINITY,
            status: EvalStatus::Failed(e),
            verified: false,
            wall_time: 0.0,
            pred_std: Vec::new(),
        },
    }
}

/// Pure-function optimization benchmark entry point evaluating `eval(&x_phys) -> (objectives, constraints)`
/// without constructing a `Project`. Objectives returned by `eval` are raw values matching `OptGoal`;
/// constraints are signed margins (`g <= 0` feasible).
pub fn optimize_fn(
    setup: &OptSetup,
    mut eval: impl FnMut(&[f64]) -> Result<(Vec<f64>, Vec<f64>), String>,
) -> Result<OptimizationResult, String> {
    let t0 = Instant::now();
    let codec = DomainCodec::new(setup.vars.clone())?;
    let d = codec.dim();
    if d == 0 || setup.objectives.is_empty() {
        return Err("optimize_fn requires >= 1 design variable and >= 1 objective".into());
    }
    let max_evals = setup.settings.max_evals.max(1);
    let method = resolve_opt_method(setup, &codec);

    let mut candidates: Vec<Candidate> = Vec::new();
    let mut surrogate_diag: Vec<SurrogateDiagnostics> = Vec::new();
    let mut log: Vec<DesignLogEntry> = Vec::new();
    let mut eval_cache: HashMap<Vec<u64>, Candidate> = HashMap::new();
    let mut next_id = 0usize;

    let run_cached = |u: &[f64],
                      record_hit: bool,
                      eval_fn: &mut dyn FnMut(&[f64]) -> Result<(Vec<f64>, Vec<f64>), String>,
                      cache: &mut HashMap<Vec<u64>, Candidate>,
                      next_id: &mut usize|
     -> (Vec<f64>, Candidate) {
        let u_snap = codec.snap_unit(u);
        let phys = codec.decode(&u_snap);
        let key = phys_cache_key(&phys);
        if let Some(cached) = cache.get(&key) {
            let mut hit = cached.clone();
            if record_hit {
                hit.id = *next_id;
                *next_id += 1;
            }
            hit.wall_time = 0.0;
            return (u_snap, hit);
        }
        let id = *next_id;
        *next_id += 1;
        let cand = eval_fn_candidate(
            id,
            phys,
            eval_fn,
            &setup.objectives,
            &setup.constraints,
        );
        cache.insert(key, cand.clone());
        (u_snap, cand)
    };

    match method {
        OptMethod::Auto => unreachable!(),
        OptMethod::BayesianOpt | OptMethod::MultiFidelity => {
            let n_doe = setup
                .settings
                .doe_samples
                .max(2 * d + 2)
                .min(max_evals.saturating_sub(1).max(1));
            let mut doe_u = sample_doe(setup.settings.doe_sampler, n_doe, d, setup.settings.seed);
            if let Some(u0) = codec.initial_unit()
                && !doe_u.is_empty()
            {
                doe_u[0] = u0;
            }
            let doe_u: Vec<Vec<f64>> = doe_u.into_iter().map(|u| codec.snap_unit(&u)).collect();

            let mut train_u = Vec::new();
            let mut train_o = vec![Vec::new(); setup.objectives.len()];
            let mut train_c = vec![Vec::new(); setup.constraints.len()];
            let mut fail_u = Vec::new();
            let mut seen_train_keys: HashSet<Vec<u64>> = HashSet::new();

            let record_sample = |u: &[f64],
                                 c: &Candidate,
                                 train_u: &mut Vec<Vec<f64>>,
                                 train_o: &mut [Vec<f64>],
                                 train_c: &mut [Vec<f64>],
                                 fail_u: &mut Vec<Vec<f64>>,
                                 seen_keys: &mut HashSet<Vec<u64>>| {
                let u_snap = codec.snap_unit(u);
                let key = phys_cache_key(&c.params);
                if !seen_keys.insert(key) {
                    return;
                }
                if matches!(c.status, EvalStatus::Ok) {
                    train_u.push(u_snap);
                    let mo = objs_to_min(&setup.objectives, &c.objectives);
                    for (m, v) in mo.into_iter().enumerate() {
                        train_o[m].push(v);
                    }
                    for (m, &v) in c.constraints.iter().enumerate() {
                        train_c[m].push(v);
                    }
                } else {
                    fail_u.push(u_snap);
                }
            };

            for u in doe_u {
                let (uu, c) =
                    run_cached(&u, true, &mut eval, &mut eval_cache, &mut next_id);
                record_sample(
                    &uu,
                    &c,
                    &mut train_u,
                    &mut train_o,
                    &mut train_c,
                    &mut fail_u,
                    &mut seen_train_keys,
                );
                candidates.push(c);
            }

            if method == OptMethod::MultiFidelity
                && candidates.len() < max_evals
                && train_u.len() >= 2
            {
                let k_obj = setup.objectives.len();
                let k_con = setup.constraints.len();
                let (obj_res, con_res) = crate::opt::opt_par_install(|| {
                    rayon::join(
                        || {
                            (0..k_obj)
                                .into_par_iter()
                                .map(|m| {
                                    SurrogateModel::fit_from_candidates(
                                        setup.settings.surrogate.kind,
                                        &candidates,
                                        &codec,
                                        SurrogateTarget::Objective(m),
                                        &setup.settings.surrogate,
                                        setup.settings.seed ^ (m as u64 + 1),
                                    )
                                })
                                .collect::<Vec<_>>()
                        },
                        || {
                            (0..k_con)
                                .into_par_iter()
                                .map(|m| {
                                    SurrogateModel::fit_from_candidates(
                                        setup.settings.surrogate.kind,
                                        &candidates,
                                        &codec,
                                        SurrogateTarget::Constraint(m),
                                        &setup.settings.surrogate,
                                        setup.settings.seed ^ ((m + 100) as u64),
                                    )
                                })
                                .collect::<Vec<_>>()
                        },
                    )
                });
                let obj_surrs: Vec<SurrogateModel> =
                    obj_res.into_iter().filter_map(Result::ok).collect();
                let con_surrs: Vec<SurrogateModel> =
                    con_res.into_iter().filter_map(Result::ok).collect();

                if obj_surrs.len() == k_obj && con_surrs.len() == k_con {
                    for (m, s) in obj_surrs.iter().enumerate() {
                        surrogate_diag.push(s.diagnostics(&setup.objectives[m].name));
                    }
                    for (m, s) in con_surrs.iter().enumerate() {
                        surrogate_diag.push(s.diagnostics(&setup.constraints[m].name));
                    }
                    let verify_k = setup
                        .settings
                        .surrogate
                        .verify_top_k
                        .max(1)
                        .min(max_evals - candidates.len());
                    let screened = screen_surrogate(
                        &codec,
                        &obj_surrs,
                        &con_surrs,
                        &setup.objectives,
                        &setup.constraints,
                        (256 * d).clamp(256, 2048),
                        verify_k,
                        setup.settings.seed,
                    );
                    for sc in screened {
                        if candidates.len() >= max_evals {
                            break;
                        }
                        let u_sc = codec.snap_unit(&codec.encode(&sc.params));
                        let (uu, c) =
                            run_cached(&u_sc, true, &mut eval, &mut eval_cache, &mut next_id);
                        record_sample(
                            &uu,
                            &c,
                            &mut train_u,
                            &mut train_o,
                            &mut train_c,
                            &mut fail_u,
                            &mut seen_train_keys,
                        );
                        candidates.push(c);
                    }
                } else {
                    log.push(DesignLogEntry {
                        timestamp: format!("{:.2}s", t0.elapsed().as_secs_f64()),
                        stage: "Coarse-to-Fine Screening".into(),
                        summary: format!(
                            "Skipped {:?} surrogate screening: fitted {}/{} objective and {}/{} constraint surrogates",
                            setup.settings.surrogate.kind,
                            obj_surrs.len(),
                            k_obj,
                            con_surrs.len(),
                            k_con,
                        ),
                        verified: false,
                    });
                }
            }

            let batch_sz = setup.settings.batch_size.max(1);
            let mut last_bo: Option<BoGpFit> = None;
            while candidates.len() < max_evals && train_u.len() >= 2 {
                let restarts = if last_bo.is_none() { 3 } else { 2 };
                let bo_fit = fit_bo_gps(
                    setup,
                    &train_u,
                    &train_o,
                    &train_c,
                    &fail_u,
                    &candidates,
                    restarts,
                    2,
                    last_bo.as_ref(),
                );
                if bo_fit.obj_gps.len() != setup.objectives.len() {
                    break;
                }
                let b = batch_sz.min(max_evals - candidates.len());
                let suggest_cons = combined_con_gps(&bo_fit.con_gps, bo_fit.fail_gp.as_ref());
                let raw_picks = bo::suggest_batch(
                    &bo_fit.obj_gps,
                    &suggest_cons,
                    bo_fit.f_best,
                    &bo_fit.p_pts,
                    &bo_fit.ref_pt,
                    &[],
                    b,
                    d,
                    candidates.len(),
                    setup.settings.seed,
                );
                last_bo = Some(bo_fit);
                if raw_picks.is_empty() {
                    break;
                }
                for raw_u in raw_picks {
                    if candidates.len() >= max_evals {
                        break;
                    }
                    let u_snap = codec.snap_unit(&raw_u);
                    let (uu, c) =
                        run_cached(&u_snap, true, &mut eval, &mut eval_cache, &mut next_id);
                    record_sample(
                        &uu,
                        &c,
                        &mut train_u,
                        &mut train_o,
                        &mut train_c,
                        &mut fail_u,
                        &mut seen_train_keys,
                    );
                    candidates.push(c);
                }
            }
            if train_u.len() >= 2 {
                let bo_final = fit_bo_gps(
                    setup,
                    &train_u,
                    &train_o,
                    &train_c,
                    &fail_u,
                    &candidates,
                    2,
                    2,
                    last_bo.as_ref(),
                );
                if bo_final.obj_gps.len() == setup.objectives.len() {
                    last_bo = Some(bo_final);
                }
            }
            if let Some(bo_fit) = last_bo {
                for (m, gp) in bo_fit.obj_gps.iter().enumerate() {
                    surrogate_diag.push(gp.loo_diagnostics(&setup.objectives[m].name));
                }
                for (m, gp) in &bo_fit.con_gps {
                    surrogate_diag.push(gp.loo_diagnostics(&setup.constraints[*m].name));
                }
            }
        }
        OptMethod::CmaEs => {
            let x0 = codec.initial_unit();
            let mut state = CmaEsState::new(d, x0.as_deref(), 0.3, None, setup.settings.seed);
            state.set_min_std(cma_min_std_from_codec(&codec));
            while candidates.len() < max_evals {
                let mut batch = state.ask();
                batch.truncate(max_evals - candidates.len());
                let mut f_vals = Vec::with_capacity(batch.len());
                let mut c_vals = Vec::with_capacity(batch.len());
                for u in &batch {
                    let (_, c) =
                        run_cached(u, true, &mut eval, &mut eval_cache, &mut next_id);
                    if matches!(c.status, EvalStatus::Ok) {
                        f_vals.push(scalarize_min(&setup.objectives, &c.objectives));
                        c_vals.push(c.constraints.clone());
                    } else {
                        f_vals.push(f64::NAN);
                        c_vals.push(vec![1e6; setup.constraints.len()]);
                    }
                    candidates.push(c);
                }
                if f_vals.len() == state.lambda {
                    state.tell(&f_vals, &c_vals);
                    if state.should_restart() && candidates.len() + 8 < max_evals {
                        state.restart_ipop(candidates.len() as u64);
                    }
                }
            }
        }
        OptMethod::Nsga2 => {
            let pop = (6 * d).clamp(32, 64).min(max_evals);
            let mut solver = Nsga2Solver::new(d, pop, setup.settings.seed);
            while candidates.len() < max_evals {
                let mut batch = solver.ask();
                batch.truncate(max_evals - candidates.len());
                let mut objs = Vec::with_capacity(batch.len());
                let mut cons = Vec::with_capacity(batch.len());
                for u in &batch {
                    let (_, c) =
                        run_cached(u, true, &mut eval, &mut eval_cache, &mut next_id);
                    if matches!(c.status, EvalStatus::Ok) {
                        objs.push(objs_to_min(&setup.objectives, &c.objectives));
                        cons.push(c.constraints.clone());
                    } else {
                        objs.push(vec![1e30; setup.objectives.len()]);
                        cons.push(vec![1e6; setup.constraints.len()]);
                    }
                    candidates.push(c);
                }
                if objs.len() == batch.len() && !objs.is_empty() {
                    solver.tell(objs, cons);
                }
            }
        }
        OptMethod::Bobyqa | OptMethod::NelderMead => {
            let u0 = codec.initial_unit().unwrap_or_else(|| vec![0.5; d]);
            let lo = vec![0.0; d];
            let hi = vec![1.0; d];
            let mut seen = SeenObjRange::new();
            let mut s0: Option<f64> = None;
            let mut f_eval = |u: &[f64]| -> f64 {
                if candidates.len() >= max_evals {
                    return seen.impute_fail_f();
                }
                let (_, c) = run_cached(u, true, &mut eval, &mut eval_cache, &mut next_id);
                let v = if matches!(c.status, EvalStatus::Ok) {
                    let s = scalarize_min(&setup.objectives, &c.objectives);
                    seen.observe(s);
                    let f_scale = (*s0.get_or_insert(s)).abs().max(1.0);
                    let viol1: f64 = c.constraints.iter().map(|&g| g.max(0.0)).sum();
                    let viol2: f64 = c.constraints.iter().map(|&g| g.max(0.0).powi(2)).sum();
                    s + 1e2 * f_scale * viol1 + 1e4 * f_scale * viol2
                } else {
                    seen.impute_fail_f()
                };
                candidates.push(c);
                v
            };
            if method == OptMethod::Bobyqa {
                let _ = bobyqa(&u0, &lo, &hi, max_evals, 0.15, 1e-7, &mut f_eval);
            } else {
                let _ = nelder_mead_box(&u0, &lo, &hi, max_evals, 1e-7, &mut f_eval);
            }
        }
        OptMethod::LbfgsB => {
            let u0 = codec.initial_unit().unwrap_or_else(|| vec![0.5; d]);
            let lo = vec![0.0; d];
            let hi = vec![1.0; d];
            let h_fd = 1e-7f64;
            let k_con = setup.constraints.len();
            let cfg = LbfgsbConfig {
                max_iter: 120,
                m: 10,
                gtol: 1e-7,
                ftol: 1e-12,
                max_evals,
            };
            struct FnLbfgsbState<'a> {
                eval_fn: &'a mut dyn FnMut(&[f64]) -> Result<(Vec<f64>, Vec<f64>), String>,
                candidates: Vec<Candidate>,
                cache: HashMap<Vec<u64>, Candidate>,
                next_id: usize,
                seen: SeenObjRange,
            }
            let shared = RefCell::new(FnLbfgsbState {
                eval_fn: &mut eval,
                candidates: std::mem::take(&mut candidates),
                cache: std::mem::take(&mut eval_cache),
                next_id,
                seen: SeenObjRange::new(),
            });

            let mut f_val = |u: &[f64]| -> (f64, Vec<f64>) {
                let mut st = shared.borrow_mut();
                if st.candidates.len() >= max_evals {
                    return (f64::NAN, vec![f64::NAN; k_con]);
                }
                let FnLbfgsbState { eval_fn, candidates: cands, cache, next_id, seen } = &mut *st;
                let (_, c) = run_cached(u, true, *eval_fn, cache, next_id);
                let out = if matches!(c.status, EvalStatus::Ok) {
                    let s = scalarize_min(&setup.objectives, &c.objectives);
                    seen.observe(s);
                    (s, c.constraints.clone())
                } else {
                    (seen.impute_fail_f(), vec![1e6; k_con])
                };
                cands.push(c);
                out
            };

            let mut f_fg = |u: &[f64]| -> (f64, Vec<f64>, Vec<f64>, Vec<Vec<f64>>) {
                let mut st = shared.borrow_mut();
                if st.candidates.len() >= max_evals {
                    return (
                        f64::NAN,
                        vec![f64::NAN; d],
                        vec![f64::NAN; k_con],
                        vec![vec![f64::NAN; d]; k_con],
                    );
                }
                let u_snap = codec.snap_unit(u);
                let phys0 = codec.decode(&u_snap);
                let key0 = phys_cache_key(&phys0);
                let c0 = if let Some(cached) = st.cache.get(&key0) {
                    cached.clone()
                } else {
                    let FnLbfgsbState { eval_fn, candidates: cands, cache, next_id, seen } = &mut *st;
                    let (_, c) = run_cached(u, true, *eval_fn, cache, next_id);
                    if matches!(c.status, EvalStatus::Ok) {
                        seen.observe(scalarize_min(&setup.objectives, &c.objectives));
                    }
                    cands.push(c.clone());
                    c
                };
                if !matches!(c0.status, EvalStatus::Ok) {
                    return (
                        st.seen.impute_fail_f(),
                        vec![0.0; d],
                        vec![1e6; k_con],
                        vec![vec![0.0; d]; k_con],
                    );
                }
                let f0 = scalarize_min(&setup.objectives, &c0.objectives);
                let g0 = c0.constraints.clone();
                let mut gf = vec![0.0; d];
                let mut jg = vec![vec![0.0; d]; k_con];
                for j in 0..d {
                    if st.candidates.len() >= max_evals {
                        break;
                    }
                    let mut up = u.to_vec();
                    let step = if up[j] + h_fd <= 1.0 { h_fd } else { -h_fd };
                    up[j] = (up[j] + step).clamp(0.0, 1.0);
                    let dx = up[j] - u[j];
                    if dx.abs() <= 1e-12 {
                        continue;
                    }
                    let FnLbfgsbState { eval_fn, candidates: cands, cache, next_id, seen } = &mut *st;
                    let (_, cj) = run_cached(&up, true, *eval_fn, cache, next_id);
                    if matches!(cj.status, EvalStatus::Ok) {
                        let fj = scalarize_min(&setup.objectives, &cj.objectives);
                        seen.observe(fj);
                        gf[j] = (fj - f0) / dx;
                        for m in 0..k_con {
                            jg[m][j] = (cj.constraints[m] - g0[m]) / dx;
                        }
                    }
                    cands.push(cj);
                }
                (f0, gf, g0, jg)
            };

            if k_con == 0 {
                let _ = minimize_box_split(
                    &u0,
                    &lo,
                    &hi,
                    &cfg,
                    &mut |u| f_val(u).0,
                    &mut |u| {
                        let (f, gf, _, _) = f_fg(u);
                        (f, gf)
                    },
                );
            } else {
                let _ = slsqp_penalty_split(&u0, &lo, &hi, 6, &cfg, &mut f_val, &mut f_fg);
            }
            candidates = shared.into_inner().candidates;
        }
    }

    Ok(finalize_opt_result(
        &codec,
        setup,
        format!("{method:?}"),
        candidates,
        surrogate_diag,
        t0.elapsed().as_secs_f64(),
        None,
        log,
    ))
}

/// Pure-function copula sampling benchmark helper.
pub fn sample_copula(
    vars: &[UncertainVar],
    corr: &CorrelationSpec,
    n: usize,
    sampler: McSampler,
    seed: u64,
) -> Result<(Vec<Vec<f64>>, Option<String>), String> {
    let (copula, warn) = GaussianCopula::new(vars, corr)?;
    Ok((sample_correlated(&copula, sampler, n, seed), warn))
}

/// Pure-function Saltelli `(d + 2) * nb` Sobol sensitivity estimator on `[0, 1]^d`.
pub fn sobol_saltelli<F>(d: usize, nb: usize, seed: u64, mut eval: F) -> Vec<(f64, f64)>
where
    F: FnMut(&[f64]) -> f64,
{
    let mats = saltelli_unit_matrices(d, nb, seed);
    let y: Vec<f64> = mats.iter().map(|u| eval(u)).collect();
    saltelli_sobol_indices(d, nb, &y)
}

/// Trains [`SurrogateModel`]s for every objective and constraint from an existing
/// [`OptimizationResult`] according to `setup.settings.surrogate`.
pub fn train_surrogates_from_result(
    setup: &OptSetup,
    result: &OptimizationResult,
) -> Result<(Vec<SurrogateModel>, Vec<SurrogateModel>, Vec<SurrogateDiagnostics>), String> {
    let codec = DomainCodec::new(setup.vars.clone())?;
    let (obj_res, con_res) = crate::opt::opt_par_install(|| {
        rayon::join(
            || {
                setup
                    .objectives
                    .par_iter()
                    .enumerate()
                    .map(|(m, obj)| {
                        let model = SurrogateModel::fit_from_candidates(
                            setup.settings.surrogate.kind,
                            &result.candidates,
                            &codec,
                            SurrogateTarget::Objective(m),
                            &setup.settings.surrogate,
                            setup.settings.seed ^ (m as u64 + 1),
                        )?;
                        let diag = model.diagnostics(&obj.name);
                        Ok::<_, String>((model, diag))
                    })
                    .collect::<Vec<_>>()
            },
            || {
                setup
                    .constraints
                    .par_iter()
                    .enumerate()
                    .map(|(m, con)| {
                        let model = SurrogateModel::fit_from_candidates(
                            setup.settings.surrogate.kind,
                            &result.candidates,
                            &codec,
                            SurrogateTarget::Constraint(m),
                            &setup.settings.surrogate,
                            setup.settings.seed ^ ((m + 100) as u64),
                        )?;
                        let diag = model.diagnostics(&con.name);
                        Ok::<_, String>((model, diag))
                    })
                    .collect::<Vec<_>>()
            },
        )
    });

    let mut obj_surrs = Vec::with_capacity(setup.objectives.len());
    let mut diags = Vec::with_capacity(setup.objectives.len() + setup.constraints.len());
    for r in obj_res {
        let (model, diag) = r?;
        diags.push(diag);
        obj_surrs.push(model);
    }

    let mut con_surrs = Vec::with_capacity(setup.constraints.len());
    for r in con_res {
        let (model, diag) = r?;
        diags.push(diag);
        con_surrs.push(model);
    }

    Ok((obj_surrs, con_surrs, diags))
}

/// Convenience helper fitting surrogates from `result` and returning `verify_top_k` screened
/// unverified [`Candidate`]s ready for high-fidelity verification.
pub fn screen_from_result(
    setup: &OptSetup,
    result: &OptimizationResult,
    n_candidates: usize,
) -> Result<(Vec<Candidate>, Vec<SurrogateDiagnostics>), String> {
    let codec = DomainCodec::new(setup.vars.clone())?;
    let (obj_s, con_s, diags) = train_surrogates_from_result(setup, result)?;
    let screened = screen_surrogate(
        &codec,
        &obj_s,
        &con_s,
        &setup.objectives,
        &setup.constraints,
        n_candidates,
        setup.settings.surrogate.verify_top_k.max(1),
        setup.settings.seed,
    );
    Ok((screened, diags))
}

/// Gradient-accelerated optimization entry point accepting exact analytical, adjoint, or
/// forward-mode AD sensitivities `eval(&x_phys) -> (objs, cons, grad_objs, jac_cons)`.
pub fn optimize_fn_grad(
    setup: &OptSetup,
    mut eval: impl FnMut(&[f64]) -> Result<(Vec<f64>, Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>), String>,
) -> Result<OptimizationResult, String> {
    let t0 = Instant::now();
    let codec = DomainCodec::new(setup.vars.clone())?;
    let d = codec.dim();
    if d == 0 || setup.objectives.is_empty() {
        return Err("optimize_fn_grad requires >= 1 design variable and >= 1 objective".into());
    }
    if !codec.all_continuous() {
        return Err("optimize_fn_grad requires all design variables to be continuous".into());
    }

    let max_evals = setup.settings.max_evals.max(1);
    let k_obj = setup.objectives.len();
    let k_con = setup.constraints.len();
    let u0 = codec.initial_unit().unwrap_or_else(|| vec![0.5; d]);
    let lo = vec![0.0; d];
    let hi = vec![1.0; d];

    let unit_scales = |phys: &[f64]| -> Vec<f64> {
        codec
            .vars()
            .iter()
            .enumerate()
            .map(|(j, v)| match &v.kind {
                VarKind::Continuous { lo, hi, log_scale } => {
                    if *log_scale {
                        phys[j] * (hi / lo).ln()
                    } else {
                        hi - lo
                    }
                }
                _ => 1.0,
            })
            .collect()
    };

    let mut candidates: Vec<Candidate> = Vec::new();
    let mut next_id = 0usize;

    let mut eval_fg = |u: &[f64]| -> (f64, Vec<f64>, Vec<f64>, Vec<Vec<f64>>) {
        if candidates.len() >= max_evals {
            return (1e30, vec![0.0; d], vec![1e6; k_con], vec![vec![0.0; d]; k_con]);
        }
        let phys = codec.decode(u);
        let scales = unit_scales(&phys);
        let id = next_id;
        next_id += 1;

        match eval(&phys) {
            Ok((objs, cons, grad_objs, jac_cons)) => {
                if objs.len() < k_obj
                    || grad_objs.len() < k_obj
                    || cons.len() < k_con
                    || jac_cons.len() < k_con
                    || objs[..k_obj].iter().any(|v| !v.is_finite())
                    || cons[..k_con].iter().any(|v| !v.is_finite())
                    || grad_objs[..k_obj].iter().any(|g| g.len() < d || g[..d].iter().any(|v| !v.is_finite()))
                    || jac_cons[..k_con].iter().any(|g| g.len() < d || g[..d].iter().any(|v| !v.is_finite()))
                {
                    candidates.push(Candidate {
                        id,
                        params: phys,
                        objectives: vec![f64::NAN; k_obj],
                        constraints: vec![f64::NAN; k_con],
                        feasible: false,
                        max_violation: f64::INFINITY,
                        status: EvalStatus::Failed("non-finite or mismatched gradient eval".into()),
                        verified: false,
                        wall_time: 0.0,
                        pred_std: Vec::new(),
                    });
                    return (1e30, vec![0.0; d], vec![1e6; k_con], vec![vec![0.0; d]; k_con]);
                }

                let max_violation = cons[..k_con].iter().fold(0.0f64, |m, &g| m.max(g));
                let feasible = cons[..k_con].iter().all(|&g| g <= 0.0);

                let mut f_scalar = 0.0;
                let mut gf_u = vec![0.0; d];
                for (m, obj) in setup.objectives.iter().enumerate() {
                    let raw = objs[m];
                    let g_phys = &grad_objs[m];
                    let (term, df_draw) = match obj.goal {
                        OptGoal::Minimize => (obj.weight * raw, obj.weight),
                        OptGoal::Maximize => (-obj.weight * raw, -obj.weight),
                        OptGoal::Target(t) => {
                            let diff = raw - t;
                            let eps = 1e-12;
                            let norm = (diff * diff + eps * eps).sqrt();
                            (obj.weight * (norm - eps), obj.weight * diff / norm)
                        }
                    };
                    f_scalar += term;
                    for j in 0..d {
                        gf_u[j] += df_draw * g_phys[j] * scales[j];
                    }
                }

                let mut jg_u = vec![vec![0.0; d]; k_con];
                for m in 0..k_con {
                    for j in 0..d {
                        jg_u[m][j] = jac_cons[m][j] * scales[j];
                    }
                }

                candidates.push(Candidate {
                    id,
                    params: phys,
                    objectives: objs[..k_obj].to_vec(),
                    constraints: cons[..k_con].to_vec(),
                    feasible,
                    max_violation,
                    status: EvalStatus::Ok,
                    verified: true,
                    wall_time: 0.0,
                    pred_std: Vec::new(),
                });
                (f_scalar, gf_u, cons[..k_con].to_vec(), jg_u)
            }
            Err(e) => {
                candidates.push(Candidate {
                    id,
                    params: phys,
                    objectives: vec![f64::NAN; k_obj],
                    constraints: vec![f64::NAN; k_con],
                    feasible: false,
                    max_violation: f64::INFINITY,
                    status: EvalStatus::Failed(e),
                    verified: false,
                    wall_time: 0.0,
                    pred_std: Vec::new(),
                });
                (1e30, vec![0.0; d], vec![1e6; k_con], vec![vec![0.0; d]; k_con])
            }
        }
    };

    if k_con == 0 {
        let cfg = LbfgsbConfig {
            max_iter: max_evals.max(20),
            m: 10,
            gtol: 1e-8,
            ftol: 1e-12,
            max_evals,
        };
        let _ = minimize_box(&u0, &lo, &hi, &cfg, &mut |u| {
            let (f, gf, _, _) = eval_fg(u);
            (f, gf)
        });
    } else {
        let max_outer = 8usize;
        let cfg = LbfgsbConfig {
            max_iter: 60,
            m: 10,
            gtol: 1e-8,
            ftol: 1e-12,
            max_evals: (max_evals / max_outer).max(8),
        };
        let _ = slsqp_penalty(&u0, &lo, &hi, max_outer, &cfg, &mut eval_fg);
    }

    let log = vec![DesignLogEntry {
        timestamp: format!("{:.2}s", t0.elapsed().as_secs_f64()),
        stage: "L-BFGS-B (Exact Grad)".into(),
        summary: format!("Completed {} exact-gradient evaluations", candidates.len()),
        verified: true,
    }];

    Ok(finalize_opt_result(
        &codec,
        setup,
        "LbfgsB (Grad)".into(),
        candidates,
        Vec::new(),
        t0.elapsed().as_secs_f64(),
        None,
        log,
    ))
}

/// Runs [`optimize_fn_grad`] using a [`GradProvider`] (for single-objective problems).
pub fn optimize_grad_provider<G: GradProvider>(
    setup: &OptSetup,
    provider: &mut G,
) -> Result<OptimizationResult, String> {
    if setup.objectives.len() != 1 {
        return Err("optimize_grad_provider requires exactly one scalar objective".into());
    }
    optimize_fn_grad(setup, |x| {
        let (f, gf, cons, jg) = provider.eval_with_grad(x)?;
        Ok((vec![f], cons, vec![gf], jg))
    })
}

/// Multi-fidelity optimization benchmark entry point combining cheap low-fidelity `eval_low`
/// and expensive high-fidelity `eval_high` through Kennedy & O'Hagan (2000) [`CoKriging`]
/// and cost-weighted infill (`cost_low`, `cost_high`).
pub fn optimize_fn_multifidelity(
    setup: &OptSetup,
    cost_low: f64,
    cost_high: f64,
    mut eval_low: impl FnMut(&[f64]) -> Result<(Vec<f64>, Vec<f64>), String>,
    mut eval_high: impl FnMut(&[f64]) -> Result<(Vec<f64>, Vec<f64>), String>,
) -> Result<OptimizationResult, String> {
    let t0 = Instant::now();
    let codec = DomainCodec::new(setup.vars.clone())?;
    let d = codec.dim();
    if d == 0 || setup.objectives.is_empty() {
        return Err("optimize_fn_multifidelity requires >= 1 variable and >= 1 objective".into());
    }
    if !cost_low.is_finite() || !cost_high.is_finite() || cost_low <= 0.0 || cost_high <= 0.0 {
        return Err("cost_low and cost_high must be positive and finite".into());
    }

    let max_hf = setup.settings.max_evals.max(1);
    let total_budget = (max_hf as f64) * cost_high;
    let n_low_init = setup
        .settings
        .doe_samples
        .max(2 * d + 4)
        .min((max_hf * 3).max(6));
    let n_high_init = (n_low_init / 2)
        .max(d + 2)
        .min((max_hf / 2).max(1))
        .min(max_hf);

    let mut doe_low_u = sample_doe(setup.settings.doe_sampler, n_low_init, d, setup.settings.seed);
    if let Some(u0) = codec.initial_unit()
        && !doe_low_u.is_empty()
    {
        doe_low_u[0] = u0;
    }

    struct MfState {
        x_low_u: Vec<Vec<f64>>,
        tried_low_u: Vec<Vec<f64>>,
        y_low_scalar: Vec<f64>,
        x_high_u: Vec<Vec<f64>>,
        tried_high_u: Vec<Vec<f64>>,
        y_high_scalar: Vec<f64>,
        c_high: Vec<Vec<f64>>,
        candidates: Vec<Candidate>,
        next_id: usize,
        spent: f64,
        n_lf_evals: usize,
        n_hf_evals: usize,
    }

    let mut st = MfState {
        x_low_u: Vec::new(),
        tried_low_u: Vec::new(),
        y_low_scalar: Vec::new(),
        x_high_u: Vec::new(),
        tried_high_u: Vec::new(),
        y_high_scalar: Vec::new(),
        c_high: vec![Vec::new(); setup.constraints.len()],
        candidates: Vec::new(),
        next_id: 0,
        spent: 0.0,
        n_lf_evals: 0,
        n_hf_evals: 0,
    };

    let run_low = |st: &mut MfState,
                   u: &[f64],
                   eval_low: &mut dyn FnMut(&[f64]) -> Result<(Vec<f64>, Vec<f64>), String>| {
        let u_snap = codec.snap_unit(u);
        let phys = codec.decode(&u_snap);
        st.n_lf_evals += 1;
        st.spent += cost_low;
        st.tried_low_u.push(u_snap.clone());
        if let Ok((objs, _cons)) = eval_low(&phys)
            && objs.len() == setup.objectives.len()
            && objs.iter().all(|v| v.is_finite())
        {
            let sc = scalarize_min(&setup.objectives, &objs);
            st.x_low_u.push(u_snap);
            st.y_low_scalar.push(sc);
        }
    };

    let run_high = |st: &mut MfState,
                    u: &[f64],
                    eval_high: &mut dyn FnMut(&[f64]) -> Result<(Vec<f64>, Vec<f64>), String>| {
        let id = st.next_id;
        st.next_id += 1;
        let u_snap = codec.snap_unit(u);
        let phys = codec.decode(&u_snap);
        st.n_hf_evals += 1;
        st.spent += cost_high;
        st.tried_high_u.push(u_snap.clone());
        let cand = match eval_high(&phys) {
            Ok((objs, cons)) => {
                if objs.len() != setup.objectives.len()
                    || cons.len() != setup.constraints.len()
                    || objs.iter().any(|v| !v.is_finite())
                    || cons.iter().any(|v| !v.is_finite())
                {
                    Candidate {
                        id,
                        params: phys,
                        objectives: vec![f64::NAN; setup.objectives.len()],
                        constraints: vec![f64::NAN; setup.constraints.len()],
                        feasible: false,
                        max_violation: f64::INFINITY,
                        status: EvalStatus::Failed(
                            "non-finite or mismatched objective/constraint output".into(),
                        ),
                        verified: false,
                        wall_time: 0.0,
                        pred_std: Vec::new(),
                    }
                } else {
                    let max_violation = cons.iter().fold(0.0f64, |m, &g| m.max(g));
                    let feasible = cons.iter().all(|&g| g <= 0.0);
                    st.x_high_u.push(u_snap);
                    st.y_high_scalar.push(scalarize_min(&setup.objectives, &objs));
                    for (m, &val) in cons.iter().enumerate() {
                        st.c_high[m].push(val);
                    }
                    Candidate {
                        id,
                        params: phys,
                        objectives: objs,
                        constraints: cons,
                        feasible,
                        max_violation,
                        status: EvalStatus::Ok,
                        verified: true,
                        wall_time: 0.0,
                        pred_std: Vec::new(),
                    }
                }
            }
            Err(e) => Candidate {
                id,
                params: phys,
                objectives: vec![f64::NAN; setup.objectives.len()],
                constraints: vec![f64::NAN; setup.constraints.len()],
                feasible: false,
                max_violation: f64::INFINITY,
                status: EvalStatus::Failed(e),
                verified: false,
                wall_time: 0.0,
                pred_std: Vec::new(),
            },
        };
        st.candidates.push(cand);
    };

    for u in &doe_low_u {
        if st.spent + cost_low > total_budget + 1e-12 {
            break;
        }
        run_low(&mut st, u, &mut eval_low);
    }

    // Select a well-spaced nested subset of DOE points for initial HF evaluations
    let mut hf_indices: Vec<usize> = Vec::with_capacity(n_high_init);
    if !doe_low_u.is_empty() {
        hf_indices.push(0);
        while hf_indices.len() < n_high_init && hf_indices.len() < doe_low_u.len() {
            let mut best_idx = 0usize;
            let mut best_d2 = -1.0f64;
            for (i, ui) in doe_low_u.iter().enumerate() {
                if hf_indices.contains(&i) {
                    continue;
                }
                let md2 = hf_indices
                    .iter()
                    .map(|&j| {
                        ui.iter()
                            .zip(doe_low_u[j].iter())
                            .map(|(a, b)| (a - b).powi(2))
                            .sum::<f64>()
                    })
                    .fold(f64::INFINITY, f64::min);
                if md2 > best_d2 {
                    best_d2 = md2;
                    best_idx = i;
                }
            }
            hf_indices.push(best_idx);
        }
    }
    for idx in hf_indices {
        if st.spent + cost_high > total_budget + 1e-12 || st.n_hf_evals >= max_hf {
            break;
        }
        run_high(&mut st, &doe_low_u[idx], &mut eval_high);
    }

    let mut last_ck: Option<CoKriging> = None;
    let mut last_con_gps: Vec<(usize, GaussianProcess)> = Vec::new();
    let max_mf_iters = max_hf * 10;

    for iter in 0..max_mf_iters {
        if st.x_low_u.len() < 2 || st.x_high_u.len() < 2 {
            break;
        }
        if st.n_hf_evals >= max_hf || st.spent + cost_low.min(cost_high) > total_budget + 1e-12 {
            break;
        }
        let Ok(ck) = CoKriging::fit(
            &st.x_low_u,
            &st.y_low_scalar,
            &st.x_high_u,
            &st.y_high_scalar,
            setup.settings.seed ^ (iter as u64 + 1),
        ) else {
            break;
        };
        let mut con_gps: Vec<(usize, GaussianProcess)> = Vec::new();
        for (m, ys) in st.c_high.iter().enumerate() {
            if ys.len() == st.x_high_u.len()
                && let Ok(gp) = GaussianProcess::fit(
                    &st.x_high_u,
                    ys,
                    MeanKind::Ordinary,
                    2,
                    setup.settings.seed ^ ((m + 200) as u64),
                )
            {
                con_gps.push((m, gp));
            }
        }
        last_con_gps = con_gps.clone();
        last_ck = Some(ck.clone());

        let best_feas = st
            .candidates
            .iter()
            .filter(|c| matches!(c.status, EvalStatus::Ok) && c.feasible)
            .map(|c| scalarize_min(&setup.objectives, &c.objectives))
            .reduce(f64::min);
        let best_y = best_feas.unwrap_or_else(|| {
            st.y_high_scalar.iter().copied().fold(f64::INFINITY, f64::min)
        });

        let (u_next, mut query_hf) = if setup.constraints.is_empty()
            || con_gps.len() != setup.constraints.len()
        {
            ck.suggest_mf_next(
                best_y,
                cost_low,
                cost_high,
                setup.settings.seed ^ ((iter as u64 + 1) * 1_000_003),
            )
        } else {
            // Constrained multi-fidelity selection over Sobol pool weighted by P(feasible)
            let mut sb = SobolSeq::new(d, true, setup.settings.seed ^ ((iter as u64 + 1) * 97_991));
            let pool = sb.draw((256 * d.min(4)).clamp(256, 1024));
            let sn_l = ck.f_low.sn * target_std_slice(&st.y_low_scalar);
            let near_existing = |pt: &[f64], existing: &[Vec<f64>]| -> bool {
                existing.iter().any(|e| {
                    pt.iter()
                        .zip(e.iter())
                        .map(|(a, b)| (a - b).powi(2))
                        .sum::<f64>()
                        < 1e-16
                })
            };
            let mut best_score = f64::NEG_INFINITY;
            let mut pick = pool[0].clone();
            let mut pick_hf = true;
            for pt in &pool {
                let dup_hf = near_existing(pt, &st.tried_high_u);
                let dup_lf = near_existing(pt, &st.tried_low_u);
                if dup_hf && dup_lf {
                    continue;
                }
                let pf: f64 = con_gps
                    .iter()
                    .map(|(_, g)| {
                        let (mc, sc) = g.predict(pt);
                        if sc <= 1e-15 {
                            if mc <= 0.0 { 1.0 } else { 0.0 }
                        } else {
                            norm_cdf(-mc / sc)
                        }
                    })
                    .product();
                let (mh, sh) = ck.predict(pt);
                let (_, sl) = ck.f_low.predict(pt);
                let ei = if best_feas.is_some() {
                    let l = log_ei(mh, sh, best_y);
                    if l > -680.0 { l.exp() } else { 0.0 }
                } else {
                    1.0
                };
                let cei = ei * pf.max(1e-12);
                let u_h = if dup_hf { f64::NEG_INFINITY } else { cei / cost_high };
                let red = (ck.rho * ck.rho * sl * sl / (sh * sh).max(1e-30)).clamp(0.0, 1.0);
                let alpha_n = 1.0 - sn_l / (sl * sl + sn_l * sn_l + 1e-30).sqrt();
                let u_l = if dup_lf {
                    f64::NEG_INFINITY
                } else {
                    (cei / cost_low) * red * alpha_n
                };
                let (u_c, is_h) = if u_h >= u_l { (u_h, true) } else { (u_l, false) };
                if u_c > best_score {
                    best_score = u_c;
                    pick = pt.clone();
                    pick_hf = is_h;
                }
            }
            if !best_score.is_finite() {
                ck.suggest_mf_next(
                    best_y,
                    cost_low,
                    cost_high,
                    setup.settings.seed ^ ((iter as u64 + 1) * 1_000_003),
                )
            } else {
                (pick, pick_hf)
            }
        };

        if query_hf && st.spent + cost_high > total_budget + 1e-12 {
            if st.spent + cost_low <= total_budget + 1e-12 {
                query_hf = false;
            } else {
                break;
            }
        }
        if !query_hf && st.spent + cost_low > total_budget + 1e-12 {
            break;
        }

        let u_next = codec.snap_unit(&u_next);
        if query_hf {
            run_high(&mut st, &u_next, &mut eval_high);
        } else {
            run_low(&mut st, &u_next, &mut eval_low);
        }
    }

    // Final surrogate-mean HF verification if budget remains
    if let Some(ck) = &last_ck
        && st.n_hf_evals < max_hf
        && st.spent + cost_high <= total_budget + 1e-12
    {
        let mut sb = SobolSeq::new(d, true, setup.settings.seed ^ 0x4649_4e41);
        let pool = sb.draw(256);
        let mut best_u = pool[0].clone();
        let mut best_mu = f64::INFINITY;
        for u in pool {
            let (mu, _) = ck.predict(&u);
            if mu < best_mu {
                best_mu = mu;
                best_u = u;
            }
        }
        let lo = vec![0.0; d];
        let hi = vec![1.0; d];
        let cfg = LbfgsbConfig {
            max_iter: 40,
            m: 8,
            gtol: 1e-6,
            ftol: 1e-10,
            max_evals: 60,
        };
        let res = minimize_box(&best_u, &lo, &hi, &cfg, &mut |u| {
            let (mu, _) = ck.predict(u);
            let (dmu, _) = ck.predict_grad(u);
            (mu, dmu)
        });
        let x_ver = codec.snap_unit(&res.x);
        let dup = st.x_high_u.iter().any(|xh| {
            xh.iter()
                .zip(x_ver.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt()
                < 1e-6
        });
        if !dup && x_ver.iter().all(|v| v.is_finite()) {
            run_high(&mut st, &x_ver, &mut eval_high);
        }
    }

    let mut surrogate_diag = Vec::new();
    let rho_final = last_ck.as_ref().map_or(1.0, |ck| ck.rho);
    if let Some(ck) = last_ck {
        let name = setup
            .objectives
            .first()
            .map_or("objective", |o| o.name.as_str());
        surrogate_diag.push(ck.loo_diagnostics(name));
    }
    for (m, gp) in &last_con_gps {
        surrogate_diag.push(gp.loo_diagnostics(&setup.constraints[*m].name));
    }

    let log = vec![DesignLogEntry {
        timestamp: format!("{:.2}s", t0.elapsed().as_secs_f64()),
        stage: "MultiFidelity Co-Kriging".into(),
        summary: format!(
            "Completed {} HF + {} LF evaluations (total cost = {:.2}, rho = {:.3})",
            st.n_hf_evals, st.n_lf_evals, st.spent, rho_final
        ),
        verified: true,
    }];

    Ok(finalize_opt_result(
        &codec,
        setup,
        format!("MultiFidelity Co-Kriging (HF={}, LF={})", st.n_hf_evals, st.n_lf_evals),
        st.candidates,
        surrogate_diag,
        t0.elapsed().as_secs_f64(),
        None,
        log,
    ))
}

fn target_std_slice(y: &[f64]) -> f64 {
    let n = y.len();
    if n == 0 {
        return 1.0;
    }
    let m = y.iter().sum::<f64>() / n as f64;
    if n == 1 {
        return m.abs().max(1e-12);
    }
    let s = (y.iter().map(|&v| (v - m).powi(2)).sum::<f64>() / n as f64).sqrt();
    if s <= 1e-15 { m.abs().max(1e-12) } else { s }
}

#[cfg(test)]
mod unit_conversion_tests {
    use super::*;
    use crate::model::CaseParam;
    use crate::opt::schema::DesignVar;

    fn sample_project() -> Project {
        let mut p = Project::default();
        p.cases.params.push(CaseParam {
            name: "length_m".into(),
            unit: "m".into(),
            description: String::new(),
            values: vec![0.1],
        });
        p.cases.params.push(CaseParam {
            name: "length_cm".into(),
            unit: "cm".into(),
            description: String::new(),
            values: vec![10.0],
        });
        p.cases.params.push(CaseParam {
            name: "temp_k".into(),
            unit: "K".into(),
            description: String::new(),
            values: vec![300.0],
        });
        p.cases.params.push(CaseParam {
            name: "temp_c".into(),
            unit: "degC".into(),
            description: String::new(),
            values: vec![25.0],
        });
        p.cases.params.push(CaseParam {
            name: "press_unspecified".into(),
            unit: String::new(),
            description: String::new(),
            values: vec![1e5],
        });
        p
    }

    #[test]
    fn convert_to_case_unit_handles_si_non_si_affine_and_fallback() {
        let p = sample_project();
        // SI passthrough & empty source unit
        assert!((convert_to_case_unit(&p, "length_m", "m", 0.25) - 0.25).abs() < 1e-12);
        assert!((convert_to_case_unit(&p, "length_m", "", 0.25) - 0.25).abs() < 1e-12);
        // Non-SI -> SI
        assert!((convert_to_case_unit(&p, "length_m", "mm", 250.0) - 0.25).abs() < 1e-12);
        // Non-SI -> non-SI
        assert!((convert_to_case_unit(&p, "length_cm", "mm", 250.0) - 25.0).abs() < 1e-12);
        // Affine temperature conversions (degC <-> K)
        assert!((convert_to_case_unit(&p, "temp_k", "degC", 25.0) - 298.15).abs() < 1e-12);
        assert!((convert_to_case_unit(&p, "temp_c", "K", 300.15) - 27.0).abs() < 1e-12);
        // Case param with empty unit falls back to SI base value
        assert!((convert_to_case_unit(&p, "press_unspecified", "bar", 2.5) - 2.5e5).abs() < 1e-9);
        // Unknown case param falls back to SI base value
        assert!((convert_to_case_unit(&p, "speed_raw", "rpm", 60.0) - std::f64::consts::TAU).abs() < 1e-12);
        // Incompatible dimensions leave value unchanged
        assert!((convert_to_case_unit(&p, "length_m", "bar", 3.0) - 3.0).abs() < 1e-12);
    }

    #[test]
    fn design_overrides_converts_mixed_si_and_non_si_variables() {
        let p = sample_project();
        let codec = DomainCodec::new(vec![
            DesignVar {
                param: "length_m".into(),
                kind: VarKind::Continuous { lo: 10.0, hi: 500.0, log_scale: false },
                unit: "mm".into(),
                initial: None,
            },
            DesignVar {
                param: "temp_k".into(),
                kind: VarKind::Continuous { lo: 0.0, hi: 100.0, log_scale: false },
                unit: "degC".into(),
                initial: None,
            },
            DesignVar {
                param: "press_unspecified".into(),
                kind: VarKind::Continuous { lo: 1.0, hi: 10.0, log_scale: false },
                unit: "bar".into(),
                initial: None,
            },
        ])
        .expect("valid codec");

        let ov = design_overrides(&p, &codec, &[120.0, 20.0, 2.0]);
        assert_eq!(ov.len(), 3);
        assert_eq!(ov[0].0, "length_m");
        assert!((ov[0].1 - 0.12).abs() < 1e-12);
        assert_eq!(ov[1].0, "temp_k");
        assert!((ov[1].1 - 293.15).abs() < 1e-12);
        assert_eq!(ov[2].0, "press_unspecified");
        assert!((ov[2].1 - 2.0e5).abs() < 1e-9);
    }
}

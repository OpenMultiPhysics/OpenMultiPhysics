//! Automatic dispatch from project-level optimization (`run_optimization`) into OpenMultiPhysics'
//! Tier-A discrete adjoint solvers:
//!
//! 1. **Lumped thermal networks** (`crate::thermal_net`): static steady state (`steady_param_grads`)
//!    and backward-Euler transient (`transient_param_grads`), mapping conductances, radiation factors,
//!    advective coolant streams, constant heat sources, and fixed temperatures through arbitrary
//!    parameter expressions and unit conversions.
//! 2. **Electrical circuits** (`crate::circuit::engine`): uncoupled DC operating point (`dc_param_grads`)
//!    and small-signal frequency-domain AC sweeps (`ac_solve_with_adjoint`), propagating nodal/branch
//!    voltages, currents, powers, dB magnitudes, phases, and impedance probes (`|Z|`, `Z phase`,
//!    `|Z| (dBΩ)`), including explicit parameter derivatives `∂y/∂p|_x`.
//! 3. **Gas network acoustics** (`crate::gas::acoustic`): frequency-domain plane-wave transfer-matrix
//!    networks (`solve_freq_adjoint`), propagating pressure, SPL, radiated power, volume velocity,
//!    impedance, transmission loss, and far-field microphones, including explicit `∂TL/∂q_source` terms.
//! 5. **2D finite-volume flow shape** (`crate::pde::fvm::shape_adjoint`): steady laminar
//!    `fvm_flow_2d` with the bump shape parameterisation (RBF morph); the component's own discrete
//!    adjoint reports `adjoint <objective>` metrics and their derivatives with respect to the bump
//!    height, centre and half-width, which are chained with the attribute expressions here.
//! 4. **Wave Based Method acoustics** (`wbm::solver`): frequency-domain WBM models built on the map
//!    (`solve_with_adjoint`), propagating microphone SPL sensitivities via `spl_grad_w`,
//!    `solve_adjoint`, `face_bc_sensitivity` (including impedance chain rule `y_n = 1 / z`),
//!    `source_sensitivity`, and `spl_source_explicit`.
//!
//! # Chain Rule & Unit Coordinates
//!
//! Optimization operates on the unit hypercube `u in [0, 1]^d` (`DomainCodec`). For continuous variable
//! `j` with physical bounds `[lo_j, hi_j]`, physical value `x_j(u_j)`, case-setup override `p_j(x_j)`,
//! and scalar objective or constraint `J`:
//!
//! ```text
//! dJ / du_j = (dx_j / du_j) * (dp_j / dx_j) * (dJ / dp_j)
//!   where dx_j / du_j = hi_j - lo_j               (linear)
//!                     = x_j * ln(hi_j / lo_j)      (log_scale = true)
//!         dp_j / dx_j = U_from.factor / U_case.factor  (or U_from.factor if case unit unset)
//! ```
//!
//! For complex frequency-domain adjoints under `e^{+jωt}`, Wirtinger conventions satisfy:
//! `δJ = 2 Re(Σ (∂J/∂v_k) δv_k) = ∂J/∂p|_x δp + 2 Re(λ^T (∂z/∂p - ∂A/∂p · x)) δp`.

use crate::assemble;
use crate::circuit::devices::SwitchKind;
use crate::circuit::engine::{Circuit, CircuitGrads, Kind, emit as circuit_emit, heat_of as circuit_heat_of};
use crate::expr::{self, Node as ExprNode, Op as ExprOp};
use crate::gas::acoustic::{
    self, AcElem, AcNet, AcousticGrads, F_MIN as GAS_F_MIN, Medium, Mic, TermKind, duct_abcd, outputs as gas_outputs,
    spl as gas_spl, term_admittance, tl_source,
};
use crate::gas::defs::TERMS as GAS_TERMS;
use crate::gas::link::GasRt;
use crate::gas::net::{End as GasEnd, FlowKind as GasFlowKind, NodeRef as GasNodeRef};
use crate::gas::thermo;
use crate::model::{self, FnSpec, Project, StudyKind, Value};
use crate::opt::kpi::{KpiLeaf, MeasNode, eval_measurement_diff, parse_measurement};
use crate::opt::samplers::DomainCodec;
use crate::opt::schema::{Candidate, CmpOp, Constraint, EvalStatus, GradMode, Objective, OptGoal, OptSetup, VarKind};
use crate::run::{CaseResult, ChannelMeta, empty_result};
use crate::thermal_net::{self, End as ThEnd, K0, Path as ThPath, Runtime as ThRuntime, SIGMA, ThermalGrads};
use crate::units;
use crate::validate;
use crate::wbm_link::{self, Spectrum};
use num_complex::Complex64;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;
use wbm::geom::V3;
use wbm::solver::{
    AdjointSolver, Settings as WbmSettings, Solution as WbmSolution, solve_with_adjoint, spl as wbm_spl,
};

const R_MIN: f64 = 1e-9;

/// Single-domain solver family supported by exact Tier-A discrete adjoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TierADomain {
    ThermalSteady,
    ThermalTransient,
    CircuitDc,
    CircuitAc,
    GasAcoustic,
    WbmAcoustic,
    FvmShape,
    /// Central finite-difference shape sensitivity for geometry/CAD-assembly design variables.
    ShapeFd,
}

impl TierADomain {
    pub(crate) fn label(self) -> &'static str {
        match self {
            TierADomain::ThermalSteady => "Thermal",
            TierADomain::ThermalTransient => "Thermal Transient",
            TierADomain::CircuitDc => "Circuit DC",
            TierADomain::CircuitAc => "Circuit AC",
            TierADomain::GasAcoustic => "Gas Acoustic",
            TierADomain::WbmAcoustic => "WBM",
            TierADomain::FvmShape => "FVM shape",
            TierADomain::ShapeFd => "Shape FD",
        }
    }
}

/// Reason an evaluation failed or required fallback to finite differences.
#[derive(Clone, Debug)]
pub enum AdjointEvalError {
    /// Physical / numerical evaluation failure for this candidate (map to `EvalStatus::Failed`).
    Failed(String),
    /// Runtime construct encountered that is outside Tier-A adjoint coverage (triggers FD fallback).
    Unsupported(String),
}

/// Result of evaluating a design point with optional exact gradients in unit coordinates `u`.
#[derive(Clone, Debug)]
pub struct AdjointEvalOut {
    pub candidate: Candidate,
    pub f_scalar: f64,
    pub grad_f_u: Vec<f64>,
    pub jac_cons_u: Vec<Vec<f64>>,
}

/// Prepared Tier-A discrete adjoint evaluator for a project and optimization setup.
pub struct AdjointEvaluator {
    domain: TierADomain,
    eval_proj: Project,
    orig_proj: Project,
    codec: DomainCodec,
    objectives: Vec<Objective>,
    constraints: Vec<Constraint>,
    /// Linear unit conversion factor `d(case_param) / d(phys)` per design variable.
    case_unit_scales: Vec<f64>,
    /// Case parameter index lookup: `var.param -> index in 0..d`.
    var_index: HashMap<String, usize>,
    /// Precomputed component-to-WBM-face map for `WbmAcoustic`: `comp_id -> Vec<face_idx>`.
    wbm_face_map: HashMap<u32, Vec<usize>>,
    /// Active frequency indices when all WBM KPIs use `spectrum_at` at constant frequencies; None => full sweep.
    wbm_fixed_freq_indices: Option<Vec<usize>>,
    /// WBM domain component id (when `domain == WbmAcoustic`).
    wbm_comp_id: u32,
}

impl AdjointEvaluator {
    pub fn domain(&self) -> TierADomain {
        self.domain
    }

    pub fn domain_label(&self) -> &'static str {
        self.domain.label()
    }
}

// ----------------------------------------------------------------------------- dual arithmetic over expr::Node

#[derive(Clone, Debug)]
struct DualVec {
    v: f64,
    g: Vec<f64>,
}

impl DualVec {
    fn constant(v: f64, d: usize) -> Self {
        Self { v, g: vec![0.0; d] }
    }

    fn add(&self, o: &Self) -> Self {
        Self { v: self.v + o.v, g: self.g.iter().zip(&o.g).map(|(a, b)| a + b).collect() }
    }

    fn sub(&self, o: &Self) -> Self {
        Self { v: self.v - o.v, g: self.g.iter().zip(&o.g).map(|(a, b)| a - b).collect() }
    }

    fn neg(&self) -> Self {
        Self { v: -self.v, g: self.g.iter().map(|a| -a).collect() }
    }

    fn mul(&self, o: &Self) -> Self {
        Self { v: self.v * o.v, g: self.g.iter().zip(&o.g).map(|(da, db)| da * o.v + self.v * db).collect() }
    }

    fn div(&self, o: &Self) -> Self {
        let inv2 = 1.0 / (o.v * o.v);
        Self { v: self.v / o.v, g: self.g.iter().zip(&o.g).map(|(da, db)| (da * o.v - self.v * db) * inv2).collect() }
    }

    fn scale(&self, c: f64, offset: f64) -> Self {
        Self { v: self.v * c + offset, g: self.g.iter().map(|da| da * c).collect() }
    }

    fn pow(&self, o: &Self) -> Result<Self, String> {
        let val = self.v.powf(o.v);
        let da = if o.v == 0.0 { 0.0 } else { o.v * self.v.powf(o.v - 1.0) };
        let b_active = o.g.iter().any(|&x| x != 0.0);
        let db = if b_active {
            if self.v > 0.0 {
                val * self.v.ln()
            } else {
                return Err("non-differentiable pow() base wrt exponent parameter".into());
            }
        } else {
            0.0
        };
        let a_active = self.g.iter().any(|&x| x != 0.0);
        if a_active && !da.is_finite() {
            return Err("non-finite pow() derivative".into());
        }
        Ok(Self { v: val, g: self.g.iter().zip(&o.g).map(|(&ga, &gb)| da * ga + db * gb).collect() })
    }

    fn has_active(&self) -> bool {
        self.g.iter().any(|&x| x != 0.0)
    }
}

fn eval_expr_node_diff(
    node: &ExprNode,
    strict: bool,
    cases: &model::CaseSetup,
    var_index: &HashMap<String, usize>,
    d: usize,
) -> Result<DualVec, String> {
    match node {
        ExprNode::Num(v) | ExprNode::Const(v) => Ok(DualVec::constant(*v, d)),
        ExprNode::Var(name) => {
            let p =
                cases.params.iter().find(|cp| cp.name == *name).ok_or_else(|| format!("unknown parameter '{name}'"))?;
            let val = p.values.first().copied().unwrap_or(0.0);
            let mut g = vec![0.0; d];
            let factor = if strict && !p.unit.trim().is_empty() {
                units::parse_unit(p.unit.trim()).map(|u| (u.factor, u.offset)).unwrap_or((1.0, 0.0))
            } else {
                (1.0, 0.0)
            };
            if let Some(&j) = var_index.get(name) {
                g[j] = factor.0;
            }
            let v = if strict { val * factor.0 + factor.1 } else { val };
            Ok(DualVec { v, g })
        }
        ExprNode::Neg(a) => Ok(eval_expr_node_diff(a, strict, cases, var_index, d)?.neg()),
        ExprNode::Unit(a, u, _) => Ok(eval_expr_node_diff(a, strict, cases, var_index, d)?.scale(u.factor, u.offset)),
        ExprNode::Bin(op, a, b) => {
            let qa = eval_expr_node_diff(a, strict, cases, var_index, d)?;
            let qb = eval_expr_node_diff(b, strict, cases, var_index, d)?;
            match op {
                ExprOp::Add => Ok(qa.add(&qb)),
                ExprOp::Sub => Ok(qa.sub(&qb)),
                ExprOp::Mul => Ok(qa.mul(&qb)),
                ExprOp::Div => Ok(qa.div(&qb)),
                ExprOp::Pow => qa.pow(&qb),
            }
        }
        ExprNode::Call(name, args) => {
            let mut qs = Vec::with_capacity(args.len());
            for a in args {
                qs.push(eval_expr_node_diff(a, strict, cases, var_index, d)?);
            }
            match name.as_str() {
                "floor" | "ceil" | "round" | "sign" | "eq" | "ne" | "lt" | "gt" | "le" | "ge" => {
                    if qs.iter().any(|q| q.has_active()) {
                        return Err(format!("attribute expression uses non-differentiable {name}()"));
                    }
                    let vs: Vec<f64> = qs.iter().map(|q| q.v).collect();
                    let val = eval_scalar_expr_fn(name, &vs);
                    Ok(DualVec::constant(val, d))
                }
                "if" => {
                    if qs[0].has_active() {
                        return Err("attribute expression uses active parameter in if() condition".into());
                    }
                    Ok(if qs[0].v != 0.0 { qs.swap_remove(1) } else { qs.swap_remove(2) })
                }
                "min" => Ok(qs
                    .into_iter()
                    .min_by(|a, b| a.v.total_cmp(&b.v))
                    .unwrap_or_else(|| DualVec::constant(f64::NAN, d))),
                "max" => Ok(qs
                    .into_iter()
                    .max_by(|a, b| a.v.total_cmp(&b.v))
                    .unwrap_or_else(|| DualVec::constant(f64::NAN, d))),
                "sqrt" => {
                    if qs[0].v <= 0.0 && qs[0].has_active() {
                        return Err("sqrt() at <= 0 in attribute expression".into());
                    }
                    let s = qs[0].v.sqrt();
                    let scale = if qs[0].has_active() { 0.5 / s } else { 0.0 };
                    Ok(DualVec { v: s, g: qs[0].g.iter().map(|&x| x * scale).collect() })
                }
                "abs" => {
                    let sgn = if qs[0].v > 0.0 {
                        1.0
                    } else if qs[0].v < 0.0 {
                        -1.0
                    } else {
                        0.0
                    };
                    Ok(DualVec { v: qs[0].v.abs(), g: qs[0].g.iter().map(|&x| x * sgn).collect() })
                }
                "sin" => Ok(DualVec { v: qs[0].v.sin(), g: qs[0].g.iter().map(|&x| x * qs[0].v.cos()).collect() }),
                "cos" => Ok(DualVec { v: qs[0].v.cos(), g: qs[0].g.iter().map(|&x| x * -qs[0].v.sin()).collect() }),
                "tan" => {
                    let c = qs[0].v.cos();
                    let sec2 = 1.0 / (c * c);
                    Ok(DualVec { v: qs[0].v.tan(), g: qs[0].g.iter().map(|&x| x * sec2).collect() })
                }
                "asin" => {
                    let df = 1.0 / (1.0 - qs[0].v * qs[0].v).sqrt();
                    Ok(DualVec { v: qs[0].v.asin(), g: qs[0].g.iter().map(|&x| x * df).collect() })
                }
                "acos" => {
                    let df = -1.0 / (1.0 - qs[0].v * qs[0].v).sqrt();
                    Ok(DualVec { v: qs[0].v.acos(), g: qs[0].g.iter().map(|&x| x * df).collect() })
                }
                "atan" => {
                    let df = 1.0 / (1.0 + qs[0].v * qs[0].v);
                    Ok(DualVec { v: qs[0].v.atan(), g: qs[0].g.iter().map(|&x| x * df).collect() })
                }
                "sinh" => Ok(DualVec { v: qs[0].v.sinh(), g: qs[0].g.iter().map(|&x| x * qs[0].v.cosh()).collect() }),
                "cosh" => Ok(DualVec { v: qs[0].v.cosh(), g: qs[0].g.iter().map(|&x| x * qs[0].v.sinh()).collect() }),
                "tanh" => {
                    let c = qs[0].v.cosh();
                    let df = 1.0 / (c * c);
                    Ok(DualVec { v: qs[0].v.tanh(), g: qs[0].g.iter().map(|&x| x * df).collect() })
                }
                "exp" => {
                    let ev = qs[0].v.exp();
                    Ok(DualVec { v: ev, g: qs[0].g.iter().map(|&x| x * ev).collect() })
                }
                "ln" => Ok(DualVec { v: qs[0].v.ln(), g: qs[0].g.iter().map(|&x| x / qs[0].v).collect() }),
                "log10" => {
                    let df = 1.0 / (qs[0].v * std::f64::consts::LN_10);
                    Ok(DualVec { v: qs[0].v.log10(), g: qs[0].g.iter().map(|&x| x * df).collect() })
                }
                "pow" => qs[0].pow(&qs[1]),
                "hypot" => {
                    let h = qs[0].v.hypot(qs[1].v);
                    if h <= 0.0 {
                        Ok(DualVec::constant(0.0, d))
                    } else {
                        Ok(DualVec {
                            v: h,
                            g: qs[0]
                                .g
                                .iter()
                                .zip(&qs[1].g)
                                .map(|(&ga, &gb)| (qs[0].v * ga + qs[1].v * gb) / h)
                                .collect(),
                        })
                    }
                }
                "atan2" => {
                    let r2 = qs[0].v * qs[0].v + qs[1].v * qs[1].v;
                    Ok(DualVec {
                        v: qs[0].v.atan2(qs[1].v),
                        g: qs[0].g.iter().zip(&qs[1].g).map(|(&ga, &gb)| (qs[1].v * ga - qs[0].v * gb) / r2).collect(),
                    })
                }
                _ => Err(format!("unsupported scalar call {name}() in attribute expression")),
            }
        }
        expr::Node::Str(_) => Err("string literal not supported in differentiable expression".into()),
    }
}

fn eval_scalar_expr_fn(name: &str, a: &[f64]) -> f64 {
    let b = |x: bool| if x { 1.0 } else { 0.0 };
    match name {
        "floor" => a[0].floor(),
        "ceil" => a[0].ceil(),
        "round" => a[0].round(),
        "sign" => {
            if a[0] > 0.0 {
                1.0
            } else if a[0] < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        "eq" => b((a[0] - a[1]).abs() < 1e-9),
        "ne" => b((a[0] - a[1]).abs() >= 1e-9),
        "lt" => b(a[0] < a[1]),
        "gt" => b(a[0] > a[1]),
        "le" => b(a[0] <= a[1]),
        "ge" => b(a[0] >= a[1]),
        _ => f64::NAN,
    }
}

fn eval_attr_text_diff(
    text: &str,
    target_unit: &str,
    cases: &model::CaseSetup,
    var_index: &HashMap<String, usize>,
    d: usize,
) -> Result<DualVec, String> {
    let node = expr::parse(text).map_err(|e| e.msg)?;
    let strict = expr::has_units(&node);
    let q = eval_expr_node_diff(&node, strict, cases, var_index, d)?;
    let target = if target_unit.trim().is_empty() { None } else { units::parse_unit(target_unit).ok() };
    if strict && let Some(t) = target { Ok(q.scale(1.0 / t.factor, -t.offset / t.factor)) } else { Ok(q) }
}

/// Evaluates scalar attribute `key` on `comp` returning `(value_in_attr_unit, ∂value/∂case_params)`.
fn eval_comp_num_diff(
    comp: &model::Component,
    key: &str,
    cases: &model::CaseSetup,
    var_index: &HashMap<String, usize>,
    d: usize,
) -> Result<DualVec, String> {
    let val = comp
        .params
        .get(key)
        .cloned()
        .or_else(|| crate::library::def(&comp.kind).and_then(|def| def.param(key)).map(|p| p.default.clone()))
        .unwrap_or(Value::Num(0.0));
    let unit = model::attr_unit(&comp.kind, key);
    match val {
        Value::Num(v) => Ok(DualVec::constant(v, d)),
        Value::Int(i) => Ok(DualVec::constant(i as f64, d)),
        Value::Bool(b) => Ok(DualVec::constant(if b { 1.0 } else { 0.0 }, d)),
        Value::Param(text) => eval_attr_text_diff(&text, &unit, cases, var_index, d),
        other => Err(format!("{}: attribute '{key}' is not numeric ({})", comp.name, other.display())),
    }
}

/// Evaluates constant function attribute `key` on `comp` returning `(value_in_attr_unit, ∂value/∂case_params)`.
fn eval_comp_const_func_diff(
    comp: &model::Component,
    key: &str,
    cases: &model::CaseSetup,
    var_index: &HashMap<String, usize>,
    d: usize,
) -> Result<DualVec, String> {
    let val = comp
        .params
        .get(key)
        .cloned()
        .or_else(|| crate::library::def(&comp.kind).and_then(|def| def.param(key)).map(|p| p.default.clone()))
        .unwrap_or(Value::Num(0.0));
    match val {
        Value::Func(FnSpec::Const { v }) => {
            let fkey = format!("{key}.const.v");
            if let Some(text) = comp.fn_exprs.get(&fkey) {
                let unit = model::attr_unit(&comp.kind, key);
                eval_attr_text_diff(text, &unit, cases, var_index, d)
            } else {
                Ok(DualVec::constant(v, d))
            }
        }
        Value::Func(other) => Err(format!(
            "{}: time-varying '{}' ({}) is not supported for exact adjoints",
            comp.name,
            key,
            other.variant_key()
        )),
        Value::Num(_) | Value::Param(_) => eval_comp_num_diff(comp, key, cases, var_index, d),
        _ => Ok(DualVec::constant(0.0, d)),
    }
}

// ----------------------------------------------------------------------------- KPI AST static checks

fn check_kpi_ast_disallowed(node: &MeasNode, domain: TierADomain, allow_peak_amp: bool) -> Result<(), String> {
    match node {
        MeasNode::Num(_) | MeasNode::Const(_) | MeasNode::Str(_) | MeasNode::Var(_) => Ok(()),
        MeasNode::Neg(a) | MeasNode::Unit(a, ..) => check_kpi_ast_disallowed(a, domain, allow_peak_amp),
        MeasNode::Bin(_, a, b) => {
            check_kpi_ast_disallowed(a, domain, allow_peak_amp)?;
            check_kpi_ast_disallowed(b, domain, allow_peak_amp)
        }
        MeasNode::Call(f, args) => {
            match f.as_str() {
                "thd" | "settling_time" | "overshoot" | "peak_freq" | "mode_freq" | "mode_damping" => {
                    return Err(format!("KPI function {f}() is not supported by Tier-A discrete adjoints"));
                }
                "user_kpi" => {
                    return Err(
                        "KPI function user_kpi() calls a user WebAssembly KPI hook, which cannot be differentiated: Tier-A discrete adjoints do not support it"
                            .into(),
                    );
                }
                "peak_amp" if !allow_peak_amp => {
                    return Err("time-series peak_amp() is not supported by Tier-A discrete adjoints".into());
                }
                "initial" | "min" | "max" | "mean" | "rms" | "integral" | "at_time" | "metric"
                    if domain == TierADomain::ThermalTransient =>
                {
                    if args.len() == 1 && matches!(args[0], MeasNode::Str(_)) {
                        return Err(format!(
                            "transient thermal adjoint only differentiates final() node temperatures, not {f}()"
                        ));
                    }
                    if f != "min" && f != "max" {
                        return Err(format!(
                            "transient thermal adjoint only differentiates final() node temperatures, not {f}()"
                        ));
                    }
                }
                _ => {}
            }
            for a in args {
                check_kpi_ast_disallowed(a, domain, allow_peak_amp)?;
            }
            Ok(())
        }
    }
}

/// Checks if a WBM KPI AST consists solely of `spectrum_at(..., const)` / `Var` / scalar arithmetic
/// and extracts the fixed target frequencies (None if `spectrum_max` / `spectrum_min` / `peak_amp` is present).
fn collect_wbm_fixed_freqs(node: &MeasNode, var_names: &HashSet<String>, freqs: &mut Vec<f64>) -> bool {
    match node {
        MeasNode::Num(_) | MeasNode::Const(_) | MeasNode::Str(_) | MeasNode::Var(_) => true,
        MeasNode::Neg(a) | MeasNode::Unit(a, ..) => collect_wbm_fixed_freqs(a, var_names, freqs),
        MeasNode::Bin(_, a, b) => {
            collect_wbm_fixed_freqs(a, var_names, freqs) && collect_wbm_fixed_freqs(b, var_names, freqs)
        }
        MeasNode::Call(f, args) => match f.as_str() {
            "spectrum_max" | "spectrum_min" | "peak_amp" => false,
            "spectrum_at" => {
                if let Some(arg_f) = args.get(1) {
                    if let Some(val) = const_kpi_eval(arg_f, var_names) {
                        freqs.push(val);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            _ => args.iter().all(|a| collect_wbm_fixed_freqs(a, var_names, freqs)),
        },
    }
}

fn const_kpi_eval(node: &MeasNode, var_names: &HashSet<String>) -> Option<f64> {
    match node {
        MeasNode::Num(v) | MeasNode::Const(v) => Some(*v),
        MeasNode::Var(_) => None,
        MeasNode::Neg(a) => const_kpi_eval(a, var_names).map(|v| -v),
        MeasNode::Unit(a, u, _) => const_kpi_eval(a, var_names).map(|v| v * u.factor + u.offset),
        MeasNode::Bin(op, a, b) => {
            let (x, y) = (const_kpi_eval(a, var_names)?, const_kpi_eval(b, var_names)?);
            use crate::opt::kpi::MeasOp;
            Some(match op {
                MeasOp::Add => x + y,
                MeasOp::Sub => x - y,
                MeasOp::Mul => x * y,
                MeasOp::Div => x / y,
                MeasOp::Pow => x.powf(y),
            })
        }
        MeasNode::Call(f, args) => {
            let vals: Option<Vec<f64>> = args.iter().map(|a| const_kpi_eval(a, var_names)).collect();
            let v = vals?;
            Some(match f.as_str() {
                "sqrt" => v[0].sqrt(),
                "abs" => v[0].abs(),
                "sin" => v[0].sin(),
                "cos" => v[0].cos(),
                "tan" => v[0].tan(),
                "exp" => v[0].exp(),
                "ln" => v[0].ln(),
                "log10" => v[0].log10(),
                "pow" => v[0].powf(v[1]),
                _ => return None,
            })
        }
        MeasNode::Str(_) => None,
    }
}

// ----------------------------------------------------------------------------- unit conversion helpers

fn case_unit_scale(project: &Project, param: &str, src_unit: &str) -> f64 {
    let from = src_unit.trim();
    if from.is_empty() {
        return 1.0;
    }
    let Ok(uf) = units::parse_unit(from) else {
        return 1.0;
    };
    let dst = project.cases.params.iter().find(|p| p.name == param).map(|p| p.unit.trim()).filter(|u| !u.is_empty());
    if let Some(to) = dst
        && let Ok(ut) = units::parse_unit(to)
        && uf.dim == ut.dim
        && ut.factor != 0.0
    {
        return uf.factor / ut.factor;
    }
    if dst.is_none() {
        return uf.factor;
    }
    1.0
}

fn design_unit_to_case_scales(
    vars: &[crate::opt::schema::DesignVar],
    case_unit_scales: &[f64],
    phys: &[f64],
) -> Vec<f64> {
    vars.iter()
        .enumerate()
        .map(|(j, v)| {
            let dx_du = match &v.kind {
                VarKind::Continuous { lo, hi, log_scale } => {
                    if *log_scale {
                        phys[j] * (hi / lo).ln()
                    } else {
                        hi - lo
                    }
                }
                _ => 0.0,
            };
            dx_du * case_unit_scales[j]
        })
        .collect()
}

// ----------------------------------------------------------------------------- eligibility check & preparation

/// Inspects `project` and `setup` to determine whether exact Tier-A discrete adjoints apply.
pub fn try_prepare_adjoint(
    project: &Project,
    setup: &OptSetup,
    codec: &DomainCodec,
    use_rdo: bool,
) -> Result<AdjointEvaluator, String> {
    if use_rdo {
        return Err("RDO uses Monte Carlo perturbations; analytical adjoints are not dispatched".into());
    }
    if setup.settings.use_gradients == GradMode::Off {
        return Err("GradMode::Off disables adjoint gradients".into());
    }
    if !codec.all_continuous() {
        return Err("discrete or integer design variables require derivative-free handling".into());
    }
    if setup.objectives.len() != 1 {
        return Err("L-BFGS-B requires a single objective".into());
    }
    let d = codec.dim();
    if d == 0 {
        return Err("optimization requires at least one design variable".into());
    }
    if !validate::validate(project).into_iter().all(|i| !i.error) {
        return Err("model validation has errors".into());
    }
    if crate::chem::has_chem(project) {
        return Err("chemistry studies have no Tier-A discrete adjoint".into());
    }

    let flat_opt = crate::subassembly::flatten_for_run(project).map_err(|e| format!("subassembly flatten: {e}"))?;
    let base_proj = flat_opt.unwrap_or_else(|| project.clone());
    let eval_proj = base_proj.resolve_choice_params(0).into_owned();

    let mut var_index = HashMap::new();
    let mut var_names = HashSet::new();
    let mut case_unit_scales = Vec::with_capacity(d);
    for (j, v) in codec.vars().iter().enumerate() {
        if !var_index.contains_key(&v.param) {
            var_index.insert(v.param.clone(), j);
        }
        var_names.insert(v.param.clone());
        case_unit_scales.push(case_unit_scale(project, &v.param, &v.unit));
    }

    // Disallow design variables bound to dropdown choices.
    for site in base_proj.choice_param_sites() {
        if var_names.contains(&site.param_name) {
            return Err(format!(
                "design variable '{}' controls a discrete dropdown Choice '{}'",
                site.param_name, site.key
            ));
        }
    }

    // If any design variable modifies a GeometryAsset or AssemblyAsset parameter, dispatch
    // the ShapeFd (central finite-difference shape sensitivity) fallback instead of failing.
    let modifies_geom = eval_proj.geometries.iter().any(|g| {
        crate::geom::eval::referenced_params_with_assets(g, Some(&eval_proj.geometries))
            .into_iter()
            .any(|pname| var_names.contains(&pname))
    });
    let modifies_asm = eval_proj.assemblies.iter().any(|asm| {
        asm.exposed_params.iter().any(|ep| var_names.contains(&ep.name) || var_names.contains(&ep.param_name))
            || asm.parts.iter().any(|pt| {
                pt.parameters.keys().any(|pname| {
                    var_names.contains(pname) || var_names.contains(&format!("{}_{}", pt.id, pname))
                })
            })
    }) || crate::geom::solidcraft_bridge::collect_cad_document_params(&eval_proj)
        .into_iter()
        .any(|(pname, _, _, _)| var_names.contains(&pname));
    if modifies_geom || modifies_asm {
        for obj in &setup.objectives {
            crate::opt::kpi::check_measurement_expr(&obj.expr)?;
        }
        for con in &setup.constraints {
            crate::opt::kpi::check_measurement_expr(&con.expr)?;
        }
        return Ok(AdjointEvaluator {
            domain: TierADomain::ShapeFd,
            eval_proj,
            orig_proj: project.clone(),
            codec: codec.clone(),
            objectives: setup.objectives.clone(),
            constraints: setup.constraints.clone(),
            case_unit_scales,
            var_index,
            wbm_face_map: HashMap::new(),
            wbm_fixed_freq_indices: None,
            wbm_comp_id: 0,
        });
    }

    let domain = detect_domain(&eval_proj)?;

    let allow_peak_amp = matches!(domain, TierADomain::CircuitAc | TierADomain::GasAcoustic | TierADomain::WbmAcoustic);
    for obj in &setup.objectives {
        let ast = parse_measurement(&obj.expr)?;
        check_kpi_ast_disallowed(&ast, domain, allow_peak_amp)?;
    }
    for con in &setup.constraints {
        let ast = parse_measurement(&con.expr)?;
        check_kpi_ast_disallowed(&ast, domain, allow_peak_amp)?;
    }

    // Check every expression site referencing a design variable lands cleanly inside supported attributes.
    verify_param_sites(&eval_proj, domain, &var_names, &var_index, d)?;

    let mut ev = AdjointEvaluator {
        domain,
        eval_proj,
        orig_proj: project.clone(),
        codec: codec.clone(),
        objectives: setup.objectives.clone(),
        constraints: setup.constraints.clone(),
        case_unit_scales,
        var_index,
        wbm_face_map: HashMap::new(),
        wbm_fixed_freq_indices: None,
        wbm_comp_id: 0,
    };

    if domain == TierADomain::WbmAcoustic {
        ev.prepare_wbm(&var_names)?;
    }

    Ok(ev)
}

fn detect_domain(p: &Project) -> Result<TierADomain, String> {
    let has_th = p.components.iter().any(|c| thermal_net::is_thermal(&c.kind));
    let has_el = p.components.iter().any(|c| crate::circuit::is_circuit(&c.kind));
    let has_gas = p.components.iter().any(|c| crate::gas::is_gas(&c.kind) && c.kind != "gas_setup");
    let has_wbm = p.components.iter().any(|c| wbm_link::is_wbm(&c.kind) || wbm_link::is_acoustic(&c.kind));
    let has_cfd = p.components.iter().any(|c| c.kind.starts_with("cfd_"));
    let has_ref = p.components.iter().any(|c| c.kind.starts_with("ref_"));
    let has_mag = p.components.iter().any(|c| c.kind.starts_with("mag_"));
    let has_vt = p.components.iter().any(|c| c.kind.starts_with("vt_"));
    let has_ctl = p.components.iter().any(|c| c.kind.starts_with("ctl_"));
    if p.components.iter().any(|c| crate::pde::fvm::model::is_fvm(&c.kind)) {
        return detect_fvm_shape(p);
    }

    if has_cfd || has_ref || has_mag || has_vt || has_ctl {
        return Err("mixed multiphysics or unsupported domain components present".into());
    }

    let n_dom = usize::from(has_th) + usize::from(has_el) + usize::from(has_gas) + usize::from(has_wbm);
    if n_dom != 1 {
        return Err("Tier-A adjoint requires a single pure domain (thermal, circuit, gas acoustic, or WBM)".into());
    }

    // Reject mechanical / Chrono-only parts that turn the model into a coupled Chrono run.
    let all_pure_kinds = p.components.iter().all(|c| {
        thermal_net::is_thermal(&c.kind)
            || crate::circuit::is_circuit(&c.kind)
            || crate::gas::is_gas(&c.kind)
            || wbm_link::is_wbm(&c.kind)
            || wbm_link::is_acoustic(&c.kind)
    });
    if !all_pure_kinds {
        return Err("model includes mechanical/FE/Chrono components outside Tier-A domains".into());
    }

    match (has_th, has_el, has_gas, has_wbm, p.study.kind) {
        (true, false, false, false, StudyKind::Static) => {
            check_thermal_purity(p, false)?;
            Ok(TierADomain::ThermalSteady)
        }
        (true, false, false, false, StudyKind::Transient) => {
            check_thermal_purity(p, true)?;
            Ok(TierADomain::ThermalTransient)
        }
        (false, true, false, false, StudyKind::Static) => {
            check_circuit_purity(p, false)?;
            Ok(TierADomain::CircuitDc)
        }
        (false, true, false, false, StudyKind::Frequency) => {
            check_circuit_purity(p, true)?;
            Ok(TierADomain::CircuitAc)
        }
        (false, false, true, false, StudyKind::Frequency) => {
            check_gas_purity(p)?;
            Ok(TierADomain::GasAcoustic)
        }
        (false, false, false, true, StudyKind::Frequency) => {
            check_wbm_purity(p)?;
            Ok(TierADomain::WbmAcoustic)
        }
        _ => Err(format!("study kind '{}' is not supported by Tier-A adjoints for this domain", p.study.kind.name())),
    }
}

/// Single steady laminar `fvm_flow_2d` with the bump shape parameterisation and adjoint sensitivities.
fn detect_fvm_shape(p: &Project) -> Result<TierADomain, String> {
    if p.components.len() != 1 {
        return Err("the finite-volume shape adjoint needs a model with one fvm_flow_2d component".into());
    }
    if p.study.kind != StudyKind::Static {
        return Err("the finite-volume shape adjoint needs the Static (steady) study".into());
    }
    let c = &p.components[0];
    let q = assemble::P { comp: c, project: p, case: 0 };
    if q.choice("shape") != "Channel" || q.choice("shape_morph") != crate::pde::fvm::shape_adjoint::MORPHS[1] {
        return Err("fvm_flow_2d: discrete-adjoint gradients need the channel with the 'Bump on the bottom wall' shape parameterisation".into());
    }
    if !q.boolean("adjoint") {
        return Err("fvm_flow_2d: the 'Adjoint shape sensitivities' option is off".into());
    }
    if q.choice("turbulence") != "Laminar" {
        return Err("fvm_flow_2d: the shape adjoint is laminar only".into());
    }
    if q.boolean("energy") {
        return Err("fvm_flow_2d: the shape adjoint does not differentiate the energy equation".into());
    }
    Ok(TierADomain::FvmShape)
}

fn check_thermal_purity(p: &Project, transient: bool) -> Result<(), String> {
    if p.components.iter().any(|c| c.kind == "th_pump") {
        return Err("th_pump requires mechanical shaft coupling".into());
    }
    if p.components.iter().any(|c| c.kind == "th_reaction") {
        return Err("th_reaction exothermic kinetics are excluded from Tier-A adjoint dispatch".into());
    }
    if transient {
        let dt = p.study.dt.max(crate::scope::min_dt_for(p));
        if !(dt > 0.0 && dt.is_finite() && p.study.t_end >= 0.0) {
            return Err("invalid transient study time setup".into());
        }
    }
    Ok(())
}

fn check_circuit_purity(p: &Project, is_ac: bool) -> Result<(), String> {
    let assembled = assemble::assemble(p, 0)?;
    let Some(rt) = assembled.circuit() else {
        return Err("circuit runtime missing".into());
    };
    if !rt.pure || !rt.links.is_empty() || !rt.electrodes.is_empty() || !rt.mag_ports.is_empty() {
        return Err("circuit has Chrono / machine / electrode / magnetics couplings".into());
    }
    if !is_ac {
        let coupled = rt.circuit.elems.iter().any(|e| {
            circuit_heat_of(&e.kind).is_some()
                || matches!(
                    &e.kind,
                    Kind::Sw(s) if s.spec.kind != SwitchKind::Ideal && !s.ext_case && (s.spec.thermal.r_jc > 0.0 || s.spec.thermal.r_ca > 0.0)
                )
        });
        if coupled {
            return Err("self-heating electro-thermal fixed point is excluded from DC adjoint".into());
        }
    }
    if is_ac
        && rt.circuit.elems.iter().any(|e| {
            !matches!(
                &e.kind,
                Kind::R { .. }
                    | Kind::C { .. }
                    | Kind::Ind(_)
                    | Kind::V(_)
                    | Kind::I(_)
                    | Kind::Voltmeter(_)
                    | Kind::Ammeter(_)
                    | Kind::Vcvs { .. }
                    | Kind::Vccs { .. }
                    | Kind::Ccvs { .. }
                    | Kind::Cccs { .. }
                    | Kind::Xfmr { .. }
            )
        })
    {
        return Err("nonlinear / semiconductor small-signal AC operating-point bias sensitivity not supported".into());
    }
    Ok(())
}

fn check_gas_purity(p: &Project) -> Result<(), String> {
    if !p.components.iter().any(|c| c.kind == "gas_source") {
        return Err("gas acoustic model has no gas_source".into());
    }
    let assembled = assemble::assemble(p, 0)?;
    let Some(g) = assembled.gas() else {
        return Err("gas runtime missing".into());
    };
    if !g.pure || !g.nozzles.is_empty() || !g.fv.is_empty() || !g.net.cyls.is_empty() || !g.net.shafts.is_empty() {
        return Err("gas network has transient engine / nozzle / shaft couplings".into());
    }
    Ok(())
}

fn check_wbm_purity(p: &Project) -> Result<(), String> {
    let wbm_comps: Vec<_> = p.components.iter().filter(|c| wbm_link::is_wbm(&c.kind)).collect();
    if wbm_comps.len() != 1 {
        return Err("Tier-A WBM adjoint requires exactly one wbm_acoustics component".into());
    }
    let wbm_c = wbm_comps[0];
    let wp = assemble::P { comp: wbm_c, project: p, case: 0 };
    if wp.choice("mode") != "Acoustic model built on the map" {
        return Err("Tier-A WBM adjoint requires mode 'Acoustic model built on the map'".into());
    }
    if wbm_link::solves_rotor_tones(p, wbm_c.id) {
        return Err("CFD rotor tones not supported for Tier-A WBM adjoint".into());
    }
    for c in p.components.iter().filter(|c| c.kind == "ac_domain") {
        let dp = assemble::P { comp: c, project: p, case: 0 };
        if dp.choice("region") == wbm_link::REGION_FE {
            return Err("hybrid FE-WBM regions are excluded from WBM adjoint".into());
        }
    }
    Ok(())
}

/// Checks every expression site touching any `DesignVar` is whitelisted for `domain`,
/// and checks differentiability of each expression site.
fn verify_param_sites(
    proj: &Project,
    domain: TierADomain,
    var_names: &HashSet<String>,
    var_index: &HashMap<String, usize>,
    d: usize,
) -> Result<(), String> {
    let is_free_end = |comp: &model::Component, iface: &str| -> bool {
        !proj.connections.iter().any(|con| {
            (con.a.comp == comp.id && con.a.interface == iface) || (con.b.comp == comp.id && con.b.interface == iface)
        })
    };

    for site in proj.expr_sites() {
        let refs = expr::names(&site.text);
        if !refs.iter().any(|r| var_names.contains(r)) {
            continue;
        }
        let Some(comp) = proj.comp(site.comp) else { continue };
        let cp = assemble::P { comp, project: proj, case: 0 };

        // Evaluate once to catch non-differentiable ops (`floor`, active `if`, etc.) inside attribute exprs.
        let _ = eval_attr_text_diff(&site.text, &site.unit, &proj.cases, var_index, d)?;

        if let Some(ref field) = site.field {
            let ok_fn = match domain {
                TierADomain::ThermalSteady | TierADomain::ThermalTransient => {
                    matches!(
                        (comp.kind.as_str(), site.key.as_str(), field.as_str()),
                        ("th_heat_source", "P", "v") | ("th_temperature", "T", "v") | ("th_flow", "speed", "v")
                    ) && (comp.kind != "th_flow" || cp.text("same_as").trim().is_empty())
                }
                _ => false,
            };
            if !ok_fn {
                return Err(format!(
                    "{}: parameterized function attribute '{}.{}' is not supported by {:?} adjoint",
                    comp.name, site.key, field, domain
                ));
            }
            continue;
        }

        let k = site.key.as_str();
        let supported = match domain {
            TierADomain::ThermalSteady | TierADomain::ThermalTransient => match (comp.kind.as_str(), k) {
                ("th_conduction", "r") => cp.choice("mode") == "Thermal resistance",
                ("th_conduction", "k" | "area" | "length") => cp.choice("mode") == "Geometry (k·A / L)",
                ("th_conduction", "g") => cp.choice("mode") == "Thermal conductance",
                ("th_convection", "h") => true,
                ("th_convection", "area") => {
                    // Only if neither end is FE surface (pure check guarantees no surfs)
                    true
                }
                ("th_radiation", "emissivity" | "view" | "area") => true,
                ("th_heat_source", "P") => true,
                ("th_temperature", "T") => true,
                ("th_flow", "q" | "rho" | "cp" | "speed") => cp.text("same_as").trim().is_empty(),
                // Note: Tf / Tenv are ONLY supported if wired to a node (unused), never if open-ended Free
                ("th_convection", "Tf") => !is_free_end(comp, "fluid"),
                ("th_radiation", "Tenv") => !is_free_end(comp, "env"),
                ("th_mass", "c" | "m" | "cp" | "T0") if domain == TierADomain::ThermalSteady => false,
                _ => false,
            },
            TierADomain::CircuitDc => match (comp.kind.as_str(), k) {
                ("el_resistor", "r") => true,
                ("el_capacitor", "c") => true,
                ("el_inductor", "r" | "l") => true,
                ("el_coupled_inductors" | "el_transformer", "r1" | "r2") => true,
                ("el_vsource" | "el_isource", "dc") => cp.choice("wave") == "DC",
                _ => false,
            },
            TierADomain::CircuitAc => match (comp.kind.as_str(), k) {
                ("el_resistor", "r") => true,
                ("el_capacitor", "c") => true,
                ("el_inductor", "r" | "l") => true,
                ("el_coupled_inductors" | "el_transformer", "r1" | "r2") => true,
                ("el_vsource" | "el_isource", "ac_mag") => true,
                _ => false,
            },
            TierADomain::GasAcoustic => match (comp.kind.as_str(), k) {
                ("gas_muffler" | "gas_quarter_wave", "length" | "d") => {
                    !(comp.kind == "gas_quarter_wave"
                        && k == "d"
                        && touches_gas_term_or_unsized_source(proj, comp.id, "node"))
                        && !(comp.kind == "gas_muffler"
                            && k == "d"
                            && (touches_gas_term_or_unsized_source(proj, comp.id, "in")
                                || touches_gas_term_or_unsized_source(proj, comp.id, "out")))
                }
                ("gas_pipe", "length") => {
                    let uniform = cp.choice("profile") != "Area table A(x)"
                        && cp.num("d_a").ok() == cp.num("d_b").ok()
                        && !has_active_var(comp, "d_a", var_names)
                        && !has_active_var(comp, "d_b", var_names);
                    uniform || cp.int("ncells").unwrap_or(0) > 0
                }
                ("gas_pipe", "d_a") => {
                    cp.choice("profile") != "Area table A(x)" && !touches_gas_term_or_unsized_source(proj, comp.id, "a")
                }
                ("gas_pipe", "d_b") => {
                    cp.choice("profile") != "Area table A(x)" && !touches_gas_term_or_unsized_source(proj, comp.id, "b")
                }
                ("gas_volume", "v") => true,
                ("gas_helmholtz", "v" | "neck_l") => true,
                ("gas_helmholtz", "neck_d") => !touches_gas_term_or_unsized_source(proj, comp.id, "node"),
                ("gas_orifice" | "gas_valve", "area" | "cd") => true,
                ("gas_source", "q_amp") => true,
                _ => false,
            },
            TierADomain::FvmShape => {
                comp.kind == "fvm_flow_2d" && crate::pde::fvm::shape_adjoint::SHAPE_KEYS.contains(&k)
            }
            TierADomain::WbmAcoustic => match (comp.kind.as_str(), k) {
                ("ac_source", "strength") => true,
                ("ac_obstacle" | "ac_wall", "vn") => cp.choice("bc") == "Normal velocity (vibrating)",
                ("ac_obstacle" | "ac_wall", "z_rel" | "z_im") => cp.choice("bc") == "Impedance",
                _ => false,
            },
            TierADomain::ShapeFd => true,
        };

        if !supported {
            return Err(format!(
                "{}: parameter attribute '{k}' is not analytically differentiated in {:?}",
                comp.name, domain
            ));
        }
    }

    // Extra Thermal guard: if any active link follows a leader (`same_as`), ensure leader is not varied implicitly
    if matches!(domain, TierADomain::ThermalSteady | TierADomain::ThermalTransient) {
        for comp in proj.components.iter().filter(|c| c.kind == "th_flow") {
            let p = assemble::P { comp, project: proj, case: 0 };
            let leader = p.text("same_as");
            if !leader.trim().is_empty()
                && let Some(lc) = proj.components.iter().find(|x| x.name == leader.trim())
            {
                for attr in ["q", "rho", "cp", "speed"] {
                    if has_active_var(lc, attr, var_names) {
                        return Err(format!("th_flow '{}' follows varied leader '{}'", comp.name, lc.name));
                    }
                }
            }
        }
    }

    Ok(())
}

fn has_active_var(comp: &model::Component, key: &str, var_names: &HashSet<String>) -> bool {
    if let Some(Value::Param(t)) = comp.params.get(key)
        && expr::names(t).iter().any(|n| var_names.contains(n))
    {
        return true;
    }
    let prefix = format!("{key}.");
    comp.fn_exprs
        .range(prefix.clone()..)
        .take_while(|(k, _)| k.starts_with(&prefix))
        .any(|(_, t)| expr::names(t).iter().any(|n| var_names.contains(n)))
}

fn touches_gas_term_or_unsized_source(proj: &Project, comp_id: u32, iface: &str) -> bool {
    // Walk gas net connected to `(comp_id, iface)`: check if directly connected to `gas_ambient` or auto-area `gas_source`
    let mut visited = HashSet::new();
    let mut stack = vec![(comp_id, iface.to_string())];
    while let Some((cid, ifname)) = stack.pop() {
        if !visited.insert((cid, ifname.clone())) {
            continue;
        }
        for con in &proj.connections {
            let other = if con.a.comp == cid && con.a.interface == ifname {
                &con.b
            } else if con.b.comp == cid && con.b.interface == ifname {
                &con.a
            } else {
                continue;
            };
            if let Some(oc) = proj.comp(other.comp) {
                if oc.kind == "gas_ambient" {
                    return true;
                }
                if oc.kind == "gas_source" {
                    let sp = assemble::P { comp: oc, project: proj, case: 0 };
                    if sp.num("area").unwrap_or(0.0) <= 0.0 {
                        return true;
                    }
                }
            }
            stack.push((other.comp, other.interface.clone()));
        }
    }
    false
}

impl AdjointEvaluator {
    /// Identifies face indices in `Prepared.faces` for each `ac_obstacle`/`ac_wall` component
    /// using sentinel perturbations in `Model::prepare()` (geometry is fixed during optimization).
    fn prepare_wbm(&mut self, var_names: &HashSet<String>) -> Result<(), String> {
        let Some(wbm_comp) = self.eval_proj.components.iter().find(|c| wbm_link::is_wbm(&c.kind)) else {
            return Err("no wbm_acoustics component found".into());
        };
        self.wbm_comp_id = wbm_comp.id;

        // Precheck whether all WBM KPIs are fixed-frequency `spectrum_at` lookups.
        let mut fixed_freqs = Vec::new();
        let all_fixed = self.objectives.iter().all(|o| {
            parse_measurement(&o.expr)
                .map(|ast| collect_wbm_fixed_freqs(&ast, var_names, &mut fixed_freqs))
                .unwrap_or(false)
        }) && self.constraints.iter().all(|c| {
            parse_measurement(&c.expr)
                .map(|ast| collect_wbm_fixed_freqs(&ast, var_names, &mut fixed_freqs))
                .unwrap_or(false)
        });
        if all_fixed && !fixed_freqs.is_empty() {
            let fs = wbm_link::analysis_freqs(&self.eval_proj, 0, wbm_comp.id);
            if fs.is_empty() {
                return Err("WBM analysis frequency list is empty".into());
            }
            let mut active = Vec::new();
            for fq in fixed_freqs {
                if fq <= fs[0] {
                    active.push(0);
                } else if fq >= fs[fs.len() - 1] {
                    active.push(fs.len() - 1);
                } else {
                    let hi = fs.partition_point(|&f| f < fq);
                    active.push(hi.saturating_sub(1));
                    active.push(hi);
                }
            }
            active.sort_unstable();
            active.dedup();
            self.wbm_fixed_freq_indices = Some(active);
        }

        // Map `Prepared.faces` for every obstacle/wall component whose BC attributes depend on design vars.
        let base_ex = |c: &model::Component, key: &str| -> Result<Complex64, String> {
            let q = assemble::P { comp: c, project: &self.eval_proj, case: 0 };
            Ok(Complex64::new(q.num(key)?, 0.0))
        };
        let (base_model, _) = wbm_link::build_model_with_sources(&self.eval_proj, 0, wbm_comp, &base_ex, &[])?;
        let base_prep = base_model.prepare()?;

        for c in &self.eval_proj.components {
            if !matches!(c.kind.as_str(), "ac_obstacle" | "ac_wall") {
                continue;
            }
            let varied = has_active_var(c, "vn", var_names)
                || has_active_var(c, "z_rel", var_names)
                || has_active_var(c, "z_im", var_names);
            if !varied {
                continue;
            }
            let target_id = c.id;
            let tag_ex = |comp: &model::Component, key: &str| -> Result<Complex64, String> {
                let q = assemble::P { comp, project: &self.eval_proj, case: 0 };
                let base = q.num(key)?;
                if comp.id == target_id && key == "vn" {
                    Ok(Complex64::new(base + 1e3, 0.12345))
                } else {
                    Ok(Complex64::new(base, 0.0))
                }
            };
            let mut tagged_proj = self.eval_proj.clone();
            if let Some(tc) = tagged_proj.comp_mut(target_id) {
                let q = assemble::P { comp: tc, project: &self.eval_proj, case: 0 };
                if q.choice("bc") == "Impedance" {
                    let zr = q.num("z_rel").unwrap_or(1.0);
                    let zi = q.num("z_im").unwrap_or(0.0);
                    tc.params.insert("z_rel".into(), Value::Num(zr + 731.25));
                    tc.params.insert("z_im".into(), Value::Num(zi + 317.75));
                }
            }
            let tagged_wbm = tagged_proj.components.iter().find(|x| x.id == self.wbm_comp_id).unwrap();
            let (tag_model, _) = wbm_link::build_model_with_sources(&tagged_proj, 0, tagged_wbm, &tag_ex, &[])?;
            let tag_prep = tag_model.prepare()?;
            if tag_prep.faces.len() != base_prep.faces.len() {
                return Err(format!("{}: WBM face count mismatch during mapping", c.name));
            }
            let mut faces = Vec::new();
            for (fi, (f0, f1)) in base_prep.faces.iter().zip(&tag_prep.faces).enumerate() {
                if f0.bc != f1.bc {
                    faces.push(fi);
                }
            }
            if faces.is_empty() {
                return Err(format!("{}: could not match component boundary faces in WBM Prepared model", c.name));
            }
            self.wbm_face_map.insert(target_id, faces);
        }

        Ok(())
    }

    /// Evaluates primal (and exact adjoint gradients when `need_grad == true`) at unit vector `u`.
    pub fn evaluate(&self, u: &[f64], need_grad: bool) -> Result<AdjointEvalOut, AdjointEvalError> {
        let t0 = Instant::now();
        let phys = self.codec.decode(u);
        let overrides = super::engine::design_overrides(&self.orig_proj, &self.codec, &phys);
        let scales = design_unit_to_case_scales(self.codec.vars(), &self.case_unit_scales, &phys);

        let mut ov_proj = self.eval_proj.clone();
        ov_proj.cases = ov_proj.cases.with_overrides(0, &overrides);

        match self.domain {
            TierADomain::ThermalSteady => self.eval_thermal_steady(&ov_proj, phys, overrides, scales, need_grad, t0),
            TierADomain::ThermalTransient => {
                self.eval_thermal_transient(&ov_proj, phys, overrides, scales, need_grad, t0)
            }
            TierADomain::CircuitDc => self.eval_circuit_dc(&ov_proj, phys, overrides, scales, need_grad, t0),
            TierADomain::CircuitAc => self.eval_circuit_ac(&ov_proj, phys, overrides, scales, need_grad, t0),
            TierADomain::GasAcoustic => self.eval_gas_acoustic(&ov_proj, phys, overrides, scales, need_grad, t0),
            TierADomain::WbmAcoustic => self.eval_wbm_acoustic(&ov_proj, phys, overrides, scales, need_grad, t0),
            TierADomain::FvmShape => self.eval_fvm_shape(&ov_proj, phys, overrides, scales, need_grad, t0),
            TierADomain::ShapeFd => self.eval_shape_fd(&ov_proj, u, phys, overrides, scales, need_grad, t0),
        }
    }

    // ------------------------------------------------------------------------- Shared KPI + Candidate assembly

    fn finalize_eval(
        &self,
        phys: Vec<f64>,
        overrides: &[(String, f64)],
        scales: &[f64],
        res: &CaseResult,
        need_grad: bool,
    ) -> Result<(Candidate, f64, Vec<(Vec<(KpiLeaf, f64)>, f64)>, Vec<(Vec<(KpiLeaf, f64)>, f64)>), AdjointEvalError>
    {
        let d = self.codec.dim();
        let mut raw_objs = Vec::with_capacity(self.objectives.len());
        let mut obj_targets = Vec::with_capacity(self.objectives.len());
        let mut f_scalar = 0.0;

        for obj in &self.objectives {
            let ev_m = if need_grad {
                eval_measurement_diff(&obj.expr, res, overrides, &obj.unit)
            } else {
                crate::opt::kpi::eval_objective_raw(obj, res, overrides)
                    .map(|value| crate::opt::kpi::EvaluatedMeasurement { value, leaf_grads: vec![] })
            };
            match ev_m {
                Ok(em) => {
                    let raw = em.value;
                    let (term, df_draw) = match obj.goal {
                        OptGoal::Minimize => (obj.weight * raw, obj.weight),
                        OptGoal::Maximize => (-obj.weight * raw, -obj.weight),
                        OptGoal::Target(t) => {
                            let diff = raw - t;
                            let sg = if diff > 0.0 {
                                1.0
                            } else if diff < 0.0 {
                                -1.0
                            } else {
                                0.0
                            };
                            (obj.weight * diff.abs(), obj.weight * sg)
                        }
                    };
                    raw_objs.push(raw);
                    f_scalar += term;
                    obj_targets.push((em.leaf_grads, df_draw));
                }
                Err(e) => return Err(AdjointEvalError::Failed(e)),
            }
        }

        let mut con_vals = Vec::with_capacity(self.constraints.len());
        let mut con_targets = Vec::with_capacity(self.constraints.len());
        for con in &self.constraints {
            let ev_m = if need_grad {
                eval_measurement_diff(&con.expr, res, overrides, "")
            } else {
                crate::opt::kpi::eval_measurement(&con.expr, res, overrides, "")
                    .map(|value| crate::opt::kpi::EvaluatedMeasurement { value, leaf_grads: vec![] })
            };
            match ev_m {
                Ok(em) => {
                    let val = em.value;
                    let (g, dg_dval) = match con.op {
                        CmpOp::Le => ((val - con.limit) - con.tol, 1.0),
                        CmpOp::Ge => ((con.limit - val) - con.tol, -1.0),
                        CmpOp::Eq => {
                            let diff = val - con.limit;
                            let sg = if diff > 0.0 {
                                1.0
                            } else if diff < 0.0 {
                                -1.0
                            } else {
                                0.0
                            };
                            (diff.abs() - con.tol, sg)
                        }
                    };
                    con_vals.push(g);
                    con_targets.push((em.leaf_grads, dg_dval));
                }
                Err(e) => return Err(AdjointEvalError::Failed(e)),
            }
        }

        let _ = scales;
        let max_violation = con_vals.iter().fold(0.0f64, |m, &g| m.max(g));
        let feasible = con_vals.iter().all(|&g| g <= 0.0);
        let cand = Candidate {
            id: 0,
            params: phys,
            objectives: raw_objs,
            constraints: con_vals,
            feasible,
            max_violation,
            status: EvalStatus::Ok,
            verified: true,
            wall_time: res.wall_time,
            pred_std: vec![],
        };
        let _ = d;
        Ok((cand, f_scalar, obj_targets, con_targets))
    }

    fn accumulate_var_leaves(&self, leaves: &[(KpiLeaf, f64)], outer_w: f64, grad_case: &mut [f64]) {
        for (lf, w) in leaves {
            if let KpiLeaf::Var(name) = lf
                && let Some(&j) = self.var_index.get(name)
            {
                grad_case[j] += outer_w * w;
            }
        }
    }

    fn to_unit_grad(&self, grad_case: &[f64], scales: &[f64]) -> Vec<f64> {
        grad_case.iter().zip(scales).map(|(&g, &s)| g * s).collect()
    }

    // ------------------------------------------------------------------------- Domain 6: Shape FD fallback

    /// Central finite-difference shape sensitivity in unit coordinates `u` for models whose
    /// design variables modify parametric [`crate::geom::GeometryAsset`] or
    /// [`omp_cad::AssemblyAsset`] dimensions.
    ///
    /// Uses central differences $\frac{J(\mathbf{u}+h\mathbf{e}_j) - J(\mathbf{u}-h\mathbf{e}_j)}{2h}$
    /// in the interior of $[0, 1]^d$, automatically falling back to one-sided differences near
    /// box boundaries or when one perturbed candidate hits an invalid B-rep rebuild.
    fn eval_shape_fd(
        &self,
        ov_proj: &Project,
        u: &[f64],
        phys: Vec<f64>,
        overrides: Vec<(String, f64)>,
        scales: Vec<f64>,
        need_grad: bool,
        t0: Instant,
    ) -> Result<AdjointEvalOut, AdjointEvalError> {
        let run_one = |proj: &Project| -> Result<CaseResult, String> {
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let res = crate::run::run_case_with_mode(
                proj,
                0,
                crate::run::EvalMode::KpiOnly,
                &cancel,
                &mut |_| {},
                &mut |_| {},
                None,
            );
            if let Some(err) = res.error {
                return Err(err);
            }
            Ok(res)
        };

        let mut res0 = run_one(ov_proj).map_err(AdjointEvalError::Failed)?;
        res0.wall_time = t0.elapsed().as_secs_f64();
        let (cand, f0, _, _) = self.finalize_eval(phys, &overrides, &scales, &res0, false)?;
        if !need_grad {
            return Ok(AdjointEvalOut { candidate: cand, f_scalar: f0, grad_f_u: vec![], jac_cons_u: vec![] });
        }

        let d = self.codec.dim();
        let k_con = self.constraints.len();
        let mut grad_f_u = vec![0.0_f64; d];
        let mut jac_cons_u = vec![vec![0.0_f64; d]; k_con];
        let h_nom = 1e-3_f64;

        let eval_at_u = |u_pert: &[f64]| -> Result<(f64, Vec<f64>), String> {
            let p_pert = self.codec.decode(u_pert);
            let ov_pert = super::engine::design_overrides(&self.orig_proj, &self.codec, &p_pert);
            let sc_pert = design_unit_to_case_scales(self.codec.vars(), &self.case_unit_scales, &p_pert);
            let mut proj_pert = self.eval_proj.clone();
            proj_pert.cases = proj_pert.cases.with_overrides(0, &ov_pert);
            let r = run_one(&proj_pert)?;
            let (c, fs, _, _) = self.finalize_eval(p_pert, &ov_pert, &sc_pert, &r, false).map_err(|e| match e {
                AdjointEvalError::Failed(m) | AdjointEvalError::Unsupported(m) => m,
            })?;
            Ok((fs, c.constraints))
        };

        for j in 0..d {
            let u_j = u[j];
            let hi_step = (1.0 - u_j).min(h_nom);
            let lo_step = u_j.min(h_nom);

            let plus_res = if hi_step > 1e-12 {
                let mut up = u.to_vec();
                up[j] = (u_j + hi_step).clamp(0.0, 1.0);
                let du = up[j] - u_j;
                if du.abs() > 1e-12 { eval_at_u(&up).ok().map(|v| (du, v)) } else { None }
            } else {
                None
            };

            let minus_res = if lo_step > 1e-12 {
                let mut um = u.to_vec();
                um[j] = (u_j - lo_step).clamp(0.0, 1.0);
                let du = u_j - um[j];
                if du.abs() > 1e-12 { eval_at_u(&um).ok().map(|v| (du, v)) } else { None }
            } else {
                None
            };

            match (plus_res, minus_res) {
                (Some((dp, (fp, gp))), Some((dm, (fm, gm)))) => {
                    let span = dp + dm;
                    grad_f_u[j] = (fp - fm) / span;
                    for m in 0..k_con {
                        jac_cons_u[m][j] = (gp[m] - gm[m]) / span;
                    }
                }
                (Some((dp, (fp, gp))), None) => {
                    grad_f_u[j] = (fp - f0) / dp;
                    for m in 0..k_con {
                        jac_cons_u[m][j] = (gp[m] - cand.constraints[m]) / dp;
                    }
                }
                (None, Some((dm, (fm, gm)))) => {
                    grad_f_u[j] = (f0 - fm) / dm;
                    for m in 0..k_con {
                        jac_cons_u[m][j] = (cand.constraints[m] - gm[m]) / dm;
                    }
                }
                (None, None) => {
                    return Err(AdjointEvalError::Failed(format!(
                        "ShapeFd: both forward and backward shape perturbations failed for variable index {j}"
                    )));
                }
            }
        }

        let mut cand_out = cand;
        cand_out.wall_time = t0.elapsed().as_secs_f64();
        Ok(AdjointEvalOut { candidate: cand_out, f_scalar: f0, grad_f_u, jac_cons_u })
    }

    // ------------------------------------------------------------------------- Domain 5: FVM shape

    /// Steady `fvm_flow_2d` run (which solves the discrete adjoint after the flow and reports the
    /// `adjoint <objective>` metrics with d(…)/d(bump_h | bump_x0 | bump_w)), then the chain rule
    /// through the bump attribute expressions. Other KPI leaves fall back to finite differences.
    fn eval_fvm_shape(
        &self,
        ov_proj: &Project,
        phys: Vec<f64>,
        overrides: Vec<(String, f64)>,
        scales: Vec<f64>,
        need_grad: bool,
        t0: Instant,
    ) -> Result<AdjointEvalOut, AdjointEvalError> {
        use crate::pde::fvm::shape_adjoint::{SHAPE_KEYS, grad_metric, is_objective};
        let mut res = empty_result(ov_proj, 0);
        let cancel = std::sync::atomic::AtomicBool::new(false);
        crate::pde::fvm::model::run(ov_proj, 0, &mut res, &cancel, &mut |_| {}, &mut |_| {})
            .map_err(AdjointEvalError::Failed)?;
        res.wall_time = t0.elapsed().as_secs_f64();

        let (cand, f_scalar, obj_t, con_t) = self.finalize_eval(phys, &overrides, &scales, &res, need_grad)?;
        if !need_grad {
            return Ok(AdjointEvalOut { candidate: cand, f_scalar, grad_f_u: vec![], jac_cons_u: vec![] });
        }
        let d = self.codec.dim();
        let Some(comp) = ov_proj.components.iter().find(|c| crate::pde::fvm::model::is_fvm(&c.kind)) else {
            return Err(AdjointEvalError::Failed("no fvm_flow_2d component".into()));
        };
        // ∂(shape attribute)/∂(case parameters)
        let mut dq: Vec<(&str, Vec<f64>)> = Vec::with_capacity(SHAPE_KEYS.len());
        for key in SHAPE_KEYS {
            let dv =
                eval_comp_num_diff(comp, key, &ov_proj.cases, &self.var_index, d).map_err(AdjointEvalError::Failed)?;
            dq.push((key, dv.g));
        }
        let metric_of =
            |name: &str| -> Option<f64> { res.metrics.iter().find(|m| m.0 == comp.name && m.1 == name).map(|m| m.2) };
        let solve_target = |leaves: &[(KpiLeaf, f64)], outer_w: f64| -> Result<Vec<f64>, AdjointEvalError> {
            let mut g_case = vec![0.0; d];
            self.accumulate_var_leaves(leaves, outer_w, &mut g_case);
            for (lf, lw) in leaves {
                let w = outer_w * lw;
                if w == 0.0 {
                    continue;
                }
                match lf {
                    KpiLeaf::Var(_) => {}
                    KpiLeaf::Metric { comp: mc, name } if *mc == comp.name && is_objective(name) => {
                        for (key, g) in &dq {
                            let Some(dj) = metric_of(&grad_metric(name, key)) else {
                                return Err(AdjointEvalError::Unsupported(format!(
                                    "metric '{}' missing (adjoint not run)",
                                    grad_metric(name, key)
                                )));
                            };
                            for (acc, gj) in g_case.iter_mut().zip(g) {
                                *acc += w * dj * gj;
                            }
                        }
                    }
                    _ => {
                        return Err(AdjointEvalError::Unsupported(
                            "fvm_flow_2d: only the 'adjoint …' objective metrics have discrete-adjoint gradients"
                                .into(),
                        ));
                    }
                }
            }
            Ok(self.to_unit_grad(&g_case, &scales))
        };
        let mut grad_f_u = vec![0.0; d];
        for (leaves, ow) in &obj_t {
            let g = solve_target(leaves, *ow)?;
            for (acc, v) in grad_f_u.iter_mut().zip(&g) {
                *acc += *v;
            }
        }
        let mut jac_cons_u = Vec::with_capacity(con_t.len());
        for (leaves, ow) in &con_t {
            jac_cons_u.push(solve_target(leaves, *ow)?);
        }
        Ok(AdjointEvalOut { candidate: cand, f_scalar, grad_f_u, jac_cons_u })
    }

    // ------------------------------------------------------------------------- Domain 1: Thermal Network

    fn eval_thermal_steady(
        &self,
        ov_proj: &Project,
        phys: Vec<f64>,
        overrides: Vec<(String, f64)>,
        scales: Vec<f64>,
        need_grad: bool,
        t0: Instant,
    ) -> Result<AdjointEvalOut, AdjointEvalError> {
        let mut built = assemble::assemble(ov_proj, 0).map_err(AdjointEvalError::Failed)?;
        let Some(mut rt) = built.domains.take_typed::<ThRuntime>().map(|b| *b) else {
            return Err(AdjointEvalError::Failed("thermal network missing after assembly".into()));
        };
        if !rt.pure || !rt.surfs.is_empty() || !rt.attach.is_empty() || !rt.ext.is_empty() || !rt.pumps.is_empty() {
            return Err(AdjointEvalError::Unsupported(
                "thermal network has coupled FE/circuit/CFD/pump elements".into(),
            ));
        }

        let mut res = empty_result(ov_proj, 0);
        res.channels = rt.labels().into_iter().map(|(comp, name, unit)| ChannelMeta { comp, name, unit }).collect();
        res.data = vec![vec![]; res.channels.len()];
        let record_th = |r: &ThRuntime, res: &mut CaseResult| {
            for (i, d) in res.data.iter_mut().enumerate() {
                d.push(r.out.get(i).copied().unwrap_or(0.0));
            }
        };
        res.time.push(0.0);
        record_th(&rt, &mut res);
        rt.steady().map_err(AdjointEvalError::Failed)?;
        res.time.push(1.0);
        record_th(&rt, &mut res);
        rt.metrics(&mut res.metrics);
        res.wall_time = t0.elapsed().as_secs_f64();

        let (cand, f_scalar, obj_t, con_t) = self.finalize_eval(phys, &overrides, &scales, &res, need_grad)?;
        let d = self.codec.dim();
        if !need_grad {
            return Ok(AdjointEvalOut { candidate: cand, f_scalar, grad_f_u: vec![], jac_cons_u: vec![] });
        }

        let attr_map = self.thermal_attr_jacobians(ov_proj, &rt)?;
        let channel_map = thermal_channel_map(&rt);

        let solve_target = |leaves: &[(KpiLeaf, f64)], outer_w: f64| -> Result<Vec<f64>, AdjointEvalError> {
            let mut g_case = vec![0.0; d];
            self.accumulate_var_leaves(leaves, outer_w, &mut g_case);
            let mut dj_dt = vec![0.0; rt.nodes.len()];
            let mut exp_grads = ThermalExpGrads::new(rt.links.len(), rt.sources.len(), rt.fixed.len());
            for (lf, lw) in leaves {
                let w = outer_w * lw;
                if w == 0.0 {
                    continue;
                }
                match lf {
                    KpiLeaf::Var(_) => {}
                    KpiLeaf::ChannelSample { ch_idx, sample_idx } => {
                        if *sample_idx == 0 {
                            // Sample 0 is initial state before steady solve: check whether it matches a varied fixed node T.
                            let Some(kind) = channel_map.get(*ch_idx) else {
                                return Err(AdjointEvalError::Unsupported("unmapped thermal channel".into()));
                            };
                            if let Some(fi) = initial_fixed_node_of_channel(&rt, kind) {
                                exp_grads.g.fixed_t[fi] += w;
                            } else {
                                // Non-fixed initial node temps depend only on T0 (checked unvaried), derivative 0.
                            }
                            continue;
                        }
                        if *sample_idx != 1 {
                            return Err(AdjointEvalError::Unsupported("unexpected static thermal sample index".into()));
                        }
                        let Some(kind) = channel_map.get(*ch_idx) else {
                            return Err(AdjointEvalError::Unsupported("unmapped thermal channel".into()));
                        };
                        accum_thermal_channel_deriv(&rt, kind, 0.0, w, &mut dj_dt, &mut exp_grads)?;
                    }
                    KpiLeaf::Metric { comp, name } => {
                        accum_thermal_metric_deriv(&rt, comp, name, w, &mut dj_dt, &mut exp_grads)?;
                    }
                    KpiLeaf::SpectrumSample { .. } => {
                        return Err(AdjointEvalError::Unsupported(
                            "unexpected spectrum lookup in thermal study".into(),
                        ));
                    }
                }
            }
            let mut rt_adj = rt.clone();
            let adj_grads = rt_adj.steady_param_grads(&dj_dt).map_err(AdjointEvalError::Failed)?;
            apply_thermal_param_chain(&rt, &adj_grads, &exp_grads, &attr_map, &mut g_case)?;
            Ok(self.to_unit_grad(&g_case, &scales))
        };

        let mut grad_f_u = vec![0.0; d];
        for (leaves, ow) in &obj_t {
            let g = solve_target(leaves, *ow)?;
            for (acc, v) in grad_f_u.iter_mut().zip(&g) {
                *acc += *v;
            }
        }
        let mut jac_cons_u = Vec::with_capacity(con_t.len());
        for (leaves, ow) in &con_t {
            jac_cons_u.push(solve_target(leaves, *ow)?);
        }

        Ok(AdjointEvalOut { candidate: cand, f_scalar, grad_f_u, jac_cons_u })
    }

    fn eval_thermal_transient(
        &self,
        ov_proj: &Project,
        phys: Vec<f64>,
        overrides: Vec<(String, f64)>,
        scales: Vec<f64>,
        need_grad: bool,
        t0: Instant,
    ) -> Result<AdjointEvalOut, AdjointEvalError> {
        let mut built = assemble::assemble(ov_proj, 0).map_err(AdjointEvalError::Failed)?;
        let Some(mut rt) = built.domains.take_typed::<ThRuntime>().map(|b| *b) else {
            return Err(AdjointEvalError::Failed("thermal network missing after assembly".into()));
        };
        if !rt.pure || !rt.surfs.is_empty() || !rt.attach.is_empty() || !rt.ext.is_empty() || !rt.pumps.is_empty() {
            return Err(AdjointEvalError::Unsupported(
                "thermal network has coupled FE/circuit/CFD/pump elements".into(),
            ));
        }
        if rt.sources.iter().any(|s| s.rx.is_some()) {
            return Err(AdjointEvalError::Unsupported(
                "reaction sources unsupported in transient thermal adjoint".into(),
            ));
        }

        let st = &ov_proj.study;
        let dt = st.dt.max(crate::scope::min_dt_for(ov_proj));
        let nsteps = (st.t_end / dt).ceil().max(1.0) as usize;
        let every = ((st.out_dt / dt).round() as usize).max(1);
        let rt0 = if need_grad { Some(rt.clone()) } else { None };

        let mut res = empty_result(ov_proj, 0);
        res.channels = rt.labels().into_iter().map(|(comp, name, unit)| ChannelMeta { comp, name, unit }).collect();
        res.data = vec![vec![]; res.channels.len()];
        let record_th = |r: &ThRuntime, res: &mut CaseResult| {
            for (i, d) in res.data.iter_mut().enumerate() {
                d.push(r.out.get(i).copied().unwrap_or(0.0));
            }
        };
        res.time.push(0.0);
        record_th(&rt, &mut res);

        for k in 1..=nsteps {
            let t1 = (k as f64) * dt;
            rt.solve(t1, Some(dt)).map_err(AdjointEvalError::Failed)?;
            rt.t = t1;
            for l in rt.links.iter_mut() {
                l.e += l.q * dt;
            }
            if k % every == 0 || k == nsteps {
                rt.outputs();
                res.time.push(t1);
                record_th(&rt, &mut res);
            }
        }
        rt.metrics(&mut res.metrics);
        res.wall_time = t0.elapsed().as_secs_f64();

        let (cand, f_scalar, obj_t, con_t) = self.finalize_eval(phys, &overrides, &scales, &res, need_grad)?;
        let d = self.codec.dim();
        if !need_grad {
            return Ok(AdjointEvalOut { candidate: cand, f_scalar, grad_f_u: vec![], jac_cons_u: vec![] });
        }

        let rt_init = rt0.unwrap();
        let last_sample_idx = res.time.len() - 1;
        let attr_map = self.thermal_attr_jacobians(ov_proj, &rt_init)?;
        let channel_map = thermal_channel_map(&rt_init);
        let t_final = (nsteps as f64) * dt;

        let solve_target = |leaves: &[(KpiLeaf, f64)], outer_w: f64| -> Result<Vec<f64>, AdjointEvalError> {
            let mut g_case = vec![0.0; d];
            self.accumulate_var_leaves(leaves, outer_w, &mut g_case);
            let mut dj_dt_final = vec![0.0; rt.nodes.len()];
            let mut exp_grads = ThermalExpGrads::new(rt.links.len(), rt.sources.len(), rt.fixed.len());
            for (lf, lw) in leaves {
                let w = outer_w * lw;
                if w == 0.0 {
                    continue;
                }
                match lf {
                    KpiLeaf::Var(_) => {}
                    KpiLeaf::ChannelSample { ch_idx, sample_idx } => {
                        if *sample_idx != last_sample_idx {
                            return Err(AdjointEvalError::Unsupported(
                                "transient thermal adjoint only supports final-time state reductions".into(),
                            ));
                        }
                        let Some(kind) = channel_map.get(*ch_idx) else {
                            return Err(AdjointEvalError::Unsupported("unmapped thermal channel".into()));
                        };
                        if !is_pure_thermal_temp_channel(kind) {
                            return Err(AdjointEvalError::Unsupported(
                                "transient thermal adjoint only differentiates node temperature channels".into(),
                            ));
                        }
                        accum_thermal_channel_deriv(&rt, kind, t_final, w, &mut dj_dt_final, &mut exp_grads)?;
                    }
                    _ => return Err(AdjointEvalError::Unsupported("unsupported transient thermal KPI leaf".into())),
                }
            }
            let adj_grads =
                rt_init.transient_param_grads(0.0, dt, nsteps, &dj_dt_final).map_err(AdjointEvalError::Failed)?;
            apply_thermal_param_chain(&rt_init, &adj_grads, &exp_grads, &attr_map, &mut g_case)?;
            Ok(self.to_unit_grad(&g_case, &scales))
        };

        let mut grad_f_u = vec![0.0; d];
        for (leaves, ow) in &obj_t {
            let g = solve_target(leaves, *ow)?;
            for (acc, v) in grad_f_u.iter_mut().zip(&g) {
                *acc += *v;
            }
        }
        let mut jac_cons_u = Vec::with_capacity(con_t.len());
        for (leaves, ow) in &con_t {
            jac_cons_u.push(solve_target(leaves, *ow)?);
        }

        Ok(AdjointEvalOut { candidate: cand, f_scalar, grad_f_u, jac_cons_u })
    }

    /// Computes `∂(solver_param) / ∂(case_params)` for every thermal link, source, fixed temperature.
    fn thermal_attr_jacobians(&self, proj: &Project, rt: &ThRuntime) -> Result<ThermalAttrJac, AdjointEvalError> {
        let d = self.codec.dim();
        let mut jac = ThermalAttrJac {
            link_g: vec![vec![0.0; d]; rt.links.len()],
            link_rad: vec![vec![0.0; d]; rt.links.len()],
            link_adv: vec![vec![0.0; d]; rt.links.len()],
            link_adv_speed: vec![vec![0.0; d]; rt.links.len()],
            source_p: vec![vec![0.0; d]; rt.sources.len()],
            fixed_t: vec![vec![0.0; d]; rt.fixed.len()],
            hp_limited: vec![false; rt.links.len()],
        };
        for h in &rt.hp {
            let li = h.link;
            let (ta, tb) = (rt.temp(rt.links[li].a, rt.t), rt.temp(rt.links[li].b, rt.t));
            let op_ok = (0.5 * (ta + tb) >= h.t_min && 0.5 * (ta + tb) <= h.t_max) && (h.g * (ta - tb).abs() < h.q_max);
            jac.hp_limited[li] = !op_ok;
        }
        let by_name: HashMap<&str, &model::Component> = proj.components.iter().map(|c| (c.name.as_str(), c)).collect();

        for (li, l) in rt.links.iter().enumerate() {
            let Some(&c) = by_name.get(l.comp.as_str()) else { continue };
            let cp = assemble::P { comp: c, project: proj, case: 0 };
            match c.kind.as_str() {
                "th_conduction" => match cp.choice("mode").as_str() {
                    "Geometry (k·A / L)" => {
                        let k = eval_comp_num_diff(c, "k", &proj.cases, &self.var_index, d)
                            .map_err(AdjointEvalError::Unsupported)?;
                        let area = eval_comp_num_diff(c, "area", &proj.cases, &self.var_index, d)
                            .map_err(AdjointEvalError::Unsupported)?;
                        let len = eval_comp_num_diff(c, "length", &proj.cases, &self.var_index, d)
                            .map_err(AdjointEvalError::Unsupported)?;
                        let l_eff = len.v.max(1e-12);
                        let dl_scale = if len.v > 1e-12 { 1.0 } else { 0.0 };
                        for j in 0..d {
                            jac.link_g[li][j] = (k.g[j] * area.v + k.v * area.g[j]) / l_eff
                                - (k.v * area.v / (l_eff * l_eff)) * len.g[j] * dl_scale;
                        }
                    }
                    "Thermal conductance" => {
                        let g = eval_comp_num_diff(c, "g", &proj.cases, &self.var_index, d)
                            .map_err(AdjointEvalError::Unsupported)?;
                        jac.link_g[li] = g.g;
                    }
                    _ => {
                        let r = eval_comp_num_diff(c, "r", &proj.cases, &self.var_index, d)
                            .map_err(AdjointEvalError::Unsupported)?;
                        let r_eff = r.v.max(1e-12);
                        let dr_scale = if r.v > 1e-12 { 1.0 } else { 0.0 };
                        for j in 0..d {
                            jac.link_g[li][j] = -r.g[j] * dr_scale / (r_eff * r_eff);
                        }
                    }
                },
                "th_convection" => {
                    let h = eval_comp_num_diff(c, "h", &proj.cases, &self.var_index, d)
                        .map_err(AdjointEvalError::Unsupported)?;
                    let area = eval_comp_num_diff(c, "area", &proj.cases, &self.var_index, d)
                        .map_err(AdjointEvalError::Unsupported)?;
                    for j in 0..d {
                        jac.link_g[li][j] = h.g[j] * area.v + h.v * area.g[j];
                    }
                }
                "th_radiation" => {
                    let eps = eval_comp_num_diff(c, "emissivity", &proj.cases, &self.var_index, d)
                        .map_err(AdjointEvalError::Unsupported)?;
                    let view = eval_comp_num_diff(c, "view", &proj.cases, &self.var_index, d)
                        .map_err(AdjointEvalError::Unsupported)?;
                    let area = eval_comp_num_diff(c, "area", &proj.cases, &self.var_index, d)
                        .map_err(AdjointEvalError::Unsupported)?;
                    for j in 0..d {
                        jac.link_rad[li][j] = SIGMA
                            * (eps.g[j] * view.v * area.v + eps.v * view.g[j] * area.v + eps.v * view.v * area.g[j]);
                    }
                }
                "th_heat_pipe" => {
                    let g = eval_comp_num_diff(c, "g", &proj.cases, &self.var_index, d)
                        .map_err(AdjointEvalError::Unsupported)?;
                    jac.link_g[li] = g.g;
                }
                "th_flow" => {
                    if cp.text("same_as").trim().is_empty() {
                        let q = eval_comp_num_diff(c, "q", &proj.cases, &self.var_index, d)
                            .map_err(AdjointEvalError::Unsupported)?;
                        let rho = eval_comp_num_diff(c, "rho", &proj.cases, &self.var_index, d)
                            .map_err(AdjointEvalError::Unsupported)?;
                        let cp_v = eval_comp_num_diff(c, "cp", &proj.cases, &self.var_index, d)
                            .map_err(AdjointEvalError::Unsupported)?;
                        let q_pos = q.v.max(0.0);
                        let dq_pos = if q.v > 0.0 { 1.0 } else { 0.0 };
                        for j in 0..d {
                            jac.link_adv[li][j] = (1.0 / 60000.0)
                                * (q.g[j] * dq_pos * rho.v * cp_v.v
                                    + q_pos * rho.g[j] * cp_v.v
                                    + q_pos * rho.v * cp_v.g[j]);
                        }
                        if matches!(l.speed, FnSpec::Const { .. }) {
                            let sp = eval_comp_const_func_diff(c, "speed", &proj.cases, &self.var_index, d)
                                .map_err(AdjointEvalError::Unsupported)?;
                            jac.link_adv_speed[li] = sp.g;
                        }
                    }
                }
                _ => {}
            }
        }
        for (si, s) in rt.sources.iter().enumerate() {
            if s.rx.is_none()
                && matches!(s.p, FnSpec::Const { .. })
                && let Some(&c) = by_name.get(s.comp.as_str())
            {
                let pv = eval_comp_const_func_diff(c, "P", &proj.cases, &self.var_index, d)
                    .map_err(AdjointEvalError::Unsupported)?;
                jac.source_p[si] = pv.g;
            }
        }
        for (fi, f) in rt.fixed.iter().enumerate() {
            if let Some(&c) = by_name.get(f.comp.as_str()) {
                let tv = eval_comp_const_func_diff(c, "T", &proj.cases, &self.var_index, d)
                    .map_err(AdjointEvalError::Unsupported)?;
                jac.fixed_t[fi] = tv.g;
            }
        }
        Ok(jac)
    }

    // ------------------------------------------------------------------------- Domain 2: Circuit DC & AC

    fn eval_circuit_dc(
        &self,
        ov_proj: &Project,
        phys: Vec<f64>,
        overrides: Vec<(String, f64)>,
        scales: Vec<f64>,
        need_grad: bool,
        t0: Instant,
    ) -> Result<AdjointEvalOut, AdjointEvalError> {
        let mut built = assemble::assemble(ov_proj, 0).map_err(AdjointEvalError::Failed)?;
        let Some(mut crt) = built.domains.take_typed::<crate::circuit::link::Runtime>().map(|b| *b) else {
            return Err(AdjointEvalError::Failed("circuit runtime missing".into()));
        };
        if !crt.pure || !crt.links.is_empty() || !crt.electrodes.is_empty() || !crt.mag_ports.is_empty() {
            return Err(AdjointEvalError::Unsupported("circuit has non-pure Chrono/FE couplings".into()));
        }

        let mut res = empty_result(ov_proj, 0);
        res.channels = crt
            .circuit
            .labels
            .iter()
            .map(|(comp, name, unit)| ChannelMeta { comp: comp.clone(), name: name.clone(), unit: unit.clone() })
            .collect();
        res.data = vec![vec![]; res.channels.len()];
        let record_circ = |c: &Circuit, res: &mut CaseResult| {
            for (i, d) in res.data.iter_mut().enumerate() {
                d.push(c.out.get(i).copied().unwrap_or(0.0));
            }
        };
        res.time.push(0.0);
        record_circ(&crt.circuit, &mut res);
        crt.circuit.dc_op().map_err(AdjointEvalError::Failed)?;
        res.time.push(1.0);
        record_circ(&crt.circuit, &mut res);
        res.wall_time = t0.elapsed().as_secs_f64();

        let (cand, f_scalar, obj_t, con_t) = self.finalize_eval(phys, &overrides, &scales, &res, need_grad)?;
        let d = self.codec.dim();
        if !need_grad {
            return Ok(AdjointEvalOut { candidate: cand, f_scalar, grad_f_u: vec![], jac_cons_u: vec![] });
        }

        let dc_init = ov_proj.study.circuit.dc_init;
        let attr_map = self.circuit_attr_jacobians(ov_proj, &crt.circuit, false)?;
        let ch_elem_map = circuit_dc_channel_map(&crt.circuit);
        let n_unk = crt.circuit.x.len();

        let mut solve_target = |leaves: &[(KpiLeaf, f64)], outer_w: f64| -> Result<Vec<f64>, AdjointEvalError> {
            let mut g_case = vec![0.0; d];
            self.accumulate_var_leaves(leaves, outer_w, &mut g_case);
            let mut dj_dx = vec![0.0; n_unk];
            let mut exp_r = vec![0.0; crt.circuit.elems.len()];
            let mut exp_c = vec![0.0; crt.circuit.elems.len()];
            let mut exp_l = vec![0.0; crt.circuit.elems.len()];
            let mut exp_i = vec![0.0; crt.circuit.elems.len()];

            for (lf, lw) in leaves {
                let w = outer_w * lw;
                if w == 0.0 {
                    continue;
                }
                match lf {
                    KpiLeaf::Var(_) => {}
                    KpiLeaf::ChannelSample { ch_idx, sample_idx } => {
                        if *sample_idx == 0 && !dc_init {
                            return Err(AdjointEvalError::Unsupported(
                                "DC adjoint requires dc_init=true when KPI depends on t=0 frame".into(),
                            ));
                        }
                        if *sample_idx > 1 {
                            return Err(AdjointEvalError::Unsupported("unexpected DC sample index".into()));
                        }
                        let Some(&(ei, local_idx)) = ch_elem_map.get(*ch_idx) else {
                            return Err(AdjointEvalError::Unsupported("unmapped circuit DC channel".into()));
                        };
                        accum_circuit_dc_channel(
                            &crt.circuit,
                            ei,
                            local_idx,
                            w,
                            &mut dj_dx,
                            &mut exp_r,
                            &mut exp_c,
                            &mut exp_l,
                            &mut exp_i,
                        )?;
                    }
                    _ => return Err(AdjointEvalError::Unsupported("unsupported DC circuit KPI leaf".into())),
                }
            }

            let cgrads = crt.circuit.dc_param_grads(&dj_dx).map_err(AdjointEvalError::Failed)?;
            apply_circuit_dc_chain(&crt.circuit, &cgrads, &exp_r, &exp_c, &exp_l, &exp_i, &attr_map, &mut g_case)?;
            Ok(self.to_unit_grad(&g_case, &scales))
        };

        let mut grad_f_u = vec![0.0; d];
        for (leaves, ow) in &obj_t {
            let g = solve_target(leaves, *ow)?;
            for (acc, v) in grad_f_u.iter_mut().zip(&g) {
                *acc += *v;
            }
        }
        let mut jac_cons_u = Vec::with_capacity(con_t.len());
        for (leaves, ow) in &con_t {
            jac_cons_u.push(solve_target(leaves, *ow)?);
        }

        Ok(AdjointEvalOut { candidate: cand, f_scalar, grad_f_u, jac_cons_u })
    }

    fn eval_circuit_ac(
        &self,
        ov_proj: &Project,
        phys: Vec<f64>,
        overrides: Vec<(String, f64)>,
        scales: Vec<f64>,
        need_grad: bool,
        t0: Instant,
    ) -> Result<AdjointEvalOut, AdjointEvalError> {
        let mut built = assemble::assemble(ov_proj, 0).map_err(AdjointEvalError::Failed)?;
        let Some(mut crt) = built.domains.take_typed::<crate::circuit::link::Runtime>().map(|b| *b) else {
            return Err(AdjointEvalError::Failed("circuit runtime missing".into()));
        };
        if !crt.pure || !crt.links.is_empty() || !crt.electrodes.is_empty() || !crt.mag_ports.is_empty() {
            return Err(AdjointEvalError::Unsupported("circuit has non-pure couplings".into()));
        }

        crt.circuit.dc_op().map_err(AdjointEvalError::Failed)?;
        let st = &ov_proj.study;
        let freqs = model::sweep_freqs(st.f_min, st.f_max, st.n_freq, st.freq_log);
        if freqs.is_empty() {
            return Err(AdjointEvalError::Failed("empty frequency sweep".into()));
        }
        let mut res = empty_result(ov_proj, 0);

        struct AcSeriesKey {
            elem_idx: usize,
            local_ch: usize,
            comp: String,
            label: String,
            unit: String,
        }
        #[derive(Clone, Copy)]
        enum AcSpecKind {
            ElemAmp { series_idx: usize },
            ElemPhase { series_idx: usize },
            ElemDb { series_idx: usize },
            ZProbeAmp { zprobe_idx: usize },
            ZProbePhase { zprobe_idx: usize },
            ZProbeDb { zprobe_idx: usize },
        }

        let mut ac_keys: Vec<AcSeriesKey> = vec![];
        let mut series: Vec<Vec<Complex64>> = vec![];
        let mut zs: Vec<Vec<Complex64>> = vec![vec![]; crt.zprobes.len()];

        for (fi, &f) in freqs.iter().enumerate() {
            let x = crt.circuit.ac_solve(f, None).map_err(AdjointEvalError::Failed)?;
            let mut k = 0usize;
            for (ei, e) in crt.circuit.elems.iter().enumerate() {
                if !e.emit {
                    continue;
                }
                let mut local = 0usize;
                crt.circuit.ac_emit(e, &x, f, |l, u, v| {
                    if fi == 0 {
                        let label = if e.tag.is_empty() { l.to_string() } else { format!("{} {l}", e.tag) };
                        ac_keys.push(AcSeriesKey {
                            elem_idx: ei,
                            local_ch: local,
                            comp: e.comp.clone(),
                            label,
                            unit: u.to_string(),
                        });
                        series.push(vec![]);
                    }
                    series[k].push(v);
                    k += 1;
                    local += 1;
                });
            }
            for (zi, &(_, p, n)) in crt.zprobes.iter().enumerate() {
                let xz = crt.circuit.ac_solve(f, Some((p, n))).map_err(AdjointEvalError::Failed)?;
                let v = |nd: usize| if nd == 0 { Complex64::new(0.0, 0.0) } else { xz[nd - 1] };
                zs[zi].push(v(p) - v(n));
            }
        }

        let unwrap = |ph: Vec<f64>| -> Vec<f64> {
            let mut out: Vec<f64> = Vec::with_capacity(ph.len());
            let mut off: f64 = 0.0;
            for (i, &p) in ph.iter().enumerate() {
                if i > 0 {
                    let d: f64 = p + off - out[i - 1];
                    if d > 180.0 {
                        off -= 360.0 * ((d + 180.0) / 360.0).floor();
                    } else if d < -180.0 {
                        off += 360.0 * ((-d + 180.0) / 360.0).floor();
                    }
                }
                out.push(p + off);
            }
            out
        };

        let mut spec_map: Vec<AcSpecKind> = vec![];
        for (si, (key, s)) in ac_keys.iter().zip(&series).enumerate() {
            let amp: Vec<f64> = s.iter().map(|v| v.norm()).collect();
            if amp.iter().all(|a| *a < 1e-30) {
                continue;
            }
            let phase = unwrap(s.iter().map(|v| v.arg().to_degrees()).collect());
            res.spectra.push(Spectrum {
                comp: key.comp.clone(),
                name: format!("{} amplitude", key.label),
                unit: key.unit.clone(),
                freq: freqs.clone(),
                data: amp.clone(),
            });
            spec_map.push(AcSpecKind::ElemAmp { series_idx: si });
            res.spectra.push(Spectrum {
                comp: key.comp.clone(),
                name: format!("{} phase", key.label),
                unit: "deg".into(),
                freq: freqs.clone(),
                data: phase,
            });
            spec_map.push(AcSpecKind::ElemPhase { series_idx: si });
            if key.unit == "V" || key.unit == "A" {
                res.spectra.push(Spectrum {
                    comp: key.comp.clone(),
                    name: format!("{} magnitude", key.label),
                    unit: "dB".into(),
                    freq: freqs.clone(),
                    data: amp.iter().map(|a| 20.0 * a.max(1e-30).log10()).collect(),
                });
                spec_map.push(AcSpecKind::ElemDb { series_idx: si });
            }
        }
        for (zi, ((name, _, _), z)) in crt.zprobes.iter().zip(&zs).enumerate() {
            res.spectra.push(Spectrum {
                comp: name.clone(),
                name: "|Z|".into(),
                unit: "Ω".into(),
                freq: freqs.clone(),
                data: z.iter().map(|v| v.norm()).collect(),
            });
            spec_map.push(AcSpecKind::ZProbeAmp { zprobe_idx: zi });
            res.spectra.push(Spectrum {
                comp: name.clone(),
                name: "Z phase".into(),
                unit: "deg".into(),
                freq: freqs.clone(),
                data: unwrap(z.iter().map(|v| v.arg().to_degrees()).collect()),
            });
            spec_map.push(AcSpecKind::ZProbePhase { zprobe_idx: zi });
            res.spectra.push(Spectrum {
                comp: name.clone(),
                name: "|Z| (dBΩ)".into(),
                unit: "dB".into(),
                freq: freqs.clone(),
                data: z.iter().map(|v| 20.0 * v.norm().max(1e-30).log10()).collect(),
            });
            spec_map.push(AcSpecKind::ZProbeDb { zprobe_idx: zi });
        }
        if res.spectra.is_empty() {
            return Err(AdjointEvalError::Failed("AC analysis has no excitation".into()));
        }
        res.wall_time = t0.elapsed().as_secs_f64();

        let (cand, f_scalar, obj_t, con_t) = self.finalize_eval(phys, &overrides, &scales, &res, need_grad)?;
        let d = self.codec.dim();
        if !need_grad {
            return Ok(AdjointEvalOut { candidate: cand, f_scalar, grad_f_u: vec![], jac_cons_u: vec![] });
        }

        let attr_map = self.circuit_attr_jacobians(ov_proj, &crt.circuit, true)?;
        let n_unk = crt.circuit.x.len();
        let nn = crt.circuit.n_nodes;
        let n_elems = crt.circuit.elems.len();

        let solve_target = |leaves: &[(KpiLeaf, f64)], outer_w: f64| -> Result<Vec<f64>, AdjointEvalError> {
            let mut g_case = vec![0.0; d];
            self.accumulate_var_leaves(leaves, outer_w, &mut g_case);

            // Group active spectral leaves by `(inject_mode, freq_idx)` where inject_mode: None | Some(zprobe_idx)
            let mut by_none: BTreeMap<usize, Vec<(usize, AcSpecKind, f64)>> = BTreeMap::new();
            let mut by_zp: BTreeMap<(usize, usize), Vec<(AcSpecKind, f64)>> = BTreeMap::new();

            for (lf, lw) in leaves {
                let w = outer_w * lw;
                if w == 0.0 {
                    continue;
                }
                match lf {
                    KpiLeaf::Var(_) => {}
                    KpiLeaf::SpectrumSample { spec_idx, freq_idx } => {
                        let Some(&sk) = spec_map.get(*spec_idx) else {
                            return Err(AdjointEvalError::Unsupported("unmapped AC spectrum index".into()));
                        };
                        match sk {
                            AcSpecKind::ZProbeAmp { zprobe_idx }
                            | AcSpecKind::ZProbePhase { zprobe_idx }
                            | AcSpecKind::ZProbeDb { zprobe_idx } => {
                                by_zp.entry((zprobe_idx, *freq_idx)).or_default().push((sk, w));
                            }
                            _ => {
                                by_none.entry(*freq_idx).or_default().push((*spec_idx, sk, w));
                            }
                        }
                    }
                    _ => return Err(AdjointEvalError::Unsupported("unsupported AC KPI leaf".into())),
                }
            }

            let mut tot_r = vec![0.0; n_elems];
            let mut tot_r2 = vec![0.0; n_elems];
            let mut tot_c = vec![0.0; n_elems];
            let mut tot_l = vec![0.0; n_elems];
            let mut tot_v = vec![0.0; n_elems];
            let mut tot_i = vec![0.0; n_elems];

            for (freq_idx, items) in by_none {
                let f = freqs[freq_idx];
                let omega = std::f64::consts::TAU * f;
                let mut dj_dv = vec![Complex64::new(0.0, 0.0); n_unk];
                let mut need_x = false;
                for &(_, sk, _) in &items {
                    if let AcSpecKind::ElemAmp { series_idx }
                    | AcSpecKind::ElemPhase { series_idx }
                    | AcSpecKind::ElemDb { series_idx } = sk
                    {
                        let key = &ac_keys[series_idx];
                        if matches!(&crt.circuit.elems[key.elem_idx].kind, Kind::R { .. } | Kind::C { .. })
                            && key.local_ch == 1
                        {
                            need_x = true;
                        }
                    }
                }
                let x_f =
                    if need_x { Some(crt.circuit.ac_solve(f, None).map_err(AdjointEvalError::Failed)?) } else { None };

                for &(_, sk, w) in &items {
                    let (si, mode_kind) = match sk {
                        AcSpecKind::ElemAmp { series_idx } => (series_idx, 0),
                        AcSpecKind::ElemPhase { series_idx } => (series_idx, 1),
                        AcSpecKind::ElemDb { series_idx } => (series_idx, 2),
                        _ => unreachable!(),
                    };
                    let zval = series[si][freq_idx];
                    let wz = wirtinger_of_complex_scalar(zval, mode_kind, w);
                    if wz == Complex64::new(0.0, 0.0) {
                        continue;
                    }
                    let key = &ac_keys[si];
                    let ei = key.elem_idx;
                    let elem = &crt.circuit.elems[ei];
                    let br = nn - 1 + elem.br;
                    let mut add_node = |nd: usize, weight: Complex64| {
                        if nd > 0 {
                            dj_dv[nd - 1] += weight;
                        }
                    };
                    match (&elem.kind, key.local_ch) {
                        (Kind::R { a, b, r, .. }, 0) => {
                            add_node(*a, wz);
                            add_node(*b, -wz);
                            let _ = r;
                        }
                        (Kind::R { a, b, r, .. }, 1) => {
                            let r_eff = r.max(R_MIN);
                            add_node(*a, wz / r_eff);
                            add_node(*b, -wz / r_eff);
                            if *r > R_MIN {
                                let x_sol = x_f.as_ref().unwrap();
                                let vv = ac_v_diff(x_sol, *a, *b);
                                tot_r[ei] += 2.0 * (wz * (-vv / (*r * *r))).re;
                            }
                        }
                        (Kind::C { a, b, .. }, 0) => {
                            add_node(*a, wz);
                            add_node(*b, -wz);
                        }
                        (Kind::C { a, b, c, .. }, 1) => {
                            let jc = Complex64::new(0.0, omega * c);
                            add_node(*a, wz * jc);
                            add_node(*b, -wz * jc);
                            let x_sol = x_f.as_ref().unwrap();
                            let vv = ac_v_diff(x_sol, *a, *b);
                            tot_c[ei] += 2.0 * (wz * Complex64::new(0.0, omega) * vv).re;
                        }
                        (Kind::Ind(_), 0) => dj_dv[br] += wz,
                        (Kind::Ind(l), 1) => {
                            add_node(l.p[0], wz);
                            add_node(l.n[0], -wz);
                        }
                        (Kind::Ind(_), 2) => dj_dv[br + 1] += wz,
                        (Kind::Ind(l), 3) => {
                            add_node(l.p[1], wz);
                            add_node(l.n[1], -wz);
                        }
                        (Kind::V(s), 0) => {
                            add_node(s.p, wz);
                            add_node(s.n, -wz);
                        }
                        (Kind::V(_), 1) => dj_dv[br] -= wz,
                        (Kind::I(s), 0) => {
                            add_node(s.p, wz);
                            add_node(s.n, -wz);
                        }
                        (Kind::I(s), 1) => {
                            let unit = Complex64::from_polar(1.0, s.ac_phase.to_radians());
                            tot_i[ei] += 2.0 * (wz * unit).re;
                        }
                        (Kind::Voltmeter(m), 0) => {
                            add_node(m.p, wz);
                            add_node(m.n, -wz);
                        }
                        (Kind::Ammeter(_), 0) => dj_dv[br] += wz,
                        (Kind::Vcvs { p, n, .. }, 0) => {
                            add_node(*p, wz);
                            add_node(*n, -wz);
                        }
                        (Kind::Vcvs { .. }, 1) => dj_dv[br] -= wz,
                        (Kind::Ccvs { p, n, .. }, 0) => {
                            add_node(*p, wz);
                            add_node(*n, -wz);
                        }
                        (Kind::Ccvs { .. }, 1) => dj_dv[br + 1] -= wz,
                        (Kind::Vccs { p, n, .. }, 0) => {
                            add_node(*p, wz);
                            add_node(*n, -wz);
                        }
                        (Kind::Vccs { cp, cn, gm, .. }, 1) => {
                            add_node(*cp, wz * *gm);
                            add_node(*cn, -wz * *gm);
                        }
                        (Kind::Cccs { p, n, .. }, 0) => {
                            add_node(*p, wz);
                            add_node(*n, -wz);
                        }
                        (Kind::Cccs { beta, .. }, 1) => dj_dv[br] += wz * *beta,
                        (Kind::Xfmr { p1, n1, .. }, 0) => {
                            add_node(*p1, wz);
                            add_node(*n1, -wz);
                        }
                        (Kind::Xfmr { p2, n2, .. }, 1) => {
                            add_node(*p2, wz);
                            add_node(*n2, -wz);
                        }
                        (Kind::Xfmr { .. }, 2) => dj_dv[br] += wz,
                        _ => {
                            return Err(AdjointEvalError::Unsupported(format!(
                                "{}: AC channel '{}' not mapped for adjoint",
                                elem.comp, key.label
                            )));
                        }
                    }
                }
                let (_, _, cgrads) =
                    crt.circuit.ac_solve_with_adjoint(f, None, &dj_dv).map_err(AdjointEvalError::Failed)?;
                accum_circuit_grads_to_vecs(
                    &cgrads,
                    &mut tot_r,
                    &mut tot_r2,
                    &mut tot_c,
                    &mut tot_l,
                    &mut tot_v,
                    &mut tot_i,
                );
            }

            for ((zprobe_idx, freq_idx), items) in by_zp {
                let f = freqs[freq_idx];
                let (_, p_nd, n_nd) = crt.zprobes[zprobe_idx];
                let zval = zs[zprobe_idx][freq_idx];
                let mut dj_dv = vec![Complex64::new(0.0, 0.0); n_unk];
                for &(sk, w) in &items {
                    let mode_kind = match sk {
                        AcSpecKind::ZProbeAmp { .. } => 0,
                        AcSpecKind::ZProbePhase { .. } => 1,
                        AcSpecKind::ZProbeDb { .. } => 2,
                        _ => unreachable!(),
                    };
                    let wz = wirtinger_of_complex_scalar(zval, mode_kind, w);
                    if p_nd > 0 {
                        dj_dv[p_nd - 1] += wz;
                    }
                    if n_nd > 0 {
                        dj_dv[n_nd - 1] -= wz;
                    }
                }
                let (_, _, cgrads) = crt
                    .circuit
                    .ac_solve_with_adjoint(f, Some((p_nd, n_nd)), &dj_dv)
                    .map_err(AdjointEvalError::Failed)?;
                accum_circuit_grads_to_vecs(
                    &cgrads,
                    &mut tot_r,
                    &mut tot_r2,
                    &mut tot_c,
                    &mut tot_l,
                    &mut tot_v,
                    &mut tot_i,
                );
            }

            for ei in 0..n_elems {
                for j in 0..d {
                    g_case[j] += tot_r[ei] * attr_map.elem_r[ei][j]
                        + tot_r2[ei] * attr_map.elem_r2[ei][j]
                        + tot_c[ei] * attr_map.elem_c[ei][j]
                        + tot_l[ei] * attr_map.elem_l[ei][j]
                        + tot_v[ei] * attr_map.elem_v[ei][j]
                        + tot_i[ei] * attr_map.elem_i[ei][j];
                }
            }
            Ok(self.to_unit_grad(&g_case, &scales))
        };

        let mut grad_f_u = vec![0.0; d];
        for (leaves, ow) in &obj_t {
            let g = solve_target(leaves, *ow)?;
            for (acc, v) in grad_f_u.iter_mut().zip(&g) {
                *acc += *v;
            }
        }
        let mut jac_cons_u = Vec::with_capacity(con_t.len());
        for (leaves, ow) in &con_t {
            jac_cons_u.push(solve_target(leaves, *ow)?);
        }

        Ok(AdjointEvalOut { candidate: cand, f_scalar, grad_f_u, jac_cons_u })
    }

    fn circuit_attr_jacobians(
        &self,
        proj: &Project,
        circ: &Circuit,
        is_ac: bool,
    ) -> Result<CircuitAttrJac, AdjointEvalError> {
        let d = self.codec.dim();
        let n = circ.elems.len();
        let mut jac = CircuitAttrJac {
            elem_r: vec![vec![0.0; d]; n],
            elem_r2: vec![vec![0.0; d]; n],
            elem_c: vec![vec![0.0; d]; n],
            elem_l: vec![vec![0.0; d]; n],
            elem_v: vec![vec![0.0; d]; n],
            elem_i: vec![vec![0.0; d]; n],
        };
        let by_name: HashMap<&str, &model::Component> = proj.components.iter().map(|c| (c.name.as_str(), c)).collect();

        for (ei, e) in circ.elems.iter().enumerate() {
            let Some(&c) = by_name.get(e.comp.as_str()) else { continue };
            match (&e.kind, c.kind.as_str()) {
                (Kind::R { .. }, "el_resistor") => {
                    let r = eval_comp_num_diff(c, "r", &proj.cases, &self.var_index, d)
                        .map_err(AdjointEvalError::Unsupported)?;
                    jac.elem_r[ei] = r.g;
                }
                (Kind::C { .. }, "el_capacitor") => {
                    let cv = eval_comp_num_diff(c, "c", &proj.cases, &self.var_index, d)
                        .map_err(AdjointEvalError::Unsupported)?;
                    jac.elem_c[ei] = cv.g;
                }
                (Kind::Ind(l), "el_inductor") => {
                    let _ = l;
                    let r = eval_comp_num_diff(c, "r", &proj.cases, &self.var_index, d)
                        .map_err(AdjointEvalError::Unsupported)?;
                    let lv = eval_comp_num_diff(c, "l", &proj.cases, &self.var_index, d)
                        .map_err(AdjointEvalError::Unsupported)?;
                    jac.elem_r[ei] = r.g;
                    jac.elem_l[ei] = lv.g;
                }
                (Kind::Ind(_), "el_coupled_inductors" | "el_transformer") => {
                    let r1 = eval_comp_num_diff(c, "r1", &proj.cases, &self.var_index, d)
                        .map_err(AdjointEvalError::Unsupported)?;
                    let r2 = eval_comp_num_diff(c, "r2", &proj.cases, &self.var_index, d)
                        .map_err(AdjointEvalError::Unsupported)?;
                    jac.elem_r[ei] = r1.g;
                    jac.elem_r2[ei] = r2.g;
                }
                (Kind::V(_), "el_vsource") => {
                    let key = if is_ac { "ac_mag" } else { "dc" };
                    let v = eval_comp_num_diff(c, key, &proj.cases, &self.var_index, d)
                        .map_err(AdjointEvalError::Unsupported)?;
                    jac.elem_v[ei] = v.g;
                }
                (Kind::I(_), "el_isource") => {
                    let key = if is_ac { "ac_mag" } else { "dc" };
                    let iv = eval_comp_num_diff(c, key, &proj.cases, &self.var_index, d)
                        .map_err(AdjointEvalError::Unsupported)?;
                    jac.elem_i[ei] = iv.g;
                }
                _ => {}
            }
        }
        Ok(jac)
    }

    // ------------------------------------------------------------------------- Domain 3: Gas Acoustics

    fn eval_gas_acoustic(
        &self,
        ov_proj: &Project,
        phys: Vec<f64>,
        overrides: Vec<(String, f64)>,
        scales: Vec<f64>,
        need_grad: bool,
        t0: Instant,
    ) -> Result<AdjointEvalOut, AdjointEvalError> {
        let mut built = assemble::assemble(ov_proj, 0).map_err(AdjointEvalError::Failed)?;
        let Some(g) = built.domains.take_typed::<GasRt>().map(|b| *b) else {
            return Err(AdjointEvalError::Failed("gas runtime missing".into()));
        };
        if !g.pure {
            return Err(AdjointEvalError::Unsupported("gas network is not pure".into()));
        }

        let (net, elem_meta) = build_gas_ac_net(&g);
        let st = &ov_proj.study;
        let freqs = model::sweep_freqs(st.f_min, st.f_max, st.n_freq, st.freq_log);
        if freqs.is_empty() {
            return Err(AdjointEvalError::Failed("empty frequency sweep".into()));
        }

        let specs = acoustic::solve(&net, &freqs).map_err(AdjointEvalError::Failed)?;
        if specs.is_empty() {
            return Err(AdjointEvalError::Failed("gas acoustic analysis produced no spectra".into()));
        }
        let mut res = empty_result(ov_proj, 0);
        for (comp, name, unit, data) in &specs {
            res.spectra.push(Spectrum {
                comp: comp.clone(),
                name: name.clone(),
                unit: unit.clone(),
                freq: freqs.clone(),
                data: data.clone(),
            });
        }
        res.wall_time = t0.elapsed().as_secs_f64();

        let (cand, f_scalar, obj_t, con_t) = self.finalize_eval(phys, &overrides, &scales, &res, need_grad)?;
        let d = self.codec.dim();
        if !need_grad {
            return Ok(AdjointEvalOut { candidate: cand, f_scalar, grad_f_u: vec![], jac_cons_u: vec![] });
        }

        let attr_map = self.gas_attr_jacobians(ov_proj, &net, &elem_meta)?;
        let tl_src = tl_source(&net);

        let solve_target = |leaves: &[(KpiLeaf, f64)], outer_w: f64| -> Result<Vec<f64>, AdjointEvalError> {
            let mut g_case = vec![0.0; d];
            self.accumulate_var_leaves(leaves, outer_w, &mut g_case);

            let mut by_freq: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
            for (lf, lw) in leaves {
                let w = outer_w * lw;
                if w == 0.0 {
                    continue;
                }
                match lf {
                    KpiLeaf::Var(_) => {}
                    KpiLeaf::SpectrumSample { spec_idx, freq_idx } => {
                        by_freq.entry(*freq_idx).or_default().push((*spec_idx, w));
                    }
                    _ => return Err(AdjointEvalError::Unsupported("unsupported gas acoustic KPI leaf".into())),
                }
            }

            let mut acc_grads = AcousticAccum::new(net.elems.len());
            for (freq_idx, items) in by_freq {
                let freq = freqs[freq_idx];
                let omega = std::f64::consts::TAU * freq.max(GAS_F_MIN);
                // First pass at `omega` to get nodal pressures `p` and output table
                let zero_dj = vec![Complex64::new(0.0, 0.0); net.n_nodes];
                let (p, _, _) =
                    acoustic::solve_freq_adjoint(&net, omega, &zero_dj).map_err(AdjointEvalError::Failed)?;
                let mut dj_dp = vec![Complex64::new(0.0, 0.0); net.n_nodes];
                let entries = gas_outputs(&net, &p, omega, tl_src);

                for (spec_idx, w) in items {
                    let spec_meta = &res.spectra[spec_idx];
                    let entry_idx = entries
                        .iter()
                        .position(|e| e.0 == spec_meta.comp && e.1 == spec_meta.name)
                        .ok_or_else(|| AdjointEvalError::Unsupported("unmatched gas spectrum entry".into()))?;
                    accum_gas_output_deriv(
                        &net,
                        &p,
                        omega,
                        tl_src,
                        &attr_map.duct_varied,
                        entry_idx,
                        w,
                        &mut dj_dp,
                        &mut acc_grads,
                    )?;
                }

                let (_, _, f_grads) =
                    acoustic::solve_freq_adjoint(&net, omega, &dj_dp).map_err(AdjointEvalError::Failed)?;
                acc_grads.add_solver_grads(&f_grads);
            }

            acc_grads.chain_to_case(&attr_map, &mut g_case);
            Ok(self.to_unit_grad(&g_case, &scales))
        };

        let mut grad_f_u = vec![0.0; d];
        for (leaves, ow) in &obj_t {
            let g = solve_target(leaves, *ow)?;
            for (acc, v) in grad_f_u.iter_mut().zip(&g) {
                *acc += *v;
            }
        }
        let mut jac_cons_u = Vec::with_capacity(con_t.len());
        for (leaves, ow) in &con_t {
            jac_cons_u.push(solve_target(leaves, *ow)?);
        }

        Ok(AdjointEvalOut { candidate: cand, f_scalar, grad_f_u, jac_cons_u })
    }

    fn gas_attr_jacobians(
        &self,
        proj: &Project,
        net: &AcNet,
        meta: &[GasElemMeta],
    ) -> Result<GasAttrJac, AdjointEvalError> {
        let d = self.codec.dim();
        let mut out = GasAttrJac {
            duct_len: Vec::with_capacity(net.elems.len()),
            duct_area: Vec::with_capacity(net.elems.len()),
            duct_varied: Vec::with_capacity(net.elems.len()),
            volume: vec![vec![0.0; d]; net.elems.len()],
            neck_area: vec![vec![0.0; d]; net.elems.len()],
            neck_l: vec![vec![0.0; d]; net.elems.len()],
            source_q: vec![vec![0.0; d]; net.elems.len()],
        };
        let by_name: HashMap<&str, &model::Component> = proj.components.iter().map(|c| (c.name.as_str(), c)).collect();

        for (idx, (e, m)) in net.elems.iter().zip(meta).enumerate() {
            match e {
                AcElem::Duct { segs, .. } => {
                    let n = segs.len();
                    let mut seg_l = vec![vec![0.0; d]; n];
                    let mut seg_a = vec![vec![0.0; d]; n];
                    if let Some(&c) = by_name.get(m.comp_name.as_str()) {
                        let cp = assemble::P { comp: c, project: proj, case: 0 };
                        match c.kind.as_str() {
                            "gas_muffler" | "gas_quarter_wave" => {
                                let lv = eval_comp_num_diff(c, "length", &proj.cases, &self.var_index, d)
                                    .map_err(AdjointEvalError::Unsupported)?;
                                let dv = eval_comp_num_diff(c, "d", &proj.cases, &self.var_index, d)
                                    .map_err(AdjointEvalError::Unsupported)?;
                                let inv_n = 1.0 / n as f64;
                                let darea_dd = 0.5 * std::f64::consts::PI * dv.v;
                                for s in 0..n {
                                    for j in 0..d {
                                        seg_l[s][j] = lv.g[j] * inv_n;
                                        seg_a[s][j] = dv.g[j] * darea_dd;
                                    }
                                }
                            }
                            "gas_helmholtz" => {
                                let lv = eval_comp_num_diff(c, "neck_l", &proj.cases, &self.var_index, d)
                                    .map_err(AdjointEvalError::Unsupported)?;
                                let dv = eval_comp_num_diff(c, "neck_d", &proj.cases, &self.var_index, d)
                                    .map_err(AdjointEvalError::Unsupported)?;
                                let end_corr = cp.boolean("end_corr");
                                let dl_dd = if end_corr { 0.5 * (0.85 + 0.61) } else { 0.0 };
                                let inv_n = 1.0 / n as f64;
                                let darea_dd = 0.5 * std::f64::consts::PI * dv.v;
                                for s in 0..n {
                                    for j in 0..d {
                                        seg_l[s][j] = (lv.g[j] + dl_dd * dv.g[j]) * inv_n;
                                        seg_a[s][j] = dv.g[j] * darea_dd;
                                    }
                                }
                            }
                            "gas_pipe" => {
                                let lv = eval_comp_num_diff(c, "length", &proj.cases, &self.var_index, d)
                                    .map_err(AdjointEvalError::Unsupported)?;
                                let da = eval_comp_num_diff(c, "d_a", &proj.cases, &self.var_index, d)
                                    .map_err(AdjointEvalError::Unsupported)?;
                                let db = eval_comp_num_diff(c, "d_b", &proj.cases, &self.var_index, d)
                                    .map_err(AdjointEvalError::Unsupported)?;
                                let prof = cp.choice("profile");
                                let inv_n = 1.0 / n as f64;
                                // Precompute face areas & derivatives wrt `d_a` / `d_b`
                                let mut daf_da = vec![0.0; n + 1];
                                let mut daf_db = vec![0.0; n + 1];
                                if prof == "Exponential horn" {
                                    let aa = 0.25 * std::f64::consts::PI * da.v * da.v;
                                    let ab = 0.25 * std::f64::consts::PI * db.v * db.v;
                                    for i in 0..=n {
                                        let s = i as f64 / n as f64;
                                        let af_i = aa * (ab / aa).powf(s);
                                        daf_da[i] = (1.0 - s) * af_i * (2.0 / da.v);
                                        daf_db[i] = s * af_i * (2.0 / db.v);
                                    }
                                } else {
                                    for i in 0..=n {
                                        let s = i as f64 / n as f64;
                                        let d_i = da.v + (db.v - da.v) * s;
                                        let da_dd = 0.5 * std::f64::consts::PI * d_i;
                                        daf_da[i] = da_dd * (1.0 - s);
                                        daf_db[i] = da_dd * s;
                                    }
                                }
                                for s in 0..n {
                                    let dac_dda = 0.5 * (daf_da[s] + daf_da[s + 1]);
                                    let dac_ddb = 0.5 * (daf_db[s] + daf_db[s + 1]);
                                    for j in 0..d {
                                        seg_l[s][j] = lv.g[j] * inv_n;
                                        seg_a[s][j] = dac_dda * da.g[j] + dac_ddb * db.g[j];
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    let varied = seg_l.iter().flatten().any(|&v| v != 0.0) || seg_a.iter().flatten().any(|&v| v != 0.0);
                    out.duct_len.push(seg_l);
                    out.duct_area.push(seg_a);
                    out.duct_varied.push(varied);
                }
                AcElem::Volume { .. } => {
                    out.duct_len.push(vec![]);
                    out.duct_area.push(vec![]);
                    out.duct_varied.push(false);
                    if let Some(&c) = by_name.get(m.comp_name.as_str()) {
                        let vv = eval_comp_num_diff(c, "v", &proj.cases, &self.var_index, d)
                            .map_err(AdjointEvalError::Unsupported)?;
                        out.volume[idx] = vv.g;
                    }
                }
                AcElem::Neck { area, .. } => {
                    out.duct_len.push(vec![]);
                    out.duct_area.push(vec![]);
                    out.duct_varied.push(false);
                    if let Some(&c) = by_name.get(m.comp_name.as_str())
                        && matches!(c.kind.as_str(), "gas_orifice" | "gas_valve")
                    {
                        let a_p = eval_comp_num_diff(c, "area", &proj.cases, &self.var_index, d)
                            .map_err(AdjointEvalError::Unsupported)?;
                        let cd_p = eval_comp_num_diff(c, "cd", &proj.cases, &self.var_index, d)
                            .map_err(AdjointEvalError::Unsupported)?;
                        let mult = if c.kind == "gas_orifice" {
                            let op = eval_comp_const_func_diff(c, "open", &proj.cases, &self.var_index, d)
                                .unwrap_or_else(|_| DualVec::constant(1.0, d));
                            op.v.clamp(0.0, 1.0)
                        } else {
                            1.0
                        };
                        let dl_da = 0.85 / (std::f64::consts::PI * area.max(1e-18)).sqrt();
                        for j in 0..d {
                            let d_a = (a_p.g[j] * cd_p.v + a_p.v * cd_p.g[j]) * mult;
                            out.neck_area[idx][j] = d_a;
                            out.neck_l[idx][j] = dl_da * d_a;
                        }
                    }
                }
                AcElem::Source { .. } => {
                    out.duct_len.push(vec![]);
                    out.duct_area.push(vec![]);
                    out.duct_varied.push(false);
                    if let Some(&c) = by_name.get(m.comp_name.as_str())
                        && c.kind == "gas_source"
                    {
                        let qv = eval_comp_num_diff(c, "q_amp", &proj.cases, &self.var_index, d)
                            .map_err(AdjointEvalError::Unsupported)?;
                        out.source_q[idx] = qv.g;
                    }
                }
                AcElem::Term { .. } => {
                    out.duct_len.push(vec![]);
                    out.duct_area.push(vec![]);
                    out.duct_varied.push(false);
                }
            }
        }
        Ok(out)
    }

    // ------------------------------------------------------------------------- Domain 4: WBM Acoustics

    fn eval_wbm_acoustic(
        &self,
        ov_proj: &Project,
        phys: Vec<f64>,
        overrides: Vec<(String, f64)>,
        scales: Vec<f64>,
        need_grad: bool,
        t0: Instant,
    ) -> Result<AdjointEvalOut, AdjointEvalError> {
        let Some(wbm_comp) = ov_proj.components.iter().find(|c| c.id == self.wbm_comp_id) else {
            return Err(AdjointEvalError::Failed("wbm_acoustics component missing".into()));
        };
        let wp = assemble::P { comp: wbm_comp, project: ov_proj, case: 0 };
        let n_trunc = wp.num("n_trunc").map_err(AdjointEvalError::Failed)?;
        let fs = wbm_link::analysis_freqs(ov_proj, 0, wbm_comp.id);

        let ex = |a: &model::Component, key: &str| -> Result<Complex64, String> {
            let q = assemble::P { comp: a, project: ov_proj, case: 0 };
            Ok(Complex64::new(q.num(key)?, 0.0))
        };
        let (model, mics_built) =
            wbm_link::build_model_with_sources(ov_proj, 0, wbm_comp, &ex, &[]).map_err(AdjointEvalError::Failed)?;
        let mics = if !mics_built.is_empty() { mics_built } else { parse_wbm_mics(&wp.text("mics")) };
        if mics.is_empty() {
            return Err(AdjointEvalError::Unsupported("WBM model has no microphone probes".into()));
        }
        let prep = Arc::new(model.prepare().map_err(AdjointEvalError::Failed)?);

        let solve_indices: Vec<usize> = match &self.wbm_fixed_freq_indices {
            Some(idx) => idx.clone(),
            None => (0..fs.len()).collect(),
        };

        let mut sols: Vec<Option<(WbmSolution, Option<AdjointSolver>)>> = (0..fs.len()).map(|_| None).collect();
        let mut spl_data: Vec<Vec<f64>> = vec![vec![0.0; fs.len()]; mics.len()];

        for &fi in &solve_indices {
            let settings = WbmSettings::new(fs[fi], n_trunc);
            if need_grad {
                let (sol, adj) = solve_with_adjoint(prep.clone(), &settings).map_err(AdjointEvalError::Failed)?;
                for (mi, m) in mics.iter().enumerate() {
                    let p = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        sol.eval(V3::from_arr(*m)).map(|fp| fp.p)
                    }))
                    .ok()
                    .flatten();
                    spl_data[mi][fi] = p.map(wbm_spl).unwrap_or(f64::NAN);
                }
                sols[fi] = Some((sol, Some(adj)));
            } else {
                let sol = wbm::solver::solve(prep.clone(), &settings).map_err(AdjointEvalError::Failed)?;
                for (mi, m) in mics.iter().enumerate() {
                    let p = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        sol.eval(V3::from_arr(*m)).map(|fp| fp.p)
                    }))
                    .ok()
                    .flatten();
                    spl_data[mi][fi] = p.map(wbm_spl).unwrap_or(f64::NAN);
                }
            }
        }

        let mut res = empty_result(ov_proj, 0);
        for (mi, m) in mics.iter().enumerate() {
            res.spectra.push(Spectrum {
                comp: wbm_comp.name.clone(),
                name: format!("SPL at ({}, {}, {})", m[0], m[1], m[2]),
                unit: "dB".into(),
                freq: fs.clone(),
                data: spl_data[mi].clone(),
            });
        }
        res.wall_time = t0.elapsed().as_secs_f64();

        let (cand, f_scalar, obj_t, con_t) = self.finalize_eval(phys, &overrides, &scales, &res, need_grad)?;
        let d = self.codec.dim();
        if !need_grad {
            return Ok(AdjointEvalOut { candidate: cand, f_scalar, grad_f_u: vec![], jac_cons_u: vec![] });
        }

        // Precompute parameter Jacobians for `ac_source` and `ac_obstacle`/`ac_wall`.
        let src_comps: Vec<&model::Component> =
            wbm_comps_in_order(ov_proj, wbm_comp).into_iter().filter(|c| c.kind == "ac_source").collect();
        let mut src_q_jac = Vec::with_capacity(src_comps.len());
        for c in &src_comps {
            let qv = eval_comp_num_diff(c, "strength", &ov_proj.cases, &self.var_index, d)
                .map_err(AdjointEvalError::Unsupported)?;
            src_q_jac.push(qv.g);
        }

        let zc = Complex64::new(prep.model.fluid.rho, 0.0) * prep.model.fluid.c_complex();
        enum WbmFaceKind {
            Velocity(Vec<f64>),
            Impedance { d_zrel: Vec<f64>, d_zim: Vec<f64>, yn: Complex64 },
        }
        let mut face_params: Vec<(Vec<usize>, WbmFaceKind)> = Vec::new();
        for (&cid, face_indices) in &self.wbm_face_map {
            let Some(c) = ov_proj.comp(cid) else { continue };
            let cp = assemble::P { comp: c, project: ov_proj, case: 0 };
            if cp.choice("bc") == "Normal velocity (vibrating)" {
                let vn = eval_comp_num_diff(c, "vn", &ov_proj.cases, &self.var_index, d)
                    .map_err(AdjointEvalError::Unsupported)?;
                face_params.push((face_indices.clone(), WbmFaceKind::Velocity(vn.g)));
            } else if cp.choice("bc") == "Impedance" {
                let zr = eval_comp_num_diff(c, "z_rel", &ov_proj.cases, &self.var_index, d)
                    .map_err(AdjointEvalError::Unsupported)?;
                let zi = eval_comp_num_diff(c, "z_im", &ov_proj.cases, &self.var_index, d)
                    .map_err(AdjointEvalError::Unsupported)?;
                let z = Complex64::new(zr.v, zi.v) * zc;
                if z.norm() <= 1e-18 {
                    return Err(AdjointEvalError::Failed(format!("{}: zero acoustic impedance", c.name)));
                }
                face_params.push((
                    face_indices.clone(),
                    WbmFaceKind::Impedance { d_zrel: zr.g, d_zim: zi.g, yn: Complex64::new(1.0, 0.0) / z },
                ));
            }
        }

        let solve_target = |leaves: &[(KpiLeaf, f64)], outer_w: f64| -> Result<Vec<f64>, AdjointEvalError> {
            let mut g_case = vec![0.0; d];
            self.accumulate_var_leaves(leaves, outer_w, &mut g_case);

            let mut by_freq: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
            for (lf, lw) in leaves {
                let w = outer_w * lw;
                if w == 0.0 {
                    continue;
                }
                match lf {
                    KpiLeaf::Var(_) => {}
                    KpiLeaf::SpectrumSample { spec_idx, freq_idx } => {
                        if *spec_idx >= mics.len() {
                            return Err(AdjointEvalError::Unsupported(
                                "WBM adjoint only supports microphone SPL spectra, not radiated power".into(),
                            ));
                        }
                        by_freq.entry(*freq_idx).or_default().push((*spec_idx, w));
                    }
                    _ => return Err(AdjointEvalError::Unsupported("unsupported WBM KPI leaf".into())),
                }
            }

            for (freq_idx, items) in by_freq {
                let Some((sol, Some(adj))) = sols[freq_idx].as_ref() else {
                    return Err(AdjointEvalError::Unsupported("missing AdjointSolver for active WBM frequency".into()));
                };
                let n_dof = sol.coeffs.len();
                let mut dj_dw = vec![Complex64::new(0.0, 0.0); n_dof];
                for &(mi, w) in &items {
                    let mic = V3::from_arr(mics[mi]);
                    let Some(g_mic) = adj.spl_grad_w(sol, mic) else {
                        return Err(AdjointEvalError::Failed("WBM microphone outside fluid domain".into()));
                    };
                    for (acc, &v) in dj_dw.iter_mut().zip(&g_mic) {
                        *acc += v * w;
                    }
                    // Explicit source particular-solution sensitivity
                    for (si, dq) in src_q_jac.iter().enumerate() {
                        if dq.iter().all(|&x| x == 0.0) {
                            continue;
                        }
                        let (dre, _) = adj.spl_source_explicit(sol, mic, si);
                        for j in 0..d {
                            g_case[j] += w * dre * dq[j];
                        }
                    }
                }
                let lam = adj.solve_adjoint(&dj_dw);
                for (si, dq) in src_q_jac.iter().enumerate() {
                    if dq.iter().all(|&x| x == 0.0) {
                        continue;
                    }
                    let (dre, _) = adj.source_sensitivity(sol, &lam, si);
                    for j in 0..d {
                        g_case[j] += dre * dq[j];
                    }
                }
                for (face_indices, kind) in &face_params {
                    for &fi in face_indices {
                        let (dvn_re, _, dyn_re, dyn_im, _, _) = adj.face_bc_sensitivity(sol, &lam, fi);
                        match kind {
                            WbmFaceKind::Velocity(dvn) => {
                                for j in 0..d {
                                    g_case[j] += dvn_re * dvn[j];
                                }
                            }
                            WbmFaceKind::Impedance { d_zrel, d_zim, yn } => {
                                // y_n = 1 / ((z_rel + j z_im) * z_c), δy_n = (-y_n^2 z_c)(δz_rel + j δz_im)
                                let wy = -(*yn) * (*yn) * zc;
                                let d_zr = dyn_re * wy.re + dyn_im * wy.im;
                                let d_zi = -dyn_re * wy.im + dyn_im * wy.re;
                                for j in 0..d {
                                    g_case[j] += d_zr * d_zrel[j] + d_zi * d_zim[j];
                                }
                            }
                        }
                    }
                }
            }
            Ok(self.to_unit_grad(&g_case, &scales))
        };

        let mut grad_f_u = vec![0.0; d];
        for (leaves, ow) in &obj_t {
            let g = solve_target(leaves, *ow)?;
            for (acc, v) in grad_f_u.iter_mut().zip(&g) {
                *acc += *v;
            }
        }
        let mut jac_cons_u = Vec::with_capacity(con_t.len());
        for (leaves, ow) in &con_t {
            jac_cons_u.push(solve_target(leaves, *ow)?);
        }

        Ok(AdjointEvalOut { candidate: cand, f_scalar, grad_f_u, jac_cons_u })
    }
}

// ----------------------------------------------------------------------------- Thermal mapping helpers

struct ThermalAttrJac {
    link_g: Vec<Vec<f64>>,
    link_rad: Vec<Vec<f64>>,
    link_adv: Vec<Vec<f64>>,
    link_adv_speed: Vec<Vec<f64>>,
    source_p: Vec<Vec<f64>>,
    fixed_t: Vec<Vec<f64>>,
    hp_limited: Vec<bool>,
}

#[derive(Clone, Copy)]
enum ThChannelKind {
    MassTemp { node: usize },
    FixedHeatOut { fi: usize },
    FixedTemp { fi: usize },
    FixedHeatIn { fi: usize },
    SourceTemp { si: usize },
    SourceHeat { si: usize },
    LinkHeat { li: usize },
    LinkTempA { li: usize },
    LinkTempB { li: usize },
    LinkEnergy,
    LinkFlow,
}

fn thermal_channel_map(rt: &ThRuntime) -> Vec<ThChannelKind> {
    let mut v = Vec::new();
    for m in &rt.masses {
        v.push(ThChannelKind::MassTemp { node: m.node });
        v.push(ThChannelKind::MassTemp { node: m.node });
        v.push(ThChannelKind::LinkEnergy);
        v.push(ThChannelKind::LinkEnergy);
    }
    for fi in 0..rt.fixed.len() {
        v.push(ThChannelKind::FixedHeatOut { fi });
        v.push(ThChannelKind::FixedTemp { fi });
        v.push(ThChannelKind::FixedHeatIn { fi });
    }
    for si in 0..rt.sources.len() {
        v.push(ThChannelKind::SourceTemp { si });
        v.push(ThChannelKind::SourceHeat { si });
    }
    for (li, l) in rt.links.iter().enumerate() {
        v.push(ThChannelKind::LinkHeat { li });
        v.push(ThChannelKind::LinkTempA { li });
        v.push(ThChannelKind::LinkTempB { li });
        v.push(ThChannelKind::LinkEnergy);
        if matches!(l.path, ThPath::Adv(_)) {
            v.push(ThChannelKind::LinkFlow);
        }
    }
    v
}

fn is_pure_thermal_temp_channel(k: &ThChannelKind) -> bool {
    matches!(
        k,
        ThChannelKind::MassTemp { .. }
            | ThChannelKind::FixedTemp { .. }
            | ThChannelKind::SourceTemp { .. }
            | ThChannelKind::LinkTempA { .. }
            | ThChannelKind::LinkTempB { .. }
    )
}

fn initial_fixed_node_of_channel(rt: &ThRuntime, k: &ThChannelKind) -> Option<usize> {
    let target_node = match k {
        ThChannelKind::MassTemp { node } => Some(*node),
        ThChannelKind::FixedTemp { fi } => match rt.fixed[*fi].at {
            ThEnd::Node(i) => Some(i),
            _ => None,
        },
        ThChannelKind::SourceTemp { si } => match rt.sources[*si].at {
            ThEnd::Node(i) => Some(i),
            _ => None,
        },
        ThChannelKind::LinkTempA { li } => match rt.links[*li].a {
            ThEnd::Node(i) => Some(i),
            _ => None,
        },
        ThChannelKind::LinkTempB { li } => match rt.links[*li].b {
            ThEnd::Node(i) => Some(i),
            _ => None,
        },
        _ => None,
    }?;
    rt.fixed.iter().position(|f| matches!(f.at, ThEnd::Node(ni) if ni == target_node))
}

fn accum_end_temp_deriv(_rt: &ThRuntime, end: ThEnd, w: f64, dj_dt: &mut [f64]) -> Result<(), AdjointEvalError> {
    match end {
        ThEnd::Node(i) => {
            dj_dt[i] += w;
            Ok(())
        }
        ThEnd::Free => Ok(()),
        ThEnd::Surf(_) => Err(AdjointEvalError::Unsupported("FE surface end not supported".into())),
    }
}

struct ThermalExpGrads {
    g: ThermalGrads,
    link_adv_speed: Vec<f64>,
}

impl ThermalExpGrads {
    fn new(n_links: usize, n_sources: usize, n_fixed: usize) -> Self {
        Self {
            g: ThermalGrads {
                link_g: vec![0.0; n_links],
                link_rad: vec![0.0; n_links],
                link_adv: vec![0.0; n_links],
                source_p: vec![0.0; n_sources],
                fixed_t: vec![0.0; n_fixed],
            },
            link_adv_speed: vec![0.0; n_links],
        }
    }
}

fn accum_link_heat_deriv(
    rt: &ThRuntime,
    li: usize,
    t: f64,
    w: f64,
    dj_dt: &mut [f64],
    exp: &mut ThermalExpGrads,
) -> Result<(), AdjointEvalError> {
    let l = &rt.links[li];
    if let Some(h) = rt.hp.iter().find(|h| h.link == li) {
        let ta = end_t_eval(rt, l, l.a, t);
        let tb = end_t_eval(rt, l, l.b, t);
        if h.g * (ta - tb).abs() >= h.q_max || !(0.5 * (ta + tb) >= h.t_min && 0.5 * (ta + tb) <= h.t_max) {
            return Err(AdjointEvalError::Unsupported("heat pipe saturated / outside operating range".into()));
        }
        exp.g.link_g[li] += w * (ta - tb);
        accum_end_temp_deriv(rt, l.a, w * h.g, dj_dt)?;
        accum_end_temp_deriv(rt, l.b, -w * h.g, dj_dt)?;
        return Ok(());
    }
    match l.path {
        ThPath::Lin(g) => {
            let ta = end_t_eval(rt, l, l.a, t);
            let tb = end_t_eval(rt, l, l.b, t);
            exp.g.link_g[li] += w * (ta - tb);
            accum_end_temp_deriv(rt, l.a, w * g, dj_dt)?;
            accum_end_temp_deriv(rt, l.b, -w * g, dj_dt)?;
        }
        ThPath::Rad(kr) => {
            let ta = end_t_eval(rt, l, l.a, t);
            let tb = end_t_eval(rt, l, l.b, t);
            exp.g.link_rad[li] += w * (ta.powi(4) - tb.powi(4));
            accum_end_temp_deriv(rt, l.a, w * 4.0 * kr * ta.powi(3), dj_dt)?;
            accum_end_temp_deriv(rt, l.b, -w * 4.0 * kr * tb.powi(3), dj_dt)?;
        }
        ThPath::Adv(k) => {
            let sp_raw = l.speed.eval(t);
            let sp = sp_raw.max(0.0);
            let ta = end_t_eval(rt, l, l.a, t);
            exp.g.link_adv[li] += w * sp * (ta - K0);
            if sp_raw > 0.0 {
                exp.link_adv_speed[li] += w * k * (ta - K0);
            }
            accum_end_temp_deriv(rt, l.a, w * k * sp, dj_dt)?;
        }
    }
    Ok(())
}

fn end_t_eval(rt: &ThRuntime, l: &thermal_net::Link, e: ThEnd, t: f64) -> f64 {
    match e {
        ThEnd::Free => l.free.eval(t),
        _ => rt.temp(e, t),
    }
}

fn accum_thermal_channel_deriv(
    rt: &ThRuntime,
    kind: &ThChannelKind,
    t: f64,
    w: f64,
    dj_dt: &mut [f64],
    exp: &mut ThermalExpGrads,
) -> Result<(), AdjointEvalError> {
    match *kind {
        ThChannelKind::MassTemp { node } => {
            dj_dt[node] += w;
        }
        ThChannelKind::FixedTemp { fi } => accum_end_temp_deriv(rt, rt.fixed[fi].at, w, dj_dt)?,
        ThChannelKind::SourceTemp { si } => accum_end_temp_deriv(rt, rt.sources[si].at, w, dj_dt)?,
        ThChannelKind::LinkTempA { li } => accum_end_temp_deriv(rt, rt.links[li].a, w, dj_dt)?,
        ThChannelKind::LinkTempB { li } => accum_end_temp_deriv(rt, rt.links[li].b, w, dj_dt)?,
        ThChannelKind::SourceHeat { si } => {
            exp.g.source_p[si] += w;
        }
        ThChannelKind::LinkHeat { li } => accum_link_heat_deriv(rt, li, t, w, dj_dt, exp)?,
        ThChannelKind::FixedHeatOut { fi } | ThChannelKind::FixedHeatIn { fi } => {
            let sgn = if matches!(kind, ThChannelKind::FixedHeatOut { .. }) { w } else { -w };
            if let ThEnd::Node(i) = rt.fixed[fi].at {
                for (li, l) in rt.links.iter().enumerate() {
                    if l.b == ThEnd::Node(i) {
                        accum_link_heat_deriv(rt, li, t, sgn, dj_dt, exp)?;
                    }
                    if l.a == ThEnd::Node(i) {
                        accum_link_heat_deriv(rt, li, t, -sgn, dj_dt, exp)?;
                    }
                }
                for (si, s) in rt.sources.iter().enumerate() {
                    if s.at == ThEnd::Node(i) {
                        exp.g.source_p[si] += sgn;
                    }
                }
            }
        }
        ThChannelKind::LinkEnergy | ThChannelKind::LinkFlow => {
            return Err(AdjointEvalError::Unsupported("energy / flow rate channel not differentiated".into()));
        }
    }
    Ok(())
}

fn accum_thermal_metric_deriv(
    rt: &ThRuntime,
    comp: &str,
    name: &str,
    w: f64,
    dj_dt: &mut [f64],
    exp: &mut ThermalExpGrads,
) -> Result<(), AdjointEvalError> {
    if name == "peak temperature"
        && let Some(m) = rt.masses.iter().find(|m| m.comp == comp)
    {
        dj_dt[m.node] += w;
        return Ok(());
    }
    if name == "heat flow"
        && let Some(li) = rt.links.iter().position(|l| l.comp == comp)
    {
        return accum_link_heat_deriv(rt, li, 0.0, w, dj_dt, exp);
    }
    Err(AdjointEvalError::Unsupported(format!("thermal metric '{comp}.{name}' is not supported by Tier-A adjoint")))
}

fn apply_thermal_param_chain(
    rt: &ThRuntime,
    adj: &ThermalGrads,
    exp: &ThermalExpGrads,
    attr: &ThermalAttrJac,
    g_case: &mut [f64],
) -> Result<(), AdjointEvalError> {
    let d = g_case.len();
    for li in 0..rt.links.len() {
        let varied_g = attr.link_g[li].iter().any(|&v| v != 0.0);
        if varied_g && attr.hp_limited[li] {
            return Err(AdjointEvalError::Unsupported("varied heat pipe hit capillary/range limit".into()));
        }
        let sp = rt.links[li].speed.eval(0.0);
        let adj_sp = if sp > 0.0
            && let ThPath::Adv(k) = rt.links[li].path
        {
            (k / sp) * adj.link_adv[li]
        } else {
            0.0
        };
        for j in 0..d {
            g_case[j] += (adj.link_g[li] + exp.g.link_g[li]) * attr.link_g[li][j]
                + (adj.link_rad[li] + exp.g.link_rad[li]) * attr.link_rad[li][j]
                + (adj.link_adv[li] + exp.g.link_adv[li]) * attr.link_adv[li][j]
                + (adj_sp + exp.link_adv_speed[li]) * attr.link_adv_speed[li][j];
        }
    }
    for si in 0..rt.sources.len() {
        let tot_s = adj.source_p[si] + exp.g.source_p[si];
        for j in 0..d {
            g_case[j] += tot_s * attr.source_p[si][j];
        }
    }
    for fi in 0..rt.fixed.len() {
        let tot_f = adj.fixed_t[fi] + exp.g.fixed_t[fi];
        for j in 0..d {
            g_case[j] += tot_f * attr.fixed_t[fi][j];
        }
    }
    Ok(())
}

// ----------------------------------------------------------------------------- Circuit mapping helpers

struct CircuitAttrJac {
    elem_r: Vec<Vec<f64>>,
    elem_r2: Vec<Vec<f64>>,
    elem_c: Vec<Vec<f64>>,
    elem_l: Vec<Vec<f64>>,
    elem_v: Vec<Vec<f64>>,
    elem_i: Vec<Vec<f64>>,
}

fn circuit_dc_channel_map(c: &Circuit) -> Vec<(usize, usize)> {
    let mut map = Vec::new();
    for (ei, e) in c.elems.iter().enumerate() {
        if !e.emit {
            continue;
        }
        let mut local = 0usize;
        circuit_emit(e, &c.x, c.n_nodes, 0.0, &mut |_, _, _| {
            map.push((ei, local));
            local += 1;
        });
    }
    map
}

fn accum_circuit_dc_channel(
    c: &Circuit,
    ei: usize,
    local_ch: usize,
    w: f64,
    dj_dx: &mut [f64],
    exp_r: &mut [f64],
    exp_c: &mut [f64],
    exp_l: &mut [f64],
    exp_i: &mut [f64],
) -> Result<(), AdjointEvalError> {
    let nn = c.n_nodes;
    let e = &c.elems[ei];
    let br = nn - 1 + e.br;
    let vol = |n: usize| if n == 0 { 0.0 } else { c.x[n - 1] };
    let mut add_node = |n: usize, v: f64| {
        if n > 0 {
            dj_dx[n - 1] += v;
        }
    };
    match (&e.kind, local_ch) {
        (Kind::R { a, b, .. }, 0) => {
            add_node(*a, w);
            add_node(*b, -w);
        }
        (Kind::R { a, b, r, .. }, 1) => {
            let r_eff = r.max(R_MIN);
            let v = vol(*a) - vol(*b);
            add_node(*a, w / r_eff);
            add_node(*b, -w / r_eff);
            if *r > R_MIN {
                exp_r[ei] -= w * v / (*r * *r);
            }
        }
        (Kind::R { a, b, r, .. }, 2) => {
            let r_eff = r.max(R_MIN);
            let v = vol(*a) - vol(*b);
            add_node(*a, w * 2.0 * v / r_eff);
            add_node(*b, -w * 2.0 * v / r_eff);
            if *r > R_MIN {
                exp_r[ei] -= w * v * v / (*r * *r);
            }
        }
        (Kind::C { a, b, .. }, 0) => {
            add_node(*a, w);
            add_node(*b, -w);
        }
        (Kind::C { .. }, 1) => {}
        (Kind::C { a, b, c: cap, .. }, 2) => {
            let v = vol(*a) - vol(*b);
            add_node(*a, w * cap * v);
            add_node(*b, -w * cap * v);
            exp_c[ei] += 0.5 * v * v * w;
        }
        (Kind::Ind(_), 0) => dj_dx[br] += w,
        (Kind::Ind(l), 1) => {
            add_node(l.p[0], w);
            add_node(l.n[0], -w);
        }
        (Kind::Ind(l), 2) if l.nw > 1 => dj_dx[br + 1] += w,
        (Kind::Ind(l), 3) if l.nw > 1 => {
            add_node(l.p[1], w);
            add_node(l.n[1], -w);
        }
        (Kind::Ind(l), lc) if (l.nw == 1 && lc == 2) || (l.nw > 1 && lc == 4) => {
            let i1 = c.x[br];
            let i2 = if l.nw > 1 { c.x[br + 1] } else { 0.0 };
            dj_dx[br] += w * (l.l[0][0] * i1 + l.l[0][1] * i2);
            if l.nw > 1 {
                dj_dx[br + 1] += w * (l.l[0][1] * i1 + l.l[1][1] * i2);
            }
            exp_l[ei] += 0.5 * i1 * i1 * w;
        }
        (Kind::V(s), 0) => {
            add_node(s.p, w);
            add_node(s.n, -w);
        }
        (Kind::V(_), 1) => dj_dx[br] -= w,
        (Kind::V(s), 2) => {
            let v = vol(s.p) - vol(s.n);
            let i_br = c.x[br];
            add_node(s.p, -w * i_br);
            add_node(s.n, w * i_br);
            dj_dx[br] -= w * v;
        }
        (Kind::I(s), 0) => {
            add_node(s.p, w);
            add_node(s.n, -w);
        }
        (Kind::I(_), 1) => exp_i[ei] += w,
        (Kind::I(s), 2) => {
            let v = vol(s.p) - vol(s.n);
            let i_val = s.wave.eval(0.0);
            add_node(s.p, w * i_val);
            add_node(s.n, -w * i_val);
            exp_i[ei] += w * v;
        }
        (Kind::Vcvs { p, n, .. }, 0) => {
            add_node(*p, w);
            add_node(*n, -w);
        }
        (Kind::Vcvs { .. }, 1) => dj_dx[br] -= w,
        (Kind::Ccvs { p, n, .. }, 0) => {
            add_node(*p, w);
            add_node(*n, -w);
        }
        (Kind::Ccvs { .. }, 1) => dj_dx[br + 1] -= w,
        (Kind::Vccs { p, n, .. }, 0) => {
            add_node(*p, w);
            add_node(*n, -w);
        }
        (Kind::Vccs { cp, cn, gm, .. }, 1) => {
            add_node(*cp, w * gm);
            add_node(*cn, -w * gm);
        }
        (Kind::Cccs { p, n, .. }, 0) => {
            add_node(*p, w);
            add_node(*n, -w);
        }
        (Kind::Cccs { beta, .. }, 1) => dj_dx[br] += w * beta,
        (Kind::Xfmr { p1, n1, .. }, 0) => {
            add_node(*p1, w);
            add_node(*n1, -w);
        }
        (Kind::Xfmr { p2, n2, .. }, 1) => {
            add_node(*p2, w);
            add_node(*n2, -w);
        }
        (Kind::Xfmr { .. }, 2) => dj_dx[br] += w,
        (Kind::Voltmeter(m), 0) => {
            add_node(m.p, w);
            add_node(m.n, -w);
        }
        (Kind::Ammeter(_), 0) => dj_dx[br] += w,
        (Kind::Diode { a, k, .. }, 0) => {
            add_node(*a, w);
            add_node(*k, -w);
        }
        _ => {
            return Err(AdjointEvalError::Unsupported(format!(
                "{}: DC channel {} not supported by adjoint",
                e.comp, local_ch
            )));
        }
    }
    Ok(())
}

fn apply_circuit_dc_chain(
    circ: &Circuit,
    cg: &CircuitGrads,
    exp_r: &[f64],
    exp_c: &[f64],
    exp_l: &[f64],
    exp_i: &[f64],
    attr: &CircuitAttrJac,
    g_case: &mut [f64],
) -> Result<(), AdjointEvalError> {
    let d = g_case.len();
    for j in 0..d {
        for ei in 0..circ.elems.len() {
            g_case[j] += exp_r[ei] * attr.elem_r[ei][j]
                + exp_c[ei] * attr.elem_c[ei][j]
                + exp_l[ei] * attr.elem_l[ei][j]
                + exp_i[ei] * attr.elem_i[ei][j];
        }
    }
    // Note `elem_r` can hold 2 entries for `nw == 2` coupled inductors/transformers (r1 then r2)
    let mut r_seen: HashMap<usize, usize> = HashMap::new();
    for &(ei, gr) in &cg.elem_r {
        let w_idx = *r_seen.entry(ei).and_modify(|k| *k += 1).or_insert(0);
        let jslice = if w_idx == 1 { &attr.elem_r2[ei] } else { &attr.elem_r[ei] };
        for j in 0..d {
            g_case[j] += gr * jslice[j];
        }
    }
    for &(ei, gc) in &cg.elem_c {
        for j in 0..d {
            g_case[j] += gc * attr.elem_c[ei][j];
        }
    }
    for &(ei, gl) in &cg.elem_l {
        for j in 0..d {
            g_case[j] += gl * attr.elem_l[ei][j];
        }
    }
    for &(ei, gv) in &cg.elem_v {
        for j in 0..d {
            g_case[j] += gv * attr.elem_v[ei][j];
        }
    }
    for &(ei, gi) in &cg.elem_i {
        for j in 0..d {
            g_case[j] += gi * attr.elem_i[ei][j];
        }
    }
    Ok(())
}

/// Wirtinger derivative `∂y/∂Z` such that `δy = 2 Re(wz · δZ)`.
/// `mode_kind`: 0 = `|Z|`, 1 = `deg(arg Z)`, 2 = `20 log10 |Z|`.
fn wirtinger_of_complex_scalar(z: Complex64, mode_kind: u8, w_outer: f64) -> Complex64 {
    let n2 = z.norm_sqr();
    let n = n2.sqrt();
    match mode_kind {
        0 => {
            if n <= 1e-30 {
                Complex64::new(0.0, 0.0)
            } else {
                z.conj() * (w_outer / (2.0 * n))
            }
        }
        1 => {
            if n2 <= 1e-60 {
                Complex64::new(0.0, 0.0)
            } else {
                (z.conj() * Complex64::new(0.0, -1.0)) * (w_outer * (180.0 / std::f64::consts::PI) / (2.0 * n2))
            }
        }
        _ => {
            if n <= 1e-30 || n2 <= 1e-60 {
                Complex64::new(0.0, 0.0)
            } else {
                z.conj() * (w_outer * 10.0 / (std::f64::consts::LN_10 * n2))
            }
        }
    }
}

fn ac_v_diff(x: &[Complex64], a: usize, b: usize) -> Complex64 {
    let va = if a == 0 { Complex64::new(0.0, 0.0) } else { x[a - 1] };
    let vb = if b == 0 { Complex64::new(0.0, 0.0) } else { x[b - 1] };
    va - vb
}

fn accum_circuit_grads_to_vecs(
    cg: &CircuitGrads,
    tot_r: &mut [f64],
    tot_r2: &mut [f64],
    tot_c: &mut [f64],
    tot_l: &mut [f64],
    tot_v: &mut [f64],
    tot_i: &mut [f64],
) {
    let mut r_seen: HashMap<usize, usize> = HashMap::new();
    for &(ei, v) in &cg.elem_r {
        let k = *r_seen.entry(ei).and_modify(|x| *x += 1).or_insert(0);
        if k == 1 {
            tot_r2[ei] += v;
        } else {
            tot_r[ei] += v;
        }
    }
    for &(ei, v) in &cg.elem_c {
        tot_c[ei] += v;
    }
    for &(ei, v) in &cg.elem_l {
        tot_l[ei] += v;
    }
    for &(ei, v) in &cg.elem_v {
        tot_v[ei] += v;
    }
    for &(ei, v) in &cg.elem_i {
        tot_i[ei] += v;
    }
}

// ----------------------------------------------------------------------------- Gas acoustic network builder & chain rule

struct GasElemMeta {
    comp_name: String,
}

fn build_gas_ac_net(g: &GasRt) -> (AcNet, Vec<GasElemMeta>) {
    let rt = &g.net;
    let medium =
        |rho: f64, c: f64, t: f64, gamma: f64| Medium { rho, c, nu: thermo::viscosity(t) / rho, gamma, pr: 0.7 };
    let mut net = AcNet::default();
    let mut meta = Vec::new();
    let mut n_nodes = 0usize;
    let mut new_node = || {
        n_nodes += 1;
        n_nodes - 1
    };
    let vnode: Vec<usize> = rt.vols.iter().map(|_| new_node()).collect();
    let mut enode: Vec<[usize; 2]> = vec![[usize::MAX; 2]; rt.pipes.len()];
    for (pi, p) in rt.pipes.iter().enumerate() {
        for e in 0..2 {
            if enode[pi][e] != usize::MAX {
                continue;
            }
            enode[pi][e] = match p.ends[e] {
                GasEnd::Vol(v) => vnode[v],
                GasEnd::Pipe(pj, ej) => {
                    let n = new_node();
                    enode[pj][ej] = n;
                    n
                }
                _ => new_node(),
            };
        }
    }
    let vol_medium = |v: &crate::gas::net::Vol| {
        let mix = v.mix.unwrap();
        medium(v.rho, mix.sound(v.t), v.t, mix.gamma(v.t))
    };
    for (pi, p) in rt.pipes.iter().enumerate() {
        let n = p.n.max(1);
        let rho = p.prim.iter().map(|q| q.rho).sum::<f64>() / n as f64;
        let c = p.prim.iter().map(|q| q.c).sum::<f64>() / n as f64;
        let t = p.prim.iter().map(|q| q.t).sum::<f64>() / n as f64;
        let gamma = p.prim.iter().map(|q| q.gamma).sum::<f64>() / n as f64;
        meta.push(GasElemMeta { comp_name: p.comp.clone() });
        net.elems.push(AcElem::Duct {
            comp: p.comp.clone(),
            a: enode[pi][0],
            b: enode[pi][1],
            segs: p.ac.iter().map(|a| (*a, p.dx)).collect(),
            m: medium(rho, c, t, gamma),
            losses: p.losses,
        });
    }
    let area_at = |vi: usize| -> f64 {
        rt.pipes
            .iter()
            .flat_map(|p| {
                (0..2).filter(move |e| p.ends[*e] == GasEnd::Vol(vi)).map(move |e| p.af[if e == 0 { 0 } else { p.n }])
            })
            .sum()
    };
    let mut term_of: HashMap<usize, usize> = HashMap::new();
    for (vi, v) in rt.vols.iter().enumerate() {
        let m = vol_medium(v);
        if v.junction {
            continue;
        }
        if v.fixed.is_some() {
            let a = area_at(vi);
            let kind = match g.terms.get(&vi).map(|s| s.as_str()) {
                Some(s) if s == GAS_TERMS[1] => TermKind::Flanged,
                Some(s) if s == GAS_TERMS[2] => TermKind::PressureRelease,
                Some(s) if s == GAS_TERMS[3] => TermKind::Anechoic,
                _ => TermKind::Unflanged,
            };
            let kind = if a <= 0.0 { TermKind::PressureRelease } else { kind };
            term_of.insert(vi, net.elems.len());
            meta.push(GasElemMeta { comp_name: v.comp.clone() });
            net.elems.push(AcElem::Term { comp: v.comp.clone(), node: vnode[vi], kind, area: a.max(1e-9), m });
        } else {
            meta.push(GasElemMeta { comp_name: v.comp.clone() });
            net.elems.push(AcElem::Volume {
                comp: if v.tag.is_empty() { v.comp.clone() } else { format!("{} {}", v.comp, v.tag) },
                node: vnode[vi],
                v: v.v,
                m,
            });
        }
    }
    let node_of = |n: GasNodeRef| -> usize {
        match n {
            GasNodeRef::Vol(v) => vnode[v],
            GasNodeRef::End(p, e) => enode[p][e],
        }
    };
    for (fi, f) in rt.flows.iter().enumerate() {
        let up = |n: GasNodeRef| -> Medium {
            match n {
                GasNodeRef::Vol(v) => vol_medium(&rt.vols[v]),
                GasNodeRef::End(p, e) => {
                    let q = rt.pipes[p].prim[if e == 0 { 0 } else { rt.pipes[p].n - 1 }];
                    medium(q.rho, q.c, q.t, q.gamma)
                }
            }
        };
        let area = match &f.kind {
            GasFlowKind::Orifice { area, open } => area * open.eval(0.0).clamp(0.0, 1.0) * f.cd,
            GasFlowKind::Valve { area, f: ff, cam, .. } => {
                area * if cam.is_some() { 1.0 } else { ff.eval(0.0).clamp(0.0, 1.0) } * f.cd
            }
            GasFlowKind::CylValve { .. }
            | GasFlowKind::Nozzle { .. }
            | GasFlowKind::Turbine { .. }
            | GasFlowKind::Compressor { .. } => 0.0,
            GasFlowKind::Source { .. } => {
                let (_, q, anechoic, a) =
                    g.sources.iter().find(|s| s.0 == fi).copied().unwrap_or((fi, 0.0, false, 0.0));
                let node = node_of(f.a);
                let a = if a > 0.0 {
                    a
                } else {
                    match f.a {
                        GasNodeRef::End(p, e) => rt.pipes[p].af[if e == 0 { 0 } else { rt.pipes[p].n }],
                        GasNodeRef::Vol(v) => area_at(v).max(1e-4),
                    }
                };
                meta.push(GasElemMeta { comp_name: f.comp.clone() });
                net.elems.push(AcElem::Source { comp: f.comp.clone(), node, q, area: a, m: up(f.a), anechoic });
                continue;
            }
            GasFlowKind::Throttle(th) => th.area() * f.cd,
            GasFlowKind::Injector { .. }
            | GasFlowKind::FuelInj(_)
            | GasFlowKind::RotaryPort { .. }
            | GasFlowKind::Catalyst(_)
            | GasFlowKind::FuelCellGas(_) => continue,
        };
        if area <= 0.0 {
            continue;
        }
        let Some(b) = f.b else { continue };
        let l_eff = 0.85 * (4.0 * area / std::f64::consts::PI).sqrt();
        meta.push(GasElemMeta { comp_name: f.comp.clone() });
        net.elems.push(AcElem::Neck {
            comp: f.comp.clone(),
            a: node_of(f.a),
            b: Some(node_of(b)),
            area,
            l_eff,
            r: 0.0,
            m: up(f.a),
        });
    }
    for (mi, (name, _, r, half)) in g.mic_defs.iter().enumerate() {
        if let Some(&t) = g.mic_vol[mi].and_then(|v| term_of.get(&v)) {
            net.mics.push(Mic { comp: name.clone(), term: t, r: *r, half_space: *half });
        }
    }
    net.n_nodes = n_nodes;
    (net, meta)
}

struct GasAttrJac {
    duct_len: Vec<Vec<Vec<f64>>>,
    duct_area: Vec<Vec<Vec<f64>>>,
    duct_varied: Vec<bool>,
    volume: Vec<Vec<f64>>,
    neck_area: Vec<Vec<f64>>,
    neck_l: Vec<Vec<f64>>,
    source_q: Vec<Vec<f64>>,
}

struct AcousticAccum {
    duct_len: HashMap<(usize, usize), f64>,
    duct_area: HashMap<(usize, usize), f64>,
    volume: Vec<f64>,
    neck_area: Vec<f64>,
    neck_l: Vec<f64>,
    source_q: Vec<f64>,
}

impl AcousticAccum {
    fn new(n_elems: usize) -> Self {
        Self {
            duct_len: HashMap::new(),
            duct_area: HashMap::new(),
            volume: vec![0.0; n_elems],
            neck_area: vec![0.0; n_elems],
            neck_l: vec![0.0; n_elems],
            source_q: vec![0.0; n_elems],
        }
    }

    fn add_solver_grads(&mut self, g: &AcousticGrads) {
        for &(ei, si, v) in &g.duct_len {
            *self.duct_len.entry((ei, si)).or_insert(0.0) += v;
        }
        for &(ei, si, v) in &g.duct_area {
            *self.duct_area.entry((ei, si)).or_insert(0.0) += v;
        }
        for &(ei, v) in &g.volume {
            self.volume[ei] += v;
        }
        for &(ei, v) in &g.neck_area {
            self.neck_area[ei] += v;
        }
        for &(ei, v) in &g.neck_l {
            self.neck_l[ei] += v;
        }
        for &(ei, v) in &g.source_q {
            self.source_q[ei] += v.re;
        }
    }

    fn chain_to_case(&self, attr: &GasAttrJac, g_case: &mut [f64]) {
        let d = g_case.len();
        for (&(ei, si), &g) in &self.duct_len {
            for j in 0..d {
                g_case[j] += g * attr.duct_len[ei][si][j];
            }
        }
        for (&(ei, si), &g) in &self.duct_area {
            for j in 0..d {
                g_case[j] += g * attr.duct_area[ei][si][j];
            }
        }
        for ei in 0..self.volume.len() {
            for j in 0..d {
                g_case[j] += self.volume[ei] * attr.volume[ei][j]
                    + self.neck_area[ei] * attr.neck_area[ei][j]
                    + self.neck_l[ei] * attr.neck_l[ei][j]
                    + self.source_q[ei] * attr.source_q[ei][j];
            }
        }
    }
}

fn accum_gas_output_deriv(
    net: &AcNet,
    p: &[Complex64],
    omega: f64,
    tl_src: Option<usize>,
    duct_varied: &[bool],
    entry_idx: usize,
    w_outer: f64,
    dj_dp: &mut [Complex64],
    exp: &mut AcousticAccum,
) -> Result<(), AdjointEvalError> {
    let mut cur = 0usize;
    for (ei, e) in net.elems.iter().enumerate() {
        match e {
            AcElem::Duct { comp: _, a, b, segs, m, losses } => {
                if entry_idx >= cur && entry_idx < cur + 5 {
                    let off = entry_idx - cur;
                    match off {
                        0 => dj_dp[*a] += wirtinger_of_complex_scalar(p[*a], 0, w_outer),
                        1 => dj_dp[*b] += wirtinger_of_complex_scalar(p[*b], 0, w_outer),
                        2 => dj_dp[*a] += wirtinger_spl_complex(p[*a], w_outer),
                        3 => dj_dp[*b] += wirtinger_spl_complex(p[*b], w_outer),
                        _ => {
                            if duct_varied.get(ei).copied().unwrap_or(false) {
                                return Err(AdjointEvalError::Unsupported(
                                    "volume velocity b amplitude on varied duct requires ABCD parameter derivative"
                                        .into(),
                                ));
                            }
                            let t = duct_abcd(segs, m, *losses, omega);
                            let bb = if t[1].norm() < 1e-300 { Complex64::new(1e-300, 0.0) } else { t[1] };
                            let q_out = (p[*a] - t[0] * p[*b]) / bb;
                            let wq = wirtinger_of_complex_scalar(q_out, 0, w_outer);
                            dj_dp[*a] += wq / bb;
                            dj_dp[*b] -= t[0] * wq / bb;
                        }
                    }
                    return Ok(());
                }
                cur += 5;
            }
            AcElem::Volume { node, .. } => {
                if entry_idx >= cur && entry_idx < cur + 2 {
                    let off = entry_idx - cur;
                    if off == 0 {
                        dj_dp[*node] += wirtinger_of_complex_scalar(p[*node], 0, w_outer);
                    } else {
                        dj_dp[*node] += wirtinger_spl_complex(p[*node], w_outer);
                    }
                    return Ok(());
                }
                cur += 2;
            }
            AcElem::Neck { .. } => {}
            AcElem::Term { node, kind, area, m, .. } => {
                if entry_idx >= cur && entry_idx < cur + 3 {
                    let off = entry_idx - cur;
                    match off {
                        0 => dj_dp[*node] += wirtinger_of_complex_scalar(p[*node], 0, w_outer),
                        1 => {
                            let y_re = term_admittance(kind, *area, m, omega).re;
                            dj_dp[*node] += p[*node].conj() * (0.5 * y_re * w_outer);
                        }
                        _ => dj_dp[*node] += wirtinger_spl_complex(p[*node], w_outer),
                    }
                    return Ok(());
                }
                cur += 3;
            }
            AcElem::Source { node, q, area, m, .. } => {
                let mut count = 4usize;
                if *q != 0.0 {
                    count += 2;
                    if tl_src == Some(ei) {
                        count += 1;
                    }
                }
                if entry_idx >= cur && entry_idx < cur + count {
                    let off = entry_idx - cur;
                    match off {
                        0 => exp.source_q[ei] += w_outer * q.signum(),
                        1 => dj_dp[*node] += wirtinger_of_complex_scalar(p[*node], 0, w_outer),
                        2 => dj_dp[*node] += wirtinger_spl_complex(p[*node], w_outer),
                        3 => {
                            dj_dp[*node] += Complex64::new(0.25 * q * w_outer, 0.0);
                            exp.source_q[ei] += 0.5 * p[*node].re * w_outer;
                        }
                        4 => {
                            let z = p[*node] / *q;
                            dj_dp[*node] += wirtinger_of_complex_scalar(z, 0, w_outer) / *q;
                            exp.source_q[ei] -= w_outer * z.norm() / *q;
                        }
                        5 => {
                            let z = p[*node] / *q;
                            dj_dp[*node] += wirtinger_of_complex_scalar(z, 1, w_outer) / *q;
                        }
                        _ => {
                            // transmission loss = 10 log10(W_inc / W_tr)
                            let mut w_tr = 0.0;
                            for t in &net.elems {
                                if let AcElem::Term { node: tn, kind: TermKind::Anechoic, area: ta, m: tm, .. } = t {
                                    w_tr += p[*tn].norm_sqr() * ta / (2.0 * tm.rho * tm.c);
                                }
                            }
                            let _ = area;
                            let _ = m;
                            if w_tr > 1.0e-300 {
                                let dtl_dwtr = -10.0 / (std::f64::consts::LN_10 * w_tr);
                                for t in &net.elems {
                                    if let AcElem::Term {
                                        node: tn, kind: TermKind::Anechoic, area: ta, m: tm, ..
                                    } = t
                                    {
                                        dj_dp[*tn] += p[*tn].conj() * (w_outer * dtl_dwtr * ta / (2.0 * tm.rho * tm.c));
                                    }
                                }
                            }
                            if *q != 0.0 {
                                exp.source_q[ei] += w_outer * 20.0 / (std::f64::consts::LN_10 * *q);
                            }
                        }
                    }
                    return Ok(());
                }
                cur += count;
            }
        }
    }
    for mic in &net.mics {
        if let Some(AcElem::Term { node, kind, area, m, .. }) = net.elems.get(mic.term) {
            if entry_idx >= cur && entry_idx < cur + 2 {
                let off = entry_idx - cur;
                let y = term_admittance(kind, *area, m, omega);
                let mut c_mic = omega * m.rho / (4.0 * std::f64::consts::PI * mic.r);
                if mic.half_space {
                    c_mic *= 2.0;
                }
                let ym = c_mic * y.norm();
                if off == 0 {
                    dj_dp[*node] += wirtinger_of_complex_scalar(p[*node], 0, w_outer * ym);
                } else if ym * p[*node].norm() > 1.0e-30 {
                    let _ = gas_spl(1.0);
                    dj_dp[*node] += wirtinger_spl_complex(p[*node], w_outer);
                }
                return Ok(());
            }
            cur += 2;
        }
    }
    Err(AdjointEvalError::Unsupported("unrecognized gas acoustic spectrum entry".into()))
}

fn wirtinger_spl_complex(p: Complex64, w_outer: f64) -> Complex64 {
    let n = p.norm();
    let n2 = p.norm_sqr();
    if n <= 1.0e-30 || n2 <= 1.0e-60 {
        Complex64::new(0.0, 0.0)
    } else {
        p.conj() * (w_outer * 10.0 / (std::f64::consts::LN_10 * n2))
    }
}

// ----------------------------------------------------------------------------- WBM helpers

fn wbm_comps_in_order<'a>(project: &'a Project, wbm_comp: &model::Component) -> Vec<&'a model::Component> {
    let mut seen: BTreeSet<u32> = BTreeSet::new();
    let mut stack: Vec<u32> = Vec::new();
    for con in &project.connections {
        if con.a.comp == wbm_comp.id && con.a.interface == "model" {
            stack.push(con.b.comp);
        }
        if con.b.comp == wbm_comp.id && con.b.interface == "model" {
            stack.push(con.a.comp);
        }
    }
    while let Some(id) = stack.pop() {
        if id == wbm_comp.id || !project.comp(id).is_some_and(|c| wbm_link::is_acoustic(&c.kind)) || !seen.insert(id) {
            continue;
        }
        for con in &project.connections {
            if con.a.comp == id {
                stack.push(con.b.comp);
            }
            if con.b.comp == id {
                stack.push(con.a.comp);
            }
        }
    }
    seen.iter().filter_map(|id| project.comp(*id)).collect()
}

fn parse_wbm_mics(t: &str) -> Vec<[f64; 3]> {
    t.split(';')
        .filter_map(|s| {
            let v: Vec<f64> = s
                .split(|c: char| c == ',' || c.is_whitespace())
                .filter(|x| !x.is_empty())
                .filter_map(|x| x.parse().ok())
                .collect();
            if v.len() >= 3 {
                Some([v[0], v[1], v[2]])
            } else if v.len() == 2 {
                Some([v[0], v[1], 0.0])
            } else {
                None
            }
        })
        .collect()
}

// ----------------------------------------------------------------------------- Unit tests (run in main session)

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Case, CaseParam, Component, Connection, InterfaceRef};
    use crate::opt::schema::{DesignVar, OptMethod, OptSettings};

    fn comp(id: u32, kind: &str, name: &str, params: Vec<(&str, Value)>) -> Component {
        Component {
            id,
            kind: kind.into(),
            name: name.into(),
            pos: [0.0, 0.0],
            params: params.into_iter().map(|(k, v)| (k.into(), v)).collect(),
            note: String::new(),
            legacy_fe: None,
            interface_places: BTreeMap::new(),
            size: None,
            image: None,
            units: BTreeMap::new(),
            fn_exprs: BTreeMap::new(),
            sub: None,
            geom: None,
            mag_regions: None,
            material: None,
            table_links: Default::default(),
            cad_link: None,
        }
    }

    fn conn(a_c: u32, a_i: &str, b_c: u32, b_i: &str) -> Connection {
        Connection {
            a: InterfaceRef { comp: a_c, interface: a_i.into() },
            b: InterfaceRef { comp: b_c, interface: b_i.into() },
            pts: vec![],
            ends: None,
            auto_sides: false,
            free_segs: vec![],
        }
    }

    fn check_grad_vs_fd(ev: &AdjointEvaluator, u: &[f64], h: f64, tol: f64, label: &str) {
        let out = ev.evaluate(u, true).expect("adjoint evaluate");
        for j in 0..u.len() {
            let mut up = u.to_vec();
            let mut um = u.to_vec();
            up[j] = (u[j] + h).min(1.0);
            um[j] = (u[j] - h).max(0.0);
            let fp = ev.evaluate(&up, false).expect("fd +");
            let fm = ev.evaluate(&um, false).expect("fd -");
            let fd = (fp.f_scalar - fm.f_scalar) / (up[j] - um[j]);
            let ad = out.grad_f_u[j];
            let err = (ad - fd).abs() / fd.abs().max(1e-12);
            assert!(err < tol, "{label} var[{j}]: adjoint={ad:.8e}, fd={fd:.8e}, rel_err={err:.3e}");
            for m in 0..out.jac_cons_u.len() {
                let gfd = (fp.candidate.constraints[m] - fm.candidate.constraints[m]) / (up[j] - um[j]);
                let gad = out.jac_cons_u[m][j];
                let gerr = (gad - gfd).abs() / gfd.abs().max(1e-12);
                assert!(gerr < tol, "{label} con[{m}][{j}]: adjoint={gad:.8e}, fd={gfd:.8e}, rel_err={gerr:.3e}");
            }
        }
    }

    #[test]
    fn thermal_steady_and_transient_adjoint_match_fd() {
        let mut proj = Project::default();
        proj.study.kind = StudyKind::Static;
        proj.components = vec![
            comp(1, "th_heat_source", "Heater", vec![("P", Value::Num(25.0))]),
            comp(2, "th_mass", "Chip", vec![("c", Value::Num(50.0)), ("T0", Value::Num(298.15))]),
            comp(
                3,
                "th_conduction",
                "TIM",
                vec![("mode", Value::Choice("Thermal resistance".into())), ("r", Value::Param("r_tim".into()))],
            ),
            comp(4, "th_mass", "Sink", vec![("c", Value::Num(200.0)), ("T0", Value::Num(298.15))]),
            comp(
                5,
                "th_convection",
                "Conv",
                vec![
                    ("h", Value::Param("h_conv".into())),
                    ("area", Value::Param("a_hs".into())),
                    ("Tf", Value::Num(298.15)),
                ],
            ),
        ];
        proj.connections = vec![
            conn(1, "node", 2, "node"),
            conn(2, "node", 3, "a"),
            conn(3, "b", 4, "node"),
            conn(4, "node", 5, "surface"),
        ];
        proj.cases.cases = vec![Case { name: "Base".into(), active: true }];
        proj.cases.params = vec![
            CaseParam { name: "r_tim".into(), unit: "K/W".into(), description: "".into(), values: vec![0.2] },
            CaseParam { name: "h_conv".into(), unit: "W/(m²·K)".into(), description: "".into(), values: vec![25.0] },
            CaseParam { name: "a_hs".into(), unit: "m²".into(), description: "".into(), values: vec![0.1] },
        ];
        let setup = OptSetup {
            vars: vec![
                DesignVar {
                    param: "r_tim".into(),
                    kind: VarKind::Continuous { lo: 0.05, hi: 0.5, log_scale: true },
                    unit: "K/W".into(),
                    initial: Some(0.2),
                },
                DesignVar {
                    param: "h_conv".into(),
                    kind: VarKind::Continuous { lo: 10.0, hi: 60.0, log_scale: false },
                    unit: "W/(m²·K)".into(),
                    initial: Some(25.0),
                },
                DesignVar {
                    param: "a_hs".into(),
                    kind: VarKind::Continuous { lo: 0.04, hi: 0.25, log_scale: false },
                    unit: "m²".into(),
                    initial: Some(0.1),
                },
            ],
            objectives: vec![Objective {
                name: "chip_temp".into(),
                expr: "final(\"Chip.temperature (°C)\") + 10.0 * a_hs".into(),
                goal: OptGoal::Minimize,
                weight: 1.0,
                unit: String::new(),
            }],
            constraints: vec![Constraint {
                name: "max_temp".into(),
                expr: "final(\"Chip.temperature (°C)\")".into(),
                op: CmpOp::Le,
                limit: 80.0,
                tol: 0.0,
            }],
            settings: OptSettings::default(),
        };
        let codec = DomainCodec::new(setup.vars.clone()).unwrap();
        let ev = try_prepare_adjoint(&proj, &setup, &codec, false).expect("steady thermal eligible");
        assert_eq!(ev.domain(), TierADomain::ThermalSteady);
        check_grad_vs_fd(&ev, &[0.45, 0.35, 0.5], 1e-6, 1e-6, "ThermalSteady");

        // Switch to Transient
        proj.study.kind = StudyKind::Transient;
        proj.study.t_end = 15.0;
        proj.study.dt = 1.0;
        proj.study.out_dt = 5.0;
        let ev_tr = try_prepare_adjoint(&proj, &setup, &codec, false).expect("transient thermal eligible");
        assert_eq!(ev_tr.domain(), TierADomain::ThermalTransient);
        check_grad_vs_fd(&ev_tr, &[0.45, 0.35, 0.5], 1e-5, 1e-6, "ThermalTransient");
    }

    #[test]
    fn circuit_dc_and_ac_adjoint_match_fd() {
        let mut proj = Project::default();
        proj.study.kind = StudyKind::Static;
        proj.components = vec![
            comp(1, "el_ground", "Gnd", vec![]),
            comp(
                2,
                "el_vsource",
                "Vs",
                vec![("wave", Value::Choice("DC".into())), ("dc", Value::Num(10.0)), ("ac_mag", Value::Num(1.0))],
            ),
            comp(3, "el_resistor", "R1", vec![("r", Value::Param("r1".into()))]),
            comp(4, "el_resistor", "R2", vec![("r", Value::Param("r2".into()))]),
            comp(5, "el_capacitor", "C1", vec![("c", Value::Param("c1".into()))]),
        ];
        proj.connections = vec![
            conn(1, "p", 2, "n"),
            conn(2, "p", 3, "p"),
            conn(3, "n", 4, "p"),
            conn(3, "n", 5, "p"),
            conn(4, "n", 1, "p"),
            conn(5, "n", 1, "p"),
        ];
        proj.cases.cases = vec![Case { name: "Base".into(), active: true }];
        proj.cases.params = vec![
            CaseParam { name: "r1".into(), unit: "Ω".into(), description: "".into(), values: vec![100.0] },
            CaseParam { name: "r2".into(), unit: "Ω".into(), description: "".into(), values: vec![200.0] },
            CaseParam { name: "c1".into(), unit: "F".into(), description: "".into(), values: vec![1.0e-6] },
        ];

        // DC check (including explicit R.power)
        let setup_dc = OptSetup {
            vars: vec![
                DesignVar {
                    param: "r1".into(),
                    kind: VarKind::Continuous { lo: 50.0, hi: 200.0, log_scale: true },
                    unit: "Ω".into(),
                    initial: Some(100.0),
                },
                DesignVar {
                    param: "r2".into(),
                    kind: VarKind::Continuous { lo: 50.0, hi: 400.0, log_scale: false },
                    unit: "Ω".into(),
                    initial: Some(200.0),
                },
            ],
            objectives: vec![Objective {
                name: "r2_pow".into(),
                expr: "final(\"R2.power\")".into(),
                goal: OptGoal::Maximize,
                weight: 1.0,
                unit: String::new(),
            }],
            constraints: vec![Constraint {
                name: "v_div".into(),
                expr: "final(\"R2.voltage\")".into(),
                op: CmpOp::Ge,
                limit: 3.0,
                tol: 0.0,
            }],
            settings: OptSettings::default(),
        };
        let codec_dc = DomainCodec::new(setup_dc.vars.clone()).unwrap();
        let ev_dc = try_prepare_adjoint(&proj, &setup_dc, &codec_dc, false).expect("DC eligible");
        assert_eq!(ev_dc.domain(), TierADomain::CircuitDc);
        check_grad_vs_fd(&ev_dc, &[0.4, 0.5], 1e-6, 1e-6, "CircuitDc");

        // AC check with log_scale capacitance in uF -> converted to case param uF -> expr converts to F
        proj.study.kind = StudyKind::Frequency;
        proj.study.f_min = 100.0;
        proj.study.f_max = 1000.0;
        proj.study.n_freq = 11;
        let setup_ac = OptSetup {
            vars: vec![
                DesignVar {
                    param: "r1".into(),
                    kind: VarKind::Continuous { lo: 50.0, hi: 500.0, log_scale: true },
                    unit: "Ω".into(),
                    initial: Some(100.0),
                },
                DesignVar {
                    param: "c1".into(),
                    kind: VarKind::Continuous { lo: 0.2, hi: 5.0, log_scale: true },
                    unit: "uF".into(),
                    initial: Some(1.0),
                },
            ],
            objectives: vec![Objective {
                name: "ac_db".into(),
                expr: "pow(spectrum_at(\"R2.voltage magnitude\", 450.0) + 6.0, 2)".into(),
                goal: OptGoal::Minimize,
                weight: 1.0,
                unit: String::new(),
            }],
            constraints: vec![Constraint {
                name: "c_cur".into(),
                expr: "spectrum_at(\"C1.current amplitude\", 1000.0)".into(),
                op: CmpOp::Le,
                limit: 0.01,
                tol: 0.0,
            }],
            settings: OptSettings::default(),
        };
        let codec_ac = DomainCodec::new(setup_ac.vars.clone()).unwrap();
        let ev_ac = try_prepare_adjoint(&proj, &setup_ac, &codec_ac, false).expect("AC eligible");
        assert_eq!(ev_ac.domain(), TierADomain::CircuitAc);
        check_grad_vs_fd(&ev_ac, &[0.35, 0.6], 1e-6, 1e-5, "CircuitAc");
    }

    #[test]
    fn wbm_2d_baffle_adjoint_matches_fd() {
        let mut proj = Project::default();
        proj.study.kind = StudyKind::Frequency;
        proj.study.f_min = 200.0;
        proj.study.f_max = 600.0;
        proj.study.n_freq = 5;
        proj.components = vec![
            comp(
                1,
                "ac_domain",
                "Fluid",
                vec![
                    ("adim", Value::Choice("2D".into())),
                    ("region", Value::Choice("Unbounded (radiation / scattering)".into())),
                    ("radius", Value::Num(1.5)),
                    ("c", Value::Num(340.0)),
                    ("rho", Value::Num(1.225)),
                ],
            ),
            comp(2, "ac_baffle", "Baffle", vec![("offset", Value::Num(0.0)), ("opening", Value::Num(0.0))]),
            comp(
                3,
                "ac_wall",
                "VibStrip",
                vec![
                    ("s0", Value::Num(-0.3)),
                    ("s1", Value::Num(0.3)),
                    ("bc", Value::Choice("Normal velocity (vibrating)".into())),
                    ("vn", Value::Param("vn0".into())),
                ],
            ),
            comp(
                4,
                "ac_wall",
                "ImpStrip",
                vec![
                    ("s0", Value::Num(0.4)),
                    ("s1", Value::Num(0.9)),
                    ("bc", Value::Choice("Impedance".into())),
                    ("z_rel", Value::Param("zr".into())),
                    ("z_im", Value::Param("zi".into())),
                ],
            ),
            comp(
                5,
                "ac_source",
                "Src",
                vec![
                    ("pos", Value::Vec3([0.0, 0.35, 0.0])),
                    ("skind", Value::Choice("Volume velocity (m³/s)".into())),
                    ("strength", Value::Param("q0".into())),
                ],
            ),
            comp(
                6,
                "ac_mic",
                "Mics",
                vec![
                    ("layout", Value::Choice("Point list".into())),
                    ("points", Value::Text("0.2 0.5 0; -0.4 0.7 0".into())),
                ],
            ),
            comp(
                7,
                "wbm_acoustics",
                "Wbm",
                vec![
                    ("mode", Value::Choice("Acoustic model built on the map".into())),
                    ("n_trunc", Value::Num(1.5)),
                    ("store_fields", Value::Bool(false)),
                ],
            ),
        ];
        proj.connections = vec![
            conn(2, "domain", 1, "boundaries"),
            conn(3, "domain", 2, "walls"),
            conn(4, "domain", 2, "walls"),
            conn(5, "domain", 1, "boundaries"),
            conn(6, "domain", 1, "boundaries"),
            conn(7, "model", 1, "boundaries"),
        ];
        proj.cases.cases = vec![Case { name: "Base".into(), active: true }];
        proj.cases.params = vec![
            CaseParam { name: "vn0".into(), unit: "m/s".into(), description: "".into(), values: vec![2e-3] },
            CaseParam { name: "zr".into(), unit: "-".into(), description: "".into(), values: vec![2.5] },
            CaseParam { name: "zi".into(), unit: "-".into(), description: "".into(), values: vec![1.2] },
            CaseParam { name: "q0".into(), unit: "m³/s".into(), description: "".into(), values: vec![1e-3] },
        ];
        let setup = OptSetup {
            vars: vec![
                DesignVar {
                    param: "vn0".into(),
                    kind: VarKind::Continuous { lo: 5e-4, hi: 5e-3, log_scale: true },
                    unit: "m/s".into(),
                    initial: Some(2e-3),
                },
                DesignVar {
                    param: "zr".into(),
                    kind: VarKind::Continuous { lo: 0.5, hi: 6.0, log_scale: false },
                    unit: "-".into(),
                    initial: Some(2.5),
                },
                DesignVar {
                    param: "zi".into(),
                    kind: VarKind::Continuous { lo: -3.0, hi: 3.0, log_scale: false },
                    unit: "-".into(),
                    initial: Some(1.2),
                },
                DesignVar {
                    param: "q0".into(),
                    kind: VarKind::Continuous { lo: 2e-4, hi: 3e-3, log_scale: false },
                    unit: "m³/s".into(),
                    initial: Some(1e-3),
                },
            ],
            objectives: vec![Objective {
                name: "spl_target".into(),
                expr: "spectrum_at(\"Wbm.SPL at (0.2, 0.5, 0)\", 350.0)".into(),
                goal: OptGoal::Minimize,
                weight: 1.0,
                unit: String::new(),
            }],
            constraints: vec![Constraint {
                name: "spl_m2".into(),
                expr: "spectrum_at(\"Wbm.SPL at (-0.4, 0.7, 0)\", 400.0)".into(),
                op: CmpOp::Le,
                limit: 120.0,
                tol: 0.0,
            }],
            settings: OptSettings::default(),
        };
        let codec = DomainCodec::new(setup.vars.clone()).unwrap();
        let ev = try_prepare_adjoint(&proj, &setup, &codec, false).expect("WBM eligible");
        assert_eq!(ev.domain(), TierADomain::WbmAcoustic);
        check_grad_vs_fd(&ev, &[0.45, 0.4, 0.65, 0.5], 1e-6, 1e-5, "WbmAcoustic");
    }

    #[test]
    fn run_optimization_dispatches_adjoint_and_fd_fallback() {
        let mut proj = Project::default();
        proj.study.kind = StudyKind::Static;
        proj.components = vec![
            comp(1, "th_temperature", "Tamb", vec![("T", Value::Num(300.0))]),
            comp(
                2,
                "th_conduction",
                "Cond",
                vec![("mode", Value::Choice("Thermal conductance".into())), ("g", Value::Param("g0".into()))],
            ),
            comp(
                3,
                "th_mass",
                "Chip",
                vec![("m", Value::Num(0.1)), ("cp", Value::Num(500.0)), ("T0", Value::Num(300.0))],
            ),
            comp(4, "th_heat_source", "Heat", vec![("P", Value::Num(20.0))]),
        ];
        proj.connections = vec![conn(1, "node", 2, "a"), conn(2, "b", 3, "node"), conn(4, "node", 3, "node")];
        proj.cases.cases = vec![Case { name: "Base".into(), active: true }];
        proj.cases.params =
            vec![CaseParam { name: "g0".into(), unit: "W/K".into(), description: "".into(), values: vec![1.0] }];

        let base_setup = OptSetup {
            vars: vec![DesignVar {
                param: "g0".into(),
                kind: VarKind::Continuous { lo: 0.2, hi: 5.0, log_scale: true },
                unit: "W/K".into(),
                initial: Some(1.0),
            }],
            objectives: vec![Objective {
                name: "chip_err".into(),
                expr: "pow(final(\"Chip.temperature\") - 310.0, 2)".into(),
                goal: OptGoal::Minimize,
                weight: 1.0,
                unit: String::new(),
            }],
            constraints: vec![],
            settings: OptSettings {
                method: OptMethod::LbfgsB,
                max_evals: 40,
                seed: 1,
                use_gradients: GradMode::Auto,
                ..OptSettings::default()
            },
        };
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let mut p_adj = proj.clone();
        p_adj.opt = Some(base_setup.clone());
        let r_adj = crate::opt::run_optimization(&p_adj, &cancel, None).expect("adjoint opt");
        assert!(r_adj.method_used.starts_with("LbfgsB (Adjoint: Thermal)"), "method_used={}", r_adj.method_used);
        let bi = r_adj.best_index.expect("best_index");
        assert!((r_adj.candidates[bi].params[0] - 2.0).abs() < 1e-2, "g0={}", r_adj.candidates[bi].params[0]);

        let mut fd_setup = base_setup.clone();
        fd_setup.settings.use_gradients = GradMode::Off;
        let mut p_fd = proj.clone();
        p_fd.opt = Some(fd_setup);
        let r_fd = crate::opt::run_optimization(&p_fd, &cancel, None).expect("fd opt");
        assert_eq!(r_fd.method_used, "LbfgsB (FD)");
        let bi_fd = r_fd.best_index.expect("best_index fd");
        assert!((r_fd.candidates[bi_fd].params[0] - 2.0).abs() < 1e-2);

        // Non-differentiable KPI (`floor`) should cleanly fall back to centered FD under GradMode::Auto
        let mut nondiff_setup = base_setup;
        nondiff_setup.objectives[0].expr = "pow(floor(final(\"Chip.temperature\")) - 310.0, 2)".into();
        let mut p_nondiff = proj.clone();
        p_nondiff.opt = Some(nondiff_setup);
        let r_nondiff = crate::opt::run_optimization(&p_nondiff, &cancel, None).expect("nondiff opt");
        assert_eq!(r_nondiff.method_used, "LbfgsB (FD)");
    }
}

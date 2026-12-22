//! Fast post-run physics conservation and numerical integrity audit.
//!
//! Runs automatically after every non-errored case (typically < 1 ms) and checks:
//! 1. **Numerical integrity**: finite samples (no NaN/Inf), no extreme blow-up ($|v| \le 10^{15}$),
//!    and no solver non-convergence / constraint-drift warnings in the run log.
//! 2. **Thermodynamic & state bounds**: absolute temperatures $T > 0\text{ K}$, absolute pressures
//!    $P \ge 0\text{ Pa}$, battery state of charge $\text{SOC} \in [-0.05, 1.05]$, and plausible
//!    efficiency / COP values (for a dynamic refrigerant loop the run's mean COP, not the instantaneous one).
//! 3. **Static mechanical equilibrium** (`StudyKind::Static`):
//!    $$r_F = \frac{\|\sum \mathbf{F}_{\text{applied}} + \sum \mathbf{F}_{\text{reaction}}\|}{\max(\|\sum \mathbf{F}_{\text{applied}}\|, \|\sum \mathbf{F}_{\text{reaction}}\|, 1\text{ N})} < 10^{-2}$$
//! 4. **Thermal steady-state energy balance** (`StudyKind::Static`):
//!    $$r_{\text{th}} = \frac{|\sum P_{\text{in}} - \sum P_{\text{out}}|}{\max(|\sum P_{\text{in}}|, |\sum P_{\text{out}}|, 10^{-6}\text{ W})} < 2\%$$
//! 5. **Refrigeration first-law balance** of the vapor-compression loops, with the gas power
//!    $W_{\text{comp}} = \sum (1 - f_{\text{loss}}) P_{\text{shaft}}$ (shell heat loss excluded):
//!    $$r_{\text{ref}} = \frac{|Q_{\text{cond}} - (Q_{\text{evap}} + W_{\text{comp}})|}{\max(|Q_{\text{cond}}|, 1\text{ W})} < 5\%$$
//!    at the last frame for static / quasi-steady loops (and for the energies integrated over a Transient
//!    run), for the integrated energies only for dynamic loops, which store refrigerant energy.
//! 6. **Power-cycle first-law balance** of the Rankine / organic Rankine loops (feed pump and turbine):
//!    $Q_{\text{boiler}} + P_{\text{pump}} = Q_{\text{cond}} + P_{\text{turbine}}$ within 2 % at the last frame.

use crate::model::{Component, Project, StudyKind, Value};
use crate::run::CaseResult;
use std::collections::HashMap;

/// Outcome of an audit check or overall case audit (ordered by severity: `Pass < Warn < Fail`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum AuditStatus {
    #[default]
    Pass,
    Warn,
    Fail,
}

impl AuditStatus {
    /// Short uppercase status label (`"PASS"`, `"WARN"`, `"FAIL"`).
    pub fn label(self) -> &'static str {
        match self {
            AuditStatus::Pass => "PASS",
            AuditStatus::Warn => "WARN",
            AuditStatus::Fail => "FAIL",
        }
    }
}

/// One individual conservation, bound, or numerical-integrity check.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AuditCheck {
    pub category: String,
    pub name: String,
    pub status: AuditStatus,
    pub detail: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual: Option<f64>,
}

/// Complete post-run physics audit for one [`CaseResult`].
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PhysicsAudit {
    pub status: AuditStatus,
    pub checks: Vec<AuditCheck>,
    pub summary: String,
}

/// Runs all fast post-run physics checks on a completed, non-errored [`CaseResult`].
pub fn audit_case(project: &Project, res: &CaseResult) -> PhysicsAudit {
    let mut checks = Vec::with_capacity(5);
    let comp_by_name: HashMap<&str, &Component> = project.components.iter().map(|c| (c.name.as_str(), c)).collect();

    checks.push(check_numerical_integrity(res));
    if let Some(c) = check_state_bounds(res, &comp_by_name) {
        checks.push(c);
    }
    if let Some(c) = check_static_mechanical_equilibrium(project, res, &comp_by_name) {
        checks.push(c);
    }
    if let Some(c) = check_thermal_steady_balance(project, res, &comp_by_name) {
        checks.push(c);
    }
    if let Some(c) = check_refrigeration_first_law(project, res, &comp_by_name) {
        checks.push(c);
    }
    if let Some(c) = check_power_cycle_first_law(project, res, &comp_by_name) {
        checks.push(c);
    }

    let status = checks.iter().map(|c| c.status).max().unwrap_or(AuditStatus::Pass);
    let n_checks = checks.len();
    let n_warn = checks.iter().filter(|c| c.status == AuditStatus::Warn).count();
    let n_fail = checks.iter().filter(|c| c.status == AuditStatus::Fail).count();
    let summary = match status {
        AuditStatus::Pass => format!("PASS ({n_checks} checks)"),
        AuditStatus::Warn => {
            let first = checks
                .iter()
                .find(|c| c.status == AuditStatus::Warn)
                .map(|c| format!("{}: {}", c.name, c.detail))
                .unwrap_or_default();
            format!("WARN ({n_warn} warning(s) across {n_checks} checks; {first})")
        }
        AuditStatus::Fail => {
            let first = checks
                .iter()
                .find(|c| c.status == AuditStatus::Fail)
                .map(|c| format!("{}: {}", c.name, c.detail))
                .unwrap_or_default();
            format!("FAIL ({n_fail} failed, {n_warn} warning(s) across {n_checks} checks; {first})")
        }
    };

    PhysicsAudit { status, checks, summary }
}

/// Extreme sample magnitude threshold above which output samples indicate numerical blow-up.
const BLOWUP_LIMIT: f64 = 1e15;

fn check_numerical_integrity(res: &CaseResult) -> AuditCheck {
    let mut non_finite = 0usize;
    let mut first_non_finite = String::new();
    let mut blowups = 0usize;
    let mut max_abs = 0.0f64;
    let mut first_blowup = String::new();

    for &t in &res.time {
        if !t.is_finite() {
            non_finite += 1;
            if first_non_finite.is_empty() {
                first_non_finite = "time".into();
            }
        }
    }
    for (ch, series) in res.channels.iter().zip(&res.data) {
        for &v in series {
            if !v.is_finite() {
                non_finite += 1;
                if first_non_finite.is_empty() {
                    first_non_finite = format!("{} | {}", ch.comp, ch.name);
                }
            } else {
                let av = v.abs();
                if av > BLOWUP_LIMIT {
                    blowups += 1;
                    if av > max_abs {
                        max_abs = av;
                        first_blowup = format!("{} | {}", ch.comp, ch.name);
                    }
                }
            }
        }
    }
    for (comp, name, val, _) in &res.metrics {
        if !val.is_finite() {
            non_finite += 1;
            if first_non_finite.is_empty() {
                first_non_finite = format!("metric {comp} | {name}");
            }
        }
    }

    let mut conv_warns = 0usize;
    let mut first_warn = String::new();
    for line in &res.log {
        let body = line.split_once("] ").map(|(_, b)| b).unwrap_or(line.as_str());
        let lo = body.to_lowercase();
        if lo.starts_with("physics audit:") {
            continue;
        }
        if lo.contains("without converging")
            || lo.contains("did not converge")
            || lo.contains("failed to converge")
            || lo.contains("constraint drift")
        {
            conv_warns += 1;
            if first_warn.is_empty() {
                first_warn = body.chars().take(120).collect();
            }
        }
    }

    if non_finite > 0 {
        AuditCheck {
            category: "Numerical".into(),
            name: "Numerical integrity".into(),
            status: AuditStatus::Fail,
            detail: format!("{non_finite} non-finite (NaN/Inf) value(s), first in '{first_non_finite}'"),
            residual: None,
        }
    } else if blowups > 0 {
        AuditCheck {
            category: "Numerical".into(),
            name: "Numerical integrity".into(),
            status: AuditStatus::Fail,
            detail: format!("{blowups} sample(s) exceeded |v| > 1e15 (peak {max_abs:.2e} in '{first_blowup}')"),
            residual: Some(max_abs),
        }
    } else if conv_warns > 0 {
        AuditCheck {
            category: "Numerical".into(),
            name: "Numerical integrity".into(),
            status: AuditStatus::Warn,
            detail: format!("{conv_warns} solver convergence/drift warning(s): {first_warn}"),
            residual: None,
        }
    } else {
        AuditCheck {
            category: "Numerical".into(),
            name: "Numerical integrity".into(),
            status: AuditStatus::Pass,
            detail: format!(
                "all {} channels finite and bounded (|v| <= 1e15); no solver convergence warnings",
                res.channels.len()
            ),
            residual: None,
        }
    }
}

/// Semantic physical role of a result channel or metric for post-run conservation and bound audits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ChannelRole {
    /// Absolute thermodynamic temperature in Kelvin ($T > 0\text{ K}$).
    Temperature,
    /// Absolute thermodynamic pressure in Pa or bar ($P \ge 0$).
    AbsPressure,
    /// Gauge, differential, acoustic, applied-traction, or CFD surface/wall pressure (signed).
    GaugePressure,
    /// Thermal or shaft/electrical power entering a thermal/refrigeration subsystem [W].
    PowerIn,
    /// Thermal or rejected power leaving a thermal/refrigeration subsystem [W].
    PowerOut,
    /// Battery or storage state of charge (`-` in $[0, 1]$ or `%` in $[0, 100]$).
    Soc,
    /// Energy conversion efficiency (`-` in $[0, 1]$ or `%` in $[0, 100]$), excluding non-energy ratios.
    Efficiency,
    /// Coefficient of performance (refrigeration / heat pump / thermoelectric module).
    Cop,
    /// Mass flow rate [kg/s or g/s].
    MassFlow,
    /// Any other physical or diagnostic quantity.
    Other,
}

/// Classifies a result channel or scalar metric `(comp, name, unit)` into a typed [`ChannelRole`].
///
/// Centralizes channel-name and unit heuristics for [`audit_case`]:
/// - Absolute Kelvin temperatures (`unit == "K"`) exclude differential quantities
///   (`superheat`, `subcool`, `delta`, `diff`, `rise`, `drop`, `margin`, `error`, `Δ`).
/// - Pressures (`unit` in `Pa` / `bar`, name containing `"pressure"`) distinguish gauge /
///   differential / acoustic / CFD `"surface pressure"` / `"wall pressure"` / `"applied ..."`
///   channels ([`ChannelRole::GaugePressure`]) from non-negative absolute thermodynamic states
///   ([`ChannelRole::AbsPressure`]).
/// - Energy efficiencies exclude non-energy ratios that may physically exceed 1.0
///   (`radiation efficiency`, `volumetric efficiency`, `stroke efficiency`, `inefficiency`).
pub fn classify_channel(comp: &str, name: &str, unit: &str) -> ChannelRole {
    let _ = comp;
    let lo = name.to_lowercase();

    if unit == "K" {
        let is_delta = lo.contains("superheat")
            || lo.contains("subcool")
            || lo.contains("delta")
            || lo.contains("diff")
            || lo.contains("rise")
            || lo.contains("drop")
            || lo.contains("margin")
            || lo.contains("error")
            || lo.contains('Δ');
        if !is_delta {
            return ChannelRole::Temperature;
        }
    }

    if (unit == "Pa" || unit == "bar") && lo.contains("pressure") {
        // Traction of a pressure load (negative: a pull), acoustic/differential pressures,
        // CFD/FVM surface/wall gauge pressures, and continuum solid mean pressure
        // (p = -tr(sigma)/3, negative in tension) are signed rather than absolute states.
        let is_signed = lo.starts_with("applied")
            || lo.contains("sound")
            || lo.contains("acoustic")
            || lo.contains("drop")
            || lo.contains("delta")
            || lo.contains("gauge")
            || lo.contains("surface pressure")
            || lo.contains("wall pressure")
            || lo.contains("mean_pressure")
            || lo.contains("diff")
            || lo.contains("error")
            || lo.contains('Δ');
        return if is_signed { ChannelRole::GaugePressure } else { ChannelRole::AbsPressure };
    }

    if lo.contains("state of charge") || lo == "soc" {
        return ChannelRole::Soc;
    }

    if (unit == "-" || unit == "%" || unit.is_empty())
        && !(lo.contains("inefficiency")
            || lo.contains("radiation efficiency")
            || lo.contains("volumetric efficiency")
            || lo.contains("stroke efficiency"))
        && (lo.contains("efficiency") || lo.contains("eff_pct"))
    {
        return ChannelRole::Efficiency;
    }

    if name.starts_with("COP") || name.contains("COP ") {
        return ChannelRole::Cop;
    }

    if unit == "W" {
        if matches!(name, "heat flow out" | "heat rejected") || lo.contains("power out") {
            return ChannelRole::PowerOut;
        }
        if matches!(name, "heat flow" | "heat absorbed" | "shaft power" | "power input (shaft)" | "electrical power")
            || lo.contains("power in")
        {
            return ChannelRole::PowerIn;
        }
    }

    if unit == "kg/s" || unit == "g/s" || lo.contains("mass flow") {
        return ChannelRole::MassFlow;
    }

    ChannelRole::Other
}

/// Whether a COP channel/metric belongs to a thermoelectric (Peltier) module, where
/// $Q_c = \alpha I T_c - \frac{1}{2} I^2 R - K \Delta T$ legitimately becomes negative
/// under Joule-dominated overdrive ($I > I_{\max}$) or reversed current (heating mode),
/// yielding finite negative cooling COP ($Q_c / P_{\text{el}} < 0$).
fn is_thermoelectric_cop(comp: &str, name: &str, comp_by_name: &HashMap<&str, &Component>) -> bool {
    if let Some(c) = comp_by_name.get(comp) {
        return c.kind == "el_peltier";
    }
    let lo = comp.to_lowercase();
    name == "COP" && (lo.contains("tec") || lo.contains("peltier"))
}

fn check_state_bounds(res: &CaseResult, comp_by_name: &HashMap<&str, &Component>) -> Option<AuditCheck> {
    let mut inspected = 0usize;
    let mut worst = AuditStatus::Pass;
    let mut problems: Vec<String> = Vec::new();

    let mut flag = |st: AuditStatus, msg: String| {
        if st > worst {
            worst = st;
        }
        if problems.len() < 3 {
            problems.push(msg);
        }
    };

    for (ch, series) in res.channels.iter().zip(&res.data) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        let mut any = false;
        for &v in series {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
                any = true;
            }
        }
        if !any {
            continue;
        }

        match classify_channel(&ch.comp, &ch.name, &ch.unit) {
            ChannelRole::Temperature => {
                inspected += 1;
                if lo <= 0.0 {
                    flag(AuditStatus::Fail, format!("{} | {} reached {:.3} K (<= 0 K)", ch.comp, ch.name, lo));
                }
            }
            ChannelRole::AbsPressure => {
                inspected += 1;
                if lo < 0.0 {
                    flag(AuditStatus::Fail, format!("{} | {} reached {:.3e} {} (< 0)", ch.comp, ch.name, lo, ch.unit));
                }
            }
            ChannelRole::Soc => {
                inspected += 1;
                let scale = if ch.unit == "%" { 0.01 } else { 1.0 };
                let (s_lo, s_hi) = (lo * scale, hi * scale);
                if s_lo < -0.5 || s_hi > 1.5 {
                    flag(
                        AuditStatus::Fail,
                        format!("{} | {} out of bounds [{:.3}, {:.3}]", ch.comp, ch.name, s_lo, s_hi),
                    );
                } else if s_lo < -0.05 || s_hi > 1.05 {
                    flag(
                        AuditStatus::Warn,
                        format!("{} | {} outside [-0.05, 1.05] (range [{:.3}, {:.3}])", ch.comp, ch.name, s_lo, s_hi),
                    );
                }
            }
            ChannelRole::Efficiency => {
                inspected += 1;
                let scale = if ch.unit == "%" { 0.01 } else { 1.0 };
                let (e_lo, e_hi) = (lo * scale, hi * scale);
                if e_lo < -0.05 || e_hi > 1.0 + 1e-3 {
                    flag(AuditStatus::Fail, format!("{} | {} unphysical [{:.4}, {:.4}]", ch.comp, ch.name, e_lo, e_hi));
                } else if e_lo < -1e-3 || e_hi > 1.0 + 1e-6 {
                    flag(
                        AuditStatus::Warn,
                        format!("{} | {} outside [0, 1] (range [{:.6}, {:.6}])", ch.comp, ch.name, e_lo, e_hi),
                    );
                }
            }
            ChannelRole::Cop => {
                // the COP channels of a dynamic refrigerant loop are instantaneous ratios Q/P whose heat flows include
                // the change of the refrigerant stored in the cells: unbounded right after a compressor start, when
                // the power is still small while the stored refrigerant boils off or condenses; its run's energy
                // ratio (metric 'mean COP …', checked below) is the bounded one
                if is_dynamic_loop(res, &ch.comp) {
                    continue;
                }
                inspected += 1;
                if is_thermoelectric_cop(&ch.comp, &ch.name, comp_by_name) {
                    if lo < -50.0 || hi > 100.0 {
                        flag(AuditStatus::Fail, format!("{} | {} unphysical [{:.2}, {:.2}]", ch.comp, ch.name, lo, hi));
                    } else if lo < -5.0 || hi > 30.0 {
                        flag(
                            AuditStatus::Warn,
                            format!("{} | {} outside [-5, 30] (range [{:.2}, {:.2}])", ch.comp, ch.name, lo, hi),
                        );
                    }
                } else if lo < -1e-3 || hi > 100.0 {
                    flag(AuditStatus::Fail, format!("{} | {} unphysical [{:.2}, {:.2}]", ch.comp, ch.name, lo, hi));
                } else if lo < 0.0 || hi > 30.0 {
                    flag(
                        AuditStatus::Warn,
                        format!("{} | {} outside [0, 30] (range [{:.2}, {:.2}])", ch.comp, ch.name, lo, hi),
                    );
                }
            }
            ChannelRole::GaugePressure
            | ChannelRole::PowerIn
            | ChannelRole::PowerOut
            | ChannelRole::MassFlow
            | ChannelRole::Other => {}
        }
    }

    for (comp, name, val, unit) in &res.metrics {
        if !val.is_finite() {
            continue;
        }
        match classify_channel(comp, name, unit) {
            ChannelRole::Efficiency => {
                inspected += 1;
                let e = if unit == "%" { *val * 0.01 } else { *val };
                if e < -0.05 || e > 1.0 + 1e-3 {
                    flag(AuditStatus::Fail, format!("metric {comp} | {name} = {e:.4} unphysical"));
                } else if e < -1e-3 || e > 1.0 + 1e-6 {
                    flag(AuditStatus::Warn, format!("metric {comp} | {name} = {e:.6} outside [0, 1]"));
                }
            }
            ChannelRole::Cop => {
                inspected += 1;
                if is_thermoelectric_cop(comp, name, comp_by_name) {
                    if *val < -50.0 || *val > 100.0 {
                        flag(AuditStatus::Fail, format!("metric {comp} | {name} = {val:.2} unphysical"));
                    } else if *val < -5.0 || *val > 30.0 {
                        flag(AuditStatus::Warn, format!("metric {comp} | {name} = {val:.2} outside [-5, 30]"));
                    }
                } else if *val < -1e-3 || *val > 100.0 {
                    flag(AuditStatus::Fail, format!("metric {comp} | {name} = {val:.2} unphysical"));
                } else if *val < 0.0 || *val > 30.0 {
                    flag(AuditStatus::Warn, format!("metric {comp} | {name} = {val:.2} outside [0, 30]"));
                }
            }
            _ => {}
        }
    }

    if inspected == 0 {
        return None;
    }

    let detail = if problems.is_empty() {
        format!("{inspected} thermodynamic / state bound series within physical limits")
    } else {
        problems.join("; ")
    };

    Some(AuditCheck {
        category: "Bounds".into(),
        name: "Thermodynamic & state bounds".into(),
        status: worst,
        detail,
        residual: None,
    })
}

fn last_finite(res: &CaseResult, idx: usize) -> Option<f64> {
    res.data.get(idx).and_then(|s| s.last()).copied().filter(|v| v.is_finite())
}

fn comp_choice<'a>(c: &'a Component, key: &str) -> &'a str {
    match c.params.get(key) {
        Some(Value::Choice(s)) => s.as_str(),
        _ => "",
    }
}

fn comp_bool(c: &Component, key: &str) -> bool {
    matches!(c.params.get(key), Some(Value::Bool(true)))
}

/// Vector attribute of `c` for case `case`, as the assembly reads it: a literal vector, a scalar, or
/// three `;`-separated expressions over case parameters. `None` when it cannot be evaluated.
fn comp_vec3_resolved(project: &Project, case: usize, c: &Component, key: &str, default: [f64; 3]) -> Option<[f64; 3]> {
    match c.params.get(key) {
        None => Some(default),
        Some(Value::Vec3(v)) => Some(*v),
        Some(Value::Num(v)) => Some([*v; 3]),
        Some(Value::Param(text)) => {
            let part: Vec<&str> = text.split(';').collect();
            if part.len() != 3 {
                return None;
            }
            let unit = crate::model::attr_unit(&c.kind, key);
            let mut v = [0.0; 3];
            for (k, t) in part.iter().enumerate() {
                v[k] = project.cases.eval_attr(t, case, &unit).ok()?;
            }
            Some(v)
        }
        _ => None,
    }
}

fn comp_num(c: &Component, key: &str) -> Option<f64> {
    match c.params.get(key) {
        Some(Value::Num(v)) if v.is_finite() => Some(*v),
        Some(Value::Int(i)) => Some(*i as f64),
        _ => None,
    }
}

fn check_static_mechanical_equilibrium(
    project: &Project,
    res: &CaseResult,
    comp_by_name: &HashMap<&str, &Component>,
) -> Option<AuditCheck> {
    if res.kind != StudyKind::Static {
        return None;
    }

    let mut f_react = [0.0f64; 3];
    let mut has_react = false;
    let mut f_app = [0.0f64; 3];
    let mut has_app = false;

    // Collect component-wise applied force channels first to avoid double-counting scalar + x/y/z channels.
    let mut app_xyz: HashMap<&str, ([f64; 3], [bool; 3])> = HashMap::new();
    let mut app_mag: HashMap<&str, f64> = HashMap::new();

    for (i, ch) in res.channels.iter().enumerate() {
        let Some(v) = last_finite(res, i) else { continue };
        let kind = comp_by_name.get(ch.comp.as_str()).map(|c| c.kind.as_str());
        let is_support = kind.is_none_or(|k| k == "fixed_support");
        if is_support && ch.unit == "N" {
            match ch.name.as_str() {
                "reaction Fx" => {
                    f_react[0] += v;
                    has_react = true;
                }
                "reaction Fy" => {
                    f_react[1] += v;
                    has_react = true;
                }
                "reaction Fz" => {
                    f_react[2] += v;
                    has_react = true;
                }
                _ => {}
            }
        }
        let is_force = kind.is_none_or(|k| k == "force");
        if is_force && ch.unit == "N" {
            if let Some(comp) = comp_by_name.get(ch.comp.as_str())
                && (comp_choice(comp, "type") == "Moment" || comp_bool(comp, "local"))
            {
                continue;
            }
            // a force applied 'Per node' on a node set reports the load of one node: the total
            // depends on the node count, which the results do not carry, so skip the check
            if let Some(comp) = comp_by_name.get(ch.comp.as_str())
                && comp_choice(comp, "distribute").starts_with("Per")
            {
                return None;
            }
            match ch.name.as_str() {
                "applied force x" => {
                    let e = app_xyz.entry(ch.comp.as_str()).or_insert(([0.0; 3], [false; 3]));
                    e.0[0] = v;
                    e.1[0] = true;
                }
                "applied force y" => {
                    let e = app_xyz.entry(ch.comp.as_str()).or_insert(([0.0; 3], [false; 3]));
                    e.0[1] = v;
                    e.1[1] = true;
                }
                "applied force z" => {
                    let e = app_xyz.entry(ch.comp.as_str()).or_insert(([0.0; 3], [false; 3]));
                    e.0[2] = v;
                    e.1[2] = true;
                }
                "applied force" => {
                    app_mag.insert(ch.comp.as_str(), v);
                }
                _ => {}
            }
        }
    }

    for (&cname, (vec, seen)) in &app_xyz {
        if seen.iter().any(|&s| s) {
            for k in 0..3 {
                f_app[k] += vec[k];
            }
            has_app = true;
            app_mag.remove(cname);
        }
    }
    for (cname, mag) in app_mag {
        // a direction that cannot be evaluated makes the applied-force vector unknown: skip the check
        let dir = match comp_by_name.get(cname) {
            Some(c) => comp_vec3_resolved(project, res.case, c, "dir", [0.0, 0.0, 1.0])?,
            None => [0.0, 0.0, 1.0],
        };
        let dn = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        if dn > 1e-12 {
            for k in 0..3 {
                f_app[k] += mag * dir[k] / dn;
            }
            has_app = true;
        }
    }

    if !has_app || !has_react {
        return None;
    }

    let g = project.study.gravity;
    let g_mag = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
    let has_other_load_or_support = project.components.iter().any(|c| {
        matches!(
            c.kind.as_str(),
            "pressure" | "prescribed_motion" | "spring" | "damper" | "actuator" | "bushing" | "floor"
        ) || (c.kind == "body" && comp_bool(c, "fixed"))
            || c.kind.starts_with("joint_")
            || c.kind == "revolute"
            || c.kind == "prismatic"
            || c.kind == "spherical"
            || c.kind == "fixed_joint"
    });
    let has_unknown_mass = g_mag > 1e-12
        && project.components.iter().any(|c| {
            c.kind.starts_with("fe_")
                || (c.kind == "body"
                    && !comp_bool(c, "fixed")
                    && !matches!(comp_choice(c, "mass_mode"), "Given mass (scaled inertia)" | "Point mass"))
        });

    if g_mag > 1e-12 && !has_unknown_mass {
        for c in project.components.iter().filter(|c| c.kind == "body" && !comp_bool(c, "fixed")) {
            if let Some(m) = comp_num(c, "mass") {
                for k in 0..3 {
                    f_app[k] += m * g[k];
                }
            }
        }
    }

    // arc-length continuation: the reactions are those of the last converged point, where the applied loads and
    // gravity are scaled by the load factor (the applied-force channels show the nominal loads)
    if let Some(i) = res.channels.iter().position(|c| c.comp == "study" && c.name == "load factor")
        && let Some(lf) = last_finite(res, i)
    {
        for v in f_app.iter_mut() {
            *v *= lf;
        }
    }

    let sum = [f_app[0] + f_react[0], f_app[1] + f_react[1], f_app[2] + f_react[2]];
    let err_norm = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
    let app_norm = (f_app[0] * f_app[0] + f_app[1] * f_app[1] + f_app[2] * f_app[2]).sqrt();
    let react_norm = (f_react[0] * f_react[0] + f_react[1] * f_react[1] + f_react[2] * f_react[2]).sqrt();
    let denom = app_norm.max(react_norm).max(1.0);
    let rel = err_norm / denom;

    // If uncounted loads (e.g. gravity on FE meshes, pressure loads, grounded joints) exist and
    // the subset balance doesn't close, skip rather than issuing a false positive.
    if (has_other_load_or_support || has_unknown_mass) && rel >= 1e-2 {
        return None;
    }

    let status = if rel < 1e-2 {
        AuditStatus::Pass
    } else if rel < 5e-2 {
        AuditStatus::Warn
    } else {
        AuditStatus::Fail
    };

    Some(AuditCheck {
        category: "Mechanics".into(),
        name: "Static force equilibrium".into(),
        status,
        detail: format!("|ΣF_applied + ΣF_reaction| / max(|F|, 1) = {rel:.3e} (|ΔF| = {err_norm:.3e} N)"),
        residual: Some(rel),
    })
}

fn iface_connected(project: &Project, comp_id: u32, iface: &str) -> bool {
    project.connections.iter().any(|cn| {
        (cn.a.comp == comp_id && cn.a.interface == iface) || (cn.b.comp == comp_id && cn.b.interface == iface)
    })
}

fn check_thermal_steady_balance(
    project: &Project,
    res: &CaseResult,
    comp_by_name: &HashMap<&str, &Component>,
) -> Option<AuditCheck> {
    if res.kind != StudyKind::Static {
        return None;
    }

    let mut p_in = 0.0f64;
    let mut p_out = 0.0f64;
    let mut has_source = false;
    let mut has_sink = false;

    for (i, ch) in res.channels.iter().enumerate() {
        let Some(v) = last_finite(res, i) else { continue };
        if ch.unit != "W" {
            continue;
        }
        let Some(comp) = comp_by_name.get(ch.comp.as_str()) else { continue };
        match (comp.kind.as_str(), ch.name.as_str()) {
            ("th_source" | "th_reaction", "heat flow") => {
                p_in += v;
                has_source = true;
            }
            ("th_temperature", "heat flow out") => {
                p_out += v;
                has_sink = true;
            }
            ("th_convection", "heat flow") if !iface_connected(project, comp.id, "fluid") => {
                p_out += v;
                has_sink = true;
            }
            ("th_radiation", "heat flow") if !iface_connected(project, comp.id, "env") => {
                p_out += v;
                has_sink = true;
            }
            _ => {}
        }
    }

    if !has_source || !has_sink {
        return None;
    }

    // External heat injections/sinks outside lumped th_source / th_temperature (e.g. circuit
    // self-heating, FE surfaces, coolant enthalpy streams, gas/refrig/CFD couplings).
    let has_external_heat = project.components.iter().any(|c| {
        matches!(
            c.kind.as_str(),
            "th_flow"
                | "th_pump"
                | "fe_solid"
                | "heat_flux_bc"
                | "temperature_bc"
                | "convection_bc"
                | "radiation_bc"
                | "heat_source"
        ) || c.kind.starts_with("el_")
            || c.kind.starts_with("gas_")
            || c.kind.starts_with("ref_")
            || c.kind.starts_with("cfd_")
    });

    let denom = p_in.abs().max(p_out.abs()).max(1e-6);
    let rel = (p_in - p_out).abs() / denom;

    if has_external_heat && rel >= 0.02 {
        return None;
    }

    let status = if rel < 0.02 {
        AuditStatus::Pass
    } else if rel < 0.10 {
        AuditStatus::Warn
    } else {
        AuditStatus::Fail
    };

    Some(AuditCheck {
        category: "Thermal".into(),
        name: "Steady-state thermal energy balance".into(),
        status,
        detail: format!(
            "ΣP_in = {} W, ΣP_out = {} W (rel imbalance {:.2}%)",
            crate::model::fmt_num(p_in),
            crate::model::fmt_num(p_out),
            rel * 100.0
        ),
        residual: Some(rel),
    })
}

/// Numeric attribute of a component for `case`: its value, the evaluated case expression, or `default` when
/// unset (None for an expression that does not evaluate).
fn comp_num_case(project: &Project, case: usize, c: &Component, key: &str, default: f64) -> Option<f64> {
    match c.params.get(key) {
        None => Some(default),
        Some(Value::Num(v)) if v.is_finite() => Some(*v),
        Some(Value::Int(i)) => Some(*i as f64),
        Some(Value::Param(text)) => project.cases.eval_attr(text, case, &crate::model::attr_unit(&c.kind, key)).ok(),
        _ => None,
    }
}

/// Whether the refrigerant loop of compressor `comp` is the dynamic (storage) model: it publishes the
/// conserved refrigerant charge.
fn is_dynamic_loop(res: &CaseResult, comp: &str) -> bool {
    res.kind == StudyKind::Transient && res.channels.iter().any(|c| c.comp == comp && c.name == "refrigerant charge")
}

/// First law of the vapor-compression loops: Q_cond = Q_evap + Σ (1 − f_loss)·P_shaft, the shaft power less
/// the shell heat loss of each compressor (the part of the power its shell rejects to the surroundings
/// instead of the gas).
///
/// * Static and quasi-steady loops store nothing: the balance holds at every output frame. It is checked at
///   the last frame and, in a Transient study, also for the energies integrated over the run.
/// * Dynamic loops store refrigerant mass and energy (and wall heat) in their cells: the instantaneous heat
///   flows differ from the power by the rate of change of that storage, by far the largest right after a
///   compressor start or stop (pump-down, pressure equalization, liquid migration), so a frame says
///   nothing about conservation. Their balance is checked for the energies integrated over the whole run,
///   ∫Q_cond dt = ∫Q_evap dt + ∫(1 − f_loss)·P_shaft dt − ΔE_stored, where the change of the stored energy
///   between the first and the last frame is small against the energy exchanged over a run of several
///   cycles (it can only warn).
fn check_refrigeration_first_law(
    project: &Project,
    res: &CaseResult,
    comp_by_name: &HashMap<&str, &Component>,
) -> Option<AuditCheck> {
    // (series, sign / factor) of the condensers (+), the evaporators (−) and the compressors' gas power (−)
    let mut terms: Vec<(usize, f64)> = Vec::new();
    let mut cond: Vec<usize> = Vec::new();
    let mut has_evap = false;
    let mut has_comp = false;
    let mut dynamic = false;
    let mut shaft_comps: Vec<&str> = Vec::new();
    for ch in &res.channels {
        let kind = comp_by_name.get(ch.comp.as_str()).map(|c| c.kind.as_str());
        if matches!(kind, Some("ref_compressor") | None) && ch.name == "shaft power" && ch.unit == "W" {
            shaft_comps.push(ch.comp.as_str());
        }
    }
    for (i, ch) in res.channels.iter().enumerate() {
        if ch.unit != "W" {
            continue;
        }
        let comp = comp_by_name.get(ch.comp.as_str()).copied();
        let kind = comp.map(|c| c.kind.as_str());
        match (kind, ch.name.as_str()) {
            (Some("ref_condenser") | None, "heat rejected") => {
                terms.push((i, 1.0));
                cond.push(i);
            }
            (Some("ref_evaporator") | None, "heat absorbed") => {
                terms.push((i, -1.0));
                has_evap = true;
            }
            (Some("ref_compressor") | None, "shaft power")
            | (Some("ref_compressor"), "power input (shaft)" | "electrical power") => {
                // the shaft power when published; else the shaft drive's input (equal to it) or the electrical
                // input times the motor efficiency
                let shaft = ch.name == "shaft power";
                if !shaft && shaft_comps.contains(&ch.comp.as_str()) {
                    continue;
                }
                let (f_loss, eta_m) = match comp {
                    Some(c) => (
                        comp_num_case(project, res.case, c, "f_loss", 0.0)?,
                        comp_num_case(project, res.case, c, "eta_motor", 0.85)?,
                    ),
                    None => (0.0, 1.0),
                };
                let to_shaft = if ch.name == "electrical power" { eta_m.clamp(0.05, 1.0) } else { 1.0 };
                terms.push((i, -(1.0 - f_loss.clamp(0.0, 0.9)) * to_shaft));
                has_comp = true;
                dynamic |= is_dynamic_loop(res, &ch.comp);
            }
            _ => {}
        }
    }
    if cond.is_empty() || !has_evap || !has_comp {
        return None;
    }
    let at = |k: usize| -> Option<(f64, f64, f64)> {
        let mut r = 0.0;
        let mut q = 0.0;
        let mut max_term = 0.0f64;
        for &(i, w) in &terms {
            let v = *res.data.get(i)?.get(k)?;
            if !v.is_finite() {
                return None;
            }
            let term = w * v;
            r += term;
            max_term = max_term.max(term.abs());
        }
        for &i in &cond {
            q += res.data[i][k];
        }
        Some((r, q, max_term))
    };
    let n = res.data.get(terms[0].0).map_or(0, |s| s.len());
    if n == 0 {
        return None;
    }

    // energies integrated over the run (trapezoidal rule on the output frames)
    let integrated = if res.kind == StudyKind::Transient && res.time.len() == n && n >= 2 {
        let (mut e_r, mut e_q) = (0.0f64, 0.0f64);
        let mut prev: Option<(f64, f64, f64)> = None;
        for k in 0..n {
            let Some((r, q, _)) = at(k) else {
                prev = None;
                continue;
            };
            let t = res.time[k];
            if let Some((t0, r0, q0)) = prev {
                e_r += 0.5 * (r + r0) * (t - t0);
                e_q += 0.5 * (q + q0) * (t - t0);
            }
            prev = Some((t, r, q));
        }
        let span = res.time[n - 1] - res.time[0];
        (span > 0.0).then(|| (e_r, e_q, e_r.abs() / e_q.abs().max(span)))
    } else {
        None
    };
    // the last frame (no storage: static and quasi-steady loops); normalize consistently with
    // `refrig::cycle::Cycle::energy_imbalance` so near-zero Q_cond from cancellation does not explode r / Q_cond
    let last = if dynamic {
        None
    } else {
        (0..n).rev().find_map(&at).map(|(r, q, max_term)| {
            let scale = q.abs().max((q - r).abs()).max(max_term).max(1.0);
            (r, q, r.abs() / scale)
        })
    };
    let (rel, detail) = match (last, integrated) {
        (_, Some((e_r, e_q, rel_e))) if dynamic => (
            rel_e,
            format!(
                "dynamic loop over the run: ∫Q_cond dt = {:.4} kWh vs ∫(Q_evap + (1 − f_loss)·P_shaft) dt = {:.4} kWh, the difference being the change of the stored refrigerant and wall energy (rel {:.2}%)",
                e_q / 3.6e6,
                (e_q - e_r) / 3.6e6,
                rel_e * 100.0
            ),
        ),
        (Some((r, q, rel_l)), Some((e_r, e_q, rel_e))) => (
            rel_l.max(rel_e),
            format!(
                "Q_cond = {q:.1} W vs Q_evap + (1 − f_loss)·P_shaft = {:.1} W at the end (rel {:.2}%); over the run {:.4} vs {:.4} kWh (rel {:.2}%)",
                q - r,
                rel_l * 100.0,
                e_q / 3.6e6,
                (e_q - e_r) / 3.6e6,
                rel_e * 100.0
            ),
        ),
        (Some((r, q, rel_l)), None) => (
            rel_l,
            format!(
                "Q_cond = {q:.1} W vs Q_evap + (1 − f_loss)·P_shaft = {:.1} W (rel imbalance {:.2}%)",
                q - r,
                rel_l * 100.0
            ),
        ),
        (None, _) => return None,
    };
    let status = if rel < 0.05 {
        AuditStatus::Pass
    } else if rel < 0.15 || dynamic {
        AuditStatus::Warn
    } else {
        AuditStatus::Fail
    };

    Some(AuditCheck {
        category: "Refrigeration".into(),
        name: "First-law cycle energy balance".into(),
        status,
        detail,
        residual: Some(rel),
    })
}

/// First law of the Rankine / organic Rankine loops (owned by a feed pump): Q_boiler + P_pump = Q_cond + P_turbine,
/// from the heat flows of the exchangers and the shaft powers of the pump and the turbine. The loops are quasi-steady
/// (no stored energy), so the balance holds at every output frame; it is checked at the last one. Only models whose
/// refrigerant loops are all power loops are checked: the channels do not say which loop an exchanger belongs to.
fn check_power_cycle_first_law(
    project: &Project,
    res: &CaseResult,
    comp_by_name: &HashMap<&str, &Component>,
) -> Option<AuditCheck> {
    let has = |k: &str| project.components.iter().any(|c| c.kind == k);
    if !has("ref_turbine") || has("ref_compressor") {
        return None;
    }
    let (mut q_in, mut q_out, mut p_pump, mut p_turb) = (0.0, 0.0, 0.0, 0.0);
    let (mut n_in, mut n_out, mut n_turb) = (0, 0, 0);
    for (i, ch) in res.channels.iter().enumerate() {
        if ch.unit != "W" {
            continue;
        }
        let Some(v) = res.data.get(i).and_then(|s| s.last()).copied() else { continue };
        if !v.is_finite() {
            return None;
        }
        match (comp_by_name.get(ch.comp.as_str()).map(|c| c.kind.as_str()), ch.name.as_str()) {
            (Some("ref_evaporator"), "heat absorbed") => {
                q_in += v;
                n_in += 1;
            }
            (Some("ref_condenser"), "heat rejected") => {
                q_out += v;
                n_out += 1;
            }
            (Some("ref_pump"), "shaft power") => p_pump += v,
            (Some("ref_turbine"), "shaft power") => {
                p_turb += v;
                n_turb += 1;
            }
            _ => {}
        }
    }
    if n_in == 0 || n_out == 0 || n_turb == 0 {
        return None;
    }
    let lhs = q_in + p_pump;
    let rhs = q_out + p_turb;
    let rel = (lhs - rhs).abs() / lhs.abs().max(rhs.abs()).max(1.0);
    let status = if rel < 0.02 {
        AuditStatus::Pass
    } else if rel < 0.10 {
        AuditStatus::Warn
    } else {
        AuditStatus::Fail
    };
    Some(AuditCheck {
        category: "Refrigeration".into(),
        name: "First-law power cycle energy balance".into(),
        status,
        detail: format!(
            "Q_boiler + P_pump = {lhs:.1} W vs Q_cond + P_turbine = {rhs:.1} W at the end (rel imbalance {:.2}%)",
            rel * 100.0
        ),
        residual: Some(rel),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Component, Project, StudyKind, Value};
    use crate::run::{ChannelMeta, empty_result};
    use std::collections::BTreeMap;

    fn make_comp(id: u32, kind: &str, name: &str, params: &[(&str, Value)]) -> Component {
        let mut map = BTreeMap::new();
        for (k, v) in params {
            map.insert((*k).to_string(), v.clone());
        }
        Component {
            id,
            kind: kind.into(),
            name: name.into(),
            pos: [0.0, 0.0],
            params: map,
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

    fn push_ch(res: &mut CaseResult, comp: &str, name: &str, unit: &str, vals: Vec<f64>) {
        res.channels.push(ChannelMeta { comp: comp.into(), name: name.into(), unit: unit.into() });
        res.data.push(vals);
    }

    #[test]
    fn audit_numerical_integrity_detects_nan_blowup_and_solver_warning() {
        let p = Project::default();
        let mut r = empty_result(&p, 0);
        r.time = vec![0.0, 1.0];
        push_ch(&mut r, "Body", "x", "m", vec![0.0, 1.5]);
        let ok = audit_case(&p, &r);
        assert_eq!(ok.status, AuditStatus::Pass);
        assert!(ok.summary.starts_with("PASS"));

        let mut r_nan = r.clone();
        r_nan.data[0][1] = f64::NAN;
        let a_nan = audit_case(&p, &r_nan);
        assert_eq!(a_nan.status, AuditStatus::Fail);
        assert!(a_nan.checks[0].detail.contains("non-finite"));

        let mut r_big = r.clone();
        r_big.data[0][1] = 2e16;
        let a_big = audit_case(&p, &r_big);
        assert_eq!(a_big.status, AuditStatus::Fail);
        assert!(a_big.checks[0].detail.contains("1e15"));

        let mut r_warn = r.clone();
        r_warn.log.push(
            "[12:00:00.000 +    0.10 s] warning: 3 Newton solve(s) reached the iteration limit without converging"
                .into(),
        );
        let a_warn = audit_case(&p, &r_warn);
        assert_eq!(a_warn.status, AuditStatus::Warn);
    }

    #[test]
    fn audit_thermodynamic_and_state_bounds() {
        let p = Project::default();
        let mut r = empty_result(&p, 0);
        r.time = vec![0.0, 1.0];
        push_ch(&mut r, "Mass", "temperature", "K", vec![300.0, 320.0]);
        push_ch(&mut r, "Vol", "pressure", "Pa", vec![1e5, 1.2e5]);
        push_ch(&mut r, "Batt", "state of charge", "%", vec![80.0, 50.0]);
        push_ch(&mut r, "Comp", "COP cooling", "-", vec![3.5, 3.8]);
        // Acoustic sound pressure and superheat margins may be <= 0 without triggering bounds failures.
        push_ch(&mut r, "Mic", "sound pressure", "Pa", vec![-0.2, 0.2]);
        push_ch(&mut r, "Evap", "outlet superheat", "K", vec![0.0, 5.0]);
        assert_eq!(audit_case(&p, &r).status, AuditStatus::Pass);

        let mut r_bad_t = r.clone();
        r_bad_t.data[0][1] = -5.0;
        assert_eq!(audit_case(&p, &r_bad_t).status, AuditStatus::Fail);

        let mut r_bad_p = r.clone();
        r_bad_p.data[1][1] = -10.0;
        assert_eq!(audit_case(&p, &r_bad_p).status, AuditStatus::Fail);

        let mut r_warn_soc = r.clone();
        r_warn_soc.data[2][1] = 110.0;
        assert_eq!(audit_case(&p, &r_warn_soc).status, AuditStatus::Warn);

        // Vapor-compression negative COP remains a failure, whereas Peltier TEC negative cooling
        // COP (Joule overdrive or reversed heating mode) is physically valid within [-5, 30].
        let mut r_bad_cop = r.clone();
        r_bad_cop.data[3][1] = -0.5;
        assert_eq!(audit_case(&p, &r_bad_cop).status, AuditStatus::Fail);

        let mut p_tec = Project::default();
        p_tec.components.push(make_comp(1, "el_peltier", "TEC", &[]));
        let mut r_tec = empty_result(&p_tec, 0);
        r_tec.time = vec![0.0, 1.0];
        push_ch(&mut r_tec, "TEC", "COP", "-", vec![-2.33, 0.75]);
        assert_eq!(audit_case(&p_tec, &r_tec).status, AuditStatus::Pass);
    }

    #[test]
    fn audit_energy_efficiency_bounds_and_non_energy_exclusions() {
        let p = Project::default();

        // Physical energy efficiency within [0, 1] passes (both dimensionless and % / eff_pct)
        let mut r_ok = empty_result(&p, 0);
        r_ok.time = vec![0.0, 1.0];
        push_ch(&mut r_ok, "Drive", "efficiency", "-", vec![0.0, 0.96]);
        push_ch(&mut r_ok, "Motor", "best_wltc_eff_pct", "%", vec![94.5, 95.2]);
        // Non-energy ratios may legitimately exceed 1.0 without warning or failing
        push_ch(&mut r_ok, "Plate", "radiation efficiency", "-", vec![0.5, 1.12]);
        push_ch(&mut r_ok, "Engine", "volumetric efficiency", "-", vec![0.9, 1.15]);
        push_ch(&mut r_ok, "Valve", "stroke efficiency", "-", vec![1.0, 1.20]);
        r_ok.metrics.push(("Drive".into(), "rated stack efficiency".into(), 0.999999, "-".into()));
        r_ok.metrics.push(("Motor".into(), "baseline_wltc_eff_pct".into(), 95.0, "%".into()));
        assert_eq!(audit_case(&p, &r_ok).status, AuditStatus::Pass);

        // Slight overshoot (1.0 + 1e-6 < e <= 1.0 + 1e-3) warns on both channels and metrics
        let mut r_warn_ch = r_ok.clone();
        r_warn_ch.data[0][1] = 1.0005;
        assert_eq!(audit_case(&p, &r_warn_ch).status, AuditStatus::Warn);

        let mut r_warn_metric = r_ok.clone();
        r_warn_metric.metrics[0].2 = 1.0005;
        assert_eq!(audit_case(&p, &r_warn_metric).status, AuditStatus::Warn);

        // > 100.1% (> 1.0 + 1e-3) fails on efficiency, eff_pct, and metrics
        let mut r_fail_ch = r_ok.clone();
        r_fail_ch.data[0][1] = 1.002;
        assert_eq!(audit_case(&p, &r_fail_ch).status, AuditStatus::Fail);

        let mut r_fail_pct = r_ok.clone();
        r_fail_pct.data[1][1] = 100.2;
        assert_eq!(audit_case(&p, &r_fail_pct).status, AuditStatus::Fail);

        let mut r_fail_metric = r_ok.clone();
        r_fail_metric.metrics[1].2 = 100.5;
        assert_eq!(audit_case(&p, &r_fail_metric).status, AuditStatus::Fail);

        // Negative efficiency < -0.05 fails, while [-0.05, -1e-3) warns
        let mut r_neg_warn = r_ok.clone();
        r_neg_warn.data[0][0] = -0.01;
        assert_eq!(audit_case(&p, &r_neg_warn).status, AuditStatus::Warn);

        let mut r_neg_fail = r_ok.clone();
        r_neg_fail.data[0][0] = -0.06;
        assert_eq!(audit_case(&p, &r_neg_fail).status, AuditStatus::Fail);
    }

    #[test]
    fn audit_static_mechanical_equilibrium() {
        let mut p = Project::default();
        p.study.kind = StudyKind::Static;
        p.study.gravity = [0.0, 0.0, 0.0];
        p.components.push(make_comp(1, "force", "Load", &[("dir", Value::Vec3([0.0, 0.0, -1.0]))]));
        p.components.push(make_comp(2, "fixed_support", "Clamp", &[]));

        let mut r = empty_result(&p, 0);
        r.time = vec![0.0, 1.0];
        push_ch(&mut r, "Load", "applied force", "N", vec![100.0, 100.0]);
        push_ch(&mut r, "Clamp", "reaction Fx", "N", vec![0.0, 0.0]);
        push_ch(&mut r, "Clamp", "reaction Fy", "N", vec![0.0, 0.0]);
        push_ch(&mut r, "Clamp", "reaction Fz", "N", vec![0.0, 100.0]);
        let ok = audit_case(&p, &r);
        assert_eq!(ok.status, AuditStatus::Pass);
        assert!(ok.checks.iter().any(|c| c.category == "Mechanics" && c.status == AuditStatus::Pass));

        let mut r_bad = r.clone();
        r_bad.data[3][1] = 80.0; // 20% imbalance
        let bad = audit_case(&p, &r_bad);
        assert_eq!(bad.status, AuditStatus::Fail);
    }

    #[test]
    fn audit_thermal_steady_state_energy_balance() {
        let mut p = Project::default();
        p.study.kind = StudyKind::Static;
        p.components.push(make_comp(1, "th_source", "Heater", &[]));
        p.components.push(make_comp(2, "th_temperature", "Sink", &[]));

        let mut r = empty_result(&p, 0);
        r.time = vec![0.0, 1.0];
        push_ch(&mut r, "Heater", "heat flow", "W", vec![50.0, 50.0]);
        push_ch(&mut r, "Sink", "heat flow out", "W", vec![0.0, 49.8]);
        let ok = audit_case(&p, &r);
        assert_eq!(ok.status, AuditStatus::Pass);
        assert!(ok.checks.iter().any(|c| c.category == "Thermal" && c.status == AuditStatus::Pass));

        let mut r_bad = r.clone();
        r_bad.data[1][1] = 35.0; // 30% imbalance
        let bad = audit_case(&p, &r_bad);
        assert_eq!(bad.status, AuditStatus::Fail);
    }

    #[test]
    fn audit_refrigeration_first_law() {
        let mut p = Project::default();
        p.study.kind = StudyKind::Static;
        p.components.push(make_comp(1, "ref_compressor", "Comp", &[]));
        p.components.push(make_comp(2, "ref_condenser", "Cond", &[]));
        p.components.push(make_comp(3, "ref_evaporator", "Evap", &[]));

        let mut r = empty_result(&p, 0);
        r.time = vec![0.0, 1.0];
        push_ch(&mut r, "Comp", "shaft power", "W", vec![1000.0, 1000.0]);
        push_ch(&mut r, "Evap", "heat absorbed", "W", vec![3000.0, 3000.0]);
        push_ch(&mut r, "Cond", "heat rejected", "W", vec![4020.0, 4020.0]);
        let ok = audit_case(&p, &r);
        assert_eq!(ok.status, AuditStatus::Pass);
        assert!(ok.checks.iter().any(|c| c.category == "Refrigeration" && c.status == AuditStatus::Pass));

        let mut r_bad = r.clone();
        r_bad.data[2][1] = 5200.0; // >20% imbalance
        let bad = audit_case(&p, &r_bad);
        assert_eq!(bad.status, AuditStatus::Fail);

        // shell heat loss: the gas receives (1 − f_loss) of the shaft power
        let mut p_loss = p.clone();
        p_loss.components[0].params.insert("f_loss".into(), Value::Num(0.3));
        let mut r_loss = r.clone();
        r_loss.data[2] = vec![3700.0, 3700.0];
        assert_eq!(audit_case(&p_loss, &r_loss).status, AuditStatus::Pass);
        assert_eq!(audit_case(&p, &r_loss).status, AuditStatus::Warn);
    }

    #[test]
    fn audit_refrigeration_dynamic_loop_uses_the_run_energies() {
        let mut p = Project::default();
        p.study.kind = StudyKind::Transient;
        p.components.push(make_comp(1, "ref_compressor", "Comp", &[]));
        p.components.push(make_comp(2, "ref_condenser", "Cond", &[]));
        p.components.push(make_comp(3, "ref_evaporator", "Evap", &[]));

        // thermostat cycling of a dynamic loop: on for 0–100 s, off after; the stored refrigerant keeps exchanging
        // heat after the stop (the condenser warms back up from the room), so the last frame is out of balance,
        // while the energies over the run balance
        let mut r = empty_result(&p, 0);
        r.time = (0..=20).map(|k| 10.0 * k as f64).collect();
        let on = |t: f64| if t <= 100.0 { 1.0 } else { 0.0 };
        let w: Vec<f64> = r.time.iter().map(|&t| 1000.0 * on(t)).collect();
        let qe: Vec<f64> = r.time.iter().map(|&t| 3000.0 * on(t) - 20.0 * (1.0 - on(t))).collect();
        let qc: Vec<f64> = w.iter().zip(&qe).map(|(w, e)| w + e).collect();
        push_ch(&mut r, "Comp", "shaft power", "W", w);
        push_ch(&mut r, "Evap", "heat absorbed", "W", qe);
        push_ch(&mut r, "Cond", "heat rejected", "W", qc);
        push_ch(&mut r, "Comp", "refrigerant charge", "kg", vec![0.5; 21]);
        push_ch(&mut r, "Comp", "COP cooling", "-", vec![60.0; 21]);
        let last = r.data[2].len() - 1;
        r.data[2][last] = -10.0;
        let ok = audit_case(&p, &r);
        assert_eq!(ok.status, AuditStatus::Pass, "{}", ok.summary);
        assert!(ok.checks.iter().any(|c| c.category == "Refrigeration" && c.status == AuditStatus::Pass));

        // a loop that loses 20 % of its condenser heat over the run still warns
        let mut r_bad = r.clone();
        r_bad.data[2].iter_mut().for_each(|v| *v *= 0.8);
        let bad = audit_case(&p, &r_bad);
        assert!(
            bad.checks.iter().any(|c| c.category == "Refrigeration" && c.status == AuditStatus::Warn),
            "{}",
            bad.summary
        );

        // the same frames from a quasi-steady loop (no stored refrigerant) are a first-law violation
        let mut r_qs = r.clone();
        let k = r_qs.channels.iter().position(|c| c.name == "refrigerant charge").unwrap();
        r_qs.channels.remove(k);
        r_qs.data.remove(k);
        let qs = audit_case(&p, &r_qs);
        assert_eq!(qs.status, AuditStatus::Fail, "{}", qs.summary);
    }

    #[test]
    fn classify_channel_distinguishes_gauge_vs_absolute_pressure_and_roles() {
        // Gauge / signed / differential pressures vs absolute thermodynamic pressures
        assert_eq!(classify_channel("Airfoil", "surface pressure", "Pa"), ChannelRole::GaugePressure);
        assert_eq!(classify_channel("Duct", "wall pressure", "Pa"), ChannelRole::GaugePressure);
        assert_eq!(classify_channel("Mic", "sound pressure", "Pa"), ChannelRole::GaugePressure);
        assert_eq!(classify_channel("Valve", "pressure drop", "Pa"), ChannelRole::GaugePressure);
        assert_eq!(classify_channel("Load", "applied pressure", "Pa"), ChannelRole::GaugePressure);
        assert_eq!(classify_channel("Chamber", "pressure", "Pa"), ChannelRole::AbsPressure);
        assert_eq!(classify_channel("Tank", "inlet pressure", "bar"), ChannelRole::AbsPressure);

        // Absolute temperature vs differential temperature
        assert_eq!(classify_channel("Mass", "temperature", "K"), ChannelRole::Temperature);
        assert_eq!(classify_channel("Evap", "outlet superheat", "K"), ChannelRole::Other);
        assert_eq!(classify_channel("Cell", "temperature rise", "K"), ChannelRole::Other);

        // COP, SOC, efficiency (including non-energy exclusions), power, mass flow
        assert_eq!(classify_channel("Comp", "COP cooling", "-"), ChannelRole::Cop);
        assert_eq!(classify_channel("Comp", "mean COP heating", "-"), ChannelRole::Cop);
        assert_eq!(classify_channel("TEC", "COP", "-"), ChannelRole::Cop);
        assert_eq!(classify_channel("Batt", "state of charge", "%"), ChannelRole::Soc);
        assert_eq!(classify_channel("Batt", "SOC", "-"), ChannelRole::Soc);
        assert_eq!(classify_channel("Drive", "efficiency", "-"), ChannelRole::Efficiency);
        assert_eq!(classify_channel("Motor", "best_wltc_eff_pct", "%"), ChannelRole::Efficiency);
        assert_eq!(classify_channel("Engine", "volumetric efficiency", "-"), ChannelRole::Other);
        assert_eq!(classify_channel("Plate", "radiation efficiency", "-"), ChannelRole::Other);
        assert_eq!(classify_channel("Heater", "heat flow", "W"), ChannelRole::PowerIn);
        assert_eq!(classify_channel("Sink", "heat flow out", "W"), ChannelRole::PowerOut);
        assert_eq!(classify_channel("Cond", "heat rejected", "W"), ChannelRole::PowerOut);
        assert_eq!(classify_channel("Pipe", "mass flow", "kg/s"), ChannelRole::MassFlow);
        assert_eq!(classify_channel("Body", "x", "m"), ChannelRole::Other);
    }
}

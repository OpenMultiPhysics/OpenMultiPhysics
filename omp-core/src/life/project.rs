//! Unified mission-profile life projection, window selection, and Weibull reliability scaling
//! shared across all `ctl_life_*` monitors.
//!
//! Short transient runs (for example 10–60 s) routinely produce small raw damage increments such
//! as $10^{-14}$–$10^{-6}$ over the simulated window. This module converts any simulated window
//! damage $D$ over duration $\Delta t$ [s] into uniform engineering life metrics:
//!
//! # Equations (SI time in s, engineering life in h and yr)
//! * Active damage rate under duty factor $f_d \in (0, 1]$:
//!   $$\dot{D} = f_d \frac{D}{\Delta t / 3600}\;[\text{h}^{-1}], \qquad D_{\text{yr}} = \dot{D}\, H_{\text{yr}}\;[\text{yr}^{-1}]$$
//!   where $H_{\text{yr}}$ is operating hours per year (default 8760 h/yr).
//! * Projected reference operating time and life:
//!   $$L_{\text{ref}} = \frac{1}{\dot{D}}\;[\text{h}], \qquad L_{\text{yr}} = \frac{L_{\text{ref}}}{H_{\text{yr}}}\;[\text{yr}]$$
//!   When $N_{\text{win}}$ cycles occurred in the window, projected cycle life is $N_{\text{life}} = N_{\text{win}} / D$.
//! * Two-parameter Weibull quantile scaling from reference failure quantile $q_{\text{ref}} \in (0, 1)$
//!   (typically $0.50$ for median S–N / Bayerer / LESIT / Arrhenius curves, $0.10$ for ISO 281 $L_{10}$
//!   bearings, or $1 - e^{-1} \approx 0.6321$ for characteristic life $\eta$) with shape $\beta > 0$:
//!   $$L_p = L_{\text{ref}} \left(\frac{-\ln(1 - p)}{-\ln(1 - q_{\text{ref}})}\right)^{1/\beta}, \qquad
//!   \eta = \frac{L_{\text{ref}}}{(-\ln(1 - q_{\text{ref}}))^{1/\beta}}$$
//!   giving $B_{10}$ ($p = 0.10$) and $B_1$ ($p = 0.01$) lives.
//! * Series competing-risks system survival across $m$ independent failure mechanisms $(\eta_i, \beta_i)$:
//!   $$R_{\text{sys}}(t) = \exp\left(-\sum_{i=1}^{m} \left(\frac{t}{\eta_i}\right)^{\beta_i}\right)$$
//!   inverted monotonically for $R_{\text{sys}}(t_p) = 1 - p$.
//! * Startup + steady-state window mode: one-time startup damage $D_{\text{start}}$ consumes part of
//!   the unit budget, leaving $(1 - D_{\text{start}})_+$ for repeating steady-state cycles at rate $\dot{D}_{\text{ss}}$:
//!   $$L_{\text{ref}} = \frac{(1 - D_{\text{start}})_+}{\dot{D}_{\text{ss}}}$$

use crate::comp_def::{ParamDef, choice, num, text};
use crate::life::monitor::Report;
use crate::life::presets::{OPERATING_PRESETS, ProjectionPreset, builtin_operating_preset, resolve_projection_preset};
use crate::params::P;

/// Default operating hours in a calendar year (continuous 24/7 operation).
pub const HOURS_PER_YEAR: f64 = 8760.0;

/// Window selection choices for life monitors.
pub const WINDOW_MODES: &[&str] = &["Full run (after t_skip)", "Last steady-state period", "Startup + steady state"];

/// Evaluation window strategy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowMode {
    /// Evaluate the entire time history after `t_skip` as one repeating block.
    FullRun,
    /// Extract the final periodic steady-state segment (`cycle_period` or `study.periodic_period`)
    /// and apply periodic Downing–Socie rainflow closure with zero half-cycle truncation artifacts.
    LastSteadyPeriod,
    /// Separate the initial transient (one-time startup damage) from the repeating steady-state
    /// final period.
    StartupPlusSteady,
}

impl WindowMode {
    pub fn from_choice(s: &str) -> Self {
        if s == WINDOW_MODES[1] {
            Self::LastSteadyPeriod
        } else if s == WINDOW_MODES[2] {
            Self::StartupPlusSteady
        } else {
            Self::FullRun
        }
    }
}

/// Shared projection and Weibull reliability specification for all `ctl_life_*` monitors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjectionSpec {
    pub window_mode: WindowMode,
    /// Steady-state period [s] (`0.0` = auto-read `project.study.periodic_period` when `> 0`).
    pub cycle_period_s: f64,
    /// Fraction of operating time the simulated duty is active (`(0, 1]`, default `1.0`).
    pub duty_factor: f64,
    /// Operating hours per year (default `8760.0`).
    pub op_hours_per_year: f64,
    /// Design life target [yr] (`0.0` = disabled; emits `life margin` when `> 0`).
    pub design_life_years: f64,
    /// Weibull shape parameter $\beta$ (`> 0`).
    pub weibull_beta: f64,
    /// Reference failure quantile $q_{\text{ref}} \in (0, 1)$ of the underlying deterministic life law.
    pub ref_quantile: f64,
}

impl ProjectionSpec {
    /// Construct a default projection spec with given model-default Weibull $\beta$ and reference quantile.
    pub fn with_defaults(default_beta: f64, default_ref_quantile: f64) -> Self {
        Self {
            window_mode: WindowMode::FullRun,
            cycle_period_s: 0.0,
            duty_factor: 1.0,
            op_hours_per_year: HOURS_PER_YEAR,
            design_life_years: 0.0,
            weibull_beta: default_beta.max(0.1),
            ref_quantile: default_ref_quantile.clamp(1e-4, 0.999),
        }
    }

    /// Read optional projection parameters from component `p` with backward-compatible defaults.
    /// Applies built-in `operating_preset` or user-defined `user_preset` / `preset_json` when
    /// selected, while honoring explicit numeric overrides on the component.
    pub fn from_p(p: &P, default_beta: f64, default_ref_quantile: f64) -> Self {
        let mut s = Self::with_defaults(default_beta, default_ref_quantile);
        let apply_preset = |s: &mut Self, pr: &ProjectionPreset| {
            if pr.op_hours_per_year.is_finite() && pr.op_hours_per_year > 0.0 {
                s.op_hours_per_year = pr.op_hours_per_year;
            }
            if pr.duty_factor.is_finite() && pr.duty_factor > 0.0 {
                s.duty_factor = pr.duty_factor.clamp(1e-6, 1.0);
            }
            if pr.design_life_years.is_finite() && pr.design_life_years > 0.0 {
                s.design_life_years = pr.design_life_years;
            }
            if pr.weibull_beta.is_finite() && pr.weibull_beta > 0.0 {
                s.weibull_beta = pr.weibull_beta.max(0.1);
            }
            if pr.ref_quantile.is_finite() && pr.ref_quantile > 0.0 && pr.ref_quantile < 1.0 {
                s.ref_quantile = pr.ref_quantile.clamp(1e-4, 0.999);
            }
            if !pr.window_mode.trim().is_empty() {
                s.window_mode = WindowMode::from_choice(pr.window_mode.trim());
            }
            if pr.cycle_period_s.is_finite() && pr.cycle_period_s > 0.0 {
                s.cycle_period_s = pr.cycle_period_s;
            }
        };

        let op_choice = p.get_opt("operating_preset").map(|_| p.choice("operating_preset")).unwrap_or_default();
        let user_preset = p.get_opt("user_preset").map(|_| p.text("user_preset")).unwrap_or_default();
        let preset_json = p.get_opt("preset_json").map(|_| p.text("preset_json")).unwrap_or_default();

        let preset_applied = if let Some(pr) = builtin_operating_preset(&op_choice) {
            apply_preset(&mut s, &pr);
            true
        } else if op_choice == OPERATING_PRESETS[5] || !user_preset.trim().is_empty() || !preset_json.trim().is_empty()
        {
            if let Some(pr) = resolve_projection_preset(&user_preset, &preset_json) {
                apply_preset(&mut s, &pr);
                true
            } else {
                false
            }
        } else {
            false
        };

        // Explicit non-default parameters on the component override preset defaults; when a preset
        // is active, parameters left at their library defaults do not overwrite the preset.
        let is_non_default_num = |k: &str, lib_default: f64| -> bool {
            p.get_opt(k)
                .and_then(|_| p.num(k).ok())
                .is_some_and(|v| v.is_finite() && (v - lib_default).abs() > 1e-9 * lib_default.abs().max(1.0))
        };
        let is_non_default_choice =
            |k: &str, lib_default: &str| -> bool { p.get_opt(k).is_some() && p.choice(k) != lib_default };

        if p.get_opt("window_mode").is_some()
            && (!preset_applied || is_non_default_choice("window_mode", WINDOW_MODES[0]))
        {
            s.window_mode = WindowMode::from_choice(&p.choice("window_mode"));
        }
        let cp = p.get_opt("cycle_period").and_then(|_| p.num("cycle_period").ok()).unwrap_or(0.0);
        if cp > 0.0 {
            s.cycle_period_s = cp;
        } else if s.cycle_period_s <= 0.0 && p.project.study.periodic_period > 0.0 {
            s.cycle_period_s = p.project.study.periodic_period;
        }
        if (!preset_applied || is_non_default_num("duty_factor", 1.0))
            && let Some(df) = p.get_opt("duty_factor").and_then(|_| p.num("duty_factor").ok())
        {
            if df.is_finite() && df > 0.0 {
                s.duty_factor = df.clamp(1e-6, 1.0);
            }
        }
        if (!preset_applied || is_non_default_num("op_hours_per_year", HOURS_PER_YEAR))
            && let Some(hy) = p.get_opt("op_hours_per_year").and_then(|_| p.num("op_hours_per_year").ok())
        {
            if hy.is_finite() && hy > 0.0 {
                s.op_hours_per_year = hy;
            }
        }
        if let Some(dl) = p.get_opt("design_life_years").and_then(|_| p.num("design_life_years").ok()) {
            if dl.is_finite() && dl > 0.0 && (!preset_applied || is_non_default_num("design_life_years", 0.0)) {
                s.design_life_years = dl;
            }
        }
        if let Some(wb) = p.get_opt("weibull_beta").and_then(|_| p.num("weibull_beta").ok()) {
            if wb.is_finite() && wb > 0.0 && (!preset_applied || is_non_default_num("weibull_beta", 0.0)) {
                s.weibull_beta = wb.max(0.1);
            }
        }
        if (!preset_applied || is_non_default_num("ref_quantile", default_ref_quantile))
            && let Some(rq) = p.get_opt("ref_quantile").and_then(|_| p.num("ref_quantile").ok())
        {
            if rq.is_finite() && rq > 0.0 && rq < 1.0 {
                s.ref_quantile = rq.clamp(1e-4, 0.999);
            }
        }
        s
    }
}

/// Shared optional projection parameter definitions (`"Projection"` group) for `ctl_life_*` components.
pub fn projection_params(default_ref_quantile: f64) -> Vec<ParamDef> {
    vec![
        choice("operating_preset", "Operating duty preset", "Projection", OPERATING_PRESETS, OPERATING_PRESETS[0]).help(
            "Select a standard operating-hours / design-life preset (24/7 Continuous 8760 h/yr, Industrial 1-Shift 2000 h/yr, Automotive EV 800 h/yr, Aerospace 1500 h/yr), load a saved user preset, or keep 'Custom' to use the numeric fields below.",
        ),
        text("user_preset", "User preset name (library)", "Projection", "").help(
            "Optional name of a user-defined preset stored in ~/.openmultiphysics/life_presets.json (matches projection and/or component technology presets).",
        ),
        text("preset_json", "Inline preset JSON (portable)", "Projection", "").help(
            "Optional inline JSON object for a portable custom preset embedded directly in the model file (overrides user library lookup when non-empty).",
        ),
        choice("window_mode", "Evaluation window", "Projection", WINDOW_MODES, WINDOW_MODES[0]).help(
            "How the simulated time window is projected to operating life: 'Full run (after t_skip)' repeats the whole post-skip history; 'Last steady-state period' isolates one periodic cycle (using cycle_period or study.periodic_period) with periodic rainflow closure; 'Startup + steady state' counts the initial transient once and repeats the steady-state period: the damage D_s of the startup part spends part of the unit damage budget once, so T = (1 - D_s) T_ss; monitors whose state is not linear in time (crack growth, battery fade, threshold shift) advance the state through the startup once and repeat the steady-state period from there.",
        ),
        num("cycle_period", "Steady-state period (0: auto)", "Projection", "s", 0.0).help(
            "Steady-state cycle period T [s] for periodic window modes (0 automatically uses Run Setup's periodic_period when > 0, or the final half of the run).",
        ),
        num("duty_factor", "Active duty factor", "Projection", "-", 1.0).help(
            "Fraction of operating hours during which the simulated duty cycle is active (0 < duty_factor <= 1; 1.0 = continuous repetition).",
        ),
        num("op_hours_per_year", "Operating hours per year", "Projection", "h/yr", HOURS_PER_YEAR).help(
            "Annual operating hours converting life in hours to calendar years (8760 = 24/7 continuous; e.g. 2000 for industrial 1-shift, 800 for passenger EV).",
        ),
        num("design_life_years", "Design life target (0: off)", "Projection", "yr", 0.0).help(
            "Optional target service life [yr] (> 0 emits 'life margin' and 'B10 life margin' ratios against this target).",
        ),
        num("weibull_beta", "Weibull shape β (0: model default)", "Projection", "-", 0.0).help(
            "Two-parameter Weibull shape slope β for B10/B1 reliability projection (0 uses the failure mechanism's literature default, e.g. 3.0 fatigue/bondwire, 1.5 bearing, 2.0 capacitor/oxide).",
        ),
        num("ref_quantile", "Reference failure quantile", "Projection", "-", default_ref_quantile).help(
            "Failure probability quantile (0..1) represented by the deterministic life model (0.50 for median S-N / LESIT / Bayerer / Arrhenius, 0.10 for L10 bearing / B10-rated capacitor).",
        ),
    ]
}

/// Selected sub-window indices into a post-`t_skip` time vector `t`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowSlice {
    /// Start index of the primary evaluated window (inclusive).
    pub start: usize,
    /// End index of the primary evaluated window (exclusive, `<= t.len()`).
    pub end: usize,
    /// Whether periodic Downing–Socie rainflow closure should be applied.
    pub periodic: bool,
    /// For `StartupPlusSteady`: index splitting startup `[0..split]` and steady `[split..end]`.
    pub startup_split: Option<usize>,
}

/// Select the evaluation window inside a post-`t_skip` time array `t`.
pub fn select_window(t: &[f64], spec: &ProjectionSpec) -> WindowSlice {
    let n = t.len();
    if n < 3 {
        return WindowSlice { start: 0, end: n, periodic: false, startup_split: None };
    }
    let t0 = t[0];
    let t1 = t[n - 1];
    let span = (t1 - t0).max(0.0);
    match spec.window_mode {
        WindowMode::FullRun => WindowSlice { start: 0, end: n, periodic: false, startup_split: None },
        WindowMode::LastSteadyPeriod => {
            let t_cut = if spec.cycle_period_s > 0.0 && span > spec.cycle_period_s * 1.01 {
                t1 - spec.cycle_period_s
            } else {
                t0 + 0.5 * span
            };
            let idx = t.iter().position(|&x| x >= t_cut - 1e-12 * span.max(1.0)).unwrap_or(0);
            let start = idx.min(n - 2);
            WindowSlice { start, end: n, periodic: true, startup_split: None }
        }
        WindowMode::StartupPlusSteady => {
            let t_cut = if spec.cycle_period_s > 0.0 && span > spec.cycle_period_s * 1.05 {
                t1 - spec.cycle_period_s
            } else {
                t0 + 0.5 * span
            };
            let idx = t.iter().position(|&x| x >= t_cut - 1e-12 * span.max(1.0)).unwrap_or(0);
            if idx >= 1 && n - idx >= 2 {
                WindowSlice { start: idx, end: n, periodic: true, startup_split: Some(idx) }
            } else {
                WindowSlice { start: 0, end: n, periodic: false, startup_split: None }
            }
        }
    }
}

/// Two-parameter Weibull quantile ratio $L_{q_{\text{target}}} / L_{q_{\text{ref}}}$ for shape `beta`.
pub fn weibull_quantile_ratio(target_q: f64, ref_q: f64, beta: f64) -> f64 {
    let pt = target_q.clamp(1e-9, 1.0 - 1e-9);
    let pr = ref_q.clamp(1e-9, 1.0 - 1e-9);
    let b = beta.max(0.1);
    ((-(1.0 - pt).ln()) / (-(1.0 - pr).ln())).powf(1.0 / b)
}

/// Weibull characteristic life $\eta$ (63.21 % failure quantile) corresponding to life `l_ref` at
/// cumulative failure quantile `ref_q` and shape `beta`.
pub fn weibull_eta(l_ref: f64, ref_q: f64, beta: f64) -> f64 {
    if !l_ref.is_finite() || l_ref <= 0.0 {
        return l_ref;
    }
    let pr = ref_q.clamp(1e-9, 1.0 - 1e-9);
    let b = beta.max(0.1);
    l_ref / (-(1.0 - pr).ln()).powf(1.0 / b)
}

/// Solve series competing-risks Weibull quantile $t_q$ satisfying
/// $\sum_i (t_q / \eta_i)^{\beta_i} = -\ln(1 - q)$ for independent failure mechanisms `(eta_i, beta_i)`.
/// Mechanisms with non-finite or non-positive $\eta_i$ are treated as non-failing (ignored).
/// Returns `f64::INFINITY` if no mechanism has finite life.
pub fn series_weibull_quantile(mechanisms: &[(f64, f64)], target_q: f64) -> f64 {
    let active: Vec<(f64, f64)> = mechanisms
        .iter()
        .copied()
        .filter(|&(eta, beta)| eta.is_finite() && eta > 0.0 && beta.is_finite() && beta > 0.0)
        .collect();
    if active.is_empty() {
        return f64::INFINITY;
    }
    let h_target = -(1.0 - target_q.clamp(1e-9, 1.0 - 1e-9)).ln();
    if active.len() == 1 {
        let (eta, beta) = active[0];
        return eta * h_target.powf(1.0 / beta);
    }
    let hazard = |t: f64| -> f64 { active.iter().map(|&(eta, beta)| (t / eta).powf(beta)).sum() };
    // Exact upper bound: minimum single-mechanism quantile (since sum >= single term).
    let hi = active.iter().map(|&(eta, beta)| eta * h_target.powf(1.0 / beta)).fold(f64::INFINITY, f64::min);
    let beta_min = active.iter().map(|&(_, b)| b).fold(f64::INFINITY, f64::min);
    let mut lo = hi / (active.len() as f64).powf(1.0 / beta_min.max(0.1));
    while hazard(lo) > h_target && lo > 1e-300 {
        lo *= 0.5;
    }
    let (mut a, mut b) = (lo, hi);
    for _ in 0..100 {
        let mid = 0.5 * (a + b);
        if hazard(mid) < h_target {
            a = mid;
        } else {
            b = mid;
        }
    }
    0.5 * (a + b)
}

/// Complete projected lifetime quantities computed from a window damage value.
#[derive(Clone, Copy, Debug)]
pub struct ProjectedLife {
    /// Raw window damage [-].
    pub damage: f64,
    /// Active operating damage rate [1/h].
    pub damage_rate_per_h: f64,
    /// Annual damage at `op_hours_per_year` [1/yr].
    pub annual_damage: f64,
    /// Projected operating time at reference quantile [h] (`f64::INFINITY` if `damage == 0`).
    pub operating_time_h: f64,
    /// Projected operating life at reference quantile [yr].
    pub operating_life_yr: f64,
    /// Projected cycles to failure [cycles] (when cycle-counted).
    pub cycle_life: Option<f64>,
    /// Repeats of the evaluated window to failure [-].
    pub repeats: f64,
    /// B10 life (10 % failure / 90 % reliability) [h].
    pub b10_h: f64,
    /// B10 life [yr].
    pub b10_yr: f64,
    /// B1 life (1 % failure / 99 % reliability) [h].
    pub b1_h: f64,
    /// Weibull characteristic life $\eta$ (63.2 % failure) [h].
    pub weibull_eta_h: f64,
    /// Life margin `operating_life_yr / design_life_years` when `design_life_years > 0`.
    pub life_margin: Option<f64>,
    /// B10 life margin `b10_yr / design_life_years` when `design_life_years > 0`.
    pub b10_margin: Option<f64>,
}

/// Project a single window's damage `damage` over duration `span_s` [s] to operating life and
/// Weibull reliability quantiles.
pub fn project_life(damage: f64, span_s: f64, cycles_in_span: Option<f64>, spec: &ProjectionSpec) -> ProjectedLife {
    let duty = spec.duty_factor.clamp(1e-6, 1.0);
    let op_h = spec.op_hours_per_year.max(1.0);
    if !(damage > 0.0) || !(span_s > 0.0) {
        return ProjectedLife {
            damage: damage.max(0.0),
            damage_rate_per_h: 0.0,
            annual_damage: 0.0,
            operating_time_h: f64::INFINITY,
            operating_life_yr: f64::INFINITY,
            cycle_life: cycles_in_span.map(|_| f64::INFINITY),
            repeats: f64::INFINITY,
            b10_h: f64::INFINITY,
            b10_yr: f64::INFINITY,
            b1_h: f64::INFINITY,
            weibull_eta_h: f64::INFINITY,
            life_margin: if spec.design_life_years > 0.0 { Some(f64::INFINITY) } else { None },
            b10_margin: if spec.design_life_years > 0.0 { Some(f64::INFINITY) } else { None },
        };
    }
    let span_h = span_s / 3600.0;
    let damage_rate_per_h = (damage / span_h) * duty;
    let annual_damage = damage_rate_per_h * op_h;
    let operating_time_h = 1.0 / damage_rate_per_h;
    let operating_life_yr = operating_time_h / op_h;
    let repeats = 1.0 / damage;
    let cycle_life = cycles_in_span.filter(|&c| c > 0.0).map(|c| c / damage);
    let b10_h = operating_time_h * weibull_quantile_ratio(0.10, spec.ref_quantile, spec.weibull_beta);
    let b10_yr = b10_h / op_h;
    let b1_h = operating_time_h * weibull_quantile_ratio(0.01, spec.ref_quantile, spec.weibull_beta);
    let weibull_eta_h = weibull_eta(operating_time_h, spec.ref_quantile, spec.weibull_beta);
    let life_margin =
        if spec.design_life_years > 0.0 { Some(operating_life_yr / spec.design_life_years) } else { None };
    let b10_margin = if spec.design_life_years > 0.0 { Some(b10_yr / spec.design_life_years) } else { None };
    ProjectedLife {
        damage,
        damage_rate_per_h,
        annual_damage,
        operating_time_h,
        operating_life_yr,
        cycle_life,
        repeats,
        b10_h,
        b10_yr,
        b1_h,
        weibull_eta_h,
        life_margin,
        b10_margin,
    }
}

/// Project a combined one-time startup damage `d_startup` plus repeating steady-state damage
/// `d_steady` over `steady_span_s` [s].
pub fn project_startup_steady(
    d_startup: f64,
    d_steady: f64,
    steady_span_s: f64,
    cycles_steady: Option<f64>,
    spec: &ProjectionSpec,
) -> ProjectedLife {
    let budget = (1.0 - d_startup.max(0.0)).max(0.0);
    if budget <= 0.0 {
        return ProjectedLife {
            damage: d_startup + d_steady,
            damage_rate_per_h: f64::INFINITY,
            annual_damage: f64::INFINITY,
            operating_time_h: 0.0,
            operating_life_yr: 0.0,
            cycle_life: Some(0.0),
            repeats: 0.0,
            b10_h: 0.0,
            b10_yr: 0.0,
            b1_h: 0.0,
            weibull_eta_h: 0.0,
            life_margin: if spec.design_life_years > 0.0 { Some(0.0) } else { None },
            b10_margin: if spec.design_life_years > 0.0 { Some(0.0) } else { None },
        };
    }
    let mut p = project_life(d_steady / budget, steady_span_s, cycles_steady, spec);
    p.damage = d_startup + d_steady;
    if d_steady > 0.0 {
        p.repeats = budget / d_steady;
        if let Some(c) = cycles_steady.filter(|&c| c > 0.0) {
            p.cycle_life = Some(c * p.repeats);
        }
    }
    p
}

/// Project the damage `damage` of the evaluated window over `span_s` [s]. With a one-time startup damage
/// (`StartupPlusSteady` window, see [`WindowSlice::startup_split`]) the startup consumes part of the unit damage
/// budget once and the window repeats: $T = (1 - D_s)\,T_{ss}$ ([`project_startup_steady`]); without it the window
/// simply repeats ([`project_life`]).
pub fn project_window(
    d_startup: Option<f64>,
    damage: f64,
    span_s: f64,
    cycles_in_span: Option<f64>,
    spec: &ProjectionSpec,
) -> ProjectedLife {
    match d_startup {
        Some(d0) => project_startup_steady(d0, damage, span_s, cycles_in_span, spec),
        None => project_life(damage, span_s, cycles_in_span, spec),
    }
}

/// Project directly from an already-computed operating life `life_h` [h] (for example non-linear
/// battery EOL, bearing L10h, or series competing-risks Weibull module life).
pub fn project_from_life_h(
    damage: f64,
    span_s: f64,
    life_h: f64,
    repeats: f64,
    cycles_in_span: Option<f64>,
    spec: &ProjectionSpec,
) -> ProjectedLife {
    let duty = spec.duty_factor.clamp(1e-6, 1.0);
    let op_h = spec.op_hours_per_year.max(1.0);
    if !life_h.is_finite() || !(life_h > 0.0) {
        return ProjectedLife {
            damage: damage.max(0.0),
            damage_rate_per_h: 0.0,
            annual_damage: 0.0,
            operating_time_h: f64::INFINITY,
            operating_life_yr: f64::INFINITY,
            cycle_life: cycles_in_span.map(|_| f64::INFINITY),
            repeats: f64::INFINITY,
            b10_h: f64::INFINITY,
            b10_yr: f64::INFINITY,
            b1_h: f64::INFINITY,
            weibull_eta_h: f64::INFINITY,
            life_margin: if spec.design_life_years > 0.0 { Some(f64::INFINITY) } else { None },
            b10_margin: if spec.design_life_years > 0.0 { Some(f64::INFINITY) } else { None },
        };
    }
    let operating_time_h = life_h / duty;
    let damage_rate_per_h =
        if span_s > 0.0 && damage > 0.0 { (damage / (span_s / 3600.0)) * duty } else { 1.0 / operating_time_h };
    let annual_damage = damage_rate_per_h * op_h;
    let operating_life_yr = operating_time_h / op_h;
    let cycle_life = cycles_in_span.filter(|&c| c > 0.0 && repeats.is_finite()).map(|c| c * repeats);
    let b10_h = operating_time_h * weibull_quantile_ratio(0.10, spec.ref_quantile, spec.weibull_beta);
    let b10_yr = b10_h / op_h;
    let b1_h = operating_time_h * weibull_quantile_ratio(0.01, spec.ref_quantile, spec.weibull_beta);
    let weibull_eta_h = weibull_eta(operating_time_h, spec.ref_quantile, spec.weibull_beta);
    let life_margin =
        if spec.design_life_years > 0.0 { Some(operating_life_yr / spec.design_life_years) } else { None };
    let b10_margin = if spec.design_life_years > 0.0 { Some(b10_yr / spec.design_life_years) } else { None };
    ProjectedLife {
        damage,
        damage_rate_per_h,
        annual_damage,
        operating_time_h,
        operating_life_yr,
        cycle_life,
        repeats,
        b10_h,
        b10_yr,
        b1_h,
        weibull_eta_h,
        life_margin,
        b10_margin,
    }
}

/// Emit both legacy backward-compatible metrics (`damage`, `life`, `life (repeats of this run)`)
/// and unified human-readable projection metrics (`damage rate`, `annual damage`,
/// `estimated cycle life`, `estimated operating time`, `estimated operating life`, `B10 life`,
/// `B10 life (yr)`, `B1 life`, and optional `life margin`) onto `r`.
///
/// Note on JSON safety: `CaseResult::metrics` is serialized as JSON numbers, where IEEE `Infinity`
/// is invalid JSON (`null`). When `damage == 0`, finite `damage = 0`, `damage rate = 0`,
/// `annual damage = 0`, and `unlimited life = 1` are emitted together with an explicit note while
/// [`ProjectedLife::operating_time_h`] holds `f64::INFINITY` for Rust callers.
pub fn emit_projection(r: &mut Report, p: &ProjectedLife, span_s: f64, emit_legacy: bool) {
    if emit_legacy {
        r.m("damage", p.damage, "-");
        if p.damage > 0.0 && span_s > 0.0 && p.operating_time_h.is_finite() {
            // Preserve exact legacy `life = span / damage / 3600` when duty = 1.0, or projected operating time.
            r.m("life", p.operating_time_h, "h");
            if p.repeats.is_finite() {
                r.m("life (repeats of this run)", p.repeats, "-");
            }
        }
    }
    r.m("damage rate", p.damage_rate_per_h, "1/h");
    r.m("annual damage", p.annual_damage, "1/yr");
    if p.operating_time_h.is_finite() {
        if let Some(cl) = p.cycle_life {
            r.m("estimated cycle life", cl, "cycles");
        }
        r.m("estimated operating time", p.operating_time_h, "h");
        r.m("estimated operating life", p.operating_life_yr, "yr");
        r.m("B10 life", p.b10_h, "h");
        r.m("B10 life (yr)", p.b10_yr, "yr");
        r.m("B1 life", p.b1_h, "h");
        if let Some(lm) = p.life_margin {
            r.m("life margin", lm, "-");
        }
        if let Some(bm) = p.b10_margin {
            r.m("B10 life margin", bm, "-");
        }
    } else {
        r.m("unlimited life", 1.0, "flag");
        let msg = "unlimited life (zero damage in evaluated window; all cycles below gate or endurance limit)";
        if r.note.is_empty() {
            r.note = msg.into();
        } else if !r.note.contains("unlimited life") {
            r.note.push_str("; ");
            r.note.push_str(msg);
        }
    }
}

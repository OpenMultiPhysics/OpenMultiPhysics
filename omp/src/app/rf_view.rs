//! Dedicated RF / Microwave / Antenna results viewer (`RTab::Rf`).
//!
//! Reads S-parameter spectra (`|S{r}{c}|` in dB, `arg(S{r}{c})` in deg), scalar RF curves,
//! polar radiation / RCS curves (`x_unit == "deg"`, `y_unit` in `["dBi", "dBsm", "dB"]`), and RF
//! metrics (`Z0`, `Q`, `f0`, cutoff frequency, passivity, directivity, HPBW) directly from
//! [`CaseResult`] without recomputing physics.
//!
//! Panels:
//! - **RF KPI strip**: min `|S11|`, mid-band `|S21|`, isolation `|S23|` / `|S41|`, passivity peak,
//!   `f0`, `Q`, `Z0`, peak directivity `D_max`, and HPBW (only metrics present in the case).
//! - **Interactive Smith chart**: unit circle `|Γ| = 1`, constant normalized resistance circles
//!   (`r = 0.2, 0.5, 1, 2, 5`) and reactance arcs (`x = ±0.2, ±0.5, ±1, ±2, ±5`), frequency-colored
//!   complex `S{i}{i}` trajectory with hover readout (`f`, `|S| dB`, `∠S deg`, `VSWR`, `Z = R + jX Ω`).
//! - **Polar radiation / RCS pattern**: concentric dB rings (peak - 40 dB to peak), angular spokes
//!   every 30°, E-plane / H-plane overlay with color + line-style legend, peak angle & HPBW callout.
//! - **S-parameter magnitude preview**: Cartesian dB-vs-frequency plot with distinct line styles.

use super::icons::{self, ui as ui_ic, views};
use super::theme;
use super::viewer_layout;
use super::viewkit::{self, DashKind, Hover, KpiItem, fmt2, paint_style_swatch};
use super::waterfall::{self, WaterfallData, WaterfallStyle};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Shape, Stroke, Vec2,
};
use egui_plot::LineStyle;
use omp::run::{CaseResult, Curve, StoreKey};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

const VIEWER_ID: &str = "rf";

/// Quick navigation request raised by toolbar buttons inside [`RfView`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RfNav {
    Curves,
    PdeField,
    ExportTouchstone,
}

/// One parsed S-parameter trace (`S{row}{col}`).
#[derive(Clone, Debug)]
struct SParamTrace {
    comp: String,
    row: usize,
    col: usize,
    label: String,
    /// Frequency samples [Hz]
    freq: Vec<f64>,
    /// Magnitude samples [dB]
    mag_db: Vec<f64>,
    /// Optional phase samples [deg], aligned with `freq` when present
    phase_deg: Option<Vec<f64>>,
    /// Complex reflection coefficient points `[re, im]` (same length as `freq` when `phase_deg` is Some)
    gamma: Vec<[f64; 2]>,
}

/// One parsed polar radiation / RCS curve (`x_unit == "deg"`).
#[derive(Clone, Debug)]
struct PolarTrace {
    key: String,
    label: String,
    unit: String,
    angles_deg: Vec<f64>,
    values_db: Vec<f64>,
    peak_deg: f64,
    peak_db: f64,
    hpbw_deg: Option<f64>,
}

/// Cached RF data extracted from a single [`CaseResult`].
#[derive(Clone, Debug, Default)]
struct RfCache {
    key: (usize, StoreKey, usize, usize, usize, String),
    sparams: Vec<SParamTrace>,
    polar: Vec<PolarTrace>,
    /// Primary RF component used to scope `Z0` and S-parameter / RF KPI lookups
    active_comp: String,
    /// Reference impedance Z0 [Ω] (metric/curve value if present, else 50.0 when S-params exist)
    z0_ohm: Option<f64>,
    /// Present KPI strings: (label, value, unit, optional note)
    kpis: Vec<(String, String, String, Option<String>)>,
    /// Reflection ports available for Smith chart `(comp, port_index)`
    refl_ports: Vec<(String, usize)>,
    /// Frequency unit scale `(divisor, suffix)` for the S-parameter preview
    freq_scale: (f64, &'static str),
    has_pde: bool,
    has_curves: bool,
}

/// State of the dedicated RF viewer (`RTab::Rf`).
pub struct RfView {
    smith_port_idx: usize,
    smith_comp: String,
    hidden_sparam: BTreeSet<String>,
    hidden_polar: BTreeSet<String>,
    sparam_waterfall: bool,
    sparam_wf_label: String,
    sparam_wf_cache: Option<(u64, WaterfallData)>,
    polar_waterfall: bool,
    polar_wf_cache: Option<(u64, WaterfallData)>,
    reset_plot: bool,
    pending_nav: Option<RfNav>,
    cache: Option<RfCache>,
}

impl Default for RfView {
    fn default() -> Self {
        Self {
            smith_port_idx: 0,
            smith_comp: String::new(),
            hidden_sparam: BTreeSet::new(),
            hidden_polar: BTreeSet::new(),
            sparam_waterfall: false,
            sparam_wf_label: String::new(),
            sparam_wf_cache: None,
            polar_waterfall: false,
            polar_wf_cache: None,
            reset_plot: false,
            pending_nav: None,
            cache: None,
        }
    }
}

/// Strips a trailing unit suffix already embedded in a curve/channel name such as `"(dB)"` or `"[Ω]"`.
pub(crate) fn strip_trailing_unit<'a>(name: &'a str, unit: &str) -> &'a str {
    let trimmed = name.trim();
    let u = unit.trim();
    if u.is_empty() || u == "-" {
        return trimmed;
    }
    for (open, close) in [("(", ")"), ("[", "]")] {
        let suf = format!("{open}{u}{close}");
        if let Some(base) = trimmed.strip_suffix(&suf) {
            return base.trim_end();
        }
    }
    trimmed
}

/// Parses an S-parameter index `(row, col)` from a spectrum/curve name.
/// Returns `Some((row, col, is_phase))`.
pub(crate) fn parse_sparam_name(name: &str) -> Option<(usize, usize, bool)> {
    let s = name.trim();
    // Phase forms: "arg(S11)", "arg(S11) [deg]", "arg(S11) (deg)", "∠S11", "phase(S11)", "S11 phase"
    for prefix in ["arg(", "phase(", "ang("] {
        if let Some(rest) = s.strip_prefix(prefix)
            && let Some((inside, _)) = rest.split_once(')')
            && let Some((r, c)) = parse_s_rc(inside.trim())
        {
            return Some((r, c, true));
        }
    }
    if let Some(rest) = s.strip_prefix('∠')
        && let Some((r, c)) = parse_s_rc(strip_unit_tail(rest))
    {
        return Some((r, c, true));
    }
    if let Some(rest) = s.strip_suffix(" phase")
        && let Some((r, c)) = parse_s_rc(strip_unit_tail(rest))
    {
        return Some((r, c, true));
    }
    // Magnitude forms: "|S11|", "|S11| (dB)", "|S11| [dB]", "S11 (dB)", "S11"
    let base = strip_unit_tail(s);
    if let Some(inner) = base.strip_prefix('|').and_then(|t| t.strip_suffix('|'))
        && let Some((r, c)) = parse_s_rc(inner.trim())
    {
        return Some((r, c, false));
    }
    // Bare "S11" or "S11 (dB)" (avoid false match on generic words starting with S)
    if s.contains("(dB") || s.contains("[dB") || base.len() == 3 {
        if let Some((r, c)) = parse_s_rc(base) {
            return Some((r, c, false));
        }
    }
    None
}

fn strip_unit_tail(s: &str) -> &str {
    let t = s.trim();
    if let Some((head, tail)) = t.rsplit_once(" (")
        && tail.ends_with(')')
    {
        return head.trim();
    }
    if let Some((head, tail)) = t.rsplit_once(" [")
        && tail.ends_with(']')
    {
        return head.trim();
    }
    t
}

fn parse_s_rc(token: &str) -> Option<(usize, usize)> {
    let t = token.trim();
    let rest = t.strip_prefix('S').or_else(|| t.strip_prefix('s'))?;
    if rest.len() == 2 {
        let mut chars = rest.chars();
        let r = chars.next()?.to_digit(10)? as usize;
        let c = chars.next()?.to_digit(10)? as usize;
        if r >= 1 && c >= 1 {
            return Some((r, c));
        }
    } else if let Some((a, b)) = rest.split_once(',') {
        let r = a.trim().parse::<usize>().ok()?;
        let c = b.trim().parse::<usize>().ok()?;
        if r >= 1 && c >= 1 {
            return Some((r, c));
        }
    }
    None
}

fn is_rf_unit(unit: &str) -> bool {
    matches!(unit.trim(), "dBi" | "dBsm" | "dB/m" | "dBΩ" | "dBm")
}

/// True when `name` / `unit` represents an RF / microwave / antenna quantity.
pub fn is_rf_label(name: &str, unit: &str) -> bool {
    if is_rf_unit(unit) {
        return true;
    }
    if parse_sparam_name(name).is_some() {
        return true;
    }
    let n = name.to_lowercase();
    let u = unit.trim();
    if [
        "|s",
        "arg(s",
        "s11",
        "s12",
        "s13",
        "s14",
        "s21",
        "s22",
        "s23",
        "s24",
        "s31",
        "s32",
        "s33",
        "s34",
        "s41",
        "s42",
        "s43",
        "s44",
        "rcs",
        "directivity",
        "return loss",
        "insertion loss",
        "vswr",
        "hpbw",
        "antenna gain",
        "realized gain",
    ]
    .iter()
    .any(|k| n.contains(k))
    {
        return true;
    }
    if n.contains("gain") && (u.starts_with("dB") || n.contains("antenna") || n.contains("array") || n.contains("patch")) {
        return true;
    }
    false
}

fn is_polar_curve(c: &Curve) -> bool {
    c.x_unit.trim().eq_ignore_ascii_case("deg")
        && matches!(c.y_unit_or_unit(), "dBi" | "dBsm" | "dB")
        && c.x.len() >= 3
        && c.x.len() == c.y.len()
}

trait CurveUnitExt {
    fn y_unit_or_unit(&self) -> &str;
}

impl CurveUnitExt for Curve {
    fn y_unit_or_unit(&self) -> &str {
        self.unit.trim()
    }
}

fn is_unambiguous_rf_metric(name: &str, unit: &str) -> bool {
    if is_rf_unit(unit) {
        return true;
    }
    let n = name.trim().to_lowercase();
    n == "hpbw"
        || n == "vswr"
        || n.contains("peak directivity")
        || n.contains("return loss")
        || n.contains("rcs")
        || n.contains("|s")
        || n.contains("s11")
        || n.contains("s21")
        || n.contains("s23")
        || n.contains("s41")
}

/// True when `r` contains RF S-parameter spectra/curves, polar radiation/RCS curves, or RF metrics.
pub fn has_data(r: &CaseResult) -> bool {
    if r.spectra.iter().any(|sp| {
        !sp.freq.is_empty() && !sp.data.is_empty() && (parse_sparam_name(&sp.name).is_some() || is_rf_label(&sp.name, &sp.unit))
    }) {
        return true;
    }
    if r.curves.iter().any(|c| {
        !c.x.is_empty()
            && c.x.len() == c.y.len()
            && (is_polar_curve(c) || parse_sparam_name(&c.name).is_some() || is_rf_unit(&c.unit))
    }) {
        return true;
    }
    r.metrics.iter().any(|(_, name, val, unit)| val.is_finite() && is_unambiguous_rf_metric(name, unit))
}

fn is_freq_axis_curve(c: &Curve) -> bool {
    let xu = c.x_unit.trim();
    matches!(xu, "Hz" | "kHz" | "MHz" | "GHz" | "THz")
        || c.x_name.to_lowercase().contains("freq")
}

fn freq_multiplier_to_hz(unit: &str) -> f64 {
    match unit.trim() {
        "GHz" => 1e9,
        "MHz" => 1e6,
        "kHz" => 1e3,
        "THz" => 1e12,
        _ => 1.0,
    }
}

fn pick_freq_scale(f_max_hz: f64) -> (f64, &'static str) {
    if f_max_hz >= 1e9 {
        (1e9, "GHz")
    } else if f_max_hz >= 1e6 {
        (1e6, "MHz")
    } else if f_max_hz >= 1e3 {
        (1e3, "kHz")
    } else {
        (1.0, "Hz")
    }
}

fn fmt_freq(hz: f64) -> String {
    if !hz.is_finite() {
        return "—".into();
    }
    let (div, u) = pick_freq_scale(hz.abs());
    format!("{} {u}", fmt2(hz / div))
}

fn freq_grids_match(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(&x, &y)| x.is_finite() && y.is_finite() && (x - y).abs() <= 1e-6 * y.abs().max(1.0))
}

fn compute_polar_stats(angles: &[f64], vals: &[f64]) -> (f64, f64, Option<f64>) {
    let mut best_i = 0usize;
    let mut peak = f64::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v.is_finite() && v > peak {
            peak = v;
            best_i = i;
        }
    }
    if !peak.is_finite() || angles.len() < 3 {
        return (0.0, 0.0, None);
    }
    let peak_deg = angles[best_i];
    let target = peak - 3.0;
    let n = angles.len();
    let span = angles[n - 1] - angles[0];
    let wrap_360 = span >= 330.0 && span <= 361.0;
    // Exclude a duplicate 360° endpoint matching 0° when wrapping around the circle.
    let ring_n = if wrap_360 && n >= 4 && (span - 360.0).abs() < 1e-3 { n - 1 } else { n };
    let peak_idx = best_i.min(ring_n - 1);

    let step_delta = |a0: f64, a1: f64| -> f64 {
        let d = (a1 - a0).rem_euclid(360.0);
        if d > 180.0 { 360.0 - d } else { d }
    };

    if wrap_360 {
        let mut left_bw: Option<f64> = None;
        let mut acc = 0.0_f64;
        for step in 0..ring_n {
            let i1 = (peak_idx + ring_n - step) % ring_n;
            let i0 = (i1 + ring_n - 1) % ring_n;
            let (v0, v1) = (vals[i0], vals[i1]);
            let d = step_delta(angles[i0], angles[i1]);
            if v0.is_finite() && v1.is_finite() && v0 <= target && v1 >= target {
                let frac = if (v1 - v0).abs() > 1e-12 { ((v1 - target) / (v1 - v0)).clamp(0.0, 1.0) } else { 0.5 };
                left_bw = Some(acc + frac * d);
                break;
            }
            acc += d;
        }
        let mut right_bw: Option<f64> = None;
        let mut acc = 0.0_f64;
        for step in 0..ring_n {
            let i0 = (peak_idx + step) % ring_n;
            let i1 = (i0 + 1) % ring_n;
            let (v0, v1) = (vals[i0], vals[i1]);
            let d = step_delta(angles[i0], angles[i1]);
            if v0.is_finite() && v1.is_finite() && v0 >= target && v1 <= target {
                let frac = if (v0 - v1).abs() > 1e-12 { ((v0 - target) / (v0 - v1)).clamp(0.0, 1.0) } else { 0.5 };
                right_bw = Some(acc + frac * d);
                break;
            }
            acc += d;
        }
        let hpbw = match (left_bw, right_bw) {
            (Some(l), Some(r)) if l + r > 0.0 && l + r <= 360.0 => Some(l + r),
            _ => None,
        };
        return (peak_deg, peak, hpbw);
    }

    // Non-wrapping sweep: walk left and right strictly inside array bounds.
    let mut left_deg: Option<f64> = None;
    for step in 1..vals.len() {
        if best_i < step {
            break;
        }
        let i0 = best_i - step;
        let i1 = i0 + 1;
        let (v0, v1) = (vals[i0], vals[i1]);
        if v0.is_finite() && v1.is_finite() && v0 <= target && v1 >= target {
            let t = if (v1 - v0).abs() > 1e-12 { (target - v0) / (v1 - v0) } else { 0.5 };
            left_deg = Some(angles[i0] + t.clamp(0.0, 1.0) * (angles[i1] - angles[i0]));
            break;
        }
    }
    let mut right_deg: Option<f64> = None;
    for i0 in best_i..vals.len().saturating_sub(1) {
        let i1 = i0 + 1;
        let (v0, v1) = (vals[i0], vals[i1]);
        if v0.is_finite() && v1.is_finite() && v0 >= target && v1 <= target {
            let t = if (v0 - v1).abs() > 1e-12 { (v0 - target) / (v0 - v1) } else { 0.5 };
            right_deg = Some(angles[i0] + t.clamp(0.0, 1.0) * (angles[i1] - angles[i0]));
            break;
        }
    }
    let hpbw = match (left_deg, right_deg) {
        (Some(l), Some(r)) if r > l => Some(r - l),
        _ => None,
    };
    (peak_deg, peak, hpbw)
}

fn dash_kind_for_idx(idx: usize) -> DashKind {
    match idx % 4 {
        0 => DashKind::Solid,
        1 | 3 => DashKind::Dashed,
        _ => DashKind::Dotted,
    }
}

fn line_style_for_idx(idx: usize) -> LineStyle {
    match idx % 4 {
        0 => LineStyle::Solid,
        1 => LineStyle::dashed_dense(),
        2 => LineStyle::dotted_dense(),
        _ => LineStyle::dashed_loose(),
    }
}

fn build_cache(case: usize, r: &CaseResult, preferred_comp: &str) -> RfCache {
    // 1. Collect S-parameters from spectra first, then curves as fallback
    type SKey = (String, usize, usize);
    let mut mag_map: BTreeMap<SKey, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
    let mut ph_map: BTreeMap<SKey, (Vec<f64>, Vec<f64>)> = BTreeMap::new();

    for sp in &r.spectra {
        if sp.freq.is_empty() || sp.freq.len() != sp.data.len() {
            continue;
        }
        let Some((row, col, is_phase)) = parse_sparam_name(&sp.name) else {
            continue;
        };
        let sk = (sp.comp.clone(), row, col);
        if is_phase {
            let mult = if sp.unit.trim().eq_ignore_ascii_case("rad") { 180.0 / PI } else { 1.0 };
            let vals: Vec<f64> = sp.data.iter().map(|v| v * mult).collect();
            ph_map.insert(sk, (sp.freq.clone(), vals));
        } else {
            let vals: Vec<f64> = if sp.unit.trim().eq_ignore_ascii_case("dB") {
                sp.data.clone()
            } else {
                sp.data.iter().map(|v| 20.0 * v.abs().max(1e-15).log10()).collect()
            };
            mag_map.insert(sk, (sp.freq.clone(), vals));
        }
    }

    for c in &r.curves {
        if c.x.is_empty() || c.x.len() != c.y.len() || !is_freq_axis_curve(c) {
            continue;
        }
        let Some((row, col, is_phase)) = parse_sparam_name(&c.name) else {
            continue;
        };
        let sk = (c.comp.clone(), row, col);
        let f_mult = freq_multiplier_to_hz(&c.x_unit);
        let freqs: Vec<f64> = c.x.iter().map(|f| f * f_mult).collect();
        if is_phase {
            if !ph_map.contains_key(&sk) {
                let mult = if c.unit.trim().eq_ignore_ascii_case("rad") { 180.0 / PI } else { 1.0 };
                let vals: Vec<f64> = c.y.iter().map(|v| v * mult).collect();
                ph_map.insert(sk, (freqs, vals));
            }
        } else if !mag_map.contains_key(&sk) {
            let vals: Vec<f64> = if c.unit.trim().eq_ignore_ascii_case("dB") || c.name.contains("dB") {
                c.y.clone()
            } else {
                c.y.iter().map(|v| 20.0 * v.abs().max(1e-15).log10()).collect()
            };
            mag_map.insert(sk, (freqs, vals));
        }
    }

    let mut sparams: Vec<SParamTrace> = Vec::with_capacity(mag_map.len());
    let mut f_max_hz = 0.0_f64;
    for ((comp, row, col), (freq, mag_db)) in mag_map {
        for &f in &freq {
            if f.is_finite() {
                f_max_hz = f_max_hz.max(f.abs());
            }
        }
        let phase_deg = ph_map.get(&(comp.clone(), row, col)).and_then(|(pf, pd)| {
            if freq_grids_match(pf, &freq) {
                Some(pd.clone())
            } else {
                None
            }
        });
        let gamma = if let Some(ref ph) = phase_deg {
            mag_db
                .iter()
                .zip(ph.iter())
                .map(|(&db, &deg)| {
                    if db.is_finite() && deg.is_finite() {
                        let m = 10.0_f64.powf(db / 20.0);
                        let rad = deg.to_radians();
                        [m * rad.cos(), m * rad.sin()]
                    } else {
                        [f64::NAN, f64::NAN]
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        let label = format!("|S{row}{col}|");
        sparams.push(SParamTrace { comp, row, col, label, freq, mag_db, phase_deg, gamma });
    }
    sparams.sort_by(|a, b| a.row.cmp(&b.row).then(a.col.cmp(&b.col)).then(a.comp.cmp(&b.comp)));

    let refl_ports: Vec<(String, usize)> = sparams
        .iter()
        .filter(|t| t.row == t.col)
        .map(|t| (t.comp.clone(), t.row))
        .collect();

    // Determine primary RF component (selected Smith port's component, else first S-param component).
    let active_comp: String = if !preferred_comp.is_empty()
        && sparams.iter().any(|t| t.comp == preferred_comp)
    {
        preferred_comp.to_string()
    } else if let Some(first_s) = sparams.first() {
        first_s.comp.clone()
    } else {
        String::new()
    };
    let key = (case, r.store_key(), r.spectra.len(), r.curves.len(), r.metrics.len(), active_comp.clone());

    // 2. Collect reference impedance Z0 scoped to active_comp (fallback to untagged/any only if absent).
    let is_z0_name = |n: &str| {
        let nl = n.trim().to_lowercase();
        nl == "z0" || nl.contains("characteristic impedance")
    };
    let mut z0_ohm: Option<f64> = (!active_comp.is_empty())
        .then(|| {
            r.metrics
                .iter()
                .find(|(c, n, v, _)| c == &active_comp && v.is_finite() && *v > 0.0 && is_z0_name(n))
                .map(|m| m.2)
        })
        .flatten();
    if z0_ohm.is_none() {
        z0_ohm = r
            .metrics
            .iter()
            .find(|(c, n, v, _)| (active_comp.is_empty() || c.is_empty()) && v.is_finite() && *v > 0.0 && is_z0_name(n))
            .map(|m| m.2);
    }
    if z0_ohm.is_none() {
        let find_z0_curve = |match_untagged: bool| -> Option<f64> {
            for c in &r.curves {
                if match_untagged {
                    if !active_comp.is_empty() && !c.comp.is_empty() {
                        continue;
                    }
                } else if !active_comp.is_empty() && c.comp != active_comp {
                    continue;
                }
                let base = strip_trailing_unit(&c.name, &c.unit);
                if is_z0_name(base) && !c.y.is_empty() {
                    if let Some(&v) = c.y.iter().rev().find(|v| v.is_finite() && **v > 0.0) {
                        return Some(v);
                    }
                }
            }
            None
        };
        z0_ohm = find_z0_curve(false).or_else(|| find_z0_curve(true));
    }
    if z0_ohm.is_none() && !sparams.is_empty() {
        z0_ohm = Some(50.0);
    }

    // 3. Collect polar radiation / RCS curves
    let mut polar: Vec<PolarTrace> = Vec::new();
    for c in &r.curves {
        if !is_polar_curve(c) {
            continue;
        }
        let mut pts: Vec<(f64, f64)> = c
            .x
            .iter()
            .copied()
            .zip(c.y.iter().copied())
            .filter(|(a, v)| a.is_finite() && v.is_finite())
            .collect();
        if pts.len() < 3 {
            continue;
        }
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let angles_deg: Vec<f64> = pts.iter().map(|p| p.0).collect();
        let values_db: Vec<f64> = pts.iter().map(|p| p.1).collect();
        let (peak_deg, peak_db, hpbw_deg) = compute_polar_stats(&angles_deg, &values_db);
        let clean_name = strip_trailing_unit(&c.name, &c.unit);
        let pkey = format!("{}|{}", c.comp, c.name);
        let label = if c.comp.is_empty() {
            clean_name.to_string()
        } else {
            format!("{}: {clean_name}", c.comp)
        };
        polar.push(PolarTrace {
            key: pkey,
            label,
            unit: c.unit.trim().to_string(),
            angles_deg,
            values_db,
            peak_deg,
            peak_db,
            hpbw_deg,
        });
    }
    polar.sort_by(|a, b| a.label.cmp(&b.label));

    // 4. Build KPI strip scoped to active_comp (only metrics present in the case)
    let mut kpis: Vec<(String, String, String, Option<String>)> = Vec::new();
    let find_sp = |row: usize, col: usize| -> Option<&SParamTrace> {
        sparams
            .iter()
            .find(|t| t.comp == active_comp && t.row == row && t.col == col)
    };
    if let Some(s11) = find_sp(1, 1) {
        let mut best: Option<(f64, f64)> = None;
        for (&f, &db) in s11.freq.iter().zip(&s11.mag_db) {
            if f.is_finite() && db.is_finite() && best.is_none_or(|b| db < b.1) {
                best = Some((f, db));
            }
        }
        if let Some((f_min, db_min)) = best {
            kpis.push(("Min |S11|".into(), fmt2(db_min), "dB".into(), Some(format!("at {}", fmt_freq(f_min)))));
        }
    }
    if let Some(s21) = find_sp(2, 1) {
        let n = s21.mag_db.len();
        if n > 0 {
            let mid = n / 2;
            let db = s21.mag_db[mid];
            let f = s21.freq[mid];
            if db.is_finite() {
                kpis.push(("Mid-band |S21|".into(), fmt2(db), "dB".into(), Some(format!("at {}", fmt_freq(f)))));
            }
        }
    }
    for (r_i, c_i, lbl) in [(2, 3, "Isolation |S23|"), (4, 1, "Isolation |S41|")] {
        if let Some(iso) = find_sp(r_i, c_i) {
            let mut worst_db = f64::NEG_INFINITY;
            let mut f_at = 0.0;
            for (&f, &db) in iso.freq.iter().zip(&iso.mag_db) {
                if f.is_finite() && db.is_finite() && db > worst_db {
                    worst_db = db;
                    f_at = f;
                }
            }
            if worst_db.is_finite() {
                kpis.push((lbl.into(), fmt2(worst_db), "dB".into(), Some(format!("worst @ {}", fmt_freq(f_at)))));
            }
        }
    }
    // Passivity peak: sum |Sk1|^2 over ALL column-1 traces of active_comp sharing the same frequency grid.
    if let Some(s11) = find_sp(1, 1) {
        let col1: Vec<&SParamTrace> = sparams
            .iter()
            .filter(|t| t.comp == s11.comp && t.col == 1 && freq_grids_match(&t.freq, &s11.freq))
            .collect();
        if col1.len() >= 2 {
            let mut p_max = 0.0_f64;
            for i in 0..s11.mag_db.len() {
                let mut sum = 0.0_f64;
                let mut all_ok = true;
                for t in &col1 {
                    let db = t.mag_db[i];
                    if db.is_finite() {
                        sum += 10.0_f64.powf(db / 10.0);
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok && sum.is_finite() {
                    p_max = p_max.max(sum);
                }
            }
            if p_max > 0.0 {
                let lbl = if col1.len() == 2 {
                    "Passivity |S11|²+|S21|²"
                } else {
                    "Passivity Σ|Sk1|²"
                };
                let note = if p_max <= 1.005 { "meets criterion (≤ 1)" } else { "exceeds 1.0" };
                kpis.push((lbl.into(), format!("{p_max:.4}"), String::new(), Some(note.into())));
            }
        }
    }
    // RF metrics present on the case (scoped to active_comp when any match; fallback to case-wide).
    let has_comp_metrics = !active_comp.is_empty() && r.metrics.iter().any(|(c, _, v, _)| c == &active_comp && v.is_finite());
    let mut added_dmax = false;
    let mut added_hpbw = false;
    for (comp, name, val, unit) in &r.metrics {
        if !val.is_finite() || (has_comp_metrics && comp != &active_comp) {
            continue;
        }
        let nl = name.trim().to_lowercase();
        if nl == "f0" || nl == "resonant frequency" || nl == "cutoff frequency" {
            let disp = if unit.trim() == "Hz" || unit.trim().is_empty() {
                fmt_freq(*val)
            } else {
                format!("{} {}", fmt2(*val), unit.trim())
            };
            let title = if nl.contains("cutoff") { "f_c" } else { "f0" };
            kpis.push((title.into(), disp, String::new(), None));
        } else if nl == "q" || nl == "q_factor" || nl == "q factor" || nl == "unloaded q" || nl == "loaded q" {
            kpis.push((name.clone(), fmt2(*val), String::new(), None));
        } else if nl.contains("peak directivity") || nl == "d_max" {
            added_dmax = true;
            kpis.push(("D_max".into(), fmt2(*val), if unit.trim().is_empty() { "dBi".into() } else { unit.trim().into() }, None));
        } else if nl.contains("hpbw") {
            added_hpbw = true;
            kpis.push(("HPBW".into(), fmt2(*val), if unit.trim().is_empty() { "deg".into() } else { unit.trim().into() }, None));
        }
    }
    if let Some(z0) = z0_ohm {
        kpis.push(("Z0".into(), fmt2(z0), "Ω".into(), None));
    }
    if !added_dmax && let Some(pt) = polar.iter().max_by(|a, b| a.peak_db.total_cmp(&b.peak_db)) {
        let lbl = if pt.unit == "dBsm" { "Peak RCS" } else { "Peak D_max" };
        kpis.push((lbl.into(), fmt2(pt.peak_db), pt.unit.clone(), Some(format!("at {:.1}°", pt.peak_deg))));
    }
    if !added_hpbw && let Some(h) = polar.iter().find_map(|p| p.hpbw_deg) {
        kpis.push(("HPBW".into(), fmt2(h), "deg".into(), Some("−3 dB beamwidth".into())));
    }

    RfCache {
        key,
        sparams,
        polar,
        active_comp,
        z0_ohm,
        kpis,
        refl_ports,
        freq_scale: pick_freq_scale(f_max_hz),
        has_pde: super::pde_view::has_data(r),
        has_curves: !r.curves.is_empty(),
    }
}

impl RfView {
    pub fn reset_views(&mut self) {
        self.reset_plot = true;
    }

    pub fn reset(&mut self) {
        self.smith_port_idx = 0;
        self.smith_comp.clear();
        self.hidden_sparam.clear();
        self.hidden_polar.clear();
        self.sparam_waterfall = false;
        self.sparam_wf_label.clear();
        self.sparam_wf_cache = None;
        self.polar_waterfall = false;
        self.polar_wf_cache = None;
        self.reset_plot = true;
        self.cache = None;
    }

    /// Consumes a toolbar navigation request (`Curves`, `PDE field`, or `Export Touchstone`).
    pub fn take_nav(&mut self) -> Option<RfNav> {
        self.pending_nav.take()
    }

    fn ensure_cache(&mut self, case: usize, r: &CaseResult) {
        let key = (
            case,
            r.store_key(),
            r.spectra.len(),
            r.curves.len(),
            r.metrics.len(),
            self.smith_comp.clone(),
        );
        if self.cache.as_ref().is_some_and(|c| c.key == key) {
            return;
        }
        let built = build_cache(case, r, &self.smith_comp);
        if self.smith_port_idx >= built.refl_ports.len() {
            self.smith_port_idx = 0;
        }
        if let Some((comp, _)) = built.refl_ports.get(self.smith_port_idx) {
            self.smith_comp = comp.clone();
        } else if self.smith_comp.is_empty() {
            self.smith_comp = built.active_comp.clone();
        }
        self.cache = Some(built);
    }

    /// Sidebar tree listing S-parameter traces, polar patterns, and RF metrics for the active case.
    pub fn tree(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult) {
        self.ensure_cache(case, r);
        let Some(cache) = self.cache.clone() else { return };
        let dark = ui.visuals().dark_mode;
        egui::ScrollArea::vertical().id_salt("rf_tree_scroll").show(ui, |ui| {
            if !cache.sparams.is_empty() {
                viewkit::section_header(ui, "S-parameters", None);
                for (i, sp) in cache.sparams.iter().enumerate() {
                    let key = format!("{}|{}", sp.comp, sp.label);
                    let mut on = !self.hidden_sparam.contains(&key);
                    let col = theme::series_line(i, dark);
                    let has_ph = sp.phase_deg.is_some();
                    let text = if has_ph {
                        format!("{} (complex)", sp.label)
                    } else {
                        format!("{} (dB)", sp.label)
                    };
                    ui.horizontal(|ui| {
                        let (sr, _) = ui.allocate_exact_size(Vec2::new(16.0, 12.0), Sense::hover());
                        paint_style_swatch(ui.painter(), sr, col, dash_kind_for_idx(i));
                        if ui.checkbox(&mut on, text).changed() {
                            if on {
                                self.hidden_sparam.remove(&key);
                            } else {
                                self.hidden_sparam.insert(key);
                            }
                        }
                    });
                }
                ui.add_space(6.0);
            }
            if !cache.polar.is_empty() {
                viewkit::section_header(ui, "Radiation / RCS", None);
                for (i, pt) in cache.polar.iter().enumerate() {
                    let mut on = !self.hidden_polar.contains(&pt.key);
                    let col = theme::series_line(i, dark);
                    ui.horizontal(|ui| {
                        let (sr, _) = ui.allocate_exact_size(Vec2::new(16.0, 12.0), Sense::hover());
                        paint_style_swatch(ui.painter(), sr, col, dash_kind_for_idx(i));
                        if ui.checkbox(&mut on, format!("{} ({})", pt.label, pt.unit)).changed() {
                            if on {
                                self.hidden_polar.remove(&pt.key);
                            } else {
                                self.hidden_polar.insert(pt.key.clone());
                            }
                        }
                    });
                }
                ui.add_space(6.0);
            }
            if !cache.kpis.is_empty() {
                viewkit::section_header(ui, "Summary", None);
                for (lbl, val, unit, _) in &cache.kpis {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(lbl).small().color(theme::ink_muted(dark)));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let s = if unit.is_empty() { val.clone() } else { format!("{val} {unit}") };
                            ui.label(RichText::new(s).small().monospace().color(theme::ink_primary(dark)));
                        });
                    });
                }
            }
        });
    }

}

fn legend_chip(ui: &mut egui::Ui, label: &str, color: Color32, kind: DashKind, is_off: bool, dark: bool) -> bool {
    let text_col = if is_off { theme::ink_muted(dark) } else { theme::ink_primary(dark) };
    let font = FontId::proportional(theme::FONT_MIN);
    let gal = ui.painter().layout_no_wrap(label.to_string(), font, text_col);
    let size = Vec2::new(18.0 + 4.0 + gal.size().x + 4.0, 16.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    if resp.hovered() {
        ui.painter().rect_filled(rect, CornerRadius::same(3), theme::hover_fill(dark));
    }
    let sw = Rect::from_min_size(Pos2::new(rect.left() + 2.0, rect.center().y - 6.0), Vec2::new(16.0, 12.0));
    paint_style_swatch(ui.painter(), sw, color, kind);
    let text_pos = Pos2::new(rect.left() + 22.0, rect.center().y - gal.size().y * 0.5);
    ui.painter().galley(text_pos, gal, text_col);
    resp.clicked()
}

fn extract_sparam_curve(r: &CaseResult, target_label: &str, f_div: f64) -> Option<Vec<[f64; 2]>> {
    for sp in &r.spectra {
        if sp.freq.is_empty() || sp.freq.len() != sp.data.len() {
            continue;
        }
        let Some((row, col, is_phase)) = parse_sparam_name(&sp.name) else {
            continue;
        };
        if is_phase || format!("|S{row}{col}|") != target_label {
            continue;
        }
        let is_db = sp.unit.trim().eq_ignore_ascii_case("dB");
        let pts: Vec<[f64; 2]> = sp
            .freq
            .iter()
            .zip(&sp.data)
            .filter_map(|(&f, &v)| {
                if !f.is_finite() || !v.is_finite() {
                    return None;
                }
                let y = if is_db { v } else { 20.0 * v.abs().max(1e-15).log10() };
                Some([f / f_div, y])
            })
            .collect();
        if pts.len() >= 2 {
            return Some(pts);
        }
    }
    for c in &r.curves {
        if c.x.is_empty() || c.x.len() != c.y.len() || !is_freq_axis_curve(c) {
            continue;
        }
        let Some((row, col, is_phase)) = parse_sparam_name(&c.name) else {
            continue;
        };
        if is_phase || format!("|S{row}{col}|") != target_label {
            continue;
        }
        let f_mult = freq_multiplier_to_hz(&c.x_unit);
        let is_db = c.unit.trim().eq_ignore_ascii_case("dB") || c.name.contains("dB");
        let pts: Vec<[f64; 2]> = c
            .x
            .iter()
            .zip(&c.y)
            .filter_map(|(&x, &v)| {
                if !x.is_finite() || !v.is_finite() {
                    return None;
                }
                let y = if is_db { v } else { 20.0 * v.abs().max(1e-15).log10() };
                Some([x * f_mult / f_div, y])
            })
            .collect();
        if pts.len() >= 2 {
            return Some(pts);
        }
    }
    None
}

fn extract_polar_curve(r: &CaseResult, target_label: &str) -> Option<Vec<[f64; 2]>> {
    for c in &r.curves {
        if !is_polar_curve(c) {
            continue;
        }
        let clean_name = strip_trailing_unit(&c.name, &c.unit);
        let lbl = if c.comp.is_empty() {
            clean_name.to_string()
        } else {
            format!("{}: {clean_name}", c.comp)
        };
        if lbl != target_label {
            continue;
        }
        let mut pts: Vec<[f64; 2]> = c
            .x
            .iter()
            .copied()
            .zip(c.y.iter().copied())
            .filter(|(a, v)| a.is_finite() && v.is_finite())
            .map(|(a, v)| [a, v])
            .collect();
        if pts.len() >= 2 {
            pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
            return Some(pts);
        }
    }
    None
}

fn enabled_case_indices(results: &[CaseResult], case_on: &[bool]) -> Vec<usize> {
    (0..results.len())
        .filter(|&i| case_on.get(i).copied().unwrap_or(true))
        .collect()
}

fn build_sparam_wf(
    cache: &RfCache,
    results: &[CaseResult],
    enabled: &[usize],
    target_label: &str,
) -> Option<WaterfallData> {
    let (f_div, f_unit) = cache.freq_scale;
    if enabled.len() >= 2 && !target_label.is_empty() {
        let mut slices = Vec::new();
        for (pos, &ci) in enabled.iter().enumerate() {
            let cr = &results[ci];
            if let Some(pts) = extract_sparam_curve(cr, target_label, f_div) {
                let name = if cr.case_name.is_empty() {
                    format!("Case {}", ci + 1)
                } else {
                    cr.case_name.clone()
                };
                slices.push((name, (pos + 1) as f64, pts));
            }
        }
        if slices.len() >= 2 {
            return waterfall::from_slice_series(
                &format!("{target_label} across cases"),
                "Frequency",
                f_unit,
                "Case",
                "",
                target_label,
                "dB",
                &slices,
                true,
            );
        }
    }
    if cache.sparams.len() >= 3 {
        let slices: Vec<(String, f64, Vec<[f64; 2]>)> = cache
            .sparams
            .iter()
            .enumerate()
            .filter_map(|(i, sp)| {
                let pts: Vec<[f64; 2]> = sp
                    .freq
                    .iter()
                    .zip(&sp.mag_db)
                    .filter(|(f, y)| f.is_finite() && y.is_finite())
                    .map(|(&f, &y)| [f / f_div, y])
                    .collect();
                (pts.len() >= 2).then(|| (sp.label.clone(), (i + 1) as f64, pts))
            })
            .collect();
        if slices.len() >= 2 {
            return waterfall::from_slice_series(
                "S-parameter cascade",
                "Frequency",
                f_unit,
                "Parameter",
                "",
                "|S|",
                "dB",
                &slices,
                true,
            );
        }
    }
    None
}

fn build_polar_wf(
    cache: &RfCache,
    results: &[CaseResult],
    enabled: &[usize],
) -> Option<WaterfallData> {
    let unit = cache.polar.first().map(|p| p.unit.as_str()).unwrap_or("dBi");
    if enabled.len() >= 2 && let Some(first) = cache.polar.first() {
        let mut slices = Vec::new();
        for (pos, &ci) in enabled.iter().enumerate() {
            let cr = &results[ci];
            if let Some(pts) = extract_polar_curve(cr, &first.label) {
                let name = if cr.case_name.is_empty() {
                    format!("Case {}", ci + 1)
                } else {
                    cr.case_name.clone()
                };
                slices.push((name, (pos + 1) as f64, pts));
            }
        }
        if slices.len() >= 2 {
            return waterfall::from_slice_series(
                &format!("{} across cases", first.label),
                "Angle",
                "deg",
                "Case",
                "",
                "Gain",
                unit,
                &slices,
                true,
            );
        }
    }
    if cache.polar.len() >= 2 {
        let slices: Vec<(String, f64, Vec<[f64; 2]>)> = cache
            .polar
            .iter()
            .enumerate()
            .filter_map(|(i, pt)| {
                let pts: Vec<[f64; 2]> = pt
                    .angles_deg
                    .iter()
                    .copied()
                    .zip(pt.values_db.iter().copied())
                    .filter(|(a, v)| a.is_finite() && v.is_finite())
                    .map(|(a, v)| [a, v])
                    .collect();
                (pts.len() >= 2).then(|| (pt.label.clone(), (i + 1) as f64, pts))
            })
            .collect();
        if slices.len() >= 2 {
            return waterfall::from_slice_series(
                "Polar cuts cascade",
                "Angle",
                "deg",
                "Cut",
                "",
                "Level",
                unit,
                &slices,
                true,
            );
        }
    }
    None
}

impl RfView {
    /// Main RF Viewer dashboard.
    pub fn show(&mut self, ui: &mut egui::Ui, case: usize, results: &[CaseResult], case_on: &[bool]) {
        let Some(r) = results.get(case) else {
            viewkit::empty_state(
                ui,
                views::SPECTRUM,
                "No RF data",
                "Run an RF / microwave / antenna model with S-parameters or polar radiation patterns to inspect it here.",
            );
            return;
        };
        self.ensure_cache(case, r);
        let Some(cache) = self.cache.clone() else {
            viewkit::empty_state(
                ui,
                views::SPECTRUM,
                "No RF data",
                "Run an RF / microwave / antenna model with S-parameters or polar radiation patterns to inspect it here.",
            );
            return;
        };
        let dark = ui.visuals().dark_mode;
        let ctx = ui.ctx().clone();
        let enabled = enabled_case_indices(results, case_on);
        let can_sparam_wf = enabled.len() >= 2 || cache.sparams.len() >= 3;
        let can_polar_wf = enabled.len() >= 2 || cache.polar.len() >= 2;
        if !can_sparam_wf {
            self.sparam_waterfall = false;
        }
        if !can_polar_wf {
            self.polar_waterfall = false;
        }
        if (self.sparam_wf_label.is_empty() || !cache.sparams.iter().any(|s| s.label == self.sparam_wf_label))
            && let Some(first) = cache.sparams.first()
        {
            self.sparam_wf_label = first.label.clone();
        }

        // Precompute cached waterfalls only when toggled on.
        let sp_wf_data = if self.sparam_waterfall && can_sparam_wf {
            let wf_key = viewkit::hash_with(|h| {
                use std::hash::Hash;
                case.hash(h);
                r.store_key().hash(h);
                enabled.hash(h);
                for &ci in &enabled {
                    results[ci].store_key().hash(h);
                }
                self.sparam_wf_label.hash(h);
            });
            if self.sparam_wf_cache.as_ref().is_none_or(|(k, _)| *k != wf_key) {
                self.sparam_wf_cache = build_sparam_wf(&cache, results, &enabled, &self.sparam_wf_label)
                    .map(|wf| (wf_key, wf));
            }
            self.sparam_wf_cache.as_ref().map(|(_, wf)| wf.clone())
        } else {
            None
        };

        let pol_wf_data = if self.polar_waterfall && can_polar_wf {
            let wf_key = viewkit::hash_with(|h| {
                use std::hash::Hash;
                case.hash(h);
                r.store_key().hash(h);
                enabled.hash(h);
                for &ci in &enabled {
                    results[ci].store_key().hash(h);
                }
            });
            if self.polar_wf_cache.as_ref().is_none_or(|(k, _)| *k != wf_key) {
                self.polar_wf_cache = build_polar_wf(&cache, results, &enabled)
                    .map(|wf| (wf_key, wf));
            }
            self.polar_wf_cache.as_ref().map(|(_, wf)| wf.clone())
        } else {
            None
        };

        egui::Frame::new()
            .fill(theme::page_fill(dark))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                ui.set_min_size(ui.available_size());
                // Compact quick-action bar
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    if cache.has_curves
                        && ui.add(icons::button(views::CURVES, "Curves")).on_hover_text("Open Curves tab").clicked()
                    {
                        self.pending_nav = Some(RfNav::Curves);
                    }
                    if cache.has_pde
                        && ui.add(icons::button(views::FIELD, "PDE field")).on_hover_text("Open PDE field tab").clicked()
                    {
                        self.pending_nav = Some(RfNav::PdeField);
                    }
                    if !cache.sparams.is_empty()
                        && ui
                            .add(icons::button(ui_ic::EXPORT, "Export Touchstone"))
                            .on_hover_text("Open Export dialog for Touchstone (.s1p–.s4p / .sNp)")
                            .clicked()
                    {
                        self.pending_nav = Some(RfNav::ExportTouchstone);
                    }
                });
                ui.add_space(6.0);

                // KPI strip (only present metrics)
                if !cache.kpis.is_empty() {
                    let items: Vec<KpiItem<'_>> = cache
                        .kpis
                        .iter()
                        .map(|(lbl, val, unit, note)| {
                            let mut it = KpiItem::new(lbl.as_str(), val.as_str(), unit.as_str());
                            if let Some(n) = note.as_deref() {
                                it = it.with_note(n, None);
                            }
                            it
                        })
                        .collect();
                    viewkit::kpi_strip(ui, &items);
                    ui.add_space(10.0);
                }

                let has_sparams = !cache.sparams.is_empty();
                let has_polar = !cache.polar.is_empty();
                if !has_sparams && !has_polar {
                    viewkit::empty_state(
                        ui,
                        views::SPECTRUM,
                        "RF metrics recorded",
                        "No frequency-swept S-parameters or polar radiation curves were stored in this case.",
                    );
                    return;
                }

                let reset = std::mem::take(&mut self.reset_plot);
                let show_smith = viewer_layout::is_visible(&ctx, VIEWER_ID, "smith", true);
                let show_sparam = viewer_layout::is_visible(&ctx, VIEWER_ID, "sparam", true);
                let show_polar = viewer_layout::is_visible(&ctx, VIEWER_ID, "polar", true);

                egui::ScrollArea::vertical().id_salt("rf_main_scroll").auto_shrink([false, false]).show(ui, |ui| {
                    let gap = 10.0_f32;
                    let avail_w = ui.available_width();

                    if has_sparams && (show_smith || show_sparam) {
                        let row1_h = viewer_layout::scaled_height(&ctx, VIEWER_ID, "row1", 330.0, 200.0, 720.0);
                        let mut smith_port_idx = self.smith_port_idx;
                        let mut smith_comp = self.smith_comp.clone();
                        let mut hidden_sparam = self.hidden_sparam.clone();
                        let mut sparam_wf = self.sparam_waterfall;
                        let mut sparam_wf_label = self.sparam_wf_label.clone();

                        viewer_layout::split_horizontal(
                            ui,
                            VIEWER_ID,
                            "row1",
                            avail_w,
                            740.0,
                            0.50,
                            300.0,
                            300.0,
                            show_smith,
                            show_sparam,
                            |ui, _w| {
                                draw_smith_card(ui, &cache, row1_h, &mut smith_port_idx, &mut smith_comp);
                            },
                            |ui, _w| {
                                draw_sparam_card(
                                    ui,
                                    &cache,
                                    row1_h,
                                    reset,
                                    &mut hidden_sparam,
                                    can_sparam_wf,
                                    enabled.len() >= 2,
                                    &mut sparam_wf,
                                    &mut sparam_wf_label,
                                    sp_wf_data.as_ref(),
                                );
                            },
                        );

                        self.smith_port_idx = smith_port_idx;
                        self.smith_comp = smith_comp;
                        self.hidden_sparam = hidden_sparam;
                        self.sparam_waterfall = sparam_wf;
                        self.sparam_wf_label = sparam_wf_label;

                        viewer_layout::resize_height_handle(ui, VIEWER_ID, "row1", row1_h, 330.0, 200.0, 720.0);
                        if has_polar && show_polar {
                            ui.add_space(gap);
                        }
                    }

                    if has_polar && show_polar {
                        let polar_h = viewer_layout::scaled_height(&ctx, VIEWER_ID, "polar", 360.0, 220.0, 720.0);
                        self.draw_polar_card(ui, &cache, polar_h, can_polar_wf, pol_wf_data.as_ref());
                        viewer_layout::resize_height_handle(ui, VIEWER_ID, "polar", polar_h, 360.0, 220.0, 720.0);
                    }
                });
            });
    }

    fn draw_polar_card(
        &mut self,
        ui: &mut egui::Ui,
        cache: &RfCache,
        h: f32,
        can_wf: bool,
        wf_data: Option<&WaterfallData>,
    ) {
        let dark = ui.visuals().dark_mode;
        let unit = cache.polar.first().map(|p| p.unit.as_str()).unwrap_or("dBi");
        let title = if unit == "dBsm" {
            "Polar RCS pattern"
        } else {
            "Polar radiation pattern"
        };
        let hidden_snap = self.hidden_polar.clone();
        let mut hidden = self.hidden_polar.clone();
        let mut use_wf = self.polar_waterfall && can_wf;
        let use_wf_snap = use_wf;

        viewkit::viz_card(
            ui,
            title,
            Some(if use_wf_snap { "Waterfall view" } else { "0° boresight · dynamic 40 dB range" }),
            |ui| {
                if !use_wf_snap {
                    // Peak & HPBW callout chips for visible traces
                    for pt in cache.polar.iter().filter(|p| !hidden_snap.contains(&p.key)).take(3) {
                        let msg = match pt.hpbw_deg {
                            Some(bw) => format!("Pk {} {} @ {:.0}° · HPBW {:.1}°", fmt2(pt.peak_db), pt.unit, pt.peak_deg, bw),
                            None => format!("Pk {} {} @ {:.0}°", fmt2(pt.peak_db), pt.unit, pt.peak_deg),
                        };
                        ui.label(RichText::new(msg).small().monospace().color(theme::ink_secondary(dark)));
                    }
                }
                if can_wf && viewkit::segmented(ui, &mut use_wf, &[(false, "2D"), (true, "Waterfall")]) {
                    ui.ctx().request_repaint();
                }
            },
            |ui| {
                if use_wf_snap {
                    if let Some(wf) = wf_data {
                        waterfall::show_waterfall(ui, "rf_polar_wf", wf, h, WaterfallStyle::Ridge3d);
                    } else {
                        ui.label(RichText::new("Need at least two matching polar curves for waterfall view.").small().weak());
                    }
                    return;
                }
                let w = ui.available_width().max(260.0);
                let (resp, painter) = ui.allocate_painter(Vec2::new(w, h), Sense::hover());
                let rect = resp.rect;
                let bg = theme::panel_fill(dark);
                let grid = theme::border_default(dark);
                let grid_minor = theme::border_subtle(dark);
                let muted = theme::ink_muted(dark);
                painter.rect_filled(rect, CornerRadius::same(theme::r_sm()), bg);

                let rad = (rect.width().min(rect.height()) * 0.40).max(48.0);
                let center = rect.center();
                let painter = painter.with_clip_rect(rect);

                let visible: Vec<(usize, &PolarTrace)> = cache
                    .polar
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| !hidden.contains(&p.key))
                    .collect();
                let peak_raw = visible
                    .iter()
                    .map(|(_, p)| p.peak_db)
                    .fold(f64::NEG_INFINITY, f64::max);
                let r_max = if peak_raw.is_finite() { (peak_raw / 5.0).ceil() * 5.0 } else { 0.0 };
                let r_min = r_max - 40.0;
                let val_to_r = |v: f64| -> f32 { (((v - r_min) / (r_max - r_min).max(1.0)).clamp(0.0, 1.0) as f32) * rad };
                let pol_to_px = |deg: f64, r_px: f32| -> Pos2 {
                    let th = deg.to_radians();
                    Pos2::new(center.x + (th.sin() as f32) * r_px, center.y - (th.cos() as f32) * r_px)
                };

                // Concentric dB rings (every 10 dB over 40 dB dynamic range)
                for step in 1..=4 {
                    let ring_db = r_min + step as f64 * 10.0;
                    let rr = val_to_r(ring_db);
                    painter.circle_stroke(center, rr, Stroke::new(if step == 4 { 1.3 } else { 0.85 }, if step == 4 { grid } else { grid_minor }));
                    painter.text(
                        Pos2::new(center.x + 4.0, center.y - rr + 2.0),
                        Align2::LEFT_TOP,
                        format!("{ring_db:.0}"),
                        FontId::monospace(9.5),
                        muted,
                    );
                }

                // Angular spokes every 30°
                for deg in (0..360).step_by(30) {
                    let outer = pol_to_px(deg as f64, rad);
                    painter.line_segment([center, outer], Stroke::new(0.75, grid_minor));
                    let lp = pol_to_px(deg as f64, rad + 15.0);
                    painter.text(lp, Align2::CENTER_CENTER, format!("{deg}°"), FontId::monospace(9.5), muted);
                }

                // Traces
                let mut best_hover: Option<(&PolarTrace, f64, f64, Pos2, f32)> = None;
                let hpos = resp.hover_pos();
                for &(idx, pt) in &visible {
                    let col = theme::series_line(idx, dark);
                    let dk = dash_kind_for_idx(idx);
                    let pts: Vec<Pos2> = pt
                        .angles_deg
                        .iter()
                        .zip(&pt.values_db)
                        .map(|(&a, &v)| pol_to_px(a, val_to_r(v)))
                        .collect();
                    match dk {
                        DashKind::Solid => {
                            painter.add(Shape::line(pts.clone(), Stroke::new(2.1, col)));
                        }
                        DashKind::Dashed => {
                            for seg in pts.chunks(2) {
                                if seg.len() == 2 {
                                    painter.line_segment([seg[0], seg[1]], Stroke::new(2.0, col));
                                }
                            }
                            if pts.len() >= 2 {
                                painter.add(Shape::line(pts.clone(), Stroke::new(0.85, col.gamma_multiply(0.35))));
                            }
                        }
                        DashKind::Dotted => {
                            if pts.len() >= 2 {
                                painter.add(Shape::line(pts.clone(), Stroke::new(0.8, col.gamma_multiply(0.35))));
                            }
                            for &p in pts.iter().step_by(2) {
                                painter.circle_filled(p, 1.8, col);
                            }
                        }
                    }
                    if let Some(hp) = hpos {
                        for (&a, &v) in pt.angles_deg.iter().zip(&pt.values_db) {
                            let sp = pol_to_px(a, val_to_r(v));
                            let d = sp.distance(hp);
                            if d < 22.0 && best_hover.is_none_or(|b| d < b.4) {
                                best_hover = Some((pt, a, v, sp, d));
                            }
                        }
                    }
                }
                if let Some((pt, a, v, sp, _)) = best_hover {
                    painter.circle_stroke(sp, 5.5, Stroke::new(1.8, theme::accent(dark)));
                    let tip = format!("{}\nθ = {:.1}°\n{} {}", pt.label, a, fmt2(v), pt.unit);
                    viewkit::tip(&painter, rect, sp, &tip, dark);
                }

                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(8.0, 2.0);
                    for (i, pt) in cache.polar.iter().enumerate() {
                        let is_off = hidden.contains(&pt.key);
                        let col = if is_off { theme::ink_muted(dark) } else { theme::series_line(i, dark) };
                        let lbl = format!("{} ({})", pt.label, pt.unit);
                        if legend_chip(ui, &lbl, col, dash_kind_for_idx(i), is_off, dark) {
                            if is_off {
                                hidden.remove(&pt.key);
                            } else {
                                hidden.insert(pt.key.clone());
                            }
                        }
                    }
                });
            },
        );
        self.hidden_polar = hidden;
        self.polar_waterfall = use_wf;
    }
}

fn draw_smith_card(
    ui: &mut egui::Ui,
    cache: &RfCache,
    h: f32,
    smith_port_idx: &mut usize,
    smith_comp: &mut String,
) {
    let dark = ui.visuals().dark_mode;
    let z0 = cache.z0_ohm.unwrap_or(50.0);
    let subtitle = format!("Normalized to Z0 = {} Ω", fmt2(z0));
    let port_idx_snap = *smith_port_idx;
    viewkit::viz_card(
        ui,
        "Smith chart",
        Some(&subtitle),
        |ui| {
            if cache.refl_ports.len() > 1 {
                let cur = cache
                    .refl_ports
                    .get(*smith_port_idx)
                    .map(|(_, p)| format!("S{p}{p}"))
                    .unwrap_or_default();
                egui::ComboBox::from_id_salt("rf_smith_port")
                    .selected_text(cur)
                    .width(72.0)
                    .show_ui(ui, |ui| {
                        for (i, (comp, p)) in cache.refl_ports.iter().enumerate() {
                            let lbl = if comp.is_empty() {
                                format!("S{p}{p}")
                            } else {
                                format!("S{p}{p} ({comp})")
                            };
                            if ui.selectable_value(smith_port_idx, i, lbl).clicked() {
                                *smith_comp = comp.clone();
                                ui.ctx().request_repaint();
                            }
                        }
                    });
            }
        },
        |ui| {
            let w = ui.available_width().max(220.0);
            let (resp, painter) = ui.allocate_painter(Vec2::new(w, h), Sense::hover());
            let rect = resp.rect;
            let bg = theme::panel_fill(dark);
            let grid = theme::border_default(dark);
            let grid_minor = theme::border_subtle(dark);
            let ink = theme::ink_primary(dark);
            let muted = theme::ink_muted(dark);
            painter.rect_filled(rect, CornerRadius::same(theme::r_sm()), bg);

            let rad = (rect.width().min(rect.height()) * 0.43).max(40.0);
            let center = rect.center();
            let to_px = |gr: f64, gi: f64| -> Pos2 {
                Pos2::new(center.x + (gr as f32) * rad, center.y - (gi as f32) * rad)
            };
            let painter = painter.with_clip_rect(rect);

            // Background tint inside |Γ| <= 1
            let disk_fill = if dark {
                Color32::from_white_alpha(6)
            } else {
                Color32::from_black_alpha(5)
            };
            painter.circle_filled(center, rad, disk_fill);

            // Real axis
            painter.line_segment([to_px(-1.0, 0.0), to_px(1.0, 0.0)], Stroke::new(1.0, grid));

            // Constant normalized resistance circles: r = 0.2, 0.5, 1, 2, 5
            for &rv in &[0.2_f64, 0.5, 1.0, 2.0, 5.0] {
                let cx_g = rv / (rv + 1.0);
                let rr = (1.0 / (rv + 1.0)) as f32 * rad;
                let stroke_w = if (rv - 1.0).abs() < 1e-6 { 1.25 } else { 0.85 };
                let col = if (rv - 1.0).abs() < 1e-6 { grid } else { grid_minor };
                painter.circle_stroke(to_px(cx_g, 0.0), rr, Stroke::new(stroke_w, col));
                let lbl_pos = to_px((rv - 1.0) / (rv + 1.0), 0.0);
                painter.text(
                    Pos2::new(lbl_pos.x + 2.0, lbl_pos.y + 3.0),
                    Align2::LEFT_TOP,
                    format!("{rv}"),
                    FontId::monospace(9.5),
                    muted,
                );
            }

            // Constant normalized reactance arcs: x = ±0.2, ±0.5, ±1, ±2, ±5 (exact interior span)
            for &xv in &[0.2_f64, 0.5, 1.0, 2.0, 5.0] {
                let span = 2.0 * xv.atan();
                for sign in [1.0_f64, -1.0] {
                    let x = sign * xv;
                    let r_arc = 1.0 / xv;
                    let cy_g = 1.0 / x;
                    let n_seg = 64usize;
                    let mut pts: Vec<Pos2> = Vec::with_capacity(n_seg + 1);
                    for k in 0..=n_seg {
                        let t = k as f64 / n_seg as f64;
                        let theta = -sign * (std::f64::consts::FRAC_PI_2 + t * span);
                        let gr = 1.0 + r_arc * theta.cos();
                        let gi = cy_g + r_arc * theta.sin();
                        pts.push(to_px(gr, gi));
                    }
                    painter.add(Shape::line(pts, Stroke::new(0.75, grid_minor)));
                    // Rim label at intersection with |Γ| = 1
                    let denom = x * x + 1.0;
                    let gr_rim = (x * x - 1.0) / denom;
                    let gi_rim = 2.0 * x / denom;
                    let rim_p = to_px(gr_rim * 1.07, gi_rim * 1.07);
                    let s_lbl = if sign > 0.0 { format!("+j{xv}") } else { format!("−j{xv}") };
                    painter.text(rim_p, Align2::CENTER_CENTER, s_lbl, FontId::monospace(9.0), muted);
                }
            }

            // Unit circle |Γ| = 1
            painter.circle_stroke(center, rad, Stroke::new(1.5, grid));

            // Locate selected reflection S{p}{p}
            let trace = cache.refl_ports.get(port_idx_snap).and_then(|(comp, port)| {
                cache.sparams.iter().find(|t| &t.comp == comp && t.row == *port && t.col == *port)
            });
            let Some(tr) = trace.filter(|t| !t.gamma.is_empty()) else {
                let msg = if trace.is_some() {
                    "Scalar magnitude only — complex phase arg(Sii) required for Smith chart"
                } else {
                    "No reflection parameter Sii in this case"
                };
                let gl = painter.layout_no_wrap(msg.into(), FontId::proportional(11.0), muted);
                let rr = Align2::CENTER_CENTER.anchor_size(center, gl.size()).expand(6.0);
                painter.rect_filled(rr, CornerRadius::same(4), theme::scrim_fill(dark));
                painter.galley(rr.min + Vec2::splat(6.0), gl, muted);
                return;
            };

            // Draw frequency-colored trajectory
            let n = tr.gamma.len();
            let denom = (n.saturating_sub(1)).max(1) as f64;
            for i in 0..n.saturating_sub(1) {
                let g0 = tr.gamma[i];
                let g1 = tr.gamma[i + 1];
                if g0[0].is_finite() && g0[1].is_finite() && g1[0].is_finite() && g1[1].is_finite() {
                    let t01 = (i as f64) / denom;
                    let [cr, cg, cb] = omp::colormap::eval_rgb(omp::colormap::Colormap::Viridis, t01);
                    let col = Color32::from_rgb(cr, cg, cb);
                    painter.line_segment([to_px(g0[0], g0[1]), to_px(g1[0], g1[1])], Stroke::new(2.3, col));
                }
            }
            if let Some(&g_start) = tr.gamma.first().filter(|g| g[0].is_finite() && g[1].is_finite()) {
                let [cr, cg, cb] = omp::colormap::eval_rgb(omp::colormap::Colormap::Viridis, 0.0);
                painter.circle_filled(to_px(g_start[0], g_start[1]), 4.0, Color32::from_rgb(cr, cg, cb));
            }
            if let Some(&g_end) = tr.gamma.last().filter(|g| g[0].is_finite() && g[1].is_finite()) {
                let [cr, cg, cb] = omp::colormap::eval_rgb(omp::colormap::Colormap::Viridis, 1.0);
                let col = Color32::from_rgb(cr, cg, cb);
                let pe = to_px(g_end[0], g_end[1]);
                painter.circle_filled(pe, 4.5, col);
                painter.circle_stroke(pe, 4.5, Stroke::new(1.2, ink));
            }

            // Frequency color key at bottom-left
            if let (Some(&f0), Some(&f1)) = (tr.freq.first(), tr.freq.last()) {
                let lbl = format!("{} → {}", fmt_freq(f0), fmt_freq(f1));
                let bar_w = 64.0_f32;
                let bx = rect.left() + 10.0;
                let by = rect.bottom() - 18.0;
                for s in 0..16 {
                    let t01 = s as f64 / 15.0;
                    let [cr, cg, cb] = omp::colormap::eval_rgb(omp::colormap::Colormap::Viridis, t01);
                    let seg = Rect::from_min_size(Pos2::new(bx + s as f32 * (bar_w / 16.0), by), Vec2::new(bar_w / 16.0 + 0.5, 6.0));
                    painter.rect_filled(seg, CornerRadius::ZERO, Color32::from_rgb(cr, cg, cb));
                }
                painter.text(Pos2::new(bx + bar_w + 6.0, by + 3.0), Align2::LEFT_CENTER, lbl, FontId::monospace(9.5), muted);
            }

            // Interactive hover readout
            if let Some(pos) = resp.hover_pos() {
                let mut best: Option<(usize, f32)> = None;
                for (i, g) in tr.gamma.iter().enumerate() {
                    if g[0].is_finite() && g[1].is_finite() {
                        let d = to_px(g[0], g[1]).distance(pos);
                        if d < 26.0 && best.is_none_or(|b| d < b.1) {
                            best = Some((i, d));
                        }
                    }
                }
                if let Some((i, _)) = best {
                    let g = tr.gamma[i];
                    let sp = to_px(g[0], g[1]);
                    painter.circle_stroke(sp, 6.0, Stroke::new(1.8, theme::accent(dark)));
                    let f = tr.freq[i];
                    let db = tr.mag_db[i];
                    let deg = tr.phase_deg.as_ref().map(|p| p[i]).unwrap_or(0.0);
                    let mag = (g[0] * g[0] + g[1] * g[1]).sqrt();
                    let vswr = if mag < 0.9999 { (1.0 + mag) / (1.0 - mag) } else { f64::INFINITY };
                    let dr = 1.0 - g[0];
                    let di = -g[1];
                    let denom_z = dr * dr + di * di;
                    let z_str = if denom_z > 1e-10 {
                        let nr = 1.0 + g[0];
                        let ni = g[1];
                        let zr = z0 * (nr * dr + ni * di) / denom_z;
                        let zi = z0 * (ni * dr - nr * di) / denom_z;
                        if zi >= 0.0 {
                            format!("{zr:.1} + j{zi:.1} Ω")
                        } else {
                            format!("{zr:.1} − j{:.1} Ω", zi.abs())
                        }
                    } else {
                        "∞ Ω".into()
                    };
                    let vswr_str = if vswr.is_finite() { format!("{vswr:.2}") } else { "∞".into() };
                    let tip = format!(
                        "{} @ {}\n|S| = {} dB   ∠S = {}°\nVSWR = {vswr_str}\nZ = {z_str}",
                        tr.label,
                        fmt_freq(f),
                        fmt2(db),
                        fmt2(deg),
                    );
                    viewkit::tip(&painter, rect, sp, &tip, dark);
                }
            }
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_sparam_card(
    ui: &mut egui::Ui,
    cache: &RfCache,
    h: f32,
    reset: bool,
    hidden: &mut BTreeSet<String>,
    can_wf: bool,
    multi_case: bool,
    sparam_wf: &mut bool,
    sparam_wf_label: &mut String,
    wf_data: Option<&WaterfallData>,
) {
    let dark = ui.visuals().dark_mode;
    let (f_div, f_unit) = cache.freq_scale;
    let card_reset = std::cell::Cell::new(reset);
    let mut use_wf = *sparam_wf && can_wf;
    let use_wf_snap = use_wf;

    viewkit::chart_card(
        ui,
        "S-parameter response",
        Some(if use_wf_snap { "Waterfall · dB" } else { "dB" }),
        |ui| {
            if use_wf_snap && multi_case && cache.sparams.len() > 1 {
                egui::ComboBox::from_id_salt("rf_sparam_wf_sel")
                    .selected_text(sparam_wf_label.as_str())
                    .width(72.0)
                    .show_ui(ui, |ui| {
                        for sp in &cache.sparams {
                            ui.selectable_value(sparam_wf_label, sp.label.clone(), &sp.label);
                        }
                    });
            }
            if can_wf && viewkit::segmented(ui, &mut use_wf, &[(false, "2D"), (true, "Waterfall")]) {
                ui.ctx().request_repaint();
            }
            if !use_wf_snap && ui.small_button("Fit").on_hover_text("Reset plot bounds").clicked() {
                card_reset.set(true);
            }
        },
        |ui| {
            if use_wf_snap {
                if let Some(wf) = wf_data {
                    waterfall::show_waterfall(ui, "rf_sparam_wf", wf, h, WaterfallStyle::Ridge3d);
                } else {
                    ui.label(RichText::new("Need at least two matching S-parameter traces for waterfall view.").small().weak());
                }
                return;
            }
            let mut plot = viewkit::plot(("rf_sparam_plot", f_unit)).height(h);
            if card_reset.get() {
                plot = plot.reset();
            }
            let resp = plot.show(ui, |pu| {
                let mut hv = Hover::begin(pu, None);
                for (i, sp) in cache.sparams.iter().enumerate() {
                    let key = format!("{}|{}", sp.comp, sp.label);
                    if hidden.contains(&key) {
                        continue;
                    }
                    let pts: Vec<[f64; 2]> = sp
                        .freq
                        .iter()
                        .zip(&sp.mag_db)
                        .filter(|(f, y)| f.is_finite() && y.is_finite())
                        .map(|(&f, &y)| [f / f_div, y])
                        .collect();
                    if pts.is_empty() {
                        continue;
                    }
                    hv.line(pu, sp.label.clone(), theme::series_line(i, dark), 2.0, line_style_for_idx(i), "dB", pts);
                }
                hv
            });
            resp.inner.paint(ui, &resp.transform, "f", f_unit);
            ui.add_space(4.0);
            // Atomic swatch + label legend chips wrap cleanly without clipping.
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(8.0, 3.0);
                for (i, sp) in cache.sparams.iter().enumerate() {
                    let key = format!("{}|{}", sp.comp, sp.label);
                    let is_off = hidden.contains(&key);
                    let col = if is_off { theme::ink_muted(dark) } else { theme::series_line(i, dark) };
                    if legend_chip(ui, &sp.label, col, dash_kind_for_idx(i), is_off, dark) {
                        if is_off {
                            hidden.remove(&key);
                        } else {
                            hidden.insert(key);
                        }
                    }
                }
            });
        },
    );
    *sparam_wf = use_wf;
}

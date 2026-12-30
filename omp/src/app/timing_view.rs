//! Digital Timing / Logic Analyzer viewer (`RTab::Timing`).
//!
//! Renders stacked stepped/piecewise-linear digital waveforms with V_IL..V_IH threshold shading
//! and indeterminate-level amber hatching, decoded multi-bit bus lanes (Hex, Binary, Unsigned,
//! Signed) using `LogicVizMeta::buses`, setup/hold timing violation markers (`LogicVizMeta::violations`),
//! dual interactive time cursors, and automated timing/delay readouts (t_r, t_f, t_pLH, t_pHL,
//! frequency, period, duty cycle).

use super::icons;
use super::viewer_layout;
use super::theme as app_theme;
use super::viewkit::{self, fmt_time, fmt2, theme};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind, Vec2,
};
use omp::circuit::viz::{LogicBusMeta, LogicVizMeta};
use omp::run::CaseResult;
use std::collections::{BTreeSet, HashMap};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BusRadix {
    Hex,
    Bin,
    Unsigned,
    Signed,
}

impl BusRadix {
    pub const ALL: [BusRadix; 4] = [BusRadix::Hex, BusRadix::Bin, BusRadix::Unsigned, BusRadix::Signed];

    pub fn name(self) -> &'static str {
        match self {
            BusRadix::Hex => "Hex",
            BusRadix::Bin => "Bin",
            BusRadix::Unsigned => "Dec",
            BusRadix::Signed => "Signed",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "bin" | "binary" => BusRadix::Bin,
            "dec" | "uint" | "unsigned" => BusRadix::Unsigned,
            "int" | "signed" => BusRadix::Signed,
            _ => BusRadix::Hex,
        }
    }

    pub fn format(self, val: u64, bits: usize) -> String {
        match self {
            BusRadix::Hex => {
                let digits = bits.div_ceil(4).max(1);
                format!("0x{:0w$X}", val, w = digits)
            }
            BusRadix::Bin => format!("0b{:0w$b}", val, w = bits.max(1)),
            BusRadix::Unsigned => format!("{val}"),
            BusRadix::Signed => {
                let shift = 64usize.saturating_sub(bits.clamp(1, 64));
                let sval = ((val << shift) as i64) >> shift;
                format!("{sval}")
            }
        }
    }
}

fn is_power_switch_kind(kind: &str) -> bool {
    matches!(
        kind,
        "el_inverter3" | "el_half_bridge" | "el_hbridge" | "el_mosfet" | "el_igbt" | "el_switch"
    )
}

fn is_power_switch_channel(name: &str) -> bool {
    matches!(name, "duty" | "output voltage" | "voltage Vds" | "gate" | "state")
        || name.ends_with(" duty")
        || name.ends_with(" output voltage")
        || name.ends_with(" voltage Vds")
        || name.ends_with(" gate")
        || name.ends_with(" state")
}

fn is_plc_digital_io(name: &str, unit: &str) -> bool {
    name.starts_with("io:") && matches!(unit.trim(), "-" | "" | "bool" | "1" | "V")
}

fn is_ctl_timing_channel(name: &str, unit: &str) -> bool {
    name == "state_id"
        || (name == "state" && matches!(unit.trim(), "-" | "" | "1"))
        || is_plc_digital_io(name, unit)
}

pub fn has_data(r: &CaseResult) -> bool {
    if r.kind != omp::model::StudyKind::Transient || r.sample_count() < 2 {
        return false;
    }
    let has_meta =
        r.circ.as_ref().is_some_and(|c| c.logic_meta.is_some() && (r.sample_count() > 0 || !c.frames.is_empty()));
    let has_logic_comp_ch = r.circ.as_ref().is_some_and(|c| {
        let mut logic_names = BTreeSet::new();
        let mut comp_schmitt_names = BTreeSet::new();
        let mut pwm_names = BTreeSet::new();
        let mut therm_names = BTreeSet::new();
        let mut power_names = BTreeSet::new();
        for g in &c.layout.comps {
            match g.kind.as_str() {
                "el_gate" | "el_dff" | "el_dlatch" | "el_clock" | "el_pattern" | "el_adc" | "el_dac" | "el_nmos"
                | "el_pmos" => {
                    logic_names.insert(g.name.as_str());
                }
                "el_comparator" | "el_schmitt" => {
                    logic_names.insert(g.name.as_str());
                    comp_schmitt_names.insert(g.name.as_str());
                }
                "el_pwm" => {
                    pwm_names.insert(g.name.as_str());
                }
                "el_thermostat" => {
                    therm_names.insert(g.name.as_str());
                }
                k if is_power_switch_kind(k) => {
                    power_names.insert(g.name.as_str());
                }
                _ => {}
            }
        }
        let has_cmos_stim = c.layout.comps.iter().any(|g| matches!(g.kind.as_str(), "el_nmos" | "el_pmos"))
            && c.layout.comps.iter().any(|g| g.kind == "el_vsource" && matches!(g.wave.as_str(), "pulse" | "fn"));
        has_cmos_stim
            || r.channels.iter().any(|ch| {
                let comp = ch.comp.as_str();
                let name = ch.name.as_str();
                (logic_names.contains(comp)
                    && matches!(name, "logic_out" | "logic_q" | "logic" | "bus" | "code" | "violations"))
                    || (comp_schmitt_names.contains(comp) && matches!(name, "state" | "vout"))
                    || (pwm_names.contains(comp) && name == "voltage")
                    || (therm_names.contains(comp) && matches!(name, "contacts closed" | "switching operations"))
                    || (power_names.contains(comp) && is_power_switch_channel(name))
            })
    });
    let has_ctl_ch = r.channels.iter().any(|ch| is_ctl_timing_channel(&ch.name, &ch.unit));
    has_meta || has_logic_comp_ch || has_ctl_ch
}

/// Extracted timing signal (voltage or logic trace aligned with `time`).
struct SigInfo {
    idx: usize,
    label: String,
    #[allow(dead_code)]
    comp: String,
    #[allow(dead_code)]
    name: String,
    unit: String,
    is_voltage: bool,
    is_logic: bool,
}

fn collect_signals(r: &CaseResult) -> Vec<SigInfo> {
    let mut out = Vec::new();
    let (logic_comps, pwm_comps, therm_comps, power_comps, cmos_comps, stim_comps, has_digital_ctx) =
        if let Some(c) = &r.circ {
            let mut lc = BTreeSet::new();
            let mut pwmc = BTreeSet::new();
            let mut thc = BTreeSet::new();
            let mut pwc = BTreeSet::new();
            let mut cc = BTreeSet::new();
            let mut sc = BTreeSet::new();
            let mut has_dig = c.logic_meta.is_some();
            for g in &c.layout.comps {
                match g.kind.as_str() {
                    "el_gate" | "el_dff" | "el_dlatch" | "el_clock" | "el_pattern" | "el_adc" | "el_dac"
                    | "el_comparator" | "el_schmitt" => {
                        lc.insert(g.name.as_str());
                        has_dig = true;
                    }
                    "el_pwm" => {
                        pwmc.insert(g.name.as_str());
                    }
                    "el_thermostat" => {
                        thc.insert(g.name.as_str());
                    }
                    k if is_power_switch_kind(k) => {
                        pwc.insert(g.name.as_str());
                    }
                    "el_nmos" | "el_pmos" => {
                        cc.insert(g.name.as_str());
                    }
                    "el_vsource" if matches!(g.wave.as_str(), "pulse" | "fn") => {
                        sc.insert(g.name.as_str());
                    }
                    _ => {}
                }
            }
            if !cc.is_empty()
                && (!sc.is_empty()
                    || lc.iter().any(|n| {
                        c.layout
                            .comps
                            .iter()
                            .any(|g| g.name == *n && matches!(g.kind.as_str(), "el_clock" | "el_pattern"))
                    }))
            {
                has_dig = true;
            }
            (lc, pwmc, thc, pwc, cc, sc, has_dig)
        } else {
            (
                BTreeSet::new(),
                BTreeSet::new(),
                BTreeSet::new(),
                BTreeSet::new(),
                BTreeSet::new(),
                BTreeSet::new(),
                false,
            )
        };

    for (i, ch) in r.channels.iter().enumerate() {
        let is_v = ch.unit == "V";
        let ln = ch.name.as_str();
        let comp = ch.comp.as_str();
        let is_dig = logic_comps.contains(comp);
        let is_pwm = pwm_comps.contains(comp) && ln == "voltage";
        let is_therm = therm_comps.contains(comp) && matches!(ln, "contacts closed" | "switching operations");
        let is_power = power_comps.contains(comp) && is_power_switch_channel(ln);
        let is_cmos = has_digital_ctx && cmos_comps.contains(comp);
        let is_stim = has_digital_ctx && stim_comps.contains(comp);
        let is_ctl = is_ctl_timing_channel(ln, &ch.unit);
        let is_bit =
            ln.strip_prefix('b').is_some_and(|rest| !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()));
        let is_logic = (is_v
            && (is_dig
                || (is_cmos && ln != "Vbs")
                || (is_stim && ln == "voltage")
                || (is_dig && (matches!(ln, "vout" | "q" | "qn" | "vin" | "out") || is_bit))))
            || (is_dig && matches!(ln, "logic_out" | "logic_q" | "logic" | "state"))
            || is_pwm
            || is_therm
            || is_power
            || is_ctl;
        out.push(SigInfo {
            idx: i,
            label: format!("{}.{}", ch.comp, ch.name),
            comp: ch.comp.clone(),
            name: ch.name.clone(),
            unit: ch.unit.clone(),
            is_voltage: is_v,
            is_logic,
        });
    }
    out
}

/// Interpolate a trace `y` sampled at `t` at arbitrary `tq`.
fn sample_at(t: &[f64], y: &[f64], tq: f64) -> f64 {
    if t.is_empty() || y.is_empty() {
        return 0.0;
    }
    let n = t.len().min(y.len());
    if tq <= t[0] {
        return y[0];
    }
    if tq >= t[n - 1] {
        return y[n - 1];
    }
    let i = t[..n].partition_point(|&x| x < tq);
    if i == 0 {
        return y[0];
    }
    let dt = t[i] - t[i - 1];
    if dt <= 0.0 {
        return y[i];
    }
    let a = ((tq - t[i - 1]) / dt).clamp(0.0, 1.0);
    y[i - 1] + a * (y[i] - y[i - 1])
}

/// First upward (`rising = true`) or downward (`rising = false`) crossing of `thresh` after `t_min`.
fn crossings(t: &[f64], y: &[f64], thresh: f64, rising: bool) -> Vec<f64> {
    let mut out = Vec::new();
    let n = t.len().min(y.len());
    for i in 1..n {
        let (y0, y1) = (y[i - 1], y[i]);
        if !y0.is_finite() || !y1.is_finite() {
            continue;
        }
        let hit = if rising { y0 < thresh && y1 >= thresh } else { y0 > thresh && y1 <= thresh };
        if hit {
            let dy = y1 - y0;
            let frac = if dy.abs() > 1e-18 { ((thresh - y0) / dy).clamp(0.0, 1.0) } else { 0.5 };
            out.push(t[i - 1] + frac * (t[i] - t[i - 1]));
        }
    }
    out
}

struct EdgeStats {
    tr: Option<f64>,
    tf: Option<f64>,
    freq: Option<f64>,
    #[allow(dead_code)]
    period: Option<f64>,
    duty: Option<f64>,
    #[allow(dead_code)]
    v_min: f64,
    #[allow(dead_code)]
    v_max: f64,
}

fn compute_edge_stats(t: &[f64], y: &[f64], v_lo: f64, v_hi: f64) -> EdgeStats {
    let (mut vmin, mut vmax) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in y {
        if v.is_finite() {
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
    }
    if !vmin.is_finite() {
        return EdgeStats { tr: None, tf: None, freq: None, period: None, duty: None, v_min: 0.0, v_max: 0.0 };
    }
    let lo = v_lo.min(v_hi);
    let hi = v_lo.max(v_hi);
    let span = (hi - lo).max(1e-9);
    let v10 = lo + 0.1 * span;
    let v50 = lo + 0.5 * span;
    let v90 = lo + 0.9 * span;

    let r10 = crossings(t, y, v10, true);
    let r90 = crossings(t, y, v90, true);
    let tr = r90.iter().rev().find_map(|&t1| r10.iter().rev().find(|&&t0| t0 <= t1).map(|&t0| t1 - t0));

    let f90 = crossings(t, y, v90, false);
    let f10 = crossings(t, y, v10, false);
    let tf = f10.iter().rev().find_map(|&t1| f90.iter().rev().find(|&&t0| t0 <= t1).map(|&t0| t1 - t0));

    let r50 = crossings(t, y, v50, true);
    let f50 = crossings(t, y, v50, false);
    let period = if r50.len() >= 2 {
        let n = r50.len();
        Some(r50[n - 1] - r50[n - 2])
    } else if f50.len() >= 2 {
        let n = f50.len();
        Some(f50[n - 1] - f50[n - 2])
    } else {
        None
    };
    let freq = period.filter(|&p| p > 0.0).map(|p| 1.0 / p);
    let duty = if let Some(per) = period.filter(|&p| p > 0.0) {
        r50.iter().rev().find_map(|&tr0| {
            f50.iter().find(|&&tf0| tf0 > tr0 && tf0 - tr0 <= per).map(|&tf0| ((tf0 - tr0) / per).clamp(0.0, 1.0))
        })
    } else {
        None
    };
    EdgeStats { tr, tf, freq, period, duty, v_min: vmin, v_max: vmax }
}

fn prop_delay(t: &[f64], y_in: &[f64], y_out: &[f64], v_mid: f64, out_rising: bool) -> Option<f64> {
    let out_edges = crossings(t, y_out, v_mid, out_rising);
    let in_all_r = crossings(t, y_in, v_mid, true);
    let in_all_f = crossings(t, y_in, v_mid, false);
    let mut in_edges: Vec<f64> = in_all_r.into_iter().chain(in_all_f).collect();
    in_edges.sort_by(|a, b| a.total_cmp(b));
    for &to in out_edges.iter().rev() {
        if let Some(&ti) = in_edges.iter().rev().find(|&&ti| ti <= to) {
            return Some(to - ti);
        }
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BusWord {
    Known(u64),
    Unknown,
}

struct BusSeg {
    t0: f64,
    t1: f64,
    word: BusWord,
}

fn decode_bus(r: &CaseResult, bus: &LogicBusMeta, v_il: f64, v_ih: f64) -> Vec<BusSeg> {
    let t = r.time_cow();
    if t.len() < 2 || bus.bits.is_empty() {
        return Vec::new();
    }
    // Look up bit channels `comp.b0`, `comp.b1`, ...
    let bit_chans: Vec<Option<std::borrow::Cow<'_, [f64]>>> = bus
        .bits
        .iter()
        .map(|b| r.channels.iter().position(|ch| ch.comp == bus.comp && ch.name == *b).map(|ci| r.channel_cow(ci)))
        .collect();
    let has_bits = bit_chans.iter().any(|c| c.is_some());
    let fallback_bus = r
        .channels
        .iter()
        .position(|ch| ch.comp == bus.comp && matches!(ch.name.as_str(), "bus" | "code"))
        .map(|ci| r.channel_cow(ci));

    let mut segs: Vec<BusSeg> = Vec::new();
    let mut cur_word: Option<BusWord> = None;
    let mut cur_t0 = t[0];

    for (si, &ti) in t.iter().enumerate() {
        let word = if has_bits {
            let mut val = 0u64;
            let mut unk = false;
            for (bi, ch_opt) in bit_chans.iter().enumerate() {
                if bi >= 64 {
                    break;
                }
                if let Some(d) = ch_opt {
                    let v = d.get(si).copied().unwrap_or(0.0);
                    if !v.is_finite() || (v >= v_il && v <= v_ih) {
                        unk = true;
                        break;
                    } else if v > v_ih {
                        val |= 1u64 << bi;
                    }
                }
            }
            if unk { BusWord::Unknown } else { BusWord::Known(val) }
        } else if let Some(d) = &fallback_bus {
            let v = d.get(si).copied().unwrap_or(0.0);
            if v.is_finite() && v >= 0.0 { BusWord::Known(v.round() as u64) } else { BusWord::Unknown }
        } else {
            BusWord::Unknown
        };

        match cur_word {
            None => {
                cur_word = Some(word);
                cur_t0 = ti;
            }
            Some(w) if w != word => {
                segs.push(BusSeg { t0: cur_t0, t1: ti, word: w });
                cur_word = Some(word);
                cur_t0 = ti;
            }
            _ => {}
        }
    }
    if let Some(w) = cur_word {
        segs.push(BusSeg { t0: cur_t0, t1: *t.last().unwrap_or(&cur_t0), word: w });
    }
    segs
}

#[derive(Clone)]
struct EdgeSummary {
    tplh: Option<f64>,
    tphl: Option<f64>,
    tr: Option<f64>,
    tf: Option<f64>,
    freq: Option<f64>,
    duty: Option<f64>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum TimingLaneMode {
    #[default]
    All,
    Bus,
    Bits,
}

pub struct TimingView {
    /// Selected signal indices into `r.channels`.
    pub sel_sigs: BTreeSet<usize>,
    /// Selected bus indices into `LogicVizMeta::buses`.
    pub sel_buses: BTreeSet<usize>,
    /// Per-bus radix overrides.
    pub bus_radix: HashMap<usize, BusRadix>,
    pub show_analog: bool,
    pub show_violations: bool,
    pub shade_indeterminate: bool,
    /// Override thresholds (initialized from `LogicVizMeta`).
    pub vdd: f64,
    pub vss: f64,
    pub vil_frac: f64,
    pub vih_frac: f64,
    /// Dual time cursors A and B.
    pub cursor_a: f64,
    pub cursor_b: f64,
    /// Reference input and target output channel indices for propagation delay readout.
    pub delay_in: Option<usize>,
    pub delay_out: Option<usize>,
    /// Snap cursor clicks/drags to nearest logic threshold crossing on the hovered signal.
    pub snap_edges: bool,
    /// Lane display mode (`All`, `Bus`, `Bits`).
    lane_mode: TimingLaneMode,
    /// Playhead transport state driving `cursor_a`.
    playing: bool,
    looping: bool,
    play_speed: f32,
    play_accum: f32,
    play_frame: usize,
    /// Sidebar filter query for buses and signals.
    tree_search: String,
    /// Visible time window `[t_lo, t_hi]`.
    t_view: (f64, f64),
    /// Show the whole time window on the next frame.
    fit_next: bool,
    init: Option<(usize, usize, usize, usize)>,
    bus_cache_key: Option<(usize, usize, u64, u64)>,
    bus_cache: HashMap<usize, Vec<BusSeg>>,
    edge_cache: Option<((usize, usize, Option<usize>, Option<usize>, u64, u64, u64, u64), EdgeSummary)>,
}

impl Default for TimingView {
    fn default() -> Self {
        Self {
            sel_sigs: BTreeSet::new(),
            sel_buses: BTreeSet::new(),
            bus_radix: HashMap::new(),
            show_analog: false,
            show_violations: true,
            shade_indeterminate: true,
            vdd: 1.8,
            vss: 0.0,
            vil_frac: 0.3,
            vih_frac: 0.7,
            cursor_a: 0.0,
            cursor_b: 0.0,
            delay_in: None,
            delay_out: None,
            snap_edges: false,
            lane_mode: TimingLaneMode::All,
            playing: false,
            looping: true,
            play_speed: 1.0,
            play_accum: 0.0,
            play_frame: 0,
            tree_search: String::new(),
            t_view: (0.0, 1.0),
            fit_next: false,
            init: None,
            bus_cache_key: None,
            bus_cache: HashMap::new(),
            edge_cache: None,
        }
    }
}

impl TimingView {
    pub fn refit(&mut self) {
        self.init = None;
        self.bus_cache_key = None;
        self.bus_cache.clear();
        self.edge_cache = None;
    }

    /// Shows the whole time window again (selection and cursors stay).
    pub fn reset_views(&mut self) {
        self.fit_next = true;
    }

    pub fn reset(&mut self, results: &[CaseResult]) {
        self.refit();
        if let Some(r) = results.first() {
            self.ensure_init(r.case, r);
        }
    }

    fn ensure_init(&mut self, case: usize, r: &CaseResult) {
        let sk = r.store_key();
        let sk_hash = (sk.store_id() as usize).wrapping_mul(31) ^ (sk.generation() as usize);
        let key = (case, r.channels.len(), r.sample_count(), sk_hash);
        if self.init == Some(key) {
            return;
        }
        self.init = Some(key);
        self.bus_cache_key = None;
        self.bus_cache.clear();
        self.edge_cache = None;
        self.sel_sigs.clear();
        self.sel_buses.clear();
        self.bus_radix.clear();

        let meta = r.circ.as_ref().and_then(|c| c.logic_meta.as_ref());
        if let Some(m) = meta {
            self.vdd = m.vdd;
            self.vss = m.vss;
            if self.vdd <= self.vss + 1e-3 {
                self.vdd = self.vss + 1.8;
            }
            self.vil_frac = m.vil_frac.clamp(0.05, 0.49);
            self.vih_frac = m.vih_frac.clamp(self.vil_frac + 0.02, 0.95);
            for (bi, b) in m.buses.iter().enumerate() {
                self.sel_buses.insert(bi);
                self.bus_radix.insert(bi, BusRadix::from_str(&b.radix));
            }
        } else {
            self.vdd = 1.8;
            self.vss = 0.0;
            self.vil_frac = 0.3;
            self.vih_frac = 0.7;
        }

        let sigs = collect_signals(r);
        let is_zero = |idx: usize| {
            if let Some(cs) = r.channel_summary(idx) {
                return cs.finite_count == 0
                    || (cs.min.abs() <= viewkit::NEAR_ZERO_TOL && cs.max.abs() <= viewkit::NEAR_ZERO_TOL);
            }
            let d = r.channel_cow(idx);
            !d.is_empty() && viewkit::is_near_zero_slice(&d)
        };
        for s in &sigs {
            if s.is_logic && s.is_voltage && !is_zero(s.idx) && self.sel_sigs.len() < 12 {
                self.sel_sigs.insert(s.idx);
            }
        }
        if self.sel_sigs.is_empty() {
            for s in &sigs {
                if s.is_logic && s.is_voltage && self.sel_sigs.len() < 12 {
                    self.sel_sigs.insert(s.idx);
                }
            }
        }
        if self.sel_sigs.is_empty() {
            for s in &sigs {
                if s.is_logic && !is_zero(s.idx) && self.sel_sigs.len() < 8 {
                    self.sel_sigs.insert(s.idx);
                }
            }
        }
        if self.sel_sigs.is_empty() {
            for s in &sigs {
                if s.is_logic && self.sel_sigs.len() < 8 {
                    self.sel_sigs.insert(s.idx);
                }
            }
        }
        let logic_v: Vec<usize> = sigs.iter().filter(|s| s.is_logic && s.is_voltage).map(|s| s.idx).collect();
        self.delay_in = logic_v.first().copied();
        self.delay_out = logic_v.get(1).copied().or(self.delay_in);

        let n_samples = r.sample_count();
        let t0 = r.time_at(0).unwrap_or(0.0);
        let t1 = n_samples.checked_sub(1).and_then(|i| r.time_at(i)).unwrap_or(1.0);
        let span = (t1 - t0).max(1e-18);
        self.t_view = (t0, t0 + span);
        self.cursor_a = t0 + 0.25 * span;
        self.cursor_b = t0 + 0.50 * span;
    }

    fn thresholds(&self) -> (f64, f64) {
        let span = (self.vdd - self.vss).max(1e-6);
        (self.vss + self.vil_frac * span, self.vss + self.vih_frac * span)
    }

    fn reset_thresholds(&mut self, meta: Option<&LogicVizMeta>) {
        if let Some(m) = meta {
            self.vdd = m.vdd;
            self.vss = m.vss;
            if self.vdd <= self.vss + 1e-3 {
                self.vdd = self.vss + 1.8;
            }
            self.vil_frac = m.vil_frac.clamp(0.05, 0.49);
            self.vih_frac = m.vih_frac.clamp(self.vil_frac + 0.02, 0.95);
        } else {
            self.vdd = 1.8;
            self.vss = 0.0;
            self.vil_frac = 0.3;
            self.vih_frac = 0.7;
        }
    }

    pub fn tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        self.ensure_init(r.case, r);
        let dark = ui.visuals().dark_mode;
        let meta: Option<&LogicVizMeta> = r.circ.as_ref().and_then(|c| c.logic_meta.as_ref());
        let sigs = collect_signals(r);

        // Thresholds popover + quick display toggles
        ui.horizontal_wrapped(|ui| {
            let btn = ui
                .add(icons::button(icons::ui::SLIDERS, "Thresholds…"))
                .on_hover_text("Configure V_DD, V_SS, V_IL and V_IH logic levels");
            egui::Popup::from_toggle_button_response(&btn)
                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                .show(|ui| {
                    ui.set_min_width(210.0);
                    ui.label(app_theme::semibold("Logic thresholds"));
                    ui.separator();
                    egui::Grid::new("timing_thresh").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
                        ui.label("V_DD [V]");
                        super::numfield::bounded_drag(ui, &mut self.vdd, -99.0_f64, 100.0_f64, |dv| dv.speed(0.05));
                        ui.end_row();
                        ui.label("V_SS [V]");
                        super::numfield::bounded_drag(ui, &mut self.vss, -100.0_f64, 99.0_f64, |dv| dv.speed(0.05));
                        ui.end_row();
                        ui.label("V_IL / span");
                        super::numfield::bounded_drag(ui, &mut self.vil_frac, 0.05_f64, 0.49_f64, |dv| dv.speed(0.01));
                        ui.end_row();
                        ui.label("V_IH / span");
                        super::numfield::bounded_drag(ui, &mut self.vih_frac, 0.51_f64, 0.95_f64, |dv| dv.speed(0.01));
                        ui.end_row();
                    });
                    if self.vdd <= self.vss + 1e-3 {
                        self.vdd = self.vss + 1e-3;
                    }
                    if self.vih_frac <= self.vil_frac + 0.02 {
                        self.vih_frac = (self.vil_frac + 0.02).min(0.95);
                    }
                    let (v_il, v_ih) = self.thresholds();
                    ui.label(RichText::new(format!("V_IL = {} V, V_IH = {} V", fmt2(v_il), fmt2(v_ih))).small().weak());
                    ui.add_space(app_theme::SP_XS);
                    if ui.add(icons::button(icons::ui::RESET, "Reset to defaults")).clicked() {
                        self.reset_thresholds(meta);
                    }
                });
            let (v_il, v_ih) = self.thresholds();
            ui.label(RichText::new(format!("{} / {} V", fmt2(v_il), fmt2(v_ih))).small().weak())
                .on_hover_text("Current V_IL / V_IH thresholds");
        });
        ui.checkbox(&mut self.shade_indeterminate, "Shade V_IL..V_IH (X)");
        ui.checkbox(&mut self.show_violations, "Setup/hold markers");
        ui.checkbox(&mut self.show_analog, "Include analog channels");
        ui.separator();

        // Filter search box for buses & signals
        let total_items =
            meta.map(|m| m.buses.len()).unwrap_or(0) + sigs.iter().filter(|s| self.show_analog || s.is_logic).count();
        let q_pre = self.tree_search.trim().to_ascii_lowercase();
        let matched_items = if q_pre.is_empty() {
            total_items
        } else {
            meta.map(|m| m.buses.iter().filter(|b| b.name.to_ascii_lowercase().contains(&q_pre)).count()).unwrap_or(0)
                + sigs
                    .iter()
                    .filter(|s| (self.show_analog || s.is_logic) && s.label.to_ascii_lowercase().contains(&q_pre))
                    .count()
        };
        let badge = (!q_pre.is_empty()).then(|| format!("{matched_items}/{total_items}"));
        viewkit::search_box(
            ui,
            ui.make_persistent_id("timing_tree_search"),
            &mut self.tree_search,
            "Filter signals & buses…",
            badge.as_deref(),
        );
        ui.add_space(app_theme::SP_XS);
        let q = self.tree_search.trim().to_ascii_lowercase();

        if let Some(m) = meta
            && !m.buses.is_empty()
        {
            let matching_buses: Vec<(usize, &LogicBusMeta)> = m
                .buses
                .iter()
                .enumerate()
                .filter(|(_, b)| q.is_empty() || b.name.to_ascii_lowercase().contains(&q))
                .collect();
            if !matching_buses.is_empty() {
                viewkit::section_header(ui, "Buses", None);
                for (bi, b) in matching_buses {
                    ui.horizontal_wrapped(|ui| {
                        let mut on = self.sel_buses.contains(&bi);
                        if ui.checkbox(&mut on, format!("{} ({}b)", b.name, b.bits.len())).changed() {
                            if on {
                                self.sel_buses.insert(bi);
                            } else {
                                self.sel_buses.remove(&bi);
                            }
                        }
                        let cur = self.bus_radix.get(&bi).copied().unwrap_or(BusRadix::Hex);
                        egui::ComboBox::from_id_salt(("bus_rad", bi)).selected_text(cur.name()).width(62.0).show_ui(
                            ui,
                            |ui| {
                                for rad in BusRadix::ALL {
                                    if ui.selectable_label(cur == rad, rad.name()).clicked() {
                                        self.bus_radix.insert(bi, rad);
                                    }
                                }
                            },
                        );
                    });
                }
                ui.separator();
            }
        }

        let is_zero = |idx: usize| {
            if let Some(cs) = r.channel_summary(idx) {
                return cs.finite_count == 0
                    || (cs.min.abs() <= viewkit::NEAR_ZERO_TOL && cs.max.abs() <= viewkit::NEAR_ZERO_TOL);
            }
            let d = r.channel_cow(idx);
            !d.is_empty() && viewkit::is_near_zero_slice(&d)
        };
        ui.horizontal_wrapped(|ui| {
            ui.label(app_theme::semibold("Signals"));
            if ui.small_button("Logic").on_hover_text("Select logic voltage signals").clicked() {
                self.sel_sigs.clear();
                for s in &sigs {
                    if s.is_logic && s.is_voltage && !is_zero(s.idx) {
                        self.sel_sigs.insert(s.idx);
                    }
                }
                if self.sel_sigs.is_empty() {
                    for s in &sigs {
                        if s.is_logic && s.is_voltage {
                            self.sel_sigs.insert(s.idx);
                        }
                    }
                }
            }
            if ui.small_button("Clear").clicked() {
                self.sel_sigs.clear();
            }
        });
        let (zero_sigs, nz_sigs): (Vec<&SigInfo>, Vec<&SigInfo>) = sigs
            .iter()
            .filter(|s| (self.show_analog || s.is_logic) && (q.is_empty() || s.label.to_ascii_lowercase().contains(&q)))
            .partition(|s| is_zero(s.idx));
        for s in &nz_sigs {
            let mut on = self.sel_sigs.contains(&s.idx);
            if ui.checkbox(&mut on, format!("{} [{}]", s.label, s.unit)).changed() {
                if on {
                    self.sel_sigs.insert(s.idx);
                } else {
                    self.sel_sigs.remove(&s.idx);
                }
            }
        }
        if !zero_sigs.is_empty() {
            let z_total = zero_sigs.len();
            let z_nsel = zero_sigs.iter().filter(|s| self.sel_sigs.contains(&s.idx)).count();
            let hdr = if z_nsel > 0 {
                format!("Zero value  ({z_nsel}/{z_total})")
            } else {
                format!("Zero value  ({z_total})")
            };
            ui.add_space(4.0);
            let resp = egui::CollapsingHeader::new(RichText::new(hdr).strong().weak())
                .id_salt("timing_zero_value")
                .default_open(z_nsel > 0)
                .show(ui, |ui| {
                    for s in &zero_sigs {
                        let mut on = self.sel_sigs.contains(&s.idx);
                        if ui.checkbox(&mut on, format!("{} [{}]", s.label, s.unit)).changed() {
                            if on {
                                self.sel_sigs.insert(s.idx);
                            } else {
                                self.sel_sigs.remove(&s.idx);
                            }
                        }
                    }
                });
            resp.header_response.on_hover_text(viewkit::ZERO_VALUE_HOVER);
        }
        if nz_sigs.is_empty() && zero_sigs.is_empty() && !q.is_empty() {
            ui.label(RichText::new("No matching signals.").small().weak());
        }

        if let Some(m) = meta
            && !m.violations.is_empty()
        {
            ui.separator();
            let err_col = app_theme::error(dark);
            ui.label(app_theme::semibold(format!("Timing violations ({})", m.violations.len())).color(err_col));
            for v in &m.violations {
                ui.label(
                    RichText::new(format!("{} ({}) @ {} ×{}", v.comp, v.kind, fmt_time(v.t), v.count))
                        .small()
                        .color(err_col),
                );
            }
        }
    }

    /// Snaps `t_hit` to the nearest `v_mid` crossing of `sig_idx` within 5% of `tv_span`.
    fn snap_to_edge(t: &[f64], ys: &[f64], v_mid: f64, t_hit: f64, tol: f64) -> f64 {
        let mut best_t = t_hit;
        let mut best_d = tol;
        let n = t.len().min(ys.len());
        for i in 1..n {
            let (y0, y1) = (ys[i - 1], ys[i]);
            if !y0.is_finite() || !y1.is_finite() {
                continue;
            }
            if (y0 < v_mid && y1 >= v_mid) || (y0 > v_mid && y1 <= v_mid) {
                let dy = y1 - y0;
                let frac = if dy.abs() > 1e-18 { ((v_mid - y0) / dy).clamp(0.0, 1.0) } else { 0.5 };
                let tc = t[i - 1] + frac * (t[i] - t[i - 1]);
                let d = (tc - t_hit).abs();
                if d < best_d {
                    best_d = d;
                    best_t = tc;
                }
            }
        }
        best_t
    }

    pub fn show(&mut self, ui: &mut egui::Ui, _case: usize, r: &CaseResult) {
        self.ensure_init(r.case, r);
        let r_time = r.time_cow();
        if r_time.len() < 2 {
            viewkit::empty_state(
                ui,
                icons::ui::CHART,
                "No transient time history",
                "Run a transient study with digital or logic components to inspect timing waveforms and decoded buses.",
            );
            return;
        }
        let meta = r.circ.as_ref().and_then(|c| c.logic_meta.as_ref());
        let sigs = collect_signals(r);
        let t_min = r_time[0];
        let t_max = *r_time.last().unwrap_or(&1.0);
        let t_span = (t_max - t_min).max(1e-18);
        let (v_il, v_ih) = self.thresholds();
        let v_mid = 0.5 * (v_il + v_ih);
        let dark = ui.visuals().dark_mode;
        let (bg, tc, wall) = theme(dark);
        let col_lo = app_theme::series_line(0, dark);
        let col_hi = app_theme::success(dark);
        let col_x = app_theme::warn(dark);
        let col_bus = app_theme::series_line(2, dark);
        let col_cur_a = app_theme::accent(dark);
        let col_cur_b = app_theme::series_text(1, dark);
        let col_analog = app_theme::series_line(7, dark);
        let t_sel = viewkit::UnitSel::get(ui.ctx(), "s");

        // Pinned 42 px bottom transport bar driving Cursor A playhead (MUST be called BEFORE body)
        let n_play = r_time.len().clamp(2, 600);
        let t_of_frame = |f: usize| -> f64 { t_min + (f as f64 / (n_play - 1) as f64) * t_span };
        let frame_of_t = |t: f64| -> usize {
            (((t - t_min) / t_span).clamp(0.0, 1.0) * (n_play - 1) as f64).round() as usize
        };
        if self.playing {
            let dt = ui.input(|i| i.stable_dt).min(0.1);
            self.play_accum += dt * 45.0 * self.play_speed.max(0.05);
            let steps = self.play_accum.floor() as usize;
            if steps > 0 {
                self.play_accum -= steps as f32;
                let last = n_play - 1;
                if self.play_frame + steps <= last {
                    self.play_frame += steps;
                } else if self.looping {
                    self.play_frame = (self.play_frame + steps) % n_play;
                } else {
                    self.play_frame = last;
                    self.playing = false;
                }
                self.cursor_a = t_of_frame(self.play_frame);
            }
            ui.ctx().request_repaint();
        } else {
            self.play_frame = frame_of_t(self.cursor_a).min(n_play - 1);
        }
        {
            let mut pb = viewkit::PlaybackState {
                playing: &mut self.playing,
                looping: &mut self.looping,
                frame: &mut self.play_frame,
                n_frames: n_play,
                speed: &mut self.play_speed,
                time_s: Some(self.cursor_a),
                total_s: Some(t_max),
            };
            if viewkit::bottom_transport_bar(ui, "timing_transport", &mut pb) {
                self.cursor_a = t_of_frame(self.play_frame);
            }
        }

        // Compute / cache edge & propagation delay summary once for both measurement strip and bottom KPI strip
        let edge_summary: Option<EdgeSummary> = if let (Some(i_in), Some(i_out)) = (self.delay_in, self.delay_out)
            && r.channel_len(i_in) > 0
            && r.channel_len(i_out) > 0
        {
            let (w0, w1) =
                if (self.t_view.1 - self.t_view.0) < t_span * 0.999 { self.t_view } else { (t_min, t_max) };
            let ekey = (
                r.case,
                r_time.len(),
                Some(i_in),
                Some(i_out),
                w0.to_bits(),
                w1.to_bits(),
                v_il.to_bits(),
                v_ih.to_bits(),
            );
            if let Some((k0, s)) = &self.edge_cache
                && *k0 == ekey
            {
                Some(s.clone())
            } else {
                let yin = r.channel_cow(i_in);
                let yout = r.channel_cow(i_out);
                let i0 = r_time.partition_point(|&t| t < w0);
                let i1 = r_time.partition_point(|&t| t <= w1).min(r_time.len()).min(yin.len()).min(yout.len());
                let s = if i1 > i0 + 1 {
                    let ts = &r_time[i0..i1];
                    let yis = &yin[i0..i1];
                    let yos = &yout[i0..i1];
                    let stats = compute_edge_stats(ts, yos, self.vss, self.vdd);
                    EdgeSummary {
                        tplh: prop_delay(ts, yis, yos, v_mid, true),
                        tphl: prop_delay(ts, yis, yos, v_mid, false),
                        tr: stats.tr,
                        tf: stats.tf,
                        freq: stats.freq,
                        duty: stats.duty,
                    }
                } else {
                    EdgeSummary { tplh: None, tphl: None, tr: None, tf: None, freq: None, duty: None }
                };
                self.edge_cache = Some((ekey, s.clone()));
                Some(s)
            }
        } else {
            None
        };

        let has_any_buses = meta.is_some_and(|m| !m.buses.is_empty());
        if !has_any_buses {
            self.lane_mode = TimingLaneMode::All;
        }
        let all_buses: Vec<(usize, &LogicBusMeta)> = meta
            .map(|m| m.buses.iter().enumerate().filter(|(i, _)| self.sel_buses.contains(i)).collect())
            .unwrap_or_default();
        let all_active_sigs: Vec<&SigInfo> = sigs.iter().filter(|s| self.sel_sigs.contains(&s.idx)).collect();
        let buses: Vec<(usize, &LogicBusMeta)> =
            if self.lane_mode == TimingLaneMode::Bits { vec![] } else { all_buses.clone() };
        let active_sigs: Vec<&SigInfo> =
            if self.lane_mode == TimingLaneMode::Bus && !all_buses.is_empty() { vec![] } else { all_active_sigs.clone() };
        let total_lanes = buses.len() + active_sigs.len();

        // Refresh bus decode cache once per threshold/case change
        let bkey = (r.case, r_time.len(), v_il.to_bits(), v_ih.to_bits());
        if self.bus_cache_key != Some(bkey) {
            self.bus_cache.clear();
            if let Some(m) = meta {
                for (bi, bus) in m.buses.iter().enumerate() {
                    self.bus_cache.insert(bi, decode_bus(r, bus, v_il, v_ih));
                }
            }
            self.bus_cache_key = Some(bkey);
        }

        let t_fmt = viewkit::TimeFormat::for_span(t_min, t_max, n_play);
        let card_sub = format!(
            "window {} – {}  ({})",
            t_fmt.fmt_with_unit(self.t_view.0),
            t_fmt.fmt_with_unit(self.t_view.1),
            t_sel.shown
        );
        let page_h = ui.available_height();
        let mut fit_req = std::mem::take(&mut self.fit_next);
        let mut next_lane_mode = self.lane_mode;
        let mut next_snap = self.snap_edges;
        let mut next_analog = self.show_analog;

        let ctx = ui.ctx().clone();
        let vis_signals = viewer_layout::is_visible(&ctx, "timing", "signals", true);
        let vis_kpi = viewer_layout::is_visible(&ctx, "timing", "kpi", true);
        let h_scale = viewer_layout::load(&ctx, "timing").height_scale.clamp(0.6, 2.0);
        let default_gutter_frac = 185.0 / 600.0;
        let gutter_w = (viewer_layout::split_ratio(&ctx, "timing", "gutter", default_gutter_frac) * 600.0).clamp(120.0, 360.0);

        egui::Frame::new()
            .fill(app_theme::page_fill(dark))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                // 1. Main full-width Digital signals viz_card
                let kpi_reserve = if vis_kpi { 94.0 } else { 0.0 };
                let card_body_max_h = (page_h - kpi_reserve - 64.0).max(200.0);

                if vis_signals {
                viewkit::viz_card(
                    ui,
                    "Digital signals",
                    Some(&card_sub),
                    |ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        if ui
                            .small_button("Fit")
                            .on_hover_text("Reset time zoom to full simulation window (or double-click canvas)")
                            .clicked()
                        {
                            fit_req = true;
                        }
                        if ui
                            .selectable_label(next_snap, "Edge snap")
                            .on_hover_text("Snap Cursor A/B clicks and drags to the nearest logic threshold crossing")
                            .clicked()
                        {
                            next_snap = !next_snap;
                        }
                        if has_any_buses {
                            ui.separator();
                            ui.selectable_value(&mut next_lane_mode, TimingLaneMode::Bits, "Bits");
                            ui.selectable_value(&mut next_lane_mode, TimingLaneMode::Bus, "Bus");
                            ui.selectable_value(&mut next_lane_mode, TimingLaneMode::All, "All");
                        } else if ui
                            .selectable_label(next_analog, "Analog")
                            .on_hover_text("Include analog channels in the signal list")
                            .clicked()
                        {
                            next_analog = !next_analog;
                        }
                    },
                    |ui| {
                        // Compact cursor & propagation delay measurement strip inside card header area
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;
                            let dt_ab = self.cursor_b - self.cursor_a;
                            let f_ab = if dt_ab.abs() > 1e-18 {
                                format!(" ({} Hz)", fmt2(1.0 / dt_ab.abs()))
                            } else {
                                String::new()
                            };
                            ui.label(RichText::new("A:").strong().color(col_cur_a));
                            if super::numfield::checked_aff_unit(
                                ui,
                                &mut self.cursor_a,
                                t_sel.a,
                                t_sel.b,
                                t_span * 1e-4,
                                t_min,
                                t_max,
                                false,
                                &t_sel.shown,
                            )
                            .on_hover_text(format!("Cursor A ({})", fmt_time(self.cursor_a)))
                            .changed()
                            {
                                self.playing = false;
                                self.play_frame = frame_of_t(self.cursor_a);
                            }
                            ui.label(RichText::new(&t_sel.shown).small().color(app_theme::ink_muted(dark)));
                            ui.label(RichText::new("B:").strong().color(col_cur_b));
                            super::numfield::checked_aff_unit(
                                ui,
                                &mut self.cursor_b,
                                t_sel.a,
                                t_sel.b,
                                t_span * 1e-4,
                                t_min,
                                t_max,
                                false,
                                &t_sel.shown,
                            )
                            .on_hover_text(format!("Cursor B ({})", fmt_time(self.cursor_b)));
                            ui.label(RichText::new(&t_sel.shown).small().color(app_theme::ink_muted(dark)));
                            let dt_lbl = format!("Δt = {}{f_ab}", t_fmt.fmt_with_unit(dt_ab));
                            let dt_sample = format!("Δt = {} (999.99 kHz)", t_fmt.fmt_with_unit(t_span));
                            viewkit::fixed_mono_label(
                                ui,
                                &dt_lbl,
                                &dt_sample,
                                app_theme::FONT_MIN,
                                app_theme::ink_primary(dark),
                            );
                            ui.separator();

                            let label_of = |idx: Option<usize>| -> String {
                                idx.and_then(|i| sigs.iter().find(|s| s.idx == i))
                                    .map(|s| s.label.clone())
                                    .unwrap_or_else(|| "(none)".into())
                            };
                            let (plotted_v, other_v): (Vec<&SigInfo>, Vec<&SigInfo>) =
                                sigs.iter().filter(|s| s.is_voltage).partition(|s| self.sel_sigs.contains(&s.idx));
                            ui.label(RichText::new("Ref:").small().color(app_theme::ink_muted(dark)));
                            egui::ComboBox::from_id_salt("timing_ref")
                                .selected_text(label_of(self.delay_in))
                                .width(116.0)
                                .show_ui(ui, |ui| {
                                    if !plotted_v.is_empty() {
                                        ui.label(RichText::new("Plotted").small().weak());
                                        for s in &plotted_v {
                                            ui.selectable_value(
                                                &mut self.delay_in,
                                                Some(s.idx),
                                                RichText::new(&s.label).strong(),
                                            );
                                        }
                                        if !other_v.is_empty() {
                                            ui.separator();
                                            ui.label(RichText::new("Other voltage channels").small().weak());
                                        }
                                    }
                                    for s in &other_v {
                                        ui.selectable_value(&mut self.delay_in, Some(s.idx), &s.label);
                                    }
                                });
                            ui.label(RichText::new("Out:").small().color(app_theme::ink_muted(dark)));
                            egui::ComboBox::from_id_salt("timing_out")
                                .selected_text(label_of(self.delay_out))
                                .width(116.0)
                                .show_ui(ui, |ui| {
                                    if !plotted_v.is_empty() {
                                        ui.label(RichText::new("Plotted").small().weak());
                                        for s in &plotted_v {
                                            ui.selectable_value(
                                                &mut self.delay_out,
                                                Some(s.idx),
                                                RichText::new(&s.label).strong(),
                                            );
                                        }
                                        if !other_v.is_empty() {
                                            ui.separator();
                                            ui.label(RichText::new("Other voltage channels").small().weak());
                                        }
                                    }
                                    for s in &other_v {
                                        ui.selectable_value(&mut self.delay_out, Some(s.idx), &s.label);
                                    }
                                });
                        });
                        ui.label(
                            RichText::new(format!(
                                "Click/drag: playhead A · Right-drag or Shift+drag: cursor B · {}scroll or pinch: zoom · Alt+drag or horizontal scroll: pan · Double-click: fit",
                                viewkit::cmd_key()
                            ))
                                .size(app_theme::FONT_MIN)
                                .color(app_theme::ink_muted(dark)),
                        );
                        ui.add_space(4.0);

                        if total_lanes == 0 {
                            viewkit::empty_state(
                                ui,
                                icons::ui::CHART,
                                "No signals selected",
                                "Select one or more buses or signals in the sidebar to view logic waveforms and timing measurements.",
                            );
                            return;
                        }

                        // Stacked lane layout constants (height scaled by viewer_layout height_scale)
                        let lane_h_bus = 36.0f32 * h_scale;
                        let lane_h_sig = 52.0f32 * h_scale;
                        let ruler_h = 26.0f32;
                        let total_w = ui.available_width().max(gutter_w + 80.0);
                        let scroll_bar_pad = 12.0f32;
                        let grid_col = app_theme::border_subtle(dark);

                        // Pinned time ruler ABOVE ScrollArea::vertical so it stays visible while scrolling
                        {
                            let (r_resp, r_painter) =
                                ui.allocate_painter(Vec2::new(total_w, ruler_h), Sense::click_and_drag());
                            let r_rect = r_resp.rect;
                            r_painter.rect_filled(r_rect, 0.0, app_theme::panel_alt_fill(dark));
                            let r_wave = Rect::from_min_max(
                                Pos2::new(r_rect.left() + gutter_w, r_rect.top()),
                                Pos2::new(r_rect.right() - scroll_bar_pad, r_rect.bottom()),
                            );
                            if r_resp.double_clicked() {
                                self.t_view = (t_min, t_max);
                            }
                            let (mods, sec_down) = ui.input(|i| (i.modifiers, i.pointer.secondary_down()));
                            if (r_resp.clicked()
                                || r_resp.secondary_clicked()
                                || r_resp.dragged()
                                || r_resp.dragged_by(egui::PointerButton::Secondary))
                                && let Some(pos) = r_resp.interact_pointer_pos()
                                && r_wave.contains(pos)
                            {
                                let frac = ((pos.x - r_wave.left()) / r_wave.width().max(1.0)) as f64;
                                let mut t_hit = self.t_view.0 + frac.clamp(0.0, 1.0) * (self.t_view.1 - self.t_view.0);
                                if self.snap_edges
                                    && let Some(ci) = self.delay_out.or(self.delay_in)
                                {
                                    let ys = r.channel_cow(ci);
                                    if !ys.is_empty() {
                                        t_hit = Self::snap_to_edge(
                                            &r_time,
                                            &ys,
                                            v_mid,
                                            t_hit,
                                            (self.t_view.1 - self.t_view.0) * 0.05,
                                        );
                                    }
                                }
                                if mods.shift
                                    || r_resp.secondary_clicked()
                                    || r_resp.dragged_by(egui::PointerButton::Secondary)
                                    || sec_down
                                {
                                    self.cursor_b = t_hit;
                                } else {
                                    self.cursor_a = t_hit;
                                    self.playing = false;
                                    self.play_frame = frame_of_t(t_hit);
                                }
                            }
                            let (tv0, tv1) = self.t_view;
                            let tv_span = (tv1 - tv0).max(1e-18);
                            let x_of_r =
                                |t: f64| -> f32 { r_wave.left() + (((t - tv0) / tv_span) as f32) * r_wave.width() };
                            r_painter.text(
                                Pos2::new(r_rect.left() + 8.0, r_rect.center().y),
                                Align2::LEFT_CENTER,
                                "Signal / Bus",
                                FontId::proportional(app_theme::FONT_MIN),
                                app_theme::ink_secondary(dark),
                            );
                            let r_clip = r_painter.with_clip_rect(r_wave);
                            let n_ticks = ((r_wave.width() / 110.0).floor() as usize).clamp(3, 12);
                            for i in 0..=n_ticks {
                                let f = i as f64 / n_ticks as f64;
                                let t_tick = tv0 + f * tv_span;
                                let x = r_wave.left() + (f as f32) * r_wave.width();
                                r_clip.line_segment(
                                    [Pos2::new(x, r_rect.bottom() - 6.0), Pos2::new(x, r_rect.bottom())],
                                    Stroke::new(1.0, app_theme::border_strong(dark)),
                                );
                                let align = if i == 0 {
                                    Align2::LEFT_TOP
                                } else if i == n_ticks {
                                    Align2::RIGHT_TOP
                                } else {
                                    Align2::CENTER_TOP
                                };
                                r_clip.text(
                                    Pos2::new(x, r_rect.top() + 5.0),
                                    align,
                                    fmt_time(t_tick),
                                    FontId::monospace(app_theme::FONT_MIN),
                                    app_theme::ink_secondary(dark),
                                );
                            }
                            // Cursor A/B badges pinned in the ruler
                            for (t_c, col, tag) in [(self.cursor_a, col_cur_a, "A"), (self.cursor_b, col_cur_b, "B")] {
                                if t_c >= tv0 && t_c <= tv1 {
                                    let cx = x_of_r(t_c);
                                    let badge = Rect::from_center_size(
                                        Pos2::new(cx, r_rect.bottom() - 8.0),
                                        Vec2::new(16.0, 14.0),
                                    );
                                    r_clip.rect_filled(badge, CornerRadius::same(3), col);
                                    r_clip.text(
                                        badge.center(),
                                        Align2::CENTER_CENTER,
                                        tag,
                                        FontId::proportional(app_theme::FONT_MIN),
                                        app_theme::on_solid(col),
                                    );
                                }
                            }
                            r_painter.line_segment(
                                [Pos2::new(r_rect.left(), r_rect.bottom()), Pos2::new(r_rect.right(), r_rect.bottom())],
                                Stroke::new(1.0, app_theme::border_default(dark)),
                            );
                            r_painter.line_segment(
                                [Pos2::new(r_wave.left(), r_rect.top()), Pos2::new(r_wave.left(), r_rect.bottom())],
                                Stroke::new(1.0, app_theme::border_default(dark)),
                            );
                        }

                        let content_h = buses.len() as f32 * lane_h_bus + active_sigs.len() as f32 * lane_h_sig + 12.0;
                        let scroll_h = (card_body_max_h - 68.0).max(160.0);

                        egui::ScrollArea::vertical()
                            .id_salt("timing_lanes_scroll")
                            .max_height(scroll_h)
                            .show(ui, |ui| {
                                let sz = Vec2::new(total_w, content_h.max(scroll_h - 4.0));
                                let (resp, painter) = ui.allocate_painter(sz, Sense::click_and_drag());
                                let rect = resp.rect;
                                let viewport = ui.clip_rect().intersect(rect);
                                painter.rect_filled(rect, 0.0, bg);
                                let painter = painter.with_clip_rect(rect);

                                let wave_rect = Rect::from_min_max(
                                    Pos2::new(rect.left() + gutter_w, rect.top()),
                                    Pos2::new(rect.right() - scroll_bar_pad, rect.bottom()),
                                );

                                // Draggable vertical splitter between signal name gutter and waveform pane
                                let sep_x = rect.left() + gutter_w;
                                let sep_rect = Rect::from_min_max(
                                    Pos2::new(sep_x - 4.0, rect.top()),
                                    Pos2::new(sep_x + 4.0, rect.bottom()),
                                );
                                let sep_resp = ui.interact(
                                    sep_rect,
                                    ui.scope_id().with("timing_gutter_split"),
                                    Sense::click_and_drag(),
                                );
                                if sep_resp.hovered() || sep_resp.dragged() {
                                    ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                                    let col = if sep_resp.dragged() {
                                        app_theme::accent(dark)
                                    } else {
                                        app_theme::border_strong(dark)
                                    };
                                    painter.line_segment(
                                        [Pos2::new(sep_x, rect.top()), Pos2::new(sep_x, rect.bottom())],
                                        Stroke::new(2.0, col),
                                    );
                                }
                                if sep_resp.dragged() {
                                    let next_gw = (gutter_w + sep_resp.drag_delta().x).clamp(120.0, 360.0);
                                    viewer_layout::set_split_ratio(&ctx, "timing", "gutter", next_gw / 600.0);
                                    ctx.request_repaint();
                                }
                                if sep_resp.double_clicked() {
                                    viewer_layout::clear_split_ratio(&ctx, "timing", "gutter");
                                    ctx.request_repaint();
                                }
                                sep_resp.on_hover_text("Drag to resize signal label gutter · Double-click to reset");

                                // Pan / Zoom on time axis
                                if resp.double_clicked() {
                                    self.t_view = (t_min, t_max);
                                }
                                let (mods, sec_down) = ui.input(|i| (i.modifiers, i.pointer.secondary_down()));
                                if resp.dragged_by(egui::PointerButton::Middle)
                                    || (resp.dragged() && (mods.alt || mods.ctrl || mods.command))
                                {
                                    let dt = -(resp.drag_delta().x as f64) / (wave_rect.width().max(1.0) as f64)
                                        * (self.t_view.1 - self.t_view.0);
                                    let w = self.t_view.1 - self.t_view.0;
                                    let nl = (self.t_view.0 + dt).clamp(t_min, (t_max - w).max(t_min));
                                    self.t_view = (nl, nl + w);
                                } else if resp.clicked()
                                    || resp.secondary_clicked()
                                    || resp.dragged()
                                    || resp.dragged_by(egui::PointerButton::Secondary)
                                {
                                    if let Some(pos) = resp.interact_pointer_pos()
                                        && wave_rect.contains(pos)
                                    {
                                        let frac = ((pos.x - wave_rect.left()) / wave_rect.width().max(1.0)) as f64;
                                        let mut t_hit =
                                            self.t_view.0 + frac.clamp(0.0, 1.0) * (self.t_view.1 - self.t_view.0);
                                        if self.snap_edges {
                                            let y_off = pos.y - rect.top() - buses.len() as f32 * lane_h_bus;
                                            let sig_idx = if y_off >= 0.0 {
                                                let si = (y_off / lane_h_sig) as usize;
                                                active_sigs.get(si).map(|s| s.idx)
                                            } else {
                                                None
                                            }
                                            .or(self.delay_out)
                                            .or(self.delay_in);
                                            if let Some(ci) = sig_idx {
                                                let ys = r.channel_cow(ci);
                                                if !ys.is_empty() {
                                                    t_hit = Self::snap_to_edge(
                                                        &r_time,
                                                        &ys,
                                                        v_mid,
                                                        t_hit,
                                                        (self.t_view.1 - self.t_view.0) * 0.05,
                                                    );
                                                }
                                            }
                                        }
                                        if mods.shift
                                            || resp.secondary_clicked()
                                            || resp.dragged_by(egui::PointerButton::Secondary)
                                            || sec_down
                                        {
                                            self.cursor_b = t_hit;
                                        } else {
                                            self.cursor_a = t_hit;
                                            self.playing = false;
                                            self.play_frame = frame_of_t(t_hit);
                                        }
                                    }
                                }
                                if resp.hovered() {
                                    let (scroll, zd) = ui.input(|i| (i.smooth_scroll_delta, i.zoom_delta()));
                                    let ctrl_zoom = mods.ctrl || mods.command;
                                    let zoom_f = if (zd - 1.0).abs() > 1e-4 {
                                        zd as f64
                                    } else if ctrl_zoom && scroll.y.abs() > 0.0 {
                                        (scroll.y as f64 * 0.0025).exp()
                                    } else {
                                        1.0
                                    };
                                    if (zoom_f - 1.0).abs() > 1e-4
                                        && let Some(pos) = resp.hover_pos()
                                    {
                                        let frac = (((pos.x - wave_rect.left()) / wave_rect.width().max(1.0)) as f64)
                                            .clamp(0.0, 1.0);
                                        let t_piv = self.t_view.0 + frac * (self.t_view.1 - self.t_view.0);
                                        let w = ((self.t_view.1 - self.t_view.0) / zoom_f).clamp(t_span * 1e-6, t_span);
                                        let nl = (t_piv - frac * w).clamp(t_min, (t_max - w).max(t_min));
                                        self.t_view = (nl, nl + w);
                                        if ctrl_zoom {
                                            ui.ctx().input_mut(|i| i.smooth_scroll_delta.y = 0.0);
                                        }
                                    } else if scroll.x.abs() > 0.0 {
                                        let w = self.t_view.1 - self.t_view.0;
                                        let dt = -(scroll.x as f64) / (wave_rect.width().max(1.0) as f64) * w;
                                        let nl = (self.t_view.0 + dt).clamp(t_min, (t_max - w).max(t_min));
                                        self.t_view = (nl, nl + w);
                                        ui.ctx().input_mut(|i| i.smooth_scroll_delta.x = 0.0);
                                    }
                                }

                                let (tv0, tv1) = self.t_view;
                                let tv_span = (tv1 - tv0).max(1e-18);
                                let x_of = |t: f64| -> f32 {
                                    wave_rect.left() + (((t - tv0) / tv_span) as f32) * wave_rect.width()
                                };

                                // Vertical grid lines aligned with pinned ruler
                                let wave_clip = painter.with_clip_rect(wave_rect);
                                let n_ticks = ((wave_rect.width() / 110.0).floor() as usize).clamp(3, 12);
                                for i in 0..=n_ticks {
                                    let f = i as f64 / n_ticks as f64;
                                    let x = wave_rect.left() + (f as f32) * wave_rect.width();
                                    wave_clip.line_segment(
                                        [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
                                        Stroke::new(1.0, grid_col),
                                    );
                                }
                                painter.line_segment(
                                    [Pos2::new(wave_rect.left(), rect.top()), Pos2::new(wave_rect.left(), rect.bottom())],
                                    Stroke::new(1.0, wall.gamma_multiply(0.5)),
                                );

                                let mut y_cur = rect.top();
                                let font_gutter_lbl = FontId::monospace(11.5);
                                let font_mono_min = FontId::monospace(app_theme::FONT_MIN);
                                let font_prop_min = FontId::proportional(app_theme::FONT_MIN);

                                // 1. Bus lanes
                                for (bi, bus) in &buses {
                                    let lane = Rect::from_min_max(
                                        Pos2::new(rect.left(), y_cur),
                                        Pos2::new(rect.right(), y_cur + lane_h_bus),
                                    );
                                    let gutter_rect = Rect::from_min_max(
                                        Pos2::new(lane.left(), lane.top()),
                                        Pos2::new(wave_rect.left() - 4.0, lane.bottom()),
                                    );
                                    let gutter_clip = painter.with_clip_rect(gutter_rect);
                                    let wlane = Rect::from_min_max(
                                        Pos2::new(wave_rect.left(), y_cur + 4.0),
                                        Pos2::new(wave_rect.right(), y_cur + lane_h_bus - 4.0),
                                    );
                                    y_cur += lane_h_bus;

                                    painter.line_segment(
                                        [Pos2::new(lane.left(), lane.bottom()), Pos2::new(lane.right(), lane.bottom())],
                                        Stroke::new(1.0, grid_col),
                                    );
                                    let radix = self.bus_radix.get(bi).copied().unwrap_or(BusRadix::Hex);
                                    let segs = self.bus_cache.get(bi).map(|v| v.as_slice()).unwrap_or(&[]);
                                    let val_a = segs
                                        .iter()
                                        .find(|s| self.cursor_a >= s.t0 && self.cursor_a <= s.t1)
                                        .map(|s| match s.word {
                                            BusWord::Known(w) => radix.format(w, bus.bits.len()),
                                            BusWord::Unknown => "X".into(),
                                        })
                                        .unwrap_or_else(|| "–".into());

                                    gutter_clip.text(
                                        Pos2::new(lane.left() + 8.0, lane.center().y - 7.0),
                                        Align2::LEFT_CENTER,
                                        &bus.name,
                                        font_gutter_lbl.clone(),
                                        tc,
                                    );
                                    gutter_clip.text(
                                        Pos2::new(lane.left() + 8.0, lane.center().y + 8.0),
                                        Align2::LEFT_CENTER,
                                        format!("{} ({})", val_a, radix.name()),
                                        font_mono_min.clone(),
                                        col_hi,
                                    );

                                    let ym = wlane.center().y;
                                    let yt = wlane.top();
                                    let yb = wlane.bottom();
                                    for seg in segs {
                                        if seg.t1 < tv0 || seg.t0 > tv1 {
                                            continue;
                                        }
                                        let x0 = x_of(seg.t0).max(wave_rect.left());
                                        let x1 = x_of(seg.t1).min(wave_rect.right());
                                        let w = x1 - x0;
                                        if w < 1.0 {
                                            continue;
                                        }
                                        let bevel = (w * 0.2).min(5.0);
                                        let stroke_col = match seg.word {
                                            BusWord::Known(_) => col_bus,
                                            BusWord::Unknown => col_x,
                                        };
                                        let fill_col = stroke_col.gamma_multiply(0.16);
                                        let pts = vec![
                                            Pos2::new(x0, ym),
                                            Pos2::new(x0 + bevel, yt),
                                            Pos2::new(x1 - bevel, yt),
                                            Pos2::new(x1, ym),
                                            Pos2::new(x1 - bevel, yb),
                                            Pos2::new(x0 + bevel, yb),
                                        ];
                                        wave_clip.add(Shape::convex_polygon(pts, fill_col, Stroke::new(1.3, stroke_col)));
                                        let inner_w = w - 2.0 * bevel - 6.0;
                                        if inner_w >= 14.0 {
                                            let full = match seg.word {
                                                BusWord::Known(v) => radix.format(v, bus.bits.len()),
                                                BusWord::Unknown => "X".into(),
                                            };
                                            let g_full = wave_clip.layout_no_wrap(full.clone(), font_mono_min.clone(), tc);
                                            if g_full.size().x <= inner_w {
                                                wave_clip.galley(
                                                    Pos2::new(
                                                        0.5 * (x0 + x1) - 0.5 * g_full.size().x,
                                                        ym - 0.5 * g_full.size().y,
                                                    ),
                                                    g_full,
                                                    tc,
                                                );
                                            } else {
                                                let chars: Vec<char> = full.chars().collect();
                                                let mut keep = chars.len().saturating_sub(1);
                                                while keep >= 1 {
                                                    let mut cand: String = chars[..keep].iter().collect();
                                                    cand.push('…');
                                                    let g = wave_clip.layout_no_wrap(cand, font_mono_min.clone(), tc);
                                                    if g.size().x <= inner_w {
                                                        wave_clip.galley(
                                                            Pos2::new(
                                                                0.5 * (x0 + x1) - 0.5 * g.size().x,
                                                                ym - 0.5 * g.size().y,
                                                            ),
                                                            g,
                                                            tc,
                                                        );
                                                        break;
                                                    }
                                                    keep -= 1;
                                                }
                                            }
                                        }
                                    }
                                }

                                // 2. Signal lanes
                                for s in &active_sigs {
                                    let lane = Rect::from_min_max(
                                        Pos2::new(rect.left(), y_cur),
                                        Pos2::new(rect.right(), y_cur + lane_h_sig),
                                    );
                                    let gutter_rect = Rect::from_min_max(
                                        Pos2::new(lane.left(), lane.top()),
                                        Pos2::new(wave_rect.left() - 4.0, lane.bottom()),
                                    );
                                    let gutter_clip = painter.with_clip_rect(gutter_rect);
                                    let wlane = Rect::from_min_max(
                                        Pos2::new(wave_rect.left(), y_cur + 6.0),
                                        Pos2::new(wave_rect.right(), y_cur + lane_h_sig - 6.0),
                                    );
                                    y_cur += lane_h_sig;

                                    painter.line_segment(
                                        [Pos2::new(lane.left(), lane.bottom()), Pos2::new(lane.right(), lane.bottom())],
                                        Stroke::new(1.0, grid_col),
                                    );
                                    let ys = r.channel_cow(s.idx);
                                    if ys.is_empty() {
                                        continue;
                                    }
                                    let val_a = sample_at(&r_time, &ys, self.cursor_a);

                                    let (y_lo, y_hi) = if s.is_voltage {
                                        (self.vss.min(self.vdd), self.vdd.max(self.vss + 1e-6))
                                    } else {
                                        let mut lo = f64::INFINITY;
                                        let mut hi = f64::NEG_INFINITY;
                                        for &v in ys.iter() {
                                            if v.is_finite() {
                                                lo = lo.min(v);
                                                hi = hi.max(v);
                                            }
                                        }
                                        if !lo.is_finite() || hi - lo < 1e-9 { (0.0, 1.0) } else { (lo, hi) }
                                    };
                                    let y_px = |v: f64| -> f32 {
                                        let f = ((v - y_lo) / (y_hi - y_lo).max(1e-12)).clamp(-0.15, 1.15) as f32;
                                        wlane.bottom() - f * wlane.height()
                                    };

                                    let state_col = if s.is_voltage {
                                        if val_a < v_il {
                                            col_lo
                                        } else if val_a > v_ih {
                                            col_hi
                                        } else {
                                            col_x
                                        }
                                    } else {
                                        col_analog
                                    };
                                    let state_tag = if s.is_voltage {
                                        if val_a < v_il {
                                            "0"
                                        } else if val_a > v_ih {
                                            "1"
                                        } else {
                                            "X"
                                        }
                                    } else {
                                        ""
                                    };

                                    gutter_clip.text(
                                        Pos2::new(lane.left() + 8.0, lane.center().y - 7.0),
                                        Align2::LEFT_CENTER,
                                        &s.label,
                                        font_gutter_lbl.clone(),
                                        tc,
                                    );
                                    let val_txt = if state_tag.is_empty() {
                                        viewkit::fmt_unit(val_a, &s.unit)
                                    } else {
                                        format!("{}  [{state_tag}]", viewkit::fmt_unit(val_a, &s.unit))
                                    };
                                    gutter_clip.text(
                                        Pos2::new(lane.left() + 8.0, lane.center().y + 8.0),
                                        Align2::LEFT_CENTER,
                                        val_txt,
                                        font_mono_min.clone(),
                                        state_col,
                                    );

                                    // V_IL..V_IH threshold band shading
                                    if s.is_voltage && self.shade_indeterminate {
                                        let y_ih = y_px(v_ih);
                                        let y_il = y_px(v_il);
                                        let band = Rect::from_min_max(
                                            Pos2::new(wave_rect.left(), y_ih.min(y_il)),
                                            Pos2::new(wave_rect.right(), y_ih.max(y_il)),
                                        );
                                        wave_clip.rect_filled(band, 0.0, col_x.gamma_multiply(0.08));
                                        let dash_col = col_x.gamma_multiply(0.35);
                                        wave_clip.line_segment(
                                            [Pos2::new(wave_rect.left(), y_ih), Pos2::new(wave_rect.right(), y_ih)],
                                            Stroke::new(0.8, dash_col),
                                        );
                                        wave_clip.line_segment(
                                            [Pos2::new(wave_rect.left(), y_il), Pos2::new(wave_rect.right(), y_il)],
                                            Stroke::new(0.8, dash_col),
                                        );
                                    }

                                    // Draw waveform segments inside [tv0, tv1] using min/max pixel envelopes when dense
                                    let i_start = r_time.partition_point(|&t| t < tv0).saturating_sub(1);
                                    let i_end =
                                        (r_time.partition_point(|&t| t <= tv1) + 1).min(r_time.len()).min(ys.len());
                                    let n_vis = i_end.saturating_sub(i_start);
                                    let n_pix = wave_rect.width().ceil().max(1.0) as usize;
                                    let color_of = |v: f64| -> Color32 {
                                        if s.is_voltage {
                                            if v < v_il {
                                                col_lo
                                            } else if v > v_ih {
                                                col_hi
                                            } else {
                                                col_x
                                            }
                                        } else {
                                            col_analog
                                        }
                                    };
                                    if n_vis <= (n_pix * 2).max(2000) {
                                        let mut prev: Option<(Pos2, f64)> = None;
                                        for i in i_start..i_end {
                                            let ti = r_time[i];
                                            let vi = ys[i];
                                            if !vi.is_finite() {
                                                prev = None;
                                                continue;
                                            }
                                            let pt = Pos2::new(x_of(ti), y_px(vi));
                                            if let Some((p0, v0)) = prev {
                                                let vavg = 0.5 * (v0 + vi);
                                                let seg_col = color_of(vavg);
                                                let in_x = (v0 >= v_il && v0 <= v_ih) || (vi >= v_il && vi <= v_ih);
                                                if s.is_voltage && self.shade_indeterminate && in_x {
                                                    let xr = Rect::from_min_max(
                                                        Pos2::new(p0.x, wlane.top()),
                                                        Pos2::new(pt.x.max(p0.x + 1.0), wlane.bottom()),
                                                    );
                                                    wave_clip.rect_filled(xr, 0.0, col_x.gamma_multiply(0.22));
                                                }
                                                wave_clip.line_segment([p0, pt], Stroke::new(1.75, seg_col));
                                            }
                                            prev = Some((pt, vi));
                                        }
                                    } else {
                                        #[derive(Clone, Copy)]
                                        struct Bucket {
                                            first: f64,
                                            last: f64,
                                            vmin: f64,
                                            vmax: f64,
                                            has_x: bool,
                                        }
                                        let mut buckets: Vec<Option<Bucket>> = vec![None; n_pix];
                                        let w_px = n_pix as f64;
                                        for i in i_start..i_end {
                                            let vi = ys[i];
                                            if !vi.is_finite() {
                                                continue;
                                            }
                                            let frac = ((r_time[i] - tv0) / tv_span).clamp(0.0, 0.999999);
                                            let b = (frac * w_px) as usize;
                                            let in_x = s.is_voltage && vi >= v_il && vi <= v_ih;
                                            match &mut buckets[b] {
                                                Some(bk) => {
                                                    bk.last = vi;
                                                    bk.vmin = bk.vmin.min(vi);
                                                    bk.vmax = bk.vmax.max(vi);
                                                    bk.has_x |= in_x;
                                                }
                                                slot @ None => {
                                                    *slot = Some(Bucket {
                                                        first: vi,
                                                        last: vi,
                                                        vmin: vi,
                                                        vmax: vi,
                                                        has_x: in_x,
                                                    });
                                                }
                                            }
                                        }
                                        let mut prev_pt: Option<(Pos2, f64)> = None;
                                        for (b, slot) in buckets.into_iter().enumerate() {
                                            let Some(bk) = slot else { continue };
                                            let x = wave_rect.left()
                                                + (b as f32 + 0.5) * (wave_rect.width() / n_pix as f32);
                                            let y0 = y_px(bk.vmin);
                                            let y1 = y_px(bk.vmax);
                                            let pf = Pos2::new(x, y_px(bk.first));
                                            let pl = Pos2::new(x, y_px(bk.last));
                                            if let Some((p0, v0)) = prev_pt {
                                                wave_clip.line_segment(
                                                    [p0, pf],
                                                    Stroke::new(1.75, color_of(0.5 * (v0 + bk.first))),
                                                );
                                            }
                                            if s.is_voltage && self.shade_indeterminate && bk.has_x {
                                                let xr = Rect::from_min_max(
                                                    Pos2::new(x - 0.5, wlane.top()),
                                                    Pos2::new(x + 0.5, wlane.bottom()),
                                                );
                                                wave_clip.rect_filled(xr, 0.0, col_x.gamma_multiply(0.22));
                                            }
                                            if (y0 - y1).abs() > 0.5 {
                                                wave_clip.line_segment(
                                                    [Pos2::new(x, y0), Pos2::new(x, y1)],
                                                    Stroke::new(1.75, color_of(0.5 * (bk.vmin + bk.vmax))),
                                                );
                                            }
                                            prev_pt = Some((pl, bk.last));
                                        }
                                    }
                                }

                                // 3. Setup/Hold violation markers
                                if self.show_violations
                                    && let Some(m) = meta
                                {
                                    let vcol = app_theme::error(dark);
                                    let mut row_ends: Vec<f32> = Vec::new();
                                    let row_step = 15.0f32;
                                    let max_rows = ((wave_rect.height() - 16.0) / row_step).floor().max(1.0) as usize;
                                    for v in &m.violations {
                                        if v.t < tv0 || v.t > tv1 {
                                            continue;
                                        }
                                        let vx = x_of(v.t);
                                        let txt = format!("{} {}", v.comp, v.kind);
                                        let g = wave_clip.layout_no_wrap(txt, font_prop_min.clone(), vcol);
                                        let lw = g.size().x + 14.0;
                                        let row = row_ends.iter().position(|&rx| vx > rx + 4.0).unwrap_or_else(|| {
                                            row_ends.push(f32::NEG_INFINITY);
                                            row_ends.len() - 1
                                        });
                                        row_ends[row] = vx + lw;
                                        let fy = wave_rect.top() + 3.0 + ((row % max_rows) as f32) * row_step;
                                        wave_clip.line_segment(
                                            [Pos2::new(vx, wave_rect.top()), Pos2::new(vx, wave_rect.bottom())],
                                            Stroke::new(1.5, vcol),
                                        );
                                        let flag = vec![
                                            Pos2::new(vx, fy),
                                            Pos2::new(vx + 8.0, fy + 5.0),
                                            Pos2::new(vx, fy + 10.0),
                                        ];
                                        wave_clip.add(Shape::convex_polygon(flag, vcol, Stroke::NONE));
                                        wave_clip.galley(Pos2::new(vx + 10.0, fy - 1.0), g, vcol);
                                    }
                                }

                                // 4. Accent playhead (Cursor A) and secondary Cursor B lines
                                if self.cursor_b >= tv0 && self.cursor_b <= tv1 {
                                    let cx = x_of(self.cursor_b);
                                    wave_clip.line_segment(
                                        [Pos2::new(cx, wave_rect.top()), Pos2::new(cx, wave_rect.bottom())],
                                        Stroke::new(1.4, col_cur_b),
                                    );
                                }
                                if self.cursor_a >= tv0 && self.cursor_a <= tv1 {
                                    let cx = x_of(self.cursor_a);
                                    wave_clip.line_segment(
                                        [Pos2::new(cx, wave_rect.top()), Pos2::new(cx, wave_rect.bottom())],
                                        Stroke::new(1.8, col_cur_a),
                                    );
                                }

                                // 5. Hover time tooltip (buses + signals, viewport clamped, +N more)
                                if let Some(pos) = resp.hover_pos()
                                    && wave_rect.contains(pos)
                                {
                                    let frac = ((pos.x - wave_rect.left()) / wave_rect.width().max(1.0)) as f64;
                                    let th = tv0 + frac * tv_span;
                                    let mut rows: Vec<String> = Vec::new();
                                    for (bi, bus) in &buses {
                                        let radix = self.bus_radix.get(bi).copied().unwrap_or(BusRadix::Hex);
                                        let segs = self.bus_cache.get(bi).map(|v| v.as_slice()).unwrap_or(&[]);
                                        let vtxt = segs
                                            .iter()
                                            .find(|s| th >= s.t0 && th <= s.t1)
                                            .map(|s| match s.word {
                                                BusWord::Known(w) => radix.format(w, bus.bits.len()),
                                                BusWord::Unknown => "X".into(),
                                            })
                                            .unwrap_or_else(|| "–".into());
                                        rows.push(format!("{}: {vtxt}", bus.name));
                                    }
                                    for s in &active_sigs {
                                        let ys = r.channel_cow(s.idx);
                                        if !ys.is_empty() {
                                            let v = sample_at(&r_time, &ys, th);
                                            rows.push(format!("{}: {}", s.label, viewkit::fmt_unit(v, &s.unit)));
                                        }
                                    }
                                    const MAX_TIP_ROWS: usize = 8;
                                    let mut lines = vec![format!("t = {}", fmt_time(th))];
                                    let total_rows = rows.len();
                                    lines.extend(rows.into_iter().take(MAX_TIP_ROWS));
                                    if total_rows > MAX_TIP_ROWS {
                                        lines.push(format!("+{} more", total_rows - MAX_TIP_ROWS));
                                    }
                                    let text = lines.join("\n");
                                    let g = painter.layout_no_wrap(text, FontId::proportional(12.0), tc);
                                    let mut tr =
                                        Rect::from_min_size(pos + Vec2::new(16.0, 12.0), g.size() + Vec2::splat(12.0));
                                    if tr.right() > viewport.right() {
                                        tr = tr.translate(Vec2::new(
                                            (viewport.right() - tr.right())
                                                .min(-tr.width() - 28.0)
                                                .max(viewport.left() - tr.left()),
                                            0.0,
                                        ));
                                    }
                                    if tr.left() < viewport.left() {
                                        tr = tr.translate(Vec2::new(viewport.left() - tr.left() + 2.0, 0.0));
                                    }
                                    if tr.bottom() > viewport.bottom() {
                                        tr = tr.translate(Vec2::new(0.0, viewport.bottom() - tr.bottom() - 2.0));
                                    }
                                    if tr.top() < viewport.top() {
                                        tr = tr.translate(Vec2::new(0.0, viewport.top() - tr.top() + 2.0));
                                    }
                                    painter.rect_filled(
                                        tr,
                                        CornerRadius::same(app_theme::R_SM),
                                        app_theme::popover_fill(dark),
                                    );
                                    painter.rect_stroke(
                                        tr,
                                        CornerRadius::same(app_theme::R_SM),
                                        Stroke::new(1.0, app_theme::popover_stroke(dark)),
                                        StrokeKind::Inside,
                                    );
                                    painter.galley(tr.min + Vec2::splat(6.0), g, tc);
                                }
                            });
                    },
                );

                if fit_req {
                    self.t_view = (t_min, t_max);
                }
                self.lane_mode = next_lane_mode;
                self.snap_edges = next_snap;
                self.show_analog = next_analog;
                }

                if vis_kpi {
                if vis_signals {
                    ui.add_space(10.0);
                }

                // 2. Bottom timing KPI strip
                let avg_dt = t_span / (r_time.len().saturating_sub(1).max(1) as f64);
                let dt_ab = (self.cursor_b - self.cursor_a).abs();
                let cursor_note = if dt_ab > 1e-18 {
                    format!("Δt = {}", t_fmt.fmt_with_unit(dt_ab))
                } else {
                    format!("span {}", t_fmt.fmt_with_unit(t_span))
                };
                let freq_val: String;
                let freq_unit: &str;
                let freq_note: String;
                if let Some(f) = edge_summary.as_ref().and_then(|s| s.freq) {
                    let u_hz = viewkit::UnitSel::get(ui.ctx(), "Hz");
                    freq_val = fmt2(u_hz.v(f));
                    freq_unit = match u_hz.shown.as_str() {
                        "kHz" => "kHz",
                        "MHz" => "MHz",
                        "GHz" => "GHz",
                        _ => "Hz",
                    };
                    freq_note = edge_summary
                        .as_ref()
                        .and_then(|s| s.duty)
                        .map(|d| format!("duty {}%", fmt2(d * 100.0)))
                        .unwrap_or_else(|| format!("avg step {}", fmt_time(avg_dt)));
                } else {
                    freq_val = fmt_time(avg_dt);
                    freq_unit = "";
                    freq_note = format!("{} samples", r_time.len());
                }
                let freq_lbl = if edge_summary.as_ref().and_then(|s| s.freq).is_some() {
                    "Frequency"
                } else {
                    "Sample step"
                };

                let (edge_lbl, edge_val, edge_note) = if let Some(s) = &edge_summary {
                    if let Some(tplh) = s.tplh {
                        let note = s.tphl.map(|v| format!("t_pHL = {}", fmt_time(v))).unwrap_or_else(|| {
                            s.tr.map(|v| format!("t_r = {}", fmt_time(v))).unwrap_or_default()
                        });
                        ("Propagation t_pLH", fmt_time(tplh), note)
                    } else if let Some(tr) = s.tr {
                        let note = s.tf.map(|v| format!("t_f = {}", fmt_time(v))).unwrap_or_default();
                        ("Rise time t_r", fmt_time(tr), note)
                    } else {
                        ("Active signals", format!("{}", all_active_sigs.len()), format!("{} buses", all_buses.len()))
                    }
                } else {
                    ("Active signals", format!("{}", all_active_sigs.len()), format!("{} buses", all_buses.len()))
                };

                let n_viol: u64 = meta.map(|m| m.violations.iter().map(|v| v.count.max(1)).sum()).unwrap_or(0);
                let (viol_note, viol_col) = if n_viol == 0 {
                    ("Meets criterion".to_string(), Some(app_theme::success(dark)))
                } else {
                    let first_t = meta
                        .and_then(|m| m.violations.first())
                        .map(|v| format!("first @ {}", fmt_time(v.t)))
                        .unwrap_or_else(|| "setup/hold violation".into());
                    (first_t, Some(app_theme::error(dark)))
                };

                let sigs_note = if !all_buses.is_empty() {
                    format!("{} decoded buses", all_buses.len())
                } else {
                    format!("V_IL {} / V_IH {} V", fmt2(v_il), fmt2(v_ih))
                };

                let kpis = [
                    viewkit::KpiItem::new("Playhead A", t_fmt.fmt_with_unit(self.cursor_a), "").with_note(&cursor_note, None),
                    viewkit::KpiItem::new(freq_lbl, freq_val, freq_unit).with_note(&freq_note, None),
                    viewkit::KpiItem::new(edge_lbl, edge_val, "").with_note(&edge_note, None),
                    viewkit::KpiItem::new("Timing violations", format!("{n_viol}"), "events")
                        .with_note(&viol_note, viol_col),
                    viewkit::KpiItem::new("Signals", format!("{}", all_active_sigs.len()), "")
                        .with_note(&sigs_note, None),
                ];
                viewkit::kpi_strip(ui, &kpis);
                } else if !vis_signals {
                    ui.label(RichText::new("All timing panels are hidden — use Layout ▾ to restore.").small().weak());
                }
            });
    }
}

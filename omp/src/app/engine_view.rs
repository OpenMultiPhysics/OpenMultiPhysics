//! Engine view: indicators of the combustion engine cylinders (`gas_cylinder`) of a transient gas run.
//! The tree picks the cylinders (several overlay in the plots, in the colors of the tree) and the cycle
//! (the last complete one, the one under the playback frame, or a number); the plots are the p–V diagram
//! (linear or log–log, optionally with the other cycles faded behind), pressure, temperature, heat release
//! rate, burned fraction and valve lifts over the crank angle of the chosen cycle, the indicated torque and
//! engine speed over time, and IMEP / peak pressure from cycle to cycle. Above them a table lists IMEP,
//! indicated work, power, efficiency, peak pressure and its angle and the burn angles CA10 / CA50 / CA90 of
//! every cylinder, with a total row.
//!
//! Everything is derived from the recorded states ([`omp::gas::viz::FlowFrame`]: crank angle of the cycle,
//! pressure, temperature, piston position, burned fraction, heat release rate, valve lifts) and the
//! `indicated torque` channels when the results are loaded; nothing is recomputed by the solver. Cycles are
//! cut where the cycle angle wraps. Work is the trapezoid sum of p dV over a complete cycle (its closing
//! sample included), IMEP the work over the displacement, power the work over the cycle time and the
//! efficiency the work over the heat released (the integral of the heat release rate), so the accuracy of
//! all of them follows the output interval of the run (a hint appears when a cycle has few samples).

use super::icons::{self, ui as ui_icons};
use super::theme;
use super::viewkit::fmt2;
use super::viewkit::{self, Hover, Severity, UnitSel};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Id, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2,
};
use egui_plot::{Line, LineStyle, PlotPoint, PlotPoints, Points};
use omp::model::StudyKind;
use omp::run::CaseResult;
use std::cmp::Ordering;
use std::f64::consts::PI;

/// Samples of the long time plots (torque, speed) after min / max decimation.
const MAX_TIME_PTS: usize = 6000;
/// Samples per cycle below which the diagrams get coarse.
const COARSE: usize = 90;

/// Cylinders (with the frames of a transient run) the engine view can show.
pub fn has_data(r: &CaseResult) -> bool {
    r.kind == StudyKind::Transient
        && r.flow.as_ref().is_some_and(|l| !l.cyls.is_empty())
        && r.flow_frames.len() >= 3
        && r.flow_frames[0].cyls.len() == r.flow.as_ref().map_or(0, |l| l.cyls.len())
}

/// Frame times of the run (playback).
pub fn times(r: &CaseResult) -> Vec<f64> {
    r.flow_frames.iter().map(|f| f.t).collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pl {
    Pv,
    Pressure,
    Temperature,
    Heat,
    Burn,
    Valves,
    Torque,
    Speed,
    PerCycle,
}

const PLOTS: [Pl; 9] =
    [Pl::Pv, Pl::Pressure, Pl::Temperature, Pl::Heat, Pl::Burn, Pl::Valves, Pl::Torque, Pl::Speed, Pl::PerCycle];

impl Pl {
    fn name(self) -> &'static str {
        match self {
            Pl::Pv => "p–V diagram",
            Pl::Pressure => "Pressure over crank angle",
            Pl::Temperature => "Temperature over crank angle",
            Pl::Heat => "Heat release rate",
            Pl::Burn => "Burned fraction",
            Pl::Valves => "Valve lift",
            Pl::Torque => "Indicated torque over time",
            Pl::Speed => "Engine speed over time",
            Pl::PerCycle => "IMEP and peak pressure per cycle",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CycleSel {
    Last,
    Follow,
    Number,
}

/// Indicators of one complete cycle.
#[derive(Clone, Debug, Default)]
struct Stats {
    /// indicated work [J]
    work: f64,
    /// [bar]
    imep: f64,
    /// [bar]
    fmep: f64,
    /// [bar]
    bmep: f64,
    /// mean friction torque [N·m]
    t_fric: f64,
    /// work over the cycle time [W]
    power: f64,
    /// brake power [W]
    p_brake: f64,
    /// mean wall heat loss [W]
    q_wall: f64,
    /// [bar] and its crank angle [deg]
    pmax: f64,
    pmax_deg: f64,
    /// heat released [J]
    q_rel: f64,
    /// work over the heat released (NaN without heat release)
    eta: f64,
    /// angles where 10 / 50 / 90 % of the fuel is burned [deg] (NaN: not reached)
    ca: [f64; 3],
    /// spark advance [deg BTDC], peak knock integral [-], knock onset angle [deg]
    spark_adv: f64,
    knock: f64,
    knock_onset: f64,
}

/// One cycle of a cylinder: frames `s..e` are its samples (in crank angle order).
struct Cyc {
    s: usize,
    e: usize,
    st: Option<Stats>,
}

/// Per-frame states of a cylinder, in the units of the plots.
struct CylData {
    name: String,
    /// volume [L], pressure [bar], temperature [K], cycle angle [deg], burned fraction, heat release rate
    /// [J/deg], valve lifts [mm]
    v: Vec<f32>,
    p: Vec<f32>,
    t: Vec<f32>,
    cyc: Vec<f32>,
    xb: Vec<f32>,
    hr: Vec<f32>,
    li: Vec<f32>,
    le: Vec<f32>,
    cycles: Vec<Cyc>,
    /// indicated torque over time (decimated)
    torque: Vec<[f64; 2]>,
    /// indicated efficiency of the last cycle as reported by the solver (fuel heating value basis)
    eta_fuel: Option<f64>,
    /// fuel energy supplied in the last cycle [J]
    fuel_supplied: Option<f64>,
    has_fric: bool,
    has_spark: bool,
    has_wall: bool,
    /// displacement [m³]
    vd: f64,
}

struct Cache {
    key: (usize, usize, usize),
    t: Vec<f64>,
    /// cylinders in natural name order
    cyls: Vec<CylData>,
    /// engine speed [rpm] over time (decimated) and its mean
    rpm: Vec<[f64; 2]>,
    rpm_mean: f64,
    /// indicated torque of all cylinders together
    torque_sum: Vec<[f64; 2]>,
    has_fric: bool,
    has_spark: bool,
    has_wall: bool,
}

pub struct EngineView {
    /// shown cylinders (by position in name order)
    sel: Vec<bool>,
    cycle: CycleSel,
    /// cycle number of [`CycleSel::Number`] (from 1)
    number: usize,
    plots: [bool; 9],
    pub loglog: bool,
    /// the other complete cycles faded behind the chosen one
    pub others: bool,
    /// markers at the playback frame
    pub marks: bool,
    cache: Option<Cache>,
}

impl Default for EngineView {
    fn default() -> Self {
        let mut plots = [false; 9];
        for (i, p) in PLOTS.iter().enumerate() {
            plots[i] = matches!(p, Pl::Pv | Pl::Pressure | Pl::Heat | Pl::Torque);
        }
        EngineView {
            sel: vec![],
            cycle: CycleSel::Last,
            number: 1,
            plots,
            loglog: false,
            others: false,
            marks: true,
            cache: None,
        }
    }
}

/// Angle difference wrapped to [-period / 2, period / 2).
fn wrap(d: f64, period: f64) -> f64 {
    (d + 0.5 * period).rem_euclid(period) - 0.5 * period
}

/// Number at the front of a character stream (consumed).
fn take_num(it: &mut std::iter::Peekable<std::str::Chars<'_>>) -> u64 {
    let mut v = 0u64;
    while let Some(d) = it.peek().and_then(|c| c.to_digit(10)) {
        v = v.saturating_mul(10).saturating_add(d as u64);
        it.next();
    }
    v
}

/// Order of names with numbers compared by value (Cylinder2 before Cylinder10).
fn natural_cmp(a: &str, b: &str) -> Ordering {
    let (mut a, mut b) = (a.chars().peekable(), b.chars().peekable());
    loop {
        match (a.peek().copied(), b.peek().copied()) {
            (None, None) => return Ordering::Equal,
            (None, _) => return Ordering::Less,
            (_, None) => return Ordering::Greater,
            (Some(x), Some(y)) if x.is_ascii_digit() && y.is_ascii_digit() => {
                match take_num(&mut a).cmp(&take_num(&mut b)) {
                    Ordering::Equal => {}
                    o => return o,
                }
            }
            (Some(x), Some(y)) => match x.to_lowercase().cmp(y.to_lowercase()) {
                Ordering::Equal => {
                    a.next();
                    b.next();
                }
                o => return o,
            },
        }
    }
}

/// Keeps the extremes of equally long runs of samples so that peaks survive.
fn decimate(pts: Vec<[f64; 2]>, max: usize) -> Vec<[f64; 2]> {
    if pts.len() <= max {
        return pts;
    }
    let bucket = pts.len().div_ceil(max / 2).max(2);
    let mut out = Vec::with_capacity(max + 2);
    for ch in pts.chunks(bucket) {
        let lo = ch
            .iter()
            .enumerate()
            .min_by(|a, b| a.1[1].partial_cmp(&b.1[1]).unwrap_or(Ordering::Equal))
            .map(|x| x.0)
            .unwrap_or(0);
        let hi = ch
            .iter()
            .enumerate()
            .max_by(|a, b| a.1[1].partial_cmp(&b.1[1]).unwrap_or(Ordering::Equal))
            .map(|x| x.0)
            .unwrap_or(0);
        let (a, b) = (lo.min(hi), lo.max(hi));
        out.push(ch[a]);
        if b != a {
            out.push(ch[b]);
        }
    }
    out
}

/// Cycle angle where the burned fraction first rises through `x` between frames `s..e`.
fn crossing(xb: &[f32], cyc: &[f32], s: usize, e: usize, x: f32) -> f64 {
    for i in s + 1..e {
        if xb[i - 1] < x && xb[i] >= x {
            let f = (x - xb[i - 1]) / (xb[i] - xb[i - 1]);
            return (cyc[i - 1] + f * (cyc[i] - cyc[i - 1])) as f64;
        }
    }
    f64::NAN
}

/// Samples channel `name` of component `comp` at the frame times `t`.
fn chan_at_times(r: &CaseResult, comp: &str, name: &str, t: &[f64]) -> Option<(Vec<f64>, String)> {
    let idx = r.channels.iter().position(|c| c.comp == comp && c.name == name)?;
    let d = r.channel_cow(idx);
    if d.is_empty() {
        return None;
    }
    let time = r.time_cow();
    let unit = r.channels[idx].unit.clone();
    if d.len() == t.len() && time.len() == t.len() {
        return Some((d.into_owned(), unit));
    }
    let out = t
        .iter()
        .map(|&ti| {
            let k = time.partition_point(|x| *x < ti);
            if k == 0 {
                d[0]
            } else if k >= d.len() || k >= time.len() {
                *d.last().unwrap()
            } else {
                let (t0, t1) = (time[k - 1], time[k]);
                let f = if t1 > t0 { (ti - t0) / (t1 - t0) } else { 0.0 };
                d[k - 1] + f * (d[k] - d[k - 1])
            }
        })
        .collect();
    Some((out, unit))
}

fn build(key: (usize, usize, usize), r: &CaseResult) -> Option<Cache> {
    let l = r.flow.as_ref()?;
    let fr = &r.flow_frames;
    let n = fr.len();
    if n < 3 {
        return None;
    }
    let t: Vec<f64> = fr.iter().map(|f| f.t).collect();
    let mut order: Vec<usize> = (0..l.cyls.len()).collect();
    order.sort_by(|a, b| natural_cmp(&l.cyls[*a].comp, &l.cyls[*b].comp));
    let mut cyls = vec![];
    let mut rpm: Vec<[f64; 2]> = vec![];
    for (pos, &ci) in order.iter().enumerate() {
        let g = &l.cyls[ci];
        let area = 0.25 * PI * g.bore * g.bore;
        let vd = area * g.stroke;
        let period = if g.period > 1.0 { g.period } else { 720.0 };
        let st = |i: usize| fr[i].cyls.get(ci).copied().unwrap_or([0.0; 7]);
        let vol = |i: usize| fr[i].vols.get(g.vol).copied().unwrap_or([0.0; 5]);
        let cyc: Vec<f32> = (0..n).map(|i| st(i)[6]).collect();
        let pa: Vec<f64> = (0..n).map(|i| vol(i)[0] as f64).collect();
        let vm: Vec<f64> = (0..n).map(|i| area * (g.clearance + st(i)[1] as f64)).collect();
        let q: Vec<f64> = (0..n).map(|i| st(i)[5] as f64).collect();
        let xb: Vec<f32> = (0..n).map(|i| st(i)[4]).collect();
        // crank speed [deg/s]: cylinder speed channel when available, else unwrapped crank-angle derivative
        let speed_ch = ["speed", "crank speed", "engine speed", "engine speed (rpm)", "angular velocity"]
            .into_iter()
            .find_map(|nm| chan_at_times(r, &g.comp, nm, &t));
        let omega: Vec<f64> = if let Some((vals, unit)) = speed_ch {
            let scale = match unit.trim() {
                "rpm" => 6.0,
                "rad/s" => 180.0 / PI,
                _ => 1.0,
            };
            vals.into_iter().map(|v| v * scale).collect()
        } else {
            let th_deg: Vec<f64> = (0..n).map(|i| (st(i)[0] as f64).to_degrees()).collect();
            let th_span = th_deg.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                - th_deg.iter().copied().fold(f64::INFINITY, f64::min);
            let mut unwrapped = vec![0.0; n];
            if th_span.is_finite() && th_span > 1e-3 {
                unwrapped[0] = th_deg[0];
                for i in 1..n {
                    let d = th_deg[i] - th_deg[i - 1];
                    unwrapped[i] = unwrapped[i - 1] + if d < -180.0 { wrap(d, 360.0) } else { d };
                }
            } else {
                unwrapped[0] = cyc[0] as f64;
                for i in 1..n {
                    unwrapped[i] = unwrapped[i - 1] + wrap((cyc[i] - cyc[i - 1]) as f64, period);
                }
            }
            (0..n)
                .map(|i| {
                    let (a, b) = (i.saturating_sub(1), (i + 1).min(n - 1));
                    let dt = t[b] - t[a];
                    if dt > 0.0 { (unwrapped[b] - unwrapped[a]) / dt } else { 0.0 }
                })
                .collect()
        };
        let hr: Vec<f32> =
            (0..n).map(|i| if omega[i].abs() > 1.0 { (q[i] / omega[i].abs()) as f32 } else { 0.0 }).collect();
        if pos == 0 {
            rpm = (0..n).map(|i| [t[i], omega[i] / 6.0]).collect();
        }
        let fric_ch = chan_at_times(r, &g.comp, "friction torque", &t).map(|x| x.0);
        let wall_ch = chan_at_times(r, &g.comp, "wall heat loss (step mean)", &t).map(|x| x.0);
        let has_fric = fric_ch.is_some();
        let has_wall = wall_ch.is_some();
        let has_spark = fr.iter().any(|f| f.sparks.get(ci).is_some_and(|s| s[3] > 0.5))
            || r.channels.iter().any(|c| c.comp == g.comp && c.name == "spark advance");
        let knock_metric_onset =
            r.metrics.iter().find(|m| m.0 == g.comp && m.1 == "knock onset (integral = 1)").map(|m| m.2);
        let knock_metric =
            r.metrics.iter().find(|m| m.0 == g.comp && m.1 == "knock integral (last combustion)").map(|m| m.2);
        // cycles: cut where the cycle angle wraps
        let mut starts = vec![0usize];
        for i in 1..n {
            if (cyc[i] - cyc[i - 1]) as f64 <= -0.5 * period {
                starts.push(i);
            }
        }
        let mut cycles = vec![];
        for (j, &s) in starts.iter().enumerate() {
            let next = starts.get(j + 1).copied();
            let e = next.unwrap_or(n);
            if e <= s {
                continue;
            }
            // the sample closing the loop: the first of the next cycle, or the last of a run that just completed one
            let span = |to: usize| -> f64 { (s + 1..=to).map(|i| wrap((cyc[i] - cyc[i - 1]) as f64, period)).sum() };
            let close = match next {
                Some(c) => Some(c),
                None if span(n - 1) >= 0.985 * period => Some(n - 1),
                None => None,
            };
            let stats = close.filter(|c| span(*c) >= 0.97 * period).map(|c| {
                let work: f64 = (s..c).map(|i| 0.5 * (pa[i] + pa[i + 1]) * (vm[i + 1] - vm[i])).sum();
                let q_rel: f64 = (s..c).map(|i| 0.5 * (q[i] + q[i + 1]) * (t[i + 1] - t[i])).sum();
                let (mut pmax, mut pdeg) = (f64::NEG_INFINITY, 0.0);
                for i in s..e {
                    if pa[i] > pmax {
                        pmax = pa[i];
                        pdeg = cyc[i] as f64;
                    }
                }
                let time = (t[c] - t[s]).max(1e-12);
                let (fmep, bmep, t_fric, p_brake) = if let Some(tf) = &fric_ch {
                    let w_fric: f64 = (s..c)
                        .map(|i| {
                            let p0 = tf[i].abs() * omega[i].abs().to_radians();
                            let p1 = tf[i + 1].abs() * omega[i + 1].abs().to_radians();
                            0.5 * (p0 + p1) * (t[i + 1] - t[i])
                        })
                        .sum();
                    let t_mean: f64 =
                        (s..c).map(|i| 0.5 * (tf[i].abs() + tf[i + 1].abs()) * (t[i + 1] - t[i])).sum::<f64>() / time;
                    let imep = work / vd.max(1e-12) * 1e-5;
                    let fmep = w_fric / vd.max(1e-12) * 1e-5;
                    (fmep, imep - fmep, t_mean, (work - w_fric) / time)
                } else {
                    (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
                };
                let q_wall = if let Some(wl) = &wall_ch {
                    (s..c).map(|i| 0.5 * (wl[i] + wl[i + 1]) * (t[i + 1] - t[i])).sum::<f64>() / time
                } else {
                    f64::NAN
                };
                let (spark_adv, knock, knock_onset) = if has_spark {
                    let adv = (s..e)
                        .filter_map(|i| fr[i].sparks.get(ci).filter(|sp| sp[3] > 0.5).map(|sp| sp[0] as f64))
                        .next()
                        .unwrap_or(f64::NAN);
                    let ks: Vec<f32> = (s..e).map(|i| fr[i].sparks.get(ci).map(|sp| sp[2]).unwrap_or(0.0)).collect();
                    let kmax = ks.iter().copied().fold(0.0f32, f32::max) as f64;
                    let onset = crossing(&ks, &cyc[s..e], 0, ks.len(), 1.0);
                    (adv, kmax, onset)
                } else {
                    (f64::NAN, f64::NAN, f64::NAN)
                };
                Stats {
                    work,
                    imep: work / vd.max(1e-12) * 1e-5,
                    fmep,
                    bmep,
                    t_fric,
                    power: work / time,
                    p_brake,
                    q_wall,
                    pmax: pmax * 1e-5,
                    pmax_deg: pdeg,
                    q_rel,
                    eta: if q_rel > 1e-3 { work / q_rel } else { f64::NAN },
                    ca: [0.1, 0.5, 0.9].map(|x| crossing(&xb, &cyc, s, e, x)),
                    spark_adv,
                    knock,
                    knock_onset,
                }
            });
            cycles.push(Cyc { s, e, st: stats });
        }
        // patch last cycle's knock onset / integral from solver metrics if frame crossing missed sub-step onset
        if let Some(last_i) = cycles.iter().rposition(|y| y.st.is_some())
            && let Some(st) = cycles[last_i].st.as_mut()
        {
            if let Some(km) = knock_metric {
                st.knock = st.knock.max(km);
            }
            if !st.knock_onset.is_finite()
                && let Some(ko) = knock_metric_onset
            {
                st.knock_onset = ko;
            }
        }
        // indicated torque channel
        let ch = r.channels.iter().position(|c| c.comp == g.comp && c.name == "indicated torque");
        let r_time = r.time_cow();
        let torque: Vec<[f64; 2]> = ch
            .map(|c| {
                let vals = r.channel_cow(c);
                r_time.iter().zip(vals.iter()).filter(|(_, v)| v.is_finite()).map(|(t, v)| [*t, *v]).collect()
            })
            .unwrap_or_default();
        let eta_fuel = r.metrics.iter().find(|m| m.0 == g.comp && m.1 == "indicated efficiency").map(|m| m.2);
        let fuel_supplied =
            r.metrics.iter().find(|m| m.0 == g.comp && m.1 == "fuel energy supplied per cycle").map(|m| m.2);
        cyls.push(CylData {
            name: g.comp.clone(),
            v: vm.iter().map(|v| (v * 1e3) as f32).collect(),
            p: pa.iter().map(|p| (p * 1e-5) as f32).collect(),
            t: (0..n).map(|i| vol(i)[1]).collect(),
            cyc,
            xb,
            hr,
            li: (0..n).map(|i| st(i)[2] * 1e3).collect(),
            le: (0..n).map(|i| st(i)[3] * 1e3).collect(),
            cycles,
            torque: decimate(torque, MAX_TIME_PTS),
            eta_fuel,
            fuel_supplied,
            has_fric,
            has_spark,
            has_wall,
            vd,
        });
    }
    // torque of all cylinders together (every channel is sampled at the result times)
    let chans: Vec<usize> = order
        .iter()
        .filter_map(|ci| r.channels.iter().position(|c| c.comp == l.cyls[*ci].comp && c.name == "indicated torque"))
        .collect();
    let torque_sum = if chans.len() > 1 {
        let r_time = r.time_cow();
        let ch_data: Vec<std::borrow::Cow<'_, [f64]>> = chans.iter().map(|&c| r.channel_cow(c)).collect();
        decimate(
            r_time
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    [
                        *t,
                        ch_data
                            .iter()
                            .map(|d| d.get(i).copied().filter(|v| v.is_finite()).unwrap_or(0.0))
                            .sum::<f64>(),
                    ]
                })
                .collect(),
            MAX_TIME_PTS,
        )
    } else {
        vec![]
    };
    let rpm_mean = if n > 1 && t[n - 1] > t[0] { rpm.iter().map(|p| p[1].abs()).sum::<f64>() / n as f64 } else { 0.0 };
    let has_fric = cyls.iter().any(|c| c.has_fric);
    let has_spark = cyls.iter().any(|c| c.has_spark);
    let has_wall = cyls.iter().any(|c| c.has_wall);
    Some(Cache { key, t, cyls, rpm: decimate(rpm, MAX_TIME_PTS), rpm_mean, torque_sum, has_fric, has_spark, has_wall })
}

/// One curve of a plot, in the native units of the plot axes.
struct PLine {
    name: String,
    color: Color32,
    width: f32,
    dashed: bool,
    pts: Vec<[f64; 2]>,
    /// value read-out at the pointer (curves with x increasing)
    track: bool,
}

struct PlotSpec {
    salt: &'static str,
    /// axis name and native unit
    x: (&'static str, &'static str),
    y: (&'static str, &'static str),
    log: (bool, bool),
    group: Option<Id>,
    lines: Vec<PLine>,
    /// markers at the playback frame or burn milestones (native units, color, optional short label)
    marks: Vec<([f64; 2], Color32, Option<&'static str>)>,
    /// subtle vertical reference lines (x in native unit, short label) e.g. TDC / BDC / IVC / EVO
    vrefs: Vec<(f64, &'static str)>,
    now_x: Option<f64>,
    /// closed loops: the tooltip names the nearest point instead of a value at the pointer's x
    loop_tip: bool,
}

fn log_label(v: f64) -> String {
    viewkit::log_tick(v)
}

fn draw_plot(ui: &mut egui::Ui, s: PlotSpec, w: f32, h: f32) {
    let ctx = ui.ctx().clone();
    let dark = ui.visuals().dark_mode;
    let (bg_col, text_col, _) = viewkit::theme(dark);
    let (xs, ys) = (UnitSel::get(&ctx, s.x.1), UnitSel::get(&ctx, s.y.1));
    let (lx, ly) = s.log;
    let mut plot = viewkit::plot((s.salt, &xs.shown, &ys.shown, lx, ly)).width(w).height(h);
    if let Some(g) = s.group {
        plot = plot.link_axis(g, [true, false]);
    }
    let spacer =
        |i: egui_plot::GridInput| if i.bounds.1 - i.bounds.0 < 3.0 { [0.1, 0.5, 1.0] } else { [1.0, 2.0, 10.0] };
    if lx {
        plot = plot.x_grid_spacer(egui_plot::uniform_grid_spacer(spacer)).x_axis_formatter(|m, _| log_label(m.value));
    }
    if ly {
        plot = plot.y_grid_spacer(egui_plot::uniform_grid_spacer(spacer)).y_axis_formatter(|m, _| log_label(m.value));
    }
    let tx = |v: f64| if lx { v.log10() } else { v };
    let ty = |v: f64| if ly { v.log10() } else { v };
    let map = |p: &[f64; 2]| [tx(xs.v(p[0])), ty(ys.v(p[1]))];
    let ok =
        |p: &&[f64; 2]| p[0].is_finite() && p[1].is_finite() && (!lx || xs.v(p[0]) > 0.0) && (!ly || ys.v(p[1]) > 0.0);
    let resp = viewkit::with_legend(ui, plot).show(ui, |pu| {
        let mut hv = Hover::begin_scaled(pu, s.group, [!lx, !ly]);
        for ln in &s.lines {
            let pts: Vec<[f64; 2]> = ln.pts.iter().filter(ok).map(map).collect();
            if pts.is_empty() {
                continue;
            }
            let style = if ln.dashed { LineStyle::dashed_dense() } else { LineStyle::Solid };
            if pts.len() == 1 {
                pu.points(Points::new(ln.name.clone(), pts).radius(4.0).color(ln.color));
            } else if ln.track {
                hv.line(pu, ln.name.clone(), ln.color, ln.width, style, &ys.shown, pts);
            } else {
                pu.line(Line::new(ln.name.clone(), PlotPoints::from(pts)).color(ln.color).width(ln.width).style(style));
            }
        }
        hv
    });
    let tr = resp.transform;
    let frame = *tr.frame();
    let painter = ui.painter_at(frame);
    // Subtle vertical crank-angle / timing reference lines (TDC, BDC, IVC, EVO)
    if !s.vrefs.is_empty() {
        let ref_col = theme::vp_grid_major(dark);
        let lbl_col = text_col.gamma_multiply(0.8);
        let mut last_lbl_x = f32::NEG_INFINITY;
        let mut refs = s.vrefs.clone();
        refs.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (rx, label) in refs {
            let x_disp = tx(xs.v(rx));
            if !x_disp.is_finite() {
                continue;
            }
            let px = tr.position_from_point_x(x_disp);
            if px >= frame.left() + 2.0 && px <= frame.right() - 2.0 {
                painter.line_segment(
                    [Pos2::new(px, frame.top()), Pos2::new(px, frame.bottom())],
                    Stroke::new(1.0, ref_col),
                );
                if px - last_lbl_x >= 34.0 {
                    let g = painter.layout_no_wrap(label.to_string(), FontId::proportional(theme::FONT_MIN), lbl_col);
                    let gx = (px + 2.0).min(frame.right() - g.size().x - 2.0).max(frame.left() + 2.0);
                    let pill = egui::Rect::from_min_size(
                        Pos2::new(gx - 2.0, frame.top() + 2.0),
                        g.size() + Vec2::new(4.0, 2.0),
                    );
                    painter.rect_filled(pill, 2.0, theme::scrim_fill(dark));
                    painter.galley(Pos2::new(gx, frame.top() + 3.0), g, lbl_col);
                    last_lbl_x = px;
                }
            }
        }
    }
    if !s.loop_tip {
        resp.inner.paint_with(ui, &tr, s.x.0, &xs.shown, &move |x| if lx { 10f64.powf(x) } else { x }, &move |y| {
            if ly { 10f64.powf(y) } else { y }
        });
    }
    if let Some(x) = s.now_x {
        viewkit::now_line(ui, &tr, tx(xs.v(x)), theme::cursor_now(dark));
    }
    let ring_col = theme::ink_primary(dark);
    for (p, col, tag) in &s.marks {
        let m = map(p);
        if !(m[0].is_finite() && m[1].is_finite()) {
            continue;
        }
        let c = tr.position_from_point(&PlotPoint::new(m[0], m[1]));
        if frame.contains(c) {
            painter.circle_filled(c, 6.0, bg_col);
            painter.circle_filled(c, 4.2, *col);
            painter.circle_stroke(c, 4.2, Stroke::new(1.2, ring_col));
            if let Some(lbl) = tag {
                let g = painter.layout_no_wrap((*lbl).to_string(), FontId::proportional(theme::FONT_MIN), text_col);
                let lx_pos = (c.x + 6.0).min(frame.right() - g.size().x - 3.0).max(frame.left() + 3.0);
                let ly_pos = (c.y - g.size().y * 0.5)
                    .clamp(frame.top() + 2.0, (frame.bottom() - g.size().y - 2.0).max(frame.top() + 2.0));
                let pill =
                    egui::Rect::from_min_size(Pos2::new(lx_pos - 2.0, ly_pos - 1.0), g.size() + Vec2::new(4.0, 2.0));
                painter.rect_filled(pill, 2.0, theme::scrim_fill(dark));
                painter.galley(Pos2::new(lx_pos, ly_pos), g, text_col);
            }
        }
    }
    // loops: the sample nearest to the pointer
    if s.loop_tip
        && let Some(ptr) = resp.response.hover_pos().filter(|p| frame.contains(*p))
    {
        let mut best: Option<(f32, &PLine, [f64; 2])> = None;
        for ln in s.lines.iter().filter(|l| !l.name.is_empty()) {
            for p in ln.pts.iter().filter(ok) {
                let m = map(p);
                let d = tr.position_from_point(&PlotPoint::new(m[0], m[1])).distance(ptr);
                if best.as_ref().is_none_or(|b| d < b.0) {
                    best = Some((d, ln, *p));
                }
            }
        }
        if let Some((_, ln, p)) = best.filter(|b| b.0 < 40.0) {
            let c = tr.position_from_point(&PlotPoint::new(tx(xs.v(p[0])), ty(ys.v(p[1]))));
            painter.circle_filled(c, 4.5, ln.color);
            painter.circle_stroke(c, 4.5, Stroke::new(1.2, ring_col));
            viewkit::tip(
                &painter,
                frame,
                ptr,
                &format!(
                    "{}\n{} = {} {}\n{} = {} {}",
                    ln.name,
                    s.x.0,
                    fmt2(xs.v(p[0])),
                    xs.shown,
                    s.y.0,
                    fmt2(ys.v(p[1])),
                    ys.shown
                ),
                dark,
            );
        }
    }
    viewkit::axis_chips(ui, &resp.response, &tr, Some((s.x.0, s.x.1)), Some((s.y.0, s.y.1)));
}

impl EngineView {
    /// Triggers a one-frame reset of plotted cylinder diagrams.
    pub fn reset_views(&mut self) {
        self.cache = None;
    }

    /// New results: forgets the choices and shows the first cylinder.
    pub fn reset(&mut self, r: &CaseResult) {
        self.cache = None;
        let n = r.flow.as_ref().map_or(0, |l| l.cyls.len());
        self.sel = (0..n).map(|i| i == 0).collect();
        self.cycle = CycleSel::Last;
        self.number = 1;
    }

    fn ensure(&mut self, case: usize, r: &CaseResult) {
        let key = (case, r.flow_frames.len(), r.flow_frames.as_ptr() as usize);
        if self.cache.as_ref().map(|c| c.key) != Some(key) {
            self.cache = build(key, r);
            let n = self.cache.as_ref().map_or(0, |c| c.cyls.len());
            if self.sel.len() != n {
                self.sel = (0..n).map(|i| i == 0).collect();
            }
        }
    }

    /// Cylinder names in the order of the tree and the table.
    fn names(r: &CaseResult) -> Vec<String> {
        let mut v: Vec<String> = r.flow.iter().flat_map(|l| l.cyls.iter().map(|c| c.comp.clone())).collect();
        v.sort_by(|a, b| natural_cmp(a, b));
        v
    }

    fn plot_is_near_zero(c: &Cache, p: Pl) -> bool {
        match p {
            Pl::Pv | Pl::Pressure => {
                viewkit::is_near_zero_iter(c.cyls.iter().flat_map(|d| d.p.iter().map(|&v| v as f64)))
            }
            Pl::Temperature => viewkit::is_near_zero_iter(c.cyls.iter().flat_map(|d| d.t.iter().map(|&v| v as f64))),
            Pl::Heat => viewkit::is_near_zero_iter(c.cyls.iter().flat_map(|d| d.hr.iter().map(|&v| v as f64))),
            Pl::Burn => viewkit::is_near_zero_iter(c.cyls.iter().flat_map(|d| d.xb.iter().map(|&v| v as f64))),
            Pl::Valves => {
                viewkit::is_near_zero_iter(c.cyls.iter().flat_map(|d| d.li.iter().chain(&d.le).map(|&v| v as f64)))
            }
            Pl::Torque => viewkit::is_near_zero_iter(c.cyls.iter().flat_map(|d| d.torque.iter().map(|pt| pt[1]))),
            Pl::Speed => viewkit::is_near_zero_iter(c.rpm.iter().map(|pt| pt[1])),
            Pl::PerCycle => viewkit::is_near_zero_iter(
                c.cyls
                    .iter()
                    .flat_map(|d| d.cycles.iter().filter_map(|y| y.st.as_ref()).flat_map(|s| [s.imep, s.pmax])),
            ),
        }
    }

    /// Settings in the tree on the left.
    pub fn tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        self.ensure(r.case, r);
        let dark = ui.visuals().dark_mode;
        let names = Self::names(r);
        if self.sel.len() != names.len() {
            self.sel = (0..names.len()).map(|i| i == 0).collect();
        }
        ui.horizontal_wrapped(|ui| {
            ui.label(theme::semibold("Cylinders").size(12.0).color(theme::ink_primary(dark)));
            if ui.small_button("All").clicked() {
                self.sel.iter_mut().for_each(|s| *s = true);
            }
            if ui.small_button("None").clicked() {
                self.sel.iter_mut().for_each(|s| *s = false);
            }
            icons::tool_button(
                ui,
                ui_icons::HELP,
                14.0,
                "Derived from recorded cylinder states (cycle angle, pressure, temperature, piston position, burned fraction, heat release rate, valve lifts) and indicated torque channels.\nIMEP = ∮p dV / V_d; efficiency = work / heat released.\nClick cylinder names in the summary table to toggle traces.",
            );
        });
        for (i, n) in names.iter().enumerate() {
            ui.checkbox(&mut self.sel[i], RichText::new(n).color(viewkit::pal_text(i, dark)));
        }
        viewkit::section_header(ui, "Cycle", None);
        ui.radio_value(&mut self.cycle, CycleSel::Last, "Last complete cycle");
        ui.radio_value(&mut self.cycle, CycleSel::Follow, "Cycle under playback frame")
            .on_hover_text("Automatically switches to the cycle containing the current playback frame");
        ui.horizontal_wrapped(|ui| {
            ui.radio_value(&mut self.cycle, CycleSel::Number, "Cycle no.");
            let max =
                self.cache.as_ref().map_or(10_000, |c| c.cyls.iter().map(|x| x.cycles.len()).max().unwrap_or(1)).max(1);
            if super::numfield::bounded_drag(ui, &mut self.number, 1.0, max as f64, |dv| dv).changed() {
                self.cycle = CycleSel::Number;
            }
        });
        ui.checkbox(&mut self.others, "Other cycles faded behind")
            .on_hover_text("Every complete cycle of the shown cylinders as a faint curve: cycle-to-cycle variation and the transient of the run");
        let zero_flags: [bool; 9] =
            std::array::from_fn(|i| self.cache.as_ref().is_some_and(|c| Self::plot_is_near_zero(c, PLOTS[i])));
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.label(theme::semibold("Plots").size(12.0).color(theme::ink_primary(dark)));
            if ui.small_button("Primary").clicked() {
                for (i, p) in PLOTS.iter().enumerate() {
                    self.plots[i] = matches!(p, Pl::Pv | Pl::Pressure | Pl::Heat | Pl::Torque) && !zero_flags[i];
                }
            }
            if ui.small_button("All").clicked() {
                self.plots = [true; 9];
            }
        });
        for (i, p) in PLOTS.iter().enumerate() {
            if !zero_flags[i] {
                ui.checkbox(&mut self.plots[i], p.name());
            }
        }
        let z_indices: Vec<usize> = (0..PLOTS.len()).filter(|&i| zero_flags[i]).collect();
        if !z_indices.is_empty() {
            let z_total = z_indices.len();
            let z_nsel = z_indices.iter().filter(|&&i| self.plots[i]).count();
            let hdr = if z_nsel > 0 {
                format!("Zero value  ({z_nsel}/{z_total})")
            } else {
                format!("Zero value  ({z_total})")
            };
            ui.add_space(4.0);
            let resp = egui::CollapsingHeader::new(RichText::new(hdr).strong().weak())
                .id_salt("engine_zero_value")
                .default_open(z_nsel > 0)
                .show(ui, |ui| {
                    for i in z_indices {
                        ui.checkbox(&mut self.plots[i], PLOTS[i].name());
                    }
                });
            resp.header_response.on_hover_text(viewkit::ZERO_VALUE_HOVER);
        }
    }

    /// Index of the cycle of cylinder `c` to show.
    fn resolve(&self, c: &CylData, k: usize) -> Option<usize> {
        let last = c.cycles.len().checked_sub(1)?;
        Some(match self.cycle {
            CycleSel::Last => c.cycles.iter().rposition(|y| y.st.is_some()).unwrap_or(last),
            CycleSel::Number => (self.number.max(1) - 1).min(last),
            CycleSel::Follow => c.cycles.iter().rposition(|y| y.s <= k).unwrap_or(0),
        })
    }

    pub fn show(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, k: usize) {
        self.ensure(case, r);
        let Some(cache) = self.cache.take() else {
            viewkit::empty_state(
                ui,
                ui_icons::CHART,
                "No engine cylinder states",
                "Run a transient study with Engine Cylinder components to inspect p–V diagrams, combustion metrics and cycle indicators.",
            );
            return;
        };
        self.body(ui, r, k.min(cache.t.len().saturating_sub(1)), &cache);
        self.cache = Some(cache);
    }

    fn body(&mut self, ui: &mut egui::Ui, r: &CaseResult, k: usize, c: &Cache) {
        let dark = ui.visuals().dark_mode;
        let ctx = ui.ctx().clone();
        let u_bar = UnitSel::get(&ctx, "bar");
        let u_kw = UnitSel::get(&ctx, "kW");
        let u_nm = UnitSel::get(&ctx, "N·m");
        let u_deg = UnitSel::get(&ctx, "deg");

        let sel: Vec<usize> = (0..c.cyls.len()).filter(|i| self.sel.get(*i).copied().unwrap_or(false)).collect();
        let cycles: Vec<Option<usize>> = (0..c.cyls.len()).map(|i| self.resolve(&c.cyls[i], k)).collect();
        let ncyc = c.cyls.iter().map(|x| x.cycles.iter().filter(|y| y.st.is_some()).count()).max().unwrap_or(0);

        // Compute aggregate cycle KPIs for the top KPI strip
        let (mut w_sum, mut wf_sum, mut p_sum, mut pb_sum, mut q_sum, mut vd_sum) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut w_fuel_sum, mut fuel_e_sum, mut has_all_fuel) = (0.0, 0.0, true);
        let (mut nst, mut n_fric) = (0usize, 0usize);
        let (mut pmax, mut pmax_deg) = (f64::NEG_INFINITY, f64::NAN);
        let (mut ca50_sum, mut n_ca50) = (0.0, 0usize);
        for (i, cd) in c.cyls.iter().enumerate() {
            if let Some(j) = cycles[i]
                && let Some(s) = cd.cycles[j].st.as_ref()
            {
                let last = cd.cycles.iter().rposition(|y| y.st.is_some()) == Some(j);
                let ef_val = cd.eta_fuel.filter(|_| last);
                if let Some(fe) = cd
                    .fuel_supplied
                    .filter(|_| last)
                    .or_else(|| ef_val.and_then(|e| (e > 1e-12).then(|| s.work / e)))
                {
                    w_fuel_sum += s.work;
                    fuel_e_sum += fe;
                } else {
                    has_all_fuel = false;
                }
                w_sum += s.work;
                p_sum += s.power;
                q_sum += s.q_rel;
                vd_sum += cd.vd;
                nst += 1;
                if c.has_fric && s.fmep.is_finite() {
                    wf_sum += s.fmep * cd.vd * 1e5;
                    pb_sum += s.p_brake;
                    n_fric += 1;
                }
                if s.pmax > pmax {
                    pmax = s.pmax;
                    pmax_deg = s.pmax_deg;
                }
                if s.ca[1].is_finite() {
                    ca50_sum += s.ca[1];
                    n_ca50 += 1;
                }
            } else {
                has_all_fuel = false;
            }
        }
        let imep_tot = if nst > 0 && vd_sum > 1e-12 { w_sum / vd_sum * 1e-5 } else { f64::NAN };
        let fmep_tot = if n_fric > 0 && vd_sum > 1e-12 { wf_sum / vd_sum * 1e-5 } else { f64::NAN };
        let bmep_tot = if imep_tot.is_finite() && fmep_tot.is_finite() { imep_tot - fmep_tot } else { f64::NAN };
        let omega_mean = c.rpm_mean * PI / 30.0;
        let use_brake = c.has_fric && n_fric > 0;
        let pwr_w = if use_brake { pb_sum } else { p_sum };
        let trq_nm = if nst > 0 && omega_mean.abs() > 1e-3 {
            pwr_w / omega_mean
        } else {
            f64::NAN
        };
        let eta_fuel_tot =
            if has_all_fuel && fuel_e_sum > 1e-3 { w_fuel_sum / fuel_e_sum * 100.0 } else { f64::NAN };
        let eta_ind_tot = if q_sum > 1e-3 { w_sum / q_sum * 100.0 } else { f64::NAN };
        let (eta_lbl, eta_val, eta_note) = if eta_fuel_tot.is_finite() {
            ("Fuel efficiency", eta_fuel_tot, "fuel heating value")
        } else {
            ("Indicated efficiency", eta_ind_tot, "work / heat release")
        };

        let speed_note = format!("{} cyl · {} complete", c.cyls.len(), ncyc);
        let bmep_note = if bmep_tot.is_finite() {
            format!("BMEP {} {}", fmt2(u_bar.v(bmep_tot)), u_bar.shown)
        } else {
            String::new()
        };
        let pmax_note = if pmax_deg.is_finite() {
            format!("at {} {}", fmt2(u_deg.v(pmax_deg)), u_deg.shown)
        } else {
            String::new()
        };
        let ca50_val = if n_ca50 > 0 { ca50_sum / n_ca50 as f64 } else { f64::NAN };
        let fmt_opt = |v: f64| if v.is_finite() { fmt2(v) } else { "–".to_string() };

        let mut kpis: Vec<viewkit::KpiItem<'_>> = vec![
            viewkit::KpiItem::new("Speed", fmt_opt(c.rpm_mean), "rpm").with_note(&speed_note, None),
            viewkit::KpiItem::new(
                if use_brake { "Brake torque" } else { "Indicated torque" },
                fmt_opt(u_nm.v(trq_nm)),
                &u_nm.shown,
            ),
            {
                let item = viewkit::KpiItem::new("IMEP", fmt_opt(u_bar.v(imep_tot)), &u_bar.shown);
                if !bmep_note.is_empty() { item.with_note(&bmep_note, None) } else { item }
            },
            viewkit::KpiItem::new(
                if use_brake { "Brake power" } else { "Indicated power" },
                fmt_opt(if nst > 0 { u_kw.v(pwr_w * 1e-3) } else { f64::NAN }),
                &u_kw.shown,
            ),
            viewkit::KpiItem::new(eta_lbl, fmt_opt(eta_val), "%").with_note(eta_note, None),
            {
                let item = viewkit::KpiItem::new(
                    "Peak pressure",
                    fmt_opt(if pmax.is_finite() { u_bar.v(pmax) } else { f64::NAN }),
                    &u_bar.shown,
                );
                if !pmax_note.is_empty() { item.with_note(&pmax_note, None) } else { item }
            },
        ];
        if ca50_val.is_finite() {
            kpis.push(viewkit::KpiItem::new("MFB50 (CA50)", fmt2(u_deg.v(ca50_val)), &u_deg.shown));
        }

        // Cycle status subtitle and coarse-sample check
        let mut coarse_msg: Option<String> = None;
        let mut play_cyc_hint: Option<String> = None;
        let cyc_sub = if let Some(&i) = sel.first()
            && let Some(j) = cycles[i]
        {
            let cy = &c.cyls[i].cycles[j];
            let n = cy.e - cy.s;
            let total_cyc = c.cyls[i].cycles.len();
            if n < COARSE {
                coarse_msg = Some(format!(
                    "Only {n} samples in shown cycle: reduce the output interval of the study for smooth diagrams and accurate IMEP."
                ));
            }
            if self.cycle != CycleSel::Follow && !(k >= cy.s && k < cy.e) && self.marks {
                let play_cyc = c.cyls[i].cycles.iter().rposition(|y| y.s <= k).map(|idx| idx + 1).unwrap_or(1);
                play_cyc_hint = Some(format!("Playback frame is in cycle {play_cyc}"));
            }
            let tf = viewkit::TimeFormat::for_span(
                c.t.first().copied().unwrap_or(0.0),
                c.t.last().copied().unwrap_or(0.0),
                c.t.len(),
            );
            format!(
                "{} · cycle {}/{}{} · t = {}",
                r.case_name,
                j + 1,
                total_cyc,
                if cy.st.is_none() { " (incomplete)" } else { "" },
                tf.fmt_with_unit(c.t[k]),
            )
        } else {
            let tf = viewkit::TimeFormat::for_span(
                c.t.first().copied().unwrap_or(0.0),
                c.t.last().copied().unwrap_or(0.0),
                c.t.len(),
            );
            format!("{} · t = {}", r.case_name, tf.fmt_with_unit(c.t[k]))
        };

        egui::Frame::new()
            .fill(theme::page_fill(dark))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                ui.set_min_size(ui.available_size());
                egui::ScrollArea::vertical()
                    .id_salt("engine_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let avail_w = (ui.available_width() - 2.0).max(240.0);

                        // Top KPI strip
                        viewkit::kpi_strip(ui, &kpis);
                        if let Some(msg) = &coarse_msg {
                            viewkit::status_banner(ui, Severity::Warn, msg);
                            ui.add_space(6.0);
                        }
                        if ncyc == 0 {
                            viewkit::status_banner(
                                ui,
                                Severity::Warn,
                                "No complete engine cycle in this run (a cycle ends where the crank passes its starting angle again): the table is empty, and diagrams show the partial cycle.",
                            );
                            ui.add_space(6.0);
                        }
                        if let Some(hint) = &play_cyc_hint {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(hint).small().color(theme::info(dark)));
                                if ui.small_button("Follow playback").clicked() {
                                    self.cycle = CycleSel::Follow;
                                }
                            });
                            ui.add_space(4.0);
                        }

                        let gap = 10.0;
                        let wide = avail_w >= 780.0;

                        // Partition enabled plots: prioritize Pressure + p-V in the right hero column
                        let on: Vec<Pl> = PLOTS.iter().zip(self.plots).filter(|(_, on)| *on).map(|(p, _)| *p).collect();
                        let mut hero_plots: Vec<Pl> = Vec::new();
                        for pref in [Pl::Pressure, Pl::Pv] {
                            if on.contains(&pref) && hero_plots.len() < 2 {
                                hero_plots.push(pref);
                            }
                        }
                        for &pl in &on {
                            if hero_plots.len() >= 2 {
                                break;
                            }
                            if !hero_plots.contains(&pl) {
                                hero_plots.push(pl);
                            }
                        }
                        let extra_plots: Vec<Pl> = on.iter().copied().filter(|p| !hero_plots.contains(p)).collect();

                        let draw_plot_card = |this: &mut Self, ui: &mut egui::Ui, pl: Pl, card_w: f32, h: f32| {
                            ui.vertical(|ui| {
                                ui.set_width(card_w);
                                ui.set_max_width(card_w);
                                viewkit::chart_card_with(
                                    ui,
                                    pl.name(),
                                    None,
                                    this,
                                    |ui, this| {
                                        if pl == Pl::Pv {
                                            ui.checkbox(&mut this.loglog, "Log–log");
                                        }
                                    },
                                    |ui, this| {
                                        let inner_w = ui.available_width().max(180.0);
                                        if pl == Pl::PerCycle {
                                            let group = Id::unique("engine_cycles_x");
                                            let imep_spec = this.spec_per_cycle(c, &sel, &cycles, true, group, dark);
                                            let pmax_spec = this.spec_per_cycle(c, &sel, &cycles, false, group, dark);
                                            let sub_h = (h * 0.65).max(140.0);
                                            draw_plot(ui, imep_spec, inner_w, sub_h);
                                            ui.add_space(6.0);
                                            draw_plot(ui, pmax_spec, inner_w, sub_h);
                                        } else {
                                            let spec = this.spec(pl, c, &sel, &cycles, k, dark);
                                            draw_plot(ui, spec, inner_w, h);
                                        }
                                    },
                                );
                            });
                        };

                        let draw_schematic_card = |this: &mut Self, ui: &mut egui::Ui, card_w: f32, body_h: f32| {
                            ui.vertical(|ui| {
                                ui.set_width(card_w);
                                ui.set_max_width(card_w);
                                viewkit::viz_card_with(
                                    ui,
                                    "Cylinder schematic",
                                    Some(&cyc_sub),
                                    this,
                                    |ui, this| {
                                        ui.checkbox(&mut this.marks, "Markers");
                                        ui.checkbox(&mut this.others, "Fade cycles");
                                        ui.selectable_value(&mut this.cycle, CycleSel::Follow, "Follow")
                                            .on_hover_text("Follow cycle under playback frame");
                                        ui.selectable_value(&mut this.cycle, CycleSel::Last, "Last")
                                            .on_hover_text("Last complete cycle");
                                    },
                                    |ui, this| {
                                        let inner_w = ui.available_width().max(180.0);
                                        this.cylinder_schematic(ui, c, &sel, k, inner_w, body_h, dark);
                                    },
                                );
                            });
                        };

                        // Top 2-column dashboard: Left cylinder schematic | Right stacked Pressure & p-V
                        if wide && !sel.is_empty() && !hero_plots.is_empty() {
                            let w_left = ((avail_w - gap) * 0.44).floor();
                            let w_right = (avail_w - gap - w_left).max(260.0);
                            let hero_plot_h = 205.0_f32;
                            let schem_h = if hero_plots.len() == 2 {
                                hero_plot_h * 2.0 + 54.0 + gap
                            } else {
                                280.0
                            };
                            ui.horizontal_top(|ui| {
                                ui.spacing_mut().item_spacing.x = gap;
                                draw_schematic_card(self, ui, w_left, schem_h);
                                ui.vertical(|ui| {
                                    ui.set_width(w_right);
                                    ui.set_max_width(w_right);
                                    for (idx, &pl) in hero_plots.iter().enumerate() {
                                        if idx > 0 {
                                            ui.add_space(gap);
                                        }
                                        draw_plot_card(self, ui, pl, w_right, hero_plot_h);
                                    }
                                });
                            });
                        } else {
                            draw_schematic_card(self, ui, avail_w, 280.0);
                            if !sel.is_empty() && !hero_plots.is_empty() {
                                for &pl in &hero_plots {
                                    ui.add_space(gap);
                                    draw_plot_card(self, ui, pl, avail_w, 220.0);
                                }
                            }
                        }

                        if on.is_empty() {
                            ui.add_space(gap);
                            viewkit::empty_state(
                                ui,
                                ui_icons::CHART,
                                "No plots selected",
                                "Tick one or more plots in the sidebar on the left.",
                            );
                        } else if sel.is_empty() {
                            ui.add_space(gap);
                            viewkit::empty_state(
                                ui,
                                ui_icons::CHART,
                                "No cylinders selected",
                                "Tick one or more cylinders in the sidebar or click a cylinder name in the table below.",
                            );
                        } else if !extra_plots.is_empty() {
                            ui.add_space(gap);
                            let cols = if avail_w >= 740.0 { 2usize.min(extra_plots.len()) } else { 1 };
                            let col_w = ((avail_w - gap * (cols as f32 - 1.0)) / cols as f32).max(220.0);
                            for row in extra_plots.chunks(cols) {
                                ui.horizontal_top(|ui| {
                                    ui.spacing_mut().item_spacing.x = gap;
                                    for &pl in row {
                                        draw_plot_card(self, ui, pl, col_w, 225.0);
                                    }
                                });
                                ui.add_space(gap);
                            }
                        }

                        ui.add_space(gap);
                        self.table(ui, c, &cycles);
                    });
            });
    }

    /// Animated 2D cylinder cross-section driven purely by recorded frame states (volume, pressure,
    /// temperature, burned fraction, heat release rate, intake/exhaust valve lifts, crank angle).
    fn cylinder_schematic(
        &self,
        ui: &mut egui::Ui,
        c: &Cache,
        sel: &[usize],
        k: usize,
        w: f32,
        h: f32,
        dark: bool,
    ) {
        let well_bg = theme::canvas_fill(dark);
        let well_border = theme::border_subtle(dark);
        let well_r = CornerRadius::same(theme::r_sm());
        let (resp, p) = ui.allocate_painter(Vec2::new(w, h.max(200.0)), Sense::hover());
        let rect = resp.rect;
        p.rect_filled(rect, well_r, well_bg);
        p.rect_stroke(rect, well_r, Stroke::new(1.0, well_border), StrokeKind::Inside);
        let p = p.with_clip_rect(rect);

        let show_ids: Vec<usize> = if sel.is_empty() {
            (0..c.cyls.len().min(4)).collect()
        } else {
            sel.iter().copied().take(4).collect()
        };
        if show_ids.is_empty() {
            return;
        }
        let ctx = ui.ctx();
        let u_bar = UnitSel::get(ctx, "bar");
        let u_k = UnitSel::get(ctx, "K");
        let u_deg = UnitSel::get(ctx, "deg");
        let (_, tc, wall) = viewkit::theme(dark);
        let muted = theme::ink_muted(dark);
        let f_min = FontId::proportional(theme::FONT_MIN);
        let f_lbl = theme::font_semibold(12.0);
        let intake_col = viewkit::pal_for(0, dark);
        let exhaust_col = viewkit::pal_for(1, dark);

        // Global temperature range across displayed cylinders for consistent gas coloring
        let (mut t_lo, mut t_hi) = (300.0_f32, 900.0_f32);
        let mut l_max = 8.0_f32;
        for &ci in &show_ids {
            let cd = &c.cyls[ci];
            for &tv in &cd.t {
                if tv.is_finite() {
                    t_lo = t_lo.min(tv);
                    t_hi = t_hi.max(tv);
                }
            }
            for &lv in cd.li.iter().chain(&cd.le) {
                if lv.is_finite() {
                    l_max = l_max.max(lv);
                }
            }
        }
        let t_span = (t_hi - t_lo).max(200.0);

        let n = show_ids.len();
        let pad_x = 10.0;
        let slot_gap = 8.0;
        let slot_w = ((rect.width() - 2.0 * pad_x - slot_gap * (n.saturating_sub(1) as f32)) / n as f32).max(60.0);
        let pointer = resp.hover_pos();
        let mut hover_tip: Option<String> = None;

        for (si, &ci) in show_ids.iter().enumerate() {
            let cd = &c.cyls[ci];
            let kk = k.min(cd.v.len().saturating_sub(1));
            let v_now = cd.v.get(kk).copied().unwrap_or(0.0);
            let p_now = cd.p.get(kk).copied().unwrap_or(0.0);
            let t_now = cd.t.get(kk).copied().unwrap_or(300.0);
            let ang = cd.cyc.get(kk).copied().unwrap_or(0.0);
            let xb_now = cd.xb.get(kk).copied().unwrap_or(0.0);
            let hr_now = cd.hr.get(kk).copied().unwrap_or(0.0);
            let li_now = cd.li.get(kk).copied().unwrap_or(0.0);
            let le_now = cd.le.get(kk).copied().unwrap_or(0.0);

            let (mut v_min, mut v_max) = (f32::INFINITY, f32::NEG_INFINITY);
            for &vv in &cd.v {
                if vv.is_finite() {
                    v_min = v_min.min(vv);
                    v_max = v_max.max(vv);
                }
            }
            let stroke_frac = if v_max > v_min + 1e-9 {
                ((v_now - v_min) / (v_max - v_min)).clamp(0.0, 1.0)
            } else {
                0.5
            };

            let x0 = rect.left() + pad_x + si as f32 * (slot_w + slot_gap);
            let slot = Rect::from_min_size(Pos2::new(x0, rect.top() + 8.0), Vec2::new(slot_w, rect.height() - 16.0));
            let cx = slot.center().x;

            // Header label + stroke phase
            let cyl_col = viewkit::pal_text(ci, dark);
            p.text(Pos2::new(cx, slot.top()), Align2::CENTER_TOP, &cd.name, f_lbl.clone(), cyl_col);
            let phase = if li_now > 0.25 {
                "Intake"
            } else if le_now > 0.25 {
                "Exhaust"
            } else if hr_now > 0.5 {
                "Combustion"
            } else if ang >= 0.0 && ang < 180.0 {
                "Expansion"
            } else {
                "Compression"
            };
            p.text(Pos2::new(cx, slot.top() + 16.0), Align2::CENTER_TOP, phase, f_min.clone(), muted);

            // Geometry layout inside slot
            let bore_w = (slot.width() * 0.62).clamp(36.0, 124.0);
            let head_y = slot.top() + 42.0;
            let footer_h = 44.0;
            let mech_h = (slot.bottom() - footer_h - head_y).max(96.0);
            let clearance_h = (mech_h * 0.11).clamp(10.0, 22.0);
            let stroke_h = (mech_h * 0.42).clamp(34.0, 108.0);
            let piston_h = (stroke_h * 0.34).clamp(14.0, 28.0);
            let liner_bot = head_y + clearance_h + stroke_h + piston_h + 6.0;
            let bore_l = cx - bore_w * 0.5;
            let bore_r = cx + bore_w * 0.5;

            // Gas charge rectangle colored by temperature via Plasma colormap
            let piston_top = head_y + clearance_h + stroke_frac * stroke_h;
            let t01 = ((t_now - t_lo) / t_span).clamp(0.0, 1.0);
            let rgb = omp::colormap::eval_rgb(omp::colormap::Colormap::Plasma, t01 as f64);
            let gas_col = Color32::from_rgba_unmultiplied(rgb[0], rgb[1], rgb[2], if dark { 205 } else { 185 });
            let gas_rect = Rect::from_min_max(Pos2::new(bore_l + 2.0, head_y + 2.0), Pos2::new(bore_r - 2.0, piston_top));
            p.rect_filled(gas_rect, 0.0, gas_col);

            // Subtle spark / flame core glow when actively burning
            if hr_now > 0.2 {
                let glow_r = (bore_w * 0.26 * (0.4 + 0.6 * xb_now.clamp(0.0, 1.0))).max(6.0);
                let spark_pos = Pos2::new(cx, (head_y + 8.0).min(piston_top - 4.0));
                p.circle_filled(spark_pos, glow_r, Color32::from_rgba_unmultiplied(255, 224, 120, 110));
                p.circle_filled(spark_pos, glow_r * 0.45, Color32::from_rgba_unmultiplied(255, 250, 220, 190));
            }

            // Cylinder walls and head
            let wall_stroke = Stroke::new(2.2, wall);
            p.line_segment([Pos2::new(bore_l, head_y), Pos2::new(bore_r, head_y)], wall_stroke);
            p.line_segment([Pos2::new(bore_l, head_y), Pos2::new(bore_l, liner_bot)], wall_stroke);
            p.line_segment([Pos2::new(bore_r, head_y), Pos2::new(bore_r, liner_bot)], wall_stroke);

            // Intake (left) and exhaust (right) valves lifting downward into chamber
            let max_valve_drop = (clearance_h * 0.95).clamp(6.0, 14.0);
            let valve_w = (bore_w * 0.22).clamp(8.0, 22.0);
            for (vx, lift, col) in [
                (cx - bore_w * 0.25, li_now, intake_col),
                (cx + bore_w * 0.25, le_now, exhaust_col),
            ] {
                let drop = (lift / l_max.max(1e-3)).clamp(0.0, 1.0) * max_valve_drop;
                let vy = head_y + 2.0 + drop;
                p.line_segment([Pos2::new(vx, head_y - 12.0 + drop), Pos2::new(vx, vy)], Stroke::new(2.0, col));
                p.line_segment(
                    [Pos2::new(vx - valve_w * 0.5, vy), Pos2::new(vx + valve_w * 0.5, vy)],
                    Stroke::new(3.0, col),
                );
            }

            // Piston body + compression rings
            let piston_rect = Rect::from_min_size(Pos2::new(bore_l + 2.5, piston_top), Vec2::new(bore_w - 5.0, piston_h));
            let piston_fill = viewkit::mix(theme::panel_alt_fill(dark), theme::border_strong(dark), 0.55);
            p.rect_filled(piston_rect, CornerRadius::same(2), piston_fill);
            p.rect_stroke(piston_rect, CornerRadius::same(2), Stroke::new(1.2, tc.gamma_multiply(0.8)), StrokeKind::Inside);
            for ring_i in 1..=2 {
                let ry = piston_top + 4.0 * ring_i as f32;
                if ry < piston_rect.bottom() - 3.0 {
                    p.line_segment(
                        [Pos2::new(piston_rect.left() + 2.0, ry), Pos2::new(piston_rect.right() - 2.0, ry)],
                        Stroke::new(1.0, muted),
                    );
                }
            }

            // Crankshaft circle & connecting rod
            let crank_r = (stroke_h * 0.44).clamp(12.0, 34.0);
            let crank_cy = (liner_bot + crank_r + 10.0).min(slot.bottom() - footer_h - crank_r - 2.0);
            let crank_c = Pos2::new(cx, crank_cy);
            let rad = (ang as f32).to_radians();
            let pin = crank_c + Vec2::new(rad.sin(), -rad.cos()) * crank_r;
            let wrist = Pos2::new(cx, piston_rect.center().y);
            p.circle_stroke(crank_c, crank_r, Stroke::new(1.2, wall.gamma_multiply(0.55)));
            p.line_segment([crank_c, pin], Stroke::new(2.6, wall));
            p.line_segment([wrist, pin], Stroke::new(2.4, tc.gamma_multiply(0.85)));
            p.circle_filled(wrist, 3.0, tc);
            p.circle_filled(pin, 3.2, cyl_col);
            p.circle_filled(crank_c, 3.0, wall);

            // Live readout footer inside slot
            let fy = slot.bottom() - footer_h + 4.0;
            p.text(
                Pos2::new(cx, fy),
                Align2::CENTER_TOP,
                format!("{} {} · {} {}", fmt2(u_bar.v(p_now as f64)), u_bar.shown, fmt2(u_k.v(t_now as f64)), u_k.shown),
                f_min.clone(),
                tc,
            );
            p.text(
                Pos2::new(cx, fy + 16.0),
                Align2::CENTER_TOP,
                format!("θ {} {} · x_b {}", fmt2(u_deg.v(ang as f64)), u_deg.shown, fmt2(xb_now as f64)),
                f_min.clone(),
                muted,
            );

            if let Some(pos) = pointer
                && slot.contains(pos)
            {
                hover_tip = Some(format!(
                    "{} ({phase})\nCrank angle: {} {}\nPressure: {} {}\nTemperature: {} {}\nBurned fraction: {}\nIntake / exhaust lift: {} / {} mm",
                    cd.name,
                    fmt2(u_deg.v(ang as f64)),
                    u_deg.shown,
                    fmt2(u_bar.v(p_now as f64)),
                    u_bar.shown,
                    fmt2(u_k.v(t_now as f64)),
                    u_k.shown,
                    fmt2(xb_now as f64),
                    fmt2(li_now as f64),
                    fmt2(le_now as f64),
                ));
            }
        }
        if let (Some(pos), Some(txt)) = (pointer, hover_tip) {
            viewkit::tip(&p, rect, pos, &txt, dark);
        }
    }

    /// Table of the indicators of the shown cycle of every cylinder.
    fn table(&mut self, ui: &mut egui::Ui, c: &Cache, cycles: &[Option<usize>]) {
        let ctx = ui.ctx();
        let dark = ui.visuals().dark_mode;
        let u_bar = UnitSel::get(ctx, "bar");
        let u_j = UnitSel::get(ctx, "J");
        let u_kw = UnitSel::get(ctx, "kW");
        let u_nm = UnitSel::get(ctx, "N·m");
        let u_deg = UnitSel::get(ctx, "deg");
        viewkit::viz_card(ui, "Cycle indicators", Some("Click a cylinder name to toggle plots"), |_| {}, |ui| {
            egui::ScrollArea::horizontal().id_salt("engine_table").auto_shrink([false, true]).show(ui, |ui| {
                let hdr_bg = ui.painter().add(egui::Shape::Noop);
                let mut hdr_y = (0.0f32, 0.0f32);
                let mut row_ys: Vec<f32> = Vec::new();
                let grid_resp = egui::Grid::new("engine_stats").spacing([14.0, 5.0]).show(ui, |ui| {
                    let mut hdrs = vec![
                        "Cylinder".to_string(),
                        "Cycle".to_string(),
                        format!("IMEP [{}]", u_bar.shown),
                    ];
                    if c.has_fric {
                        hdrs.push(format!("FMEP [{}]", u_bar.shown));
                        hdrs.push(format!("BMEP [{}]", u_bar.shown));
                        hdrs.push(format!("T fric [{}]", u_nm.shown));
                    }
                    hdrs.push(format!("Work [{}]", u_j.shown));
                    hdrs.push(format!("Power [{}]", u_kw.shown));
                    if c.has_fric {
                        hdrs.push(format!("Brake power [{}]", u_kw.shown));
                    }
                    if c.has_wall {
                        hdrs.push(format!("Wall loss [{}]", u_kw.shown));
                    }
                    hdrs.extend([
                        "η indicated [%]".to_string(),
                        "η fuel [%]".to_string(),
                        format!("p max [{}]", u_bar.shown),
                        format!("At [{}]", u_deg.shown),
                        format!("CA10 [{}]", u_deg.shown),
                        format!("CA50 [{}]", u_deg.shown),
                        format!("CA90 [{}]", u_deg.shown),
                        format!("10–90 [{}]", u_deg.shown),
                    ]);
                    if c.has_spark {
                        hdrs.push(format!("Spark [{} BTDC]", u_deg.shown));
                        hdrs.push("Knock [-]".to_string());
                        hdrs.push(format!("Knock onset [{}]", u_deg.shown));
                    }
                    hdr_y.0 = ui.cursor().top() - 2.0;
                    for h in &hdrs {
                        ui.label(theme::semibold(h).size(11.5).color(theme::ink_secondary(dark)));
                    }
                    ui.end_row();
                    hdr_y.1 = ui.cursor().top() - 2.0;
                    let num = |v: f64| if v.is_finite() { fmt2(v) } else { "–".into() };
                    let (mut w_sum, mut wf_sum, mut p_sum, mut pb_sum, mut qw_sum, mut q_sum, mut vd_sum, mut tf_sum, mut nst, mut pmax) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, f64::NEG_INFINITY);
                    let (mut w_fuel_sum, mut fuel_e_sum, mut has_all_fuel) = (0.0, 0.0, true);
                    let mut n_fric = 0usize;
                    for (i, cd) in c.cyls.iter().enumerate() {
                        if i > 0 {
                            row_ys.push(ui.cursor().top() - 2.5);
                        }
                    let on = self.sel.get(i).copied().unwrap_or(false);
                    let eye = if on { ui_icons::EYE } else { ui_icons::EYE_OFF };
                    let txt = if on {
                        RichText::new(&cd.name).color(viewkit::pal_text(i, dark)).strong()
                    } else {
                        RichText::new(&cd.name).weak()
                    };
                    if ui
                        .add(egui::Button::selectable(on, (icons::atom(eye), txt)))
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .on_hover_text("Click to show / hide this cylinder in the plots")
                        .clicked()
                    {
                        self.sel[i] = !on;
                    }
                    let cy = cycles[i].map(|j| (j, &cd.cycles[j]));
                    ui.label(cy.map_or("–".to_string(), |(j, y)| if y.st.is_some() { format!("{}", j + 1) } else { format!("{} (incomplete)", j + 1) }));
                    match cy.and_then(|(j, y)| y.st.as_ref().map(|s| (j, s))) {
                        Some((j, s)) => {
                            let last = cd.cycles.iter().rposition(|y| y.st.is_some()) == Some(j);
                            let ef_val = cd.eta_fuel.filter(|_| last);
                            if let Some(fe) = cd.fuel_supplied.filter(|_| last).or_else(|| ef_val.and_then(|e| (e > 1e-12).then(|| s.work / e))) {
                                w_fuel_sum += s.work;
                                fuel_e_sum += fe;
                            } else {
                                has_all_fuel = false;
                            }
                            ui.label(num(u_bar.v(s.imep)));
                            if c.has_fric {
                                ui.label(num(u_bar.v(s.fmep)));
                                ui.label(num(u_bar.v(s.bmep)));
                                ui.label(num(u_nm.v(s.t_fric)));
                                if s.fmep.is_finite() {
                                    wf_sum += s.fmep * cd.vd * 1e5;
                                    pb_sum += s.p_brake;
                                    tf_sum += s.t_fric;
                                    n_fric += 1;
                                }
                            }
                            ui.label(num(u_j.v(s.work)));
                            ui.label(num(u_kw.v(s.power * 1e-3)));
                            if c.has_fric {
                                ui.label(num(u_kw.v(s.p_brake * 1e-3)));
                            }
                            if c.has_wall {
                                ui.label(num(u_kw.v(s.q_wall * 1e-3)));
                                if s.q_wall.is_finite() {
                                    qw_sum += s.q_wall;
                                }
                            }
                            ui.label(num(s.eta * 100.0));
                            ui.label(ef_val.map_or("–".to_string(), |e| num(e * 100.0)));
                            ui.label(num(u_bar.v(s.pmax)));
                            for ang in [s.pmax_deg, s.ca[0], s.ca[1], s.ca[2], s.ca[2] - s.ca[0]] {
                                ui.label(num(u_deg.v(ang)));
                            }
                            if c.has_spark {
                                ui.label(num(u_deg.v(s.spark_adv)));
                                ui.label(num(s.knock));
                                ui.label(num(u_deg.v(s.knock_onset)));
                            }
                            w_sum += s.work;
                            p_sum += s.power;
                            q_sum += s.q_rel;
                            vd_sum += cd.vd;
                            nst += 1;
                            pmax = pmax.max(s.pmax);
                        }
                        None => {
                            has_all_fuel = false;
                            for _ in 2..hdrs.len() {
                                ui.label("–");
                            }
                        }
                    }
                    ui.end_row();
                }
                    if nst > 1 {
                        row_ys.push(ui.cursor().top() - 2.5);
                        ui.label(RichText::new("All cylinders").italics()).on_hover_text("Totals of the shown cycle of every cylinder (with 'cycle under the playback frame' these cycles can differ per cylinder). IMEP = total work over total displacement.");
                        ui.label("");
                        let imep_tot = w_sum / vd_sum.max(1e-12) * 1e-5;
                        ui.label(RichText::new(num(u_bar.v(imep_tot))).italics());
                        if c.has_fric {
                            let fmep_tot = if n_fric > 0 { wf_sum / vd_sum.max(1e-12) * 1e-5 } else { f64::NAN };
                            let bmep_tot = if fmep_tot.is_finite() { imep_tot - fmep_tot } else { f64::NAN };
                            ui.label(RichText::new(num(u_bar.v(fmep_tot))).italics());
                            ui.label(RichText::new(num(u_bar.v(bmep_tot))).italics());
                            ui.label(RichText::new(num(if n_fric > 0 { u_nm.v(tf_sum) } else { f64::NAN })).italics());
                        }
                        ui.label(RichText::new(num(u_j.v(w_sum))).italics());
                        ui.label(RichText::new(num(u_kw.v(p_sum * 1e-3))).italics());
                        if c.has_fric {
                            ui.label(RichText::new(num(if n_fric > 0 { u_kw.v(pb_sum * 1e-3) } else { f64::NAN })).italics());
                        }
                        if c.has_wall {
                            ui.label(RichText::new(num(u_kw.v(qw_sum * 1e-3))).italics());
                        }
                        ui.label(RichText::new(num(if q_sum > 1e-3 { w_sum / q_sum * 100.0 } else { f64::NAN })).italics());
                        let eta_fuel_tot = if has_all_fuel && fuel_e_sum > 1e-3 { w_fuel_sum / fuel_e_sum * 100.0 } else { f64::NAN };
                        ui.label(RichText::new(num(eta_fuel_tot)).italics());
                        ui.label(RichText::new(num(u_bar.v(pmax))).italics());
                        ui.end_row();
                    }
                });
                let gr = grid_resp.response.rect;
                let hdr_rect = egui::Rect::from_min_max(Pos2::new(gr.left() - 4.0, hdr_y.0), Pos2::new(gr.right() + 4.0, hdr_y.1));
                ui.painter().set(
                    hdr_bg,
                    egui::Shape::rect_filled(hdr_rect, egui::CornerRadius::same(theme::r_sm()), theme::panel_alt_fill(dark)),
                );
                ui.painter().hline(hdr_rect.x_range(), hdr_y.1, Stroke::new(1.0, theme::border_default(dark)));
                for y in row_ys {
                    ui.painter().hline(hdr_rect.x_range(), y, Stroke::new(1.0, theme::border_subtle(dark)));
                }
            });
        });
    }

    /// Crank-angle reference markers (TDC, BDC, IVC, EVO) for the first selected cylinder's shown cycle.
    fn crank_refs(c: &Cache, sel: &[usize], cycles: &[Option<usize>]) -> Vec<(f64, &'static str)> {
        let Some(&ci) = sel.first() else { return vec![] };
        let Some(j) = cycles[ci] else { return vec![] };
        let cd = &c.cyls[ci];
        let y = &cd.cycles[j];
        if y.e <= y.s {
            return vec![];
        }
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for q in y.s..y.e {
            let a = cd.cyc[q] as f64;
            if a.is_finite() {
                lo = lo.min(a);
                hi = hi.max(a);
            }
        }
        if !lo.is_finite() || !(hi > lo) {
            return vec![];
        }
        let mut refs: Vec<(f64, &'static str)> = vec![];
        // TDC / BDC every 180 deg within the plotted cycle angle span
        let k0 = (lo / 180.0).ceil() as i32;
        let k1 = (hi / 180.0).floor() as i32;
        for m in k0..=k1 {
            let deg = m as f64 * 180.0;
            let lbl = if m == 0 {
                "TDC"
            } else if m % 2 == 0 {
                "TDC"
            } else {
                "BDC"
            };
            refs.push((deg, lbl));
        }
        // Detect IVC (intake falling below 0.1 mm) and EVO (exhaust rising above 0.1 mm)
        let mut ivc = None;
        let mut evo = None;
        for q in (y.s + 1)..y.e {
            if ivc.is_none() && cd.li[q - 1] >= 0.1 && cd.li[q] < 0.1 {
                ivc = Some(cd.cyc[q] as f64);
            }
            if evo.is_none() && cd.le[q - 1] < 0.1 && cd.le[q] >= 0.1 {
                evo = Some(cd.cyc[q] as f64);
            }
        }
        if let Some(a) = ivc {
            refs.push((a, "IVC"));
        }
        if let Some(a) = evo {
            refs.push((a, "EVO"));
        }
        refs
    }

    /// The curves of plot `pl` for the shown cylinders and cycles.
    fn spec(&self, pl: Pl, c: &Cache, sel: &[usize], cycles: &[Option<usize>], k: usize, dark: bool) -> PlotSpec {
        let many = sel.len() > 1;
        let ca_axis = Id::unique("engine_crank_axis");
        let time_axis = Id::unique("engine_time_axis");
        let mut s = PlotSpec {
            salt: "engine_plot",
            x: ("crank angle (0 = firing TDC)", "deg"),
            y: ("", ""),
            log: (false, false),
            group: Some(ca_axis),
            lines: vec![],
            marks: vec![],
            vrefs: vec![],
            now_x: None,
            loop_tip: false,
        };
        let faded =
            |col: Color32| Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), if dark { 55 } else { 70 });
        // curve `f(i) -> [x, y]` of the shown cycle of cylinder `i`, and the faded other complete cycles
        let cycle_lines = |s: &mut PlotSpec,
                           f: &dyn Fn(&CylData, usize) -> [f64; 2],
                           suffix: &str,
                           color: &dyn Fn(usize) -> Color32,
                           dashed: bool,
                           track: bool,
                           closed: bool| {
            for &i in sel {
                let cd = &c.cyls[i];
                let Some(j) = cycles[i] else { continue };
                if self.others {
                    // at most ~40 faded cycles
                    let step = (cd.cycles.len() / 40).max(1);
                    for y in cd
                        .cycles
                        .iter()
                        .enumerate()
                        .filter(|(jj, y)| *jj != j && y.st.is_some() && jj % step == 0)
                        .map(|(_, y)| y)
                    {
                        s.lines.push(PLine {
                            name: String::new(),
                            color: faded(color(i)),
                            width: 1.0,
                            dashed: false,
                            pts: (y.s..if closed { (y.e + 1).min(cd.cyc.len()) } else { y.e })
                                .map(|q| f(cd, q))
                                .collect(),
                            track: false,
                        });
                    }
                }
                let y = &cd.cycles[j];
                let end = if closed { (y.e + 1).min(cd.cyc.len()) } else { y.e };
                s.lines.push(PLine {
                    name: format!("{}{}", cd.name, suffix),
                    color: color(i),
                    width: 2.0,
                    dashed,
                    pts: (y.s..end).map(|q| f(cd, q)).collect(),
                    track,
                });
            }
        };
        let own = |i: usize| viewkit::pal_for(i, dark);
        let mark = |s: &mut PlotSpec, f: &dyn Fn(&CylData) -> [f64; 2]| {
            if self.marks {
                for &i in sel {
                    s.marks.push((f(&c.cyls[i]), viewkit::pal_for(i, dark), None));
                }
            }
        };
        match pl {
            Pl::Pv => {
                s.salt = "engine_pv";
                s.x = ("volume", "L");
                s.y = ("pressure", "bar");
                s.log = (self.loglog, self.loglog);
                s.group = None;
                s.loop_tip = true;
                cycle_lines(&mut s, &|d, q| [d.v[q] as f64, d.p[q] as f64], "", &own, false, false, true);
                mark(&mut s, &|d| [d.v[k] as f64, d.p[k] as f64]);
            }
            Pl::Pressure => {
                s.salt = "engine_p";
                s.y = ("pressure", "bar");
                s.vrefs = Self::crank_refs(c, sel, cycles);
                cycle_lines(&mut s, &|d, q| [d.cyc[q] as f64, d.p[q] as f64], "", &own, false, true, false);
                mark(&mut s, &|d| [d.cyc[k] as f64, d.p[k] as f64]);
            }
            Pl::Temperature => {
                s.salt = "engine_t";
                s.y = ("temperature", "K");
                s.vrefs = Self::crank_refs(c, sel, cycles);
                cycle_lines(&mut s, &|d, q| [d.cyc[q] as f64, d.t[q] as f64], "", &own, false, true, false);
                mark(&mut s, &|d| [d.cyc[k] as f64, d.t[k] as f64]);
            }
            Pl::Heat => {
                s.salt = "engine_hr";
                s.y = ("heat release rate", "J/deg");
                s.vrefs = Self::crank_refs(c, sel, cycles);
                cycle_lines(&mut s, &|d, q| [d.cyc[q] as f64, d.hr[q] as f64], "", &own, false, true, false);
                mark(&mut s, &|d| [d.cyc[k] as f64, d.hr[k] as f64]);
            }
            Pl::Burn => {
                s.salt = "engine_xb";
                s.y = ("burned fraction", "");
                s.vrefs = Self::crank_refs(c, sel, cycles);
                cycle_lines(&mut s, &|d, q| [d.cyc[q] as f64, d.xb[q] as f64], "", &own, false, true, false);
                mark(&mut s, &|d| [d.cyc[k] as f64, d.xb[k] as f64]);
                // burn angles of the shown cycles (labeled CA10 / CA50 / CA90 for the first selected cylinder)
                let burn_col = theme::iface_active(dark);
                let ca_tags = ["CA10", "CA50", "CA90"];
                for (si, &i) in sel.iter().enumerate() {
                    if let Some(st) = cycles[i].and_then(|j| c.cyls[i].cycles[j].st.as_ref()) {
                        for ((a, frac), tag) in st.ca.iter().zip([0.1, 0.5, 0.9]).zip(ca_tags) {
                            if a.is_finite() && self.marks {
                                s.marks.push(([*a, frac], burn_col, (si == 0).then_some(tag)));
                            }
                        }
                    }
                }
            }
            Pl::Valves => {
                s.salt = "engine_lift";
                s.y = ("valve lift", "mm");
                s.vrefs = Self::crank_refs(c, sel, cycles);
                let (cin, cex) = (viewkit::pal_for(0, dark), viewkit::pal_for(1, dark));
                // one cylinder: the colors of the flow view (intake blue, exhaust orange); several: the cylinder colors, exhaust dashed
                let col = |i: usize, ex: bool| {
                    if many {
                        viewkit::pal_for(i, dark)
                    } else if ex {
                        cex
                    } else {
                        cin
                    }
                };
                cycle_lines(
                    &mut s,
                    &|d, q| [d.cyc[q] as f64, d.li[q] as f64],
                    " intake",
                    &|i| col(i, false),
                    false,
                    true,
                    false,
                );
                cycle_lines(
                    &mut s,
                    &|d, q| [d.cyc[q] as f64, d.le[q] as f64],
                    " exhaust",
                    &|i| col(i, true),
                    many,
                    true,
                    false,
                );
                if self.marks {
                    for &i in sel {
                        let d = &c.cyls[i];
                        s.marks.push(([d.cyc[k] as f64, d.li[k] as f64], col(i, false), None));
                        s.marks.push(([d.cyc[k] as f64, d.le[k] as f64], col(i, true), None));
                    }
                }
            }
            Pl::Torque => {
                s.salt = "engine_torque";
                s.x = ("time", "s");
                s.y = ("indicated torque", "N·m");
                s.group = Some(time_axis);
                s.now_x = Some(c.t[k]);
                for &i in sel {
                    let cd = &c.cyls[i];
                    if !cd.torque.is_empty() {
                        s.lines.push(PLine {
                            name: cd.name.clone(),
                            color: viewkit::pal_for(i, dark),
                            width: 1.6,
                            dashed: false,
                            pts: cd.torque.clone(),
                            track: true,
                        });
                    }
                }
                if !c.torque_sum.is_empty() {
                    let sum_col = theme::ink_secondary(dark);
                    s.lines.push(PLine {
                        name: "all cylinders".into(),
                        color: sum_col,
                        width: 1.8,
                        dashed: true,
                        pts: c.torque_sum.clone(),
                        track: true,
                    });
                }
            }
            Pl::Speed => {
                s.salt = "engine_rpm";
                s.x = ("time", "s");
                s.y = ("engine speed", "rpm");
                s.group = Some(time_axis);
                s.now_x = Some(c.t[k]);
                s.lines.push(PLine {
                    name: "engine speed".into(),
                    color: viewkit::pal_for(0, dark),
                    width: 1.8,
                    dashed: false,
                    pts: c.rpm.clone(),
                    track: true,
                });
            }
            Pl::PerCycle => {
                s.salt = "engine_cycles";
                s.x = ("cycle", "");
                s.y = ("", "bar");
                s.group = None;
                for &i in sel {
                    let cd = &c.cyls[i];
                    let done: Vec<(usize, &Stats)> =
                        cd.cycles.iter().enumerate().filter_map(|(j, y)| y.st.as_ref().map(|st| (j + 1, st))).collect();
                    s.lines.push(PLine {
                        name: format!("{} IMEP", cd.name),
                        color: viewkit::pal_for(i, dark),
                        width: 2.0,
                        dashed: false,
                        pts: done.iter().map(|(j, st)| [*j as f64, st.imep]).collect(),
                        track: true,
                    });
                    s.lines.push(PLine {
                        name: format!("{} peak pressure", cd.name),
                        color: viewkit::pal_for(i, dark),
                        width: 1.6,
                        dashed: true,
                        pts: done.iter().map(|(j, st)| [*j as f64, st.pmax]).collect(),
                        track: true,
                    });
                }
                // the shown cycle of the first cylinder
                if self.marks {
                    s.now_x = sel.first().and_then(|i| cycles[*i]).map(|j| (j + 1) as f64);
                }
            }
        }
        s
    }

    fn spec_per_cycle(
        &self,
        c: &Cache,
        sel: &[usize],
        cycles: &[Option<usize>],
        imep: bool,
        group: Id,
        dark: bool,
    ) -> PlotSpec {
        let mut s = PlotSpec {
            salt: if imep { "engine_cycles_imep" } else { "engine_cycles_pmax" },
            x: ("cycle", ""),
            y: (if imep { "IMEP / BMEP" } else { "peak pressure" }, "bar"),
            log: (false, false),
            group: Some(group),
            lines: vec![],
            marks: vec![],
            vrefs: vec![],
            now_x: if self.marks { sel.first().and_then(|i| cycles[*i]).map(|j| (j + 1) as f64) } else { None },
            loop_tip: false,
        };
        for &i in sel {
            let cd = &c.cyls[i];
            let done: Vec<(usize, &Stats)> =
                cd.cycles.iter().enumerate().filter_map(|(j, y)| y.st.as_ref().map(|st| (j + 1, st))).collect();
            if imep {
                s.lines.push(PLine {
                    name: format!("{} IMEP", cd.name),
                    color: viewkit::pal_for(i, dark),
                    width: 2.0,
                    dashed: false,
                    pts: done.iter().map(|(j, st)| [*j as f64, st.imep]).collect(),
                    track: true,
                });
                if cd.has_fric {
                    s.lines.push(PLine {
                        name: format!("{} BMEP", cd.name),
                        color: viewkit::pal_for(i, dark),
                        width: 1.6,
                        dashed: true,
                        pts: done
                            .iter()
                            .filter(|(_, st)| st.bmep.is_finite())
                            .map(|(j, st)| [*j as f64, st.bmep])
                            .collect(),
                        track: true,
                    });
                }
            } else {
                s.lines.push(PLine {
                    name: format!("{} peak pressure", cd.name),
                    color: viewkit::pal_for(i, dark),
                    width: 2.0,
                    dashed: false,
                    pts: done.iter().map(|(j, st)| [*j as f64, st.pmax]).collect(),
                    track: true,
                });
            }
        }
        s
    }
}

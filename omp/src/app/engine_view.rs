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

use super::viewkit::{self, Hover, UnitSel};
use eframe::egui::{self, Color32, Id, RichText, Stroke};
use egui_plot::{Line, LineStyle, PlotPoint, PlotPoints, Points};
use omp::model::{StudyKind, fmt_num};
use omp::run::CaseResult;
use std::cmp::Ordering;
use std::f64::consts::PI;

/// Samples of the long time plots (torque, speed) after min / max decimation.
const MAX_TIME_PTS: usize = 6000;
/// Samples per cycle below which the diagrams get coarse.
const COARSE: usize = 90;

/// Cylinders (with the frames of a transient run) the engine view can show.
pub fn has_data(r: &CaseResult) -> bool {
    r.kind == StudyKind::Transient && r.flow.as_ref().is_some_and(|l| !l.cyls.is_empty()) && r.flow_frames.len() >= 3 && r.flow_frames[0].cyls.len() == r.flow.as_ref().map_or(0, |l| l.cyls.len())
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

const PLOTS: [Pl; 9] = [Pl::Pv, Pl::Pressure, Pl::Temperature, Pl::Heat, Pl::Burn, Pl::Valves, Pl::Torque, Pl::Speed, Pl::PerCycle];

impl Pl {
    fn name(self) -> &'static str {
        match self {
            Pl::Pv => "p–V diagram",
            Pl::Pressure => "pressure over crank angle",
            Pl::Temperature => "temperature over crank angle",
            Pl::Heat => "heat release rate",
            Pl::Burn => "burned fraction",
            Pl::Valves => "valve lift",
            Pl::Torque => "indicated torque over time",
            Pl::Speed => "engine speed over time",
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
    /// work over the cycle time [W]
    power: f64,
    /// [bar] and its crank angle [deg]
    pmax: f64,
    pmax_deg: f64,
    /// heat released [J]
    q_rel: f64,
    /// work over the heat released (NaN without heat release)
    eta: f64,
    /// angles where 10 / 50 / 90 % of the fuel is burned [deg] (NaN: not reached)
    ca: [f64; 3],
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
        EngineView { sel: vec![], cycle: CycleSel::Last, number: 1, plots: [true; 9], loglog: false, others: false, marks: true, cache: None }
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
            (Some(x), Some(y)) if x.is_ascii_digit() && y.is_ascii_digit() => match take_num(&mut a).cmp(&take_num(&mut b)) {
                Ordering::Equal => {}
                o => return o,
            },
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
        let lo = ch.iter().enumerate().min_by(|a, b| a.1[1].partial_cmp(&b.1[1]).unwrap_or(Ordering::Equal)).map(|x| x.0).unwrap_or(0);
        let hi = ch.iter().enumerate().max_by(|a, b| a.1[1].partial_cmp(&b.1[1]).unwrap_or(Ordering::Equal)).map(|x| x.0).unwrap_or(0);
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
        // crank speed [deg/s] from the neighbouring frames
        let omega: Vec<f64> = (0..n)
            .map(|i| {
                let (a, b) = (i.saturating_sub(1), (i + 1).min(n - 1));
                let dt = t[b] - t[a];
                if dt > 0.0 { wrap((cyc[b] - cyc[a]) as f64, period) / dt } else { 0.0 }
            })
            .collect();
        let hr: Vec<f32> = (0..n).map(|i| if omega[i].abs() > 1.0 { (q[i] / omega[i].abs()) as f32 } else { 0.0 }).collect();
        if pos == 0 {
            rpm = (0..n).map(|i| [t[i], omega[i] / 6.0]).collect();
        }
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
                Stats {
                    work,
                    imep: work / vd.max(1e-12) * 1e-5,
                    power: work / time,
                    pmax: pmax * 1e-5,
                    pmax_deg: pdeg,
                    q_rel,
                    eta: if q_rel > 1e-3 { work / q_rel } else { f64::NAN },
                    ca: [0.1, 0.5, 0.9].map(|x| crossing(&xb, &cyc, s, e, x)),
                }
            });
            cycles.push(Cyc { s, e, st: stats });
        }
        // indicated torque channel
        let ch = r.channels.iter().position(|c| c.comp == g.comp && c.name == "indicated torque");
        let torque: Vec<[f64; 2]> = ch.map(|c| r.time.iter().zip(&r.data[c]).filter(|(_, v)| v.is_finite()).map(|(t, v)| [*t, *v]).collect()).unwrap_or_default();
        let eta_fuel = r.metrics.iter().find(|m| m.0 == g.comp && m.1 == "indicated efficiency").map(|m| m.2);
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
            vd,
        });
    }
    // torque of all cylinders together (every channel is sampled at the result times)
    let chans: Vec<usize> = order.iter().filter_map(|ci| r.channels.iter().position(|c| c.comp == l.cyls[*ci].comp && c.name == "indicated torque")).collect();
    let torque_sum = if chans.len() > 1 {
        decimate(r.time.iter().enumerate().map(|(i, t)| [*t, chans.iter().map(|c| r.data[*c].get(i).copied().filter(|v| v.is_finite()).unwrap_or(0.0)).sum::<f64>()]).collect(), MAX_TIME_PTS)
    } else {
        vec![]
    };
    let rpm_mean = if n > 1 && t[n - 1] > t[0] { rpm.iter().map(|p| p[1].abs()).sum::<f64>() / n as f64 } else { 0.0 };
    Some(Cache { key, t, cyls, rpm: decimate(rpm, MAX_TIME_PTS), rpm_mean, torque_sum })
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
    /// markers at the playback frame (native units)
    marks: Vec<([f64; 2], Color32)>,
    now_x: Option<f64>,
    /// closed loops: the tooltip names the nearest point instead of a value at the pointer's x
    loop_tip: bool,
}

fn log_label(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 { format!("1e{}", v.round() as i32) } else { format!("{:.2e}", 10f64.powf(v)) }
}

fn draw_plot(ui: &mut egui::Ui, s: PlotSpec, w: f32, h: f32) {
    let ctx = ui.ctx().clone();
    let (xs, ys) = (UnitSel::get(&ctx, s.x.1), UnitSel::get(&ctx, s.y.1));
    let (lx, ly) = s.log;
    let mut plot = viewkit::plot((s.salt, &xs.shown, &ys.shown, lx, ly)).width(w).height(h);
    if let Some(g) = s.group {
        plot = plot.link_axis(g, [true, false]);
    }
    let spacer = |i: egui_plot::GridInput| if i.bounds.1 - i.bounds.0 < 3.0 { [0.1, 0.5, 1.0] } else { [1.0, 2.0, 10.0] };
    if lx {
        plot = plot.x_grid_spacer(egui_plot::uniform_grid_spacer(spacer)).x_axis_formatter(|m, _| log_label(m.value));
    }
    if ly {
        plot = plot.y_grid_spacer(egui_plot::uniform_grid_spacer(spacer)).y_axis_formatter(|m, _| log_label(m.value));
    }
    let tx = |v: f64| if lx { v.log10() } else { v };
    let ty = |v: f64| if ly { v.log10() } else { v };
    let map = |p: &[f64; 2]| [tx(xs.v(p[0])), ty(ys.v(p[1]))];
    let ok = |p: &&[f64; 2]| p[0].is_finite() && p[1].is_finite() && (!lx || xs.v(p[0]) > 0.0) && (!ly || ys.v(p[1]) > 0.0);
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
    if !s.loop_tip {
        resp.inner.paint_with(ui, &tr, s.x.0, &xs.shown, &move |x| if lx { 10f64.powf(x) } else { x }, &move |y| if ly { 10f64.powf(y) } else { y });
    }
    let painter = ui.painter_at(frame);
    if let Some(x) = s.now_x {
        viewkit::now_line(ui, &tr, tx(xs.v(x)), Color32::from_rgba_unmultiplied(255, 210, 60, 140));
    }
    for (p, col) in &s.marks {
        let m = map(p);
        if !(m[0].is_finite() && m[1].is_finite()) {
            continue;
        }
        let c = tr.position_from_point(&PlotPoint::new(m[0], m[1]));
        if frame.contains(c) {
            painter.circle_filled(c, 6.0, Color32::from_black_alpha(200));
            painter.circle_filled(c, 4.2, *col);
            painter.circle_stroke(c, 4.2, Stroke::new(1.0, Color32::WHITE));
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
            painter.circle_stroke(c, 4.5, Stroke::new(1.0, Color32::WHITE));
            viewkit::tip(&painter, frame, ptr, &format!("{}\n{} = {} {}\n{} = {} {}", ln.name, s.x.0, fmt_num(xs.v(p[0])), xs.shown, s.y.0, fmt_num(ys.v(p[1])), ys.shown), ui.visuals().dark_mode);
        }
    }
    viewkit::axis_chips(ui, &resp.response, &tr, Some((s.x.0, s.x.1)), Some((s.y.0, s.y.1)));
}

impl EngineView {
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

    /// Settings in the tree on the left.
    pub fn tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        let names = Self::names(r);
        if self.sel.len() != names.len() {
            self.sel = (0..names.len()).map(|i| i == 0).collect();
        }
        ui.horizontal(|ui| {
            ui.label(RichText::new("Cylinders").strong());
            if ui.small_button("all").clicked() {
                self.sel.iter_mut().for_each(|s| *s = true);
            }
            if ui.small_button("none").clicked() {
                self.sel.iter_mut().for_each(|s| *s = false);
            }
        });
        for (i, n) in names.iter().enumerate() {
            ui.checkbox(&mut self.sel[i], RichText::new(n).color(viewkit::pal(i)));
        }
        ui.separator();
        ui.label(RichText::new("Cycle").strong());
        ui.radio_value(&mut self.cycle, CycleSel::Last, "last complete cycle");
        ui.radio_value(&mut self.cycle, CycleSel::Follow, "cycle under the playback frame").on_hover_text("Follows the frame slider and the play button");
        ui.horizontal(|ui| {
            ui.radio_value(&mut self.cycle, CycleSel::Number, "cycle no.");
            let max = self.cache.as_ref().map_or(10_000, |c| c.cyls.iter().map(|x| x.cycles.len()).max().unwrap_or(1)).max(1);
            if ui.add(egui::DragValue::new(&mut self.number).range(1..=max)).changed() {
                self.cycle = CycleSel::Number;
            }
        });
        ui.checkbox(&mut self.others, "other cycles faded behind").on_hover_text("Every complete cycle of the shown cylinders as a faint curve: cycle-to-cycle variation and the transient of the run");
        ui.separator();
        ui.label(RichText::new("Plots").strong());
        for (i, p) in PLOTS.iter().enumerate() {
            ui.checkbox(&mut self.plots[i], p.name());
        }
        ui.separator();
        ui.label(RichText::new("Display").strong());
        ui.checkbox(&mut self.loglog, "log–log p–V diagram").on_hover_text("Logarithmic volume and pressure axes: the compression and expansion strokes become straight lines of slope −n (polytropic exponent)");
        ui.checkbox(&mut self.marks, "markers at the playback frame");
        ui.separator();
        ui.label(RichText::new("Derived from the recorded cylinder states (cycle angle, pressure, temperature, piston position, burned fraction, heat release rate, valve lifts) and the indicated torque channels. IMEP = ∮p dV over the displacement; efficiency = work over the heat released.").small().weak());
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
            ui.label(RichText::new("No cylinder states were stored for this run.").weak());
            return;
        };
        self.body(ui, r, k.min(cache.t.len().saturating_sub(1)), &cache);
        self.cache = Some(cache);
    }

    fn body(&mut self, ui: &mut egui::Ui, r: &CaseResult, k: usize, c: &Cache) {
        let sel: Vec<usize> = (0..c.cyls.len()).filter(|i| self.sel.get(*i).copied().unwrap_or(false)).collect();
        let cycles: Vec<Option<usize>> = (0..c.cyls.len()).map(|i| self.resolve(&c.cyls[i], k)).collect();
        // header: what is shown and hints
        let ncyc = c.cyls.iter().map(|x| x.cycles.iter().filter(|y| y.st.is_some()).count()).max().unwrap_or(0);
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(format!("{} · {} cylinder(s) · {} complete cycle(s) · mean speed {} rpm", r.case_name, c.cyls.len(), ncyc, fmt_num(c.rpm_mean.round()))).weak());
            if let Some(&i) = sel.first() {
                if let Some(j) = cycles[i] {
                    let cy = &c.cyls[i].cycles[j];
                    let n = cy.e - cy.s;
                    ui.label(RichText::new(format!("· shown: cycle {}{} of {}", j + 1, if cy.st.is_none() { " (incomplete)" } else { "" }, c.cyls[i].name)).weak());
                    if n < COARSE {
                        ui.label(RichText::new(format!("· only {n} samples in the cycle: reduce the output interval of the study for smooth diagrams and accurate IMEP")).color(Color32::from_rgb(230, 160, 60)));
                    }
                }
            }
        });
        if ncyc == 0 {
            ui.label(RichText::new("No complete engine cycle in this run (a cycle ends where the crank passes its starting angle again): the table is empty, the diagrams show the partial cycle.").color(Color32::from_rgb(230, 160, 60)));
        }
        egui::ScrollArea::vertical().id_salt("engine_scroll").auto_shrink([false, false]).show(ui, |ui| {
            self.table(ui, c, &cycles);
            ui.add_space(8.0);
            let on: Vec<Pl> = PLOTS.iter().zip(self.plots).filter(|(_, on)| *on).map(|(p, _)| *p).collect();
            if on.is_empty() {
                ui.label(RichText::new("Tick plots in the tree on the left.").weak());
                return;
            }
            if sel.is_empty() {
                ui.label(RichText::new("Tick one or more cylinders in the tree on the left.").weak());
                return;
            }
            let gap = ui.spacing().item_spacing.x;
            let avail = ui.available_width() - 18.0;
            let cols = ((avail / 430.0).floor() as usize).clamp(1, 3).min(on.len());
            let w = ((avail - gap * (cols as f32 - 1.0)) / cols as f32).max(220.0);
            let h = 230.0;
            for row in on.chunks(cols) {
                ui.horizontal_top(|ui| {
                    for pl in row {
                        ui.vertical(|ui| {
                            ui.set_width(w);
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(pl.name()).strong());
                                if *pl == Pl::Pv {
                                    ui.checkbox(&mut self.loglog, "log–log");
                                }
                            });
                            let spec = self.spec(*pl, c, &sel, &cycles, k);
                            draw_plot(ui, spec, w, h);
                        });
                    }
                });
                ui.add_space(6.0);
            }
        });
    }

    /// Table of the indicators of the shown cycle of every cylinder.
    fn table(&mut self, ui: &mut egui::Ui, c: &Cache, cycles: &[Option<usize>]) {
        egui::ScrollArea::horizontal().id_salt("engine_table").auto_shrink([false, true]).show(ui, |ui| {
            egui::Grid::new("engine_stats").striped(true).spacing([14.0, 3.0]).show(ui, |ui| {
                for h in ["cylinder", "cycle", "IMEP [bar]", "work [J]", "power [kW]", "η indicated [%]", "η fuel [%]", "p max [bar]", "at [deg]", "CA10 [deg]", "CA50 [deg]", "CA90 [deg]", "10–90 [deg]"] {
                    ui.label(RichText::new(h).strong());
                }
                ui.end_row();
                let num = |v: f64| if v.is_finite() { viewkit::fmt_val(v) } else { "–".into() };
                let (mut w_sum, mut p_sum, mut q_sum, mut vd_sum, mut nst, mut pmax) = (0.0, 0.0, 0.0, 0.0, 0, f64::NEG_INFINITY);
                for (i, cd) in c.cyls.iter().enumerate() {
                    let on = self.sel.get(i).copied().unwrap_or(false);
                    if ui.selectable_label(on, RichText::new(&cd.name).color(viewkit::pal(i))).on_hover_text("Show / hide this cylinder in the plots").clicked() {
                        self.sel[i] = !on;
                    }
                    let cy = cycles[i].map(|j| (j, &cd.cycles[j]));
                    ui.label(cy.map_or("–".to_string(), |(j, y)| if y.st.is_some() { format!("{}", j + 1) } else { format!("{} (incomplete)", j + 1) }));
                    match cy.and_then(|(j, y)| y.st.as_ref().map(|s| (j, s))) {
                        Some((j, s)) => {
                            // the solver reports the efficiency on the fuel heating value for the last complete cycle only
                            let last = cd.cycles.iter().rposition(|y| y.st.is_some()) == Some(j);
                            let ef = cd.eta_fuel.filter(|_| last).map_or("–".to_string(), |e| num(e * 100.0));
                            for t in [num(s.imep), num(s.work), num(s.power * 1e-3), num(s.eta * 100.0), ef, num(s.pmax), num(s.pmax_deg), num(s.ca[0]), num(s.ca[1]), num(s.ca[2]), num(s.ca[2] - s.ca[0])] {
                                ui.label(t);
                            }
                            w_sum += s.work;
                            p_sum += s.power;
                            q_sum += s.q_rel;
                            vd_sum += cd.vd;
                            nst += 1;
                            pmax = pmax.max(s.pmax);
                        }
                        None => {
                            for _ in 0..11 {
                                ui.label("–");
                            }
                        }
                    }
                    ui.end_row();
                }
                if nst > 1 {
                    ui.label(RichText::new("all cylinders").italics()).on_hover_text("Totals of the shown cycle of every cylinder (with 'cycle under the playback frame' these cycles can differ per cylinder). IMEP = total work over total displacement.");
                    ui.label("");
                    for t in [num(w_sum / vd_sum.max(1e-12) * 1e-5), num(w_sum), num(p_sum * 1e-3), num(if q_sum > 1e-3 { w_sum / q_sum * 100.0 } else { f64::NAN }), "".into(), num(pmax)] {
                        ui.label(RichText::new(t).italics());
                    }
                    ui.end_row();
                }
            });
        });
    }

    /// The curves of plot `pl` for the shown cylinders and cycles.
    fn spec(&self, pl: Pl, c: &Cache, sel: &[usize], cycles: &[Option<usize>], k: usize) -> PlotSpec {
        let many = sel.len() > 1;
        let ca_axis = Id::unique("engine_crank_axis");
        let time_axis = Id::unique("engine_time_axis");
        let mut s = PlotSpec { salt: "engine_plot", x: ("crank angle (0 = firing TDC)", "deg"), y: ("", ""), log: (false, false), group: Some(ca_axis), lines: vec![], marks: vec![], now_x: None, loop_tip: false };
        let faded = |col: Color32| Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 55);
        // curve `f(i) -> [x, y]` of the shown cycle of cylinder `i`, and the faded other complete cycles
        let cycle_lines = |s: &mut PlotSpec, f: &dyn Fn(&CylData, usize) -> [f64; 2], suffix: &str, color: &dyn Fn(usize) -> Color32, dashed: bool, track: bool, closed: bool| {
            for &i in sel {
                let cd = &c.cyls[i];
                let Some(j) = cycles[i] else { continue };
                if self.others {
                    // at most ~40 faded cycles
                    let step = (cd.cycles.len() / 40).max(1);
                    for y in cd.cycles.iter().enumerate().filter(|(jj, y)| *jj != j && y.st.is_some() && jj % step == 0).map(|(_, y)| y) {
                        s.lines.push(PLine { name: String::new(), color: faded(color(i)), width: 1.0, dashed: false, pts: (y.s..if closed { (y.e + 1).min(cd.cyc.len()) } else { y.e }).map(|q| f(cd, q)).collect(), track: false });
                    }
                }
                let y = &cd.cycles[j];
                let end = if closed { (y.e + 1).min(cd.cyc.len()) } else { y.e };
                s.lines.push(PLine { name: format!("{}{}", cd.name, suffix), color: color(i), width: 2.0, dashed, pts: (y.s..end).map(|q| f(cd, q)).collect(), track });
            }
        };
        let own = |i: usize| viewkit::pal(i);
        let mark = |s: &mut PlotSpec, f: &dyn Fn(&CylData) -> [f64; 2]| {
            if self.marks {
                for &i in sel {
                    s.marks.push((f(&c.cyls[i]), viewkit::pal(i)));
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
                cycle_lines(&mut s, &|d, q| [d.cyc[q] as f64, d.p[q] as f64], "", &own, false, true, false);
                mark(&mut s, &|d| [d.cyc[k] as f64, d.p[k] as f64]);
            }
            Pl::Temperature => {
                s.salt = "engine_t";
                s.y = ("temperature", "K");
                cycle_lines(&mut s, &|d, q| [d.cyc[q] as f64, d.t[q] as f64], "", &own, false, true, false);
                mark(&mut s, &|d| [d.cyc[k] as f64, d.t[k] as f64]);
            }
            Pl::Heat => {
                s.salt = "engine_hr";
                s.y = ("heat release rate", "J/deg");
                cycle_lines(&mut s, &|d, q| [d.cyc[q] as f64, d.hr[q] as f64], "", &own, false, true, false);
                mark(&mut s, &|d| [d.cyc[k] as f64, d.hr[k] as f64]);
            }
            Pl::Burn => {
                s.salt = "engine_xb";
                s.y = ("burned fraction", "");
                cycle_lines(&mut s, &|d, q| [d.cyc[q] as f64, d.xb[q] as f64], "", &own, false, true, false);
                mark(&mut s, &|d| [d.cyc[k] as f64, d.xb[k] as f64]);
                // burn angles of the shown cycles
                for &i in sel {
                    if let Some(st) = cycles[i].and_then(|j| c.cyls[i].cycles[j].st.as_ref()) {
                        for (a, frac) in st.ca.iter().zip([0.1, 0.5, 0.9]) {
                            if a.is_finite() && self.marks {
                                s.marks.push(([*a, frac], Color32::from_gray(200)));
                            }
                        }
                    }
                }
            }
            Pl::Valves => {
                s.salt = "engine_lift";
                s.y = ("valve lift", "mm");
                let (cin, cex) = (Color32::from_rgb(90, 150, 240), Color32::from_rgb(235, 110, 80));
                // one cylinder: the colors of the flow view (intake blue, exhaust orange); several: the cylinder colors, exhaust dashed
                let col = |i: usize, ex: bool| if many { viewkit::pal(i) } else if ex { cex } else { cin };
                cycle_lines(&mut s, &|d, q| [d.cyc[q] as f64, d.li[q] as f64], " intake", &|i| col(i, false), false, true, false);
                cycle_lines(&mut s, &|d, q| [d.cyc[q] as f64, d.le[q] as f64], " exhaust", &|i| col(i, true), many, true, false);
                mark(&mut s, &|d| [d.cyc[k] as f64, d.li[k] as f64]);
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
                        s.lines.push(PLine { name: cd.name.clone(), color: viewkit::pal(i), width: 1.6, dashed: false, pts: cd.torque.clone(), track: true });
                    }
                }
                if !c.torque_sum.is_empty() {
                    s.lines.push(PLine { name: "all cylinders".into(), color: Color32::from_gray(170), width: 1.6, dashed: true, pts: c.torque_sum.clone(), track: true });
                }
            }
            Pl::Speed => {
                s.salt = "engine_rpm";
                s.x = ("time", "s");
                s.y = ("engine speed", "rpm");
                s.group = Some(time_axis);
                s.now_x = Some(c.t[k]);
                s.lines.push(PLine { name: "engine speed".into(), color: viewkit::pal(0), width: 1.8, dashed: false, pts: c.rpm.clone(), track: true });
            }
            Pl::PerCycle => {
                s.salt = "engine_cycles";
                s.x = ("cycle", "");
                s.y = ("", "bar");
                s.group = None;
                for &i in sel {
                    let cd = &c.cyls[i];
                    let done: Vec<(usize, &Stats)> = cd.cycles.iter().enumerate().filter_map(|(j, y)| y.st.as_ref().map(|st| (j + 1, st))).collect();
                    s.lines.push(PLine { name: format!("{} IMEP", cd.name), color: viewkit::pal(i), width: 2.0, dashed: false, pts: done.iter().map(|(j, st)| [*j as f64, st.imep]).collect(), track: true });
                    s.lines.push(PLine { name: format!("{} peak pressure", cd.name), color: viewkit::pal(i), width: 1.6, dashed: true, pts: done.iter().map(|(j, st)| [*j as f64, st.pmax]).collect(), track: true });
                }
                // the shown cycle of the first cylinder
                if self.marks {
                    s.now_x = sel.first().and_then(|i| cycles[*i]).map(|j| (j + 1) as f64);
                }
            }
        }
        s
    }
}

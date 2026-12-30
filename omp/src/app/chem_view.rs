//! Chemistry view: results of the chemistry studies (`chem_*` components) and of gas-network reactors with
//! Cantera kinetics (`gas_volume` / `gas_cylinder` with species channels: `gas_cv_ignition`, `gas_hcci`, the
//! `cfd_chem_*` stirred reactors).
//!
//! Five panels:
//! * Histories: species mole or mass fractions over time (linear or logarithmic scale, the `top N` species by
//!   their peak value, a name search, pinned and hidden species), the temperature, pressure and heat release
//!   rate traces below, and vertical markers at the ignition delay of every case.
//! * Composition: horizontal bars of the species at a chosen time (start, ignition, end, or a slider), as
//!   fractions (linear or logarithmic) or as the change since the start of the run (consumed species point left,
//!   formed species right; the net effect of the reaction path).
//! * Pathways: reaction-path diagrams of the reactor (net flux of an element between species from Cantera's
//!   ReactionPathDiagram, stored at the ignition, the peak of the heat release and the end of the run): layered
//!   graph with the element, the instant and a flux threshold chosen, edge width and colour by flux, node size by the
//!   flux through it, node colour by the mole fraction.
//! * Sweeps: x–y curves of the study components over their sweep variable (flame temperature, composition,
//!   laminar flame speed, ignition delay over 1000 / T, properties), grouped per component and per unit, with
//!   the maximum marked, the equilibrium composition as bars at a chosen point of the sweep, and the metrics
//!   (apparent activation energy, peak temperature).
//! * Overview: a table of the reactors (start, peak and final temperature, peak pressure, ignition delay under
//!   every criterion) and of the study metrics.
//!
//! Everything is derived from the result channels, curves and path graphs (`CaseResult::pathways`); nothing is
//! recomputed. A reactor is a component
//! with a temperature channel (`T` or `temperature`, in K) and species fractions named `X_<s>` / `X <s>` (mole)
//! or `Y_<s>` / `Y <s>` (mass); the pressure (`p` or `pressure` in Pa, or in bar in results saved earlier; shown in bar), `heat release rate` and `wall heat
//! flow` channels are optional. The ignition delay is taken from the temperature (steepest rise, or a rise of
//! 400 K), from the peak of OH or from the peak of the heat release rate; the accuracy follows the output interval
//! of the run. Every number on screen and in the tooltips has at most two decimals ([`fmt2`]: scientific notation
//! below 0.01).

use super::icons::{self, ui as ui_icons};
use super::viewer_layout;
use super::theme;
use super::viewkit::{self, Hover, KpiItem, UnitSel, fmt2};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2,
};
use egui_plot::{LineStyle, PlotPoint, PlotPoints, Points};
use omp::chem::PathGraph;
use omp::model::StudyKind;
use omp::run::{CaseResult, Curve, CurveDomain};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Mole / mass fractions below this value are not drawn on logarithmic scales.
const FLOOR: f64 = 1e-12;
/// Temperature rise [K] of the "rise" ignition criterion (as the `ign_rise` setting of the chemistry studies).
const RISE: f64 = 400.0;
/// Temperature rise [K] below which a run counts as not ignited.
const MIN_RISE: f64 = 100.0;

// ------------------------------------------------------------------------------------------ data access

/// `("X_H2" | "X H2")` → `(false, "H2")`, `("Y_H2" | "Y H2")` → `(true, "H2")`.
fn species_name(n: &str) -> Option<(bool, &str)> {
    let (mass, rest) = if let Some(s) = n.strip_prefix("X_").or_else(|| n.strip_prefix("X ")) {
        (false, s)
    } else if let Some(s) = n.strip_prefix("Y_").or_else(|| n.strip_prefix("Y ")) {
        (true, s)
    } else {
        return None;
    };
    (!rest.is_empty() && !rest.contains(' ')).then_some((mass, rest))
}

fn is_inert(name: &str) -> bool {
    matches!(name.to_ascii_uppercase().as_str(), "N2" | "AR" | "HE")
}

fn finite_max(v: &[f64]) -> f64 {
    v.iter().copied().filter(|x| x.is_finite()).fold(f64::NEG_INFINITY, f64::max)
}

fn finite_min(v: &[f64]) -> f64 {
    v.iter().copied().filter(|x| x.is_finite()).fold(f64::INFINITY, f64::min)
}

/// Species channels of a reactor: mole and mass fraction histories.
struct Sp<'a> {
    name: &'a str,
    x: Option<std::borrow::Cow<'a, [f64]>>,
    y: Option<std::borrow::Cow<'a, [f64]>>,
}

/// The channels of one reactor component of one case.
struct Rx<'a> {
    time: std::borrow::Cow<'a, [f64]>,
    temp: std::borrow::Cow<'a, [f64]>,
    /// pressure and the factor to bar
    p: Option<(std::borrow::Cow<'a, [f64]>, f64)>,
    /// density [kg/m³]
    rho: Option<std::borrow::Cow<'a, [f64]>>,
    /// heat release rate and its unit
    hrr: Option<(std::borrow::Cow<'a, [f64]>, &'a str)>,
    wall: Option<std::borrow::Cow<'a, [f64]>>,
    t_wall: Option<std::borrow::Cow<'a, [f64]>>,
    sp: Vec<Sp<'a>>,
}

impl<'a> Rx<'a> {
    /// All species have a mass fraction channel.
    fn has_mass(&self) -> bool {
        !self.sp.is_empty() && self.sp.iter().all(|s| s.y.is_some())
    }

    /// History of species `k` on the mass or mole basis (the other one when the basis is missing).
    fn vals(&self, k: usize, mass: bool) -> Option<&[f64]> {
        let s = &self.sp[k];
        if mass { s.y.as_deref().or(s.x.as_deref()) } else { s.x.as_deref().or(s.y.as_deref()) }
    }

    fn index(&self, name: &str) -> Option<usize> {
        self.sp.iter().position(|s| s.name == name)
    }
}

fn rx<'a>(r: &'a CaseResult, comp: &str) -> Option<Rx<'a>> {
    let time = r.time_cow();
    if time.len() < 2 {
        return None;
    }
    let (mut temp, mut p_bar, mut p_pa, mut rho, mut hrr, mut wall, mut t_wall) =
        (None, None, None, None, None, None, None);
    let mut sp: Vec<Sp<'a>> = vec![];
    for (i, c) in r.channels.iter().enumerate() {
        if c.comp != comp {
            continue;
        }
        let d = r.channel_cow(i);
        if d.len() != time.len() {
            continue;
        }
        match c.name.as_str() {
            "T" | "temperature" if c.unit == "K" => temp = Some(d),
            "p" | "pressure (bar)" if c.unit == "bar" => p_bar = Some(d),
            "p" | "pressure" if c.unit == "Pa" => p_pa = Some(d),
            "rho" | "density" if c.unit == "kg/m³" => rho = Some(d),
            "wall heat flow" => wall = Some(d),
            "wall temperature" if c.unit == "K" => t_wall = Some(d),
            n if n.starts_with("heat release rate") => hrr = Some((d, c.unit.as_str())),
            n => {
                if let Some((mass, s)) = species_name(n) {
                    let k = match sp.iter().position(|e| e.name == s) {
                        Some(k) => k,
                        None => {
                            sp.push(Sp { name: s, x: None, y: None });
                            sp.len() - 1
                        }
                    };
                    if mass {
                        sp[k].y = Some(d);
                    } else {
                        sp[k].x = Some(d);
                    }
                }
            }
        }
    }
    // Pa channels (shown in bar); results saved earlier stored bar
    let p = p_pa.map(|d| (d, 1e-5)).or(p_bar.map(|d| (d, 1.0)));
    Some(Rx { time, temp: temp?, p, rho, hrr, wall, t_wall, sp })
        .filter(|x| !x.sp.is_empty() && x.time.len() >= 2)
}

fn species_varies(x: &Rx) -> bool {
    (0..x.sp.len()).any(|k| {
        let Some(v) = x.vals(k, true).or_else(|| x.vals(k, false)) else { return false };
        let lo = finite_min(v);
        let hi = finite_max(v);
        lo.is_finite() && hi.is_finite() && (hi - lo) > 1e-8
    })
}

/// A reactor: temperature and species, and a non-trivial heat release rate or varying mass-fraction species
/// (cold / motored non-reacting gas volumes or cylinders do not trigger Chemistry).
fn is_reactor(x: &Rx) -> bool {
    x.hrr.as_ref().is_some_and(|(d, u)| *u == "W/m³" || d.iter().any(|v| v.is_finite() && *v != 0.0))
        || (x.sp.len() >= 2 && x.has_mass() && species_varies(x))
}

/// Whether `c` is a chemistry sweep / property curve (never Circuit, Refrig, Nozzle or Valvetrain).
pub fn is_chem_curve(r: &CaseResult, c: &Curve) -> bool {
    match c.domain {
        CurveDomain::Chemistry => true,
        CurveDomain::Other => {
            if r.kind == StudyKind::DcSweep {
                return false;
            }
            is_species_curve(c)
                || matches!(c.x_name.as_str(), "φ" | "1000 / T" | "1000/T")
                || matches!(
                    c.name.as_str(),
                    "T" | "T_eq"
                        | "p_eq"
                        | "ρ"
                        | "cp"
                        | "cp (equilibrium)"
                        | "cp (frozen composition)"
                        | "cv (frozen composition)"
                        | "h"
                        | "s"
                        | "W (mean molar mass)"
                        | "γ (frozen)"
                        | "a (frozen sound speed)"
                        | "μ (viscosity)"
                        | "λ (thermal conductivity)"
                        | "Pr"
                        | "ν = μ/ρ (kinematic viscosity)"
                        | "α = λ/(ρ·cp) (thermal diffusivity)"
                        | "τ_ign"
                        | "S_L"
                        | "T_ad"
                )
                || ((c.name.starts_with("D_") || c.name.starts_with("Le_")) && c.x_name == "T")
        }
        _ => false,
    }
}

/// Names of the reactor components of the results, in order of appearance.
fn reactors(results: &[CaseResult]) -> Vec<String> {
    let mut v: Vec<String> = vec![];
    for r in results {
        let mut seen: Vec<&str> = vec![];
        for c in &r.channels {
            if species_name(&c.name).is_some() && !seen.contains(&c.comp.as_str()) {
                seen.push(&c.comp);
                if !v.contains(&c.comp) && rx(r, &c.comp).is_some_and(|x| is_reactor(&x)) {
                    v.push(c.comp.clone());
                }
            }
        }
    }
    v
}

/// Whether the results have anything the chemistry view shows: reactor histories, pathways or sweep curves.
pub fn has_data(results: &[CaseResult]) -> bool {
    results.iter().any(|r| r.curves.iter().any(|c| is_chem_curve(r, c)) || !r.pathways.is_empty())
        || !reactors(results).is_empty()
}

/// Cases that are switched on (and have no error), with their index.
fn enabled<'a>(results: &'a [CaseResult], on: &[bool]) -> Vec<(usize, &'a CaseResult)> {
    results.iter().enumerate().filter(|(i, r)| on.get(*i).copied().unwrap_or(true) && r.error.is_none()).collect()
}

/// Index of the sample nearest to time `t`.
fn nearest(time: &[f64], t: f64) -> usize {
    let i = time.partition_point(|x| *x < t);
    if i == 0 {
        0
    } else if i >= time.len() {
        time.len() - 1
    } else if (t - time[i - 1]).abs() <= (time[i] - t).abs() {
        i - 1
    } else {
        i
    }
}

// ----------------------------------------------------------------------------------------- ignition

/// How the ignition delay is read from a run.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ign {
    Steepest,
    Rise,
    Oh,
    Heat,
}

impl Ign {
    const ALL: [Ign; 4] = [Ign::Steepest, Ign::Rise, Ign::Oh, Ign::Heat];

    fn name(self) -> &'static str {
        match self {
            Ign::Steepest => "steepest temperature rise",
            Ign::Rise => "temperature rise of 400 K",
            Ign::Oh => "peak of OH",
            Ign::Heat => "peak heat release rate",
        }
    }

    fn short(self) -> &'static str {
        match self {
            Ign::Steepest => "dT/dt max",
            Ign::Rise => "+400 K",
            Ign::Oh => "OH peak",
            Ign::Heat => "q peak",
        }
    }
}

fn argmax_time(time: &[f64], v: &[f64]) -> Option<f64> {
    v.iter()
        .enumerate()
        .filter(|(_, x)| x.is_finite())
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(Ordering::Equal))
        .and_then(|(i, _)| time.get(i).copied())
}

/// Ignition delay [s] of a reactor run (None: the temperature rises by less than 100 K, or the criterion needs a
/// channel the run does not have).
fn ignition(x: &Rx, crit: Ign) -> Option<f64> {
    let (t, temp): (&[f64], &[f64]) = (&x.time, &x.temp);
    if t.len() < 3 {
        return None;
    }
    let t0 = temp.iter().copied().find(|v| v.is_finite())?;
    let tmax = finite_max(temp);
    if !(tmax - t0 >= MIN_RISE) {
        return None;
    }
    match crit {
        Ign::Steepest => {
            let (mut best, mut at) = (0.0, None);
            for i in 1..t.len() {
                let dt = t[i] - t[i - 1];
                if dt <= 0.0 {
                    continue;
                }
                let r = (temp[i] - temp[i - 1]) / dt;
                if r > best {
                    best = r;
                    at = Some(0.5 * (t[i] + t[i - 1]));
                }
            }
            at
        }
        Ign::Rise => {
            // a smaller total rise than 400 K: half of it
            let target = t0 + RISE.min(0.5 * (tmax - t0));
            (1..t.len()).find(|i| temp[*i] >= target && temp[*i - 1] < target).map(|i| {
                let f = (target - temp[i - 1]) / (temp[i] - temp[i - 1]);
                t[i - 1] + f * (t[i] - t[i - 1])
            })
        }
        Ign::Oh => {
            let k = x.sp.iter().position(|s| s.name.eq_ignore_ascii_case("OH"))?;
            argmax_time(t, x.vals(k, false)?)
        }
        Ign::Heat => argmax_time(t, &x.hrr.as_ref()?.0),
    }
}

// ------------------------------------------------------------------------------------------- state

#[derive(Clone, Copy, PartialEq, Eq)]
enum Sub {
    Hist,
    Comp,
    Path,
    Sweep,
    Over,
}

pub struct ChemView {
    sub: Sub,
    /// reactor component shown
    comp: String,
    /// mass instead of mole fractions
    mass: bool,
    log_y: bool,
    log_t: bool,
    top_n: usize,
    search: String,
    /// species always shown / never shown, whatever their rank
    pinned: BTreeSet<String>,
    hidden: BTreeSet<String>,
    /// leave N2, Ar and He out of the automatic selection
    no_inert: bool,
    ign: Ign,
    /// composition panel: position in the run (0..1), at the ignition delay, logarithmic bars, change since the start
    at: f64,
    at_ign: bool,
    bars_log: bool,
    delta: bool,
    /// sweep plots: logarithmic axes per plot key
    sweep_log: HashMap<String, (bool, bool)>,
    /// equilibrium composition of a sweep: position along the sweep (0..1) per component
    sweep_at: HashMap<String, f64>,
    /// pathways panel: case (index into the results), element, instant (time of the snapshot), flux threshold as a
    /// fraction of the largest flux, flux labels, click-locked species node
    path_case: usize,
    path_el: String,
    path_t: Option<f64>,
    path_thr: f64,
    path_labels: bool,
    path_locked: Option<String>,
    path_cam: viewkit::Cam,
}

impl Default for ChemView {
    fn default() -> Self {
        ChemView {
            sub: Sub::Hist,
            comp: String::new(),
            mass: false,
            log_y: true,
            log_t: false,
            top_n: 8,
            search: String::new(),
            pinned: BTreeSet::new(),
            hidden: BTreeSet::new(),
            no_inert: true,
            ign: Ign::Steepest,
            at: 1.0,
            at_ign: false,
            bars_log: false,
            delta: false,
            sweep_log: HashMap::new(),
            sweep_at: HashMap::new(),
            path_case: 0,
            path_el: String::new(),
            path_t: None,
            path_thr: 0.02,
            path_labels: true,
            path_locked: None,
            path_cam: viewkit::Cam::default(),
        }
    }
}

// ------------------------------------------------------------------------------------- plot helpers

/// One line of a plot, in the native units of the data.
struct Series {
    label: String,
    color: Color32,
    width: f32,
    /// 0 solid, 1 dashed, 2 dotted
    style: u8,
    pts: Vec<[f64; 2]>,
}

struct Axis<'a> {
    name: &'a str,
    /// native unit ("-" or "": dimensionless)
    unit: &'a str,
    log: bool,
    /// smallest value drawn on a logarithmic axis
    floor: f64,
}

/// Vertical marker at a native x value (ignition delay).
struct VMark {
    x: f64,
    color: Color32,
    label: String,
}

/// Marked point of a curve (its maximum), native values.
struct PeakMark {
    x: f64,
    y: f64,
    color: Color32,
    label: String,
}

fn line_style(s: u8) -> LineStyle {
    match s {
        0 => LineStyle::Solid,
        1 => LineStyle::dashed_dense(),
        _ => LineStyle::dotted_dense(),
    }
}

fn native(u: &str) -> &str {
    if u == "-" { "" } else { u }
}

/// Tick label of a logarithmic axis from the exponent `v`.
fn log_label(v: f64) -> String {
    viewkit::log_tick(v)
}

/// The export menu of a chart card drawn by [`line_plot`]; `x` and `y_unit` in the data's native units.
fn series_menu(ui: &mut egui::Ui, title: &str, x: (&str, &str), y_unit: &str, series: &[Series]) {
    let ctx = ui.ctx().clone();
    let (xs, ys) = (UnitSel::get(&ctx, native(x.1)), UnitSel::get(&ctx, native(y_unit)));
    viewkit::chart_menu(ui, title, (x.0, &xs.shown), || {
        series
            .iter()
            .map(|s| viewkit::ChartSeries {
                name: s.label.clone(),
                unit: ys.shown.clone(),
                pts: std::sync::Arc::new(s.pts.iter().map(|p| [xs.v(p[0]), ys.v(p[1])]).collect()),
            })
            .collect()
    });
}

/// A plot of lines over `xa` / `ya` with shared [`viewkit::Hover`] readouts, vertical markers, marked peaks and unit chips on the axes.
fn line_plot(
    ui: &mut egui::Ui,
    salt: &str,
    h: f32,
    w: Option<f32>,
    series: &[Series],
    xa: &Axis,
    ya: &Axis,
    marks: &[VMark],
    peaks: &[PeakMark],
    link: Option<egui::Id>,
    now: Option<f64>,
) {
    let ctx = ui.ctx().clone();
    let dark = ui.visuals().dark_mode;
    let (xs, ys) = (UnitSel::get(&ctx, native(xa.unit)), UnitSel::get(&ctx, native(ya.unit)));
    let (lx, ly) = (xa.log, ya.log);
    let tx = |v: f64| if lx { v.log10() } else { v };
    let ty = |v: f64| if ly { v.log10() } else { v };
    let mut plot = viewkit::with_legend(ui, viewkit::plot((salt, &xs.shown, &ys.shown, lx, ly)).height(h));
    if let Some(w) = w {
        plot = plot.width(w);
    }
    if let Some(id) = link {
        plot = plot.link_axis(id, [true, false]);
    }
    let spacer =
        |i: egui_plot::GridInput| if i.bounds.1 - i.bounds.0 < 3.0 { [0.1, 0.5, 1.0] } else { [1.0, 2.0, 10.0] };
    if lx {
        plot = plot.x_grid_spacer(egui_plot::uniform_grid_spacer(spacer)).x_axis_formatter(|m, _| log_label(m.value));
    }
    if ly {
        plot = plot.y_grid_spacer(egui_plot::uniform_grid_spacer(spacer)).y_axis_formatter(|m, _| log_label(m.value));
    }
    let (xfloor, yfloor) = (0.0, ya.floor);
    let resp = plot.show(ui, |pu| {
        let mut hv = Hover::begin_scaled(pu, link, [!lx, !ly]);
        for s in series {
            let pts: Vec<[f64; 2]> = s
                .pts
                .iter()
                .map(|p| [xs.v(p[0]), ys.v(p[1])])
                .filter(|p| {
                    p[0].is_finite() && p[1].is_finite() && (!lx || p[0] > xfloor) && (!ly || p[1] > yfloor.max(0.0))
                })
                .map(|p| [tx(p[0]), ty(p[1])])
                .collect();
            if pts.is_empty() {
                continue;
            }
            let col = theme::adapt_for_theme(s.color, dark);
            if pts.len() == 1 {
                hv.track(pu, &s.label, col, &ys.shown, &pts);
                pu.points(Points::new(s.label.clone(), PlotPoints::from(pts)).radius(4.0).color(col));
            } else {
                hv.line(pu, s.label.clone(), col, s.width, line_style(s.style), &ys.shown, pts);
            }
        }
        hv
    });
    if let Some(t) = now.map(|t| xs.v(t)).filter(|t| !lx || *t > 0.0) {
        viewkit::now_line_themed(ui, &resp.transform, tx(t));
    }
    let frame = *resp.transform.frame();
    let painter = ui.painter_at(frame);
    for (i, m) in marks.iter().enumerate() {
        let xv = xs.v(m.x);
        if !xv.is_finite() || (lx && xv <= 0.0) {
            continue;
        }
        let px = resp.transform.position_from_point_x(tx(xv));
        if !px.is_finite() || px < frame.left() || px > frame.right() {
            continue;
        }
        let mcol = theme::adapt_for_theme(m.color, dark);
        // dashed vertical line
        let mut y = frame.top();
        while y < frame.bottom() {
            painter
                .line_segment([Pos2::new(px, y), Pos2::new(px, (y + 5.0).min(frame.bottom()))], Stroke::new(1.3, mcol));
            y += 9.0;
        }
        let mtxt = theme::adapt_text_for_theme(m.color, dark);
        let g = painter.layout_no_wrap(m.label.clone(), FontId::proportional(theme::FONT_MIN), mtxt);
        let gx = (px + 4.0).min(frame.right() - g.size().x - 4.0).max(frame.left() + 4.0);
        let gy = frame.top() + 3.0 + (g.size().y + 4.0) * i as f32;
        let pill = Rect::from_min_size(Pos2::new(gx - 2.0, gy - 1.0), g.size() + Vec2::new(4.0, 2.0));
        painter.rect_filled(pill, CornerRadius::same(2), theme::scrim_fill(dark));
        painter.galley(Pos2::new(gx, gy), g, mtxt);
    }
    for pk in peaks {
        let (xv, yv) = (xs.v(pk.x), ys.v(pk.y));
        if !xv.is_finite() || !yv.is_finite() || (lx && xv <= xfloor) || (ly && yv <= yfloor.max(0.0)) {
            continue;
        }
        let c = resp.transform.position_from_point(&PlotPoint::new(tx(xv), ty(yv)));
        if !frame.contains(c) {
            continue;
        }
        let (bg, tc, _) = viewkit::theme(dark);
        painter.circle_filled(c, 5.0, bg);
        painter.circle_filled(c, 3.4, theme::adapt_for_theme(pk.color, dark));
        let g = painter.layout_no_wrap(pk.label.clone(), FontId::proportional(theme::FONT_MIN), tc);
        let gx = if c.x > frame.center().x {
            (c.x - 7.0 - g.size().x).max(frame.left() + 3.0)
        } else {
            (c.x + 7.0).min(frame.right() - g.size().x - 3.0)
        };
        let gy = (c.y - 4.0 - g.size().y)
            .clamp(frame.top() + 3.0, (frame.bottom() - g.size().y - 3.0).max(frame.top() + 3.0));
        let pill = Rect::from_min_size(Pos2::new(gx - 2.0, gy - 1.0), g.size() + Vec2::new(4.0, 2.0));
        painter.rect_filled(pill, CornerRadius::same(2), theme::scrim_fill(dark));
        painter.galley(Pos2::new(gx, gy), g, tc);
    }
    resp.inner.paint_with(
        ui,
        &resp.transform,
        xa.name,
        &xs.shown,
        &move |x| if lx { 10f64.powf(x) } else { x },
        &move |y| if ly { 10f64.powf(y) } else { y },
    );
    let (xname, yname) = (
        if lx { format!("{} (log scale)", xa.name) } else { xa.name.to_string() },
        if ly { "log scale".to_string() } else { ya.name.to_string() },
    );
    viewkit::axis_chips(
        ui,
        &resp.response,
        &resp.transform,
        Some((xname.as_str(), native(xa.unit))),
        Some((yname.as_str(), native(ya.unit))),
    );
}

/// One row of a bar block.
struct BarRow {
    name: String,
    value: f64,
    color: Color32,
}

/// Elides `text` with `"…"` so it fits within `max_w` pixels when laid out in `font`.
fn elide_label(
    painter: &egui::Painter,
    text: &str,
    font: &FontId,
    max_w: f32,
    col: Color32,
) -> std::sync::Arc<egui::Galley> {
    let g = painter.layout_no_wrap(text.to_string(), font.clone(), col);
    if g.size().x <= max_w || text.chars().count() <= 2 {
        return g;
    }
    let chars: Vec<char> = text.chars().collect();
    let mut lo = 1usize;
    let mut hi = chars.len();
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        let cand: String = chars[..mid].iter().collect::<String>() + "…";
        let cg = painter.layout_no_wrap(cand, font.clone(), col);
        if cg.size().x <= max_w {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let cand: String = chars[..lo.max(1)].iter().collect::<String>() + "…";
    painter.layout_no_wrap(cand, font.clone(), col)
}

/// Horizontal bars, one per species: linear or logarithmic (decades from the smallest value down to 1e-12), or
/// signed around a centre line (`signed`: a change). Labels carry the value (two decimals at most).
fn bar_block(ui: &mut egui::Ui, title: &str, rows: &[BarRow], log: bool, signed: bool) {
    let dark = ui.visuals().dark_mode;
    if !title.is_empty() {
        ui.label(theme::semibold(title).size(12.5).color(theme::ink_primary(dark)));
    }
    if rows.is_empty() {
        ui.label(RichText::new("No species selected").weak());
        return;
    }
    let (_, tc, _) = viewkit::theme(dark);
    let weak = ui.visuals().weak_text_color();
    let log = log && !signed;
    let rh = 20.0_f32;
    let footer_h = if log { 18.0 } else { 0.0 };
    let name_font = FontId::proportional(12.0);
    let val_font = FontId::proportional(11.5);
    let max_name_px = rows
        .iter()
        .map(|r| ui.painter().layout_no_wrap(r.name.clone(), name_font.clone(), tc).size().x)
        .fold(48.0_f32, f32::max);
    let label_w = (max_name_px + 12.0).clamp(58.0, 128.0);
    let w = (ui.available_width() - 8.0).max(label_w + 130.0);
    let total_h = rh * rows.len() as f32 + 6.0 + footer_h;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, total_h), Sense::hover());
    let painter = ui.painter_at(rect);
    let area = Rect::from_min_max(
        Pos2::new(rect.left() + label_w, rect.top() + 2.0),
        Pos2::new(rect.right() - 6.0, rect.bottom() - 2.0 - footer_h),
    );
    let vmax = rows.iter().map(|r| r.value.abs()).fold(0.0, f64::max).max(1e-300);
    let vmin = rows.iter().map(|r| r.value).filter(|v| *v > FLOOR).fold(f64::INFINITY, f64::min);
    let (lo, hi) = if vmin.is_finite() {
        ((vmin.log10().floor()).max(FLOOR.log10()) - 0.5, vmax.log10().ceil().max(vmin.log10().floor() + 1.0))
    } else {
        (FLOOR.log10(), 0.0)
    };
    let hover = ui.input(|i| i.pointer.hover_pos()).filter(|p| rect.contains(*p));
    let centre = if signed { area.center().x } else { area.left() };
    let half = if signed { area.width() * 0.5 } else { area.width() };
    for (i, r) in rows.iter().enumerate() {
        let y0 = area.top() + rh * i as f32;
        let row = Rect::from_min_max(Pos2::new(rect.left(), y0), Pos2::new(rect.right(), y0 + rh));
        if hover.is_some_and(|p| row.contains(p)) {
            painter.rect_filled(row, CornerRadius::same(2), theme::hover_fill(dark));
        }
        let name_g = elide_label(&painter, &r.name, &name_font, label_w - 8.0, tc);
        painter.galley(
            Pos2::new(rect.left() + label_w - 6.0 - name_g.size().x, y0 + 0.5 * (rh - name_g.size().y)),
            name_g,
            tc,
        );
        let frac = if signed {
            (r.value / vmax).clamp(-1.0, 1.0) as f32
        } else if log {
            (((r.value.max(FLOOR).log10() - lo) / (hi - lo)).clamp(0.0, 1.0)) as f32
        } else {
            (r.value / vmax).clamp(0.0, 1.0) as f32
        };
        let (a, b) = (centre, centre + frac * half);
        let bar =
            Rect::from_min_max(Pos2::new(a.min(b), y0 + 2.5), Pos2::new(a.max(b).max(a.min(b) + 1.0), y0 + rh - 2.5));
        let col = if signed && r.value < 0.0 { theme::error(dark) } else { theme::adapt_for_theme(r.color, dark) };
        painter.rect_filled(bar, CornerRadius::same(2), col);
        let val_str = fmt2(r.value);
        let val_w = painter.layout_no_wrap(val_str.clone(), val_font.clone(), weak).size().x;
        if signed && r.value < 0.0 {
            if bar.left() - 5.0 - val_w >= area.left() + 2.0 {
                painter.text(
                    Pos2::new(bar.left() - 5.0, y0 + 0.5 * rh),
                    Align2::RIGHT_CENTER,
                    val_str,
                    val_font.clone(),
                    weak,
                );
            } else {
                painter.text(
                    Pos2::new(bar.left() + 5.0, y0 + 0.5 * rh),
                    Align2::LEFT_CENTER,
                    val_str,
                    val_font.clone(),
                    theme::contrast_ink(col),
                );
            }
        } else if bar.right() + 5.0 + val_w <= area.right() - 2.0 {
            painter.text(
                Pos2::new(bar.right() + 5.0, y0 + 0.5 * rh),
                Align2::LEFT_CENTER,
                val_str,
                val_font.clone(),
                weak,
            );
        } else {
            painter.text(
                Pos2::new(bar.right() - 5.0, y0 + 0.5 * rh),
                Align2::RIGHT_CENTER,
                val_str,
                val_font.clone(),
                theme::contrast_ink(col),
            );
        }
    }
    if signed {
        painter.line_segment([Pos2::new(centre, area.top()), Pos2::new(centre, area.bottom())], Stroke::new(1.0, weak));
    } else if log {
        painter.text(
            Pos2::new(area.right(), rect.bottom() - 2.0),
            Align2::RIGHT_BOTTOM,
            format!("log scale: {} … {}", fmt2(10f64.powf(lo)), fmt2(10f64.powf(hi))),
            FontId::proportional(theme::FONT_MIN),
            weak,
        );
    }
    if let (Some(p), true) = (hover, resp.hovered())
        && p.y >= area.top()
        && p.y <= area.bottom()
    {
        let i = (((p.y - area.top()) / rh).floor().max(0.0) as usize).min(rows.len() - 1);
        viewkit::tip(&painter, rect, p, &format!("{}: {}", rows[i].name, fmt2(rows[i].value)), dark);
    }
}

// ------------------------------------------------------------------------------------------ selection

impl ChemView {
    /// Called when a new set of results arrives: keeps the choices that still apply.
    pub fn reset(&mut self, results: &[CaseResult]) {
        let comps = reactors(results);
        if !comps.contains(&self.comp) {
            self.comp = comps.first().cloned().unwrap_or_default();
        }
        let curves = results.iter().any(|r| r.curves.iter().any(|c| is_chem_curve(r, c)));
        let paths = results.iter().any(|r| !r.pathways.is_empty());
        let ok = match self.sub {
            Sub::Hist | Sub::Comp => !comps.is_empty(),
            Sub::Path => paths,
            Sub::Sweep => curves,
            Sub::Over => true,
        };
        if !ok {
            self.sub = if !comps.is_empty() {
                Sub::Hist
            } else if paths {
                Sub::Path
            } else {
                Sub::Sweep
            };
        }
        self.sweep_at.clear();
        self.path_t = None;
        self.path_locked = None;
        self.path_cam.fitted = false;
    }

    pub fn reset_views(&mut self) {
        self.path_cam.fitted = false;
    }

    /// The species to draw out of `peaks` (name, largest value, near-zero; sorted by peak, largest first):
    /// the `top_n` non-zero ones that match the search and are not hidden, plus the pinned ones, in the order of `peaks`.
    fn select(&self, peaks: &[(String, f64, bool)]) -> Vec<String> {
        let f = self.search.trim().to_lowercase();
        let mut out: Vec<String> = peaks
            .iter()
            .filter(|(n, _, nz)| {
                !*nz && (f.is_empty() || n.to_lowercase().contains(&f))
                    && !self.hidden.contains(n)
                    && !(self.no_inert && is_inert(n) && !self.pinned.contains(n))
            })
            .take(self.top_n)
            .map(|p| p.0.clone())
            .collect();
        for (n, _, _) in peaks {
            if self.pinned.contains(n) && !out.contains(n) {
                out.push(n.clone());
            }
        }
        out.sort_by_key(|n| peaks.iter().position(|p| &p.0 == n).unwrap_or(usize::MAX));
        out
    }

    /// Species of the shown reactor with their largest value and near-zero status over the enabled cases, largest first.
    fn peaks_reactor(&self, results: &[CaseResult], on: &[bool], mass: bool) -> Vec<(String, f64, bool)> {
        let mut m: BTreeMap<String, (f64, bool, bool)> = BTreeMap::new();
        for (_, r) in enabled(results, on) {
            let Some(x) = rx(r, &self.comp) else { continue };
            for k in 0..x.sp.len() {
                if let Some(v) = x.vals(k, mass) {
                    let e = m.entry(x.sp[k].name.to_string()).or_insert((f64::NEG_INFINITY, false, false));
                    for &val in v {
                        if val.is_finite() {
                            e.0 = e.0.max(val);
                            e.1 = true;
                            if val.abs() > viewkit::NEAR_ZERO_TOL {
                                e.2 = true;
                            }
                        }
                    }
                }
            }
        }
        sorted(m)
    }

    /// Species curves of the enabled cases (all components, or one) with their largest value and near-zero status.
    fn peaks_sweep(&self, results: &[CaseResult], on: &[bool], comp: Option<&str>) -> Vec<(String, f64, bool)> {
        let mut m: BTreeMap<String, (f64, bool, bool)> = BTreeMap::new();
        for (_, r) in enabled(results, on) {
            for c in r
                .curves
                .iter()
                .filter(|c| is_chem_curve(r, c) && comp.is_none_or(|k| c.comp == k) && is_species_curve(c))
            {
                if let Some((_, s)) = species_name(&c.name) {
                    let e = m.entry(s.to_string()).or_insert((f64::NEG_INFINITY, false, false));
                    for &val in &c.y {
                        if val.is_finite() {
                            e.0 = e.0.max(val);
                            e.1 = true;
                            if val.abs() > viewkit::NEAR_ZERO_TOL {
                                e.2 = true;
                            }
                        }
                    }
                }
            }
        }
        sorted(m)
    }

    fn mass_ok(&self, results: &[CaseResult], on: &[bool]) -> bool {
        let cases = enabled(results, on);
        !cases.is_empty() && cases.iter().all(|(_, r)| rx(r, &self.comp).is_some_and(|x| x.has_mass()))
    }

    /// Panel on the left of the results view: reactor, species search and the species list.
    pub fn tree(&mut self, ui: &mut egui::Ui, results: &[CaseResult], on: &[bool]) {
        let dark = ui.visuals().dark_mode;
        ui.horizontal_wrapped(|ui| {
            ui.label(theme::semibold("Chemistry").size(12.0).color(theme::ink_primary(dark)));
            icons::tool_button(
                ui,
                ui_icons::HELP,
                14.0,
                "Histories & Composition: filter species, choose top-N or pin/hide individual species.\nPathways: search highlights species nodes; click a node to lock its reaction neighborhood, drag to pan, scroll to zoom.",
            );
        });
        let comps = reactors(results);
        if self.sub != Sub::Sweep && !comps.is_empty() {
            self.reactor_combo(ui, &comps);
        }
        viewkit::search_box(
            ui,
            ui.scope_id().with("chem_species_search"),
            &mut self.search,
            if self.sub == Sub::Path { "Highlight species in graph…" } else { "Search species…" },
            None,
        );
        if self.sub == Sub::Path {
            ui.add_space(4.0);
            ui.label(RichText::new("Pathways shows all species linked by element flux above the threshold. Type above to highlight nodes, or click a node in the graph to lock its neighborhood.").small().weak());
            if let Some(locked) = self.path_locked.clone() {
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(format!("Locked: {locked}")).small().strong());
                    if ui.small_button("Unlock").clicked() {
                        self.path_locked = None;
                    }
                });
            }
            return;
        }
        ui.horizontal_wrapped(|ui| {
            ui.label("Show top");
            super::numfield::bounded_drag(ui, &mut self.top_n, 1.0, 40.0, |dv| dv).on_hover_text(
                "Number of species drawn: the largest by their peak value among those matching the search",
            );
            ui.checkbox(&mut self.no_inert, "No N2, Ar")
                .on_hover_text("Leave the inert gases out of the automatic selection");
        });
        let mass = self.mass && self.mass_ok(results, on);
        let peaks = if self.sub == Sub::Sweep {
            self.peaks_sweep(results, on, None)
        } else {
            self.peaks_reactor(results, on, mass)
        };
        let plotted = self.select(&peaks);
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(format!("{} of {} species", plotted.len(), peaks.len())).small().weak());
            if (!self.pinned.is_empty() || !self.hidden.is_empty())
                && ui
                    .small_button("Reset picks")
                    .on_hover_text("Forget the species ticked or unticked by hand")
                    .clicked()
            {
                self.pinned.clear();
                self.hidden.clear();
            }
        });
        let f = self.search.trim().to_lowercase();
        let (zero_sp, nz_sp): (Vec<&(String, f64, bool)>, Vec<&(String, f64, bool)>) =
            peaks.iter().filter(|(n, _, _)| f.is_empty() || n.to_lowercase().contains(&f)).partition(|(_, _, nz)| *nz);
        egui::ScrollArea::vertical().id_salt("chem_species").show(ui, |ui| {
            let mut render_row = |ui: &mut egui::Ui, n: &String, peak: f64| {
                let mut on = plotted.contains(n);
                let was = on;
                ui.horizontal(|ui| {
                    ui.checkbox(&mut on, n);
                    ui.label(RichText::new(fmt2(peak)).small().weak());
                });
                if on != was {
                    if on {
                        self.hidden.remove(n);
                        self.pinned.insert(n.clone());
                    } else {
                        self.pinned.remove(n);
                        self.hidden.insert(n.clone());
                    }
                }
            };
            for (n, peak, _) in &nz_sp {
                render_row(ui, n, *peak);
            }
            if !zero_sp.is_empty() {
                let z_total = zero_sp.len();
                let z_nsel = zero_sp.iter().filter(|(n, _, _)| plotted.contains(n)).count();
                let hdr = if z_nsel > 0 {
                    format!("Zero value  ({z_nsel}/{z_total})")
                } else {
                    format!("Zero value  ({z_total})")
                };
                ui.add_space(4.0);
                let resp = egui::CollapsingHeader::new(RichText::new(hdr).strong().weak())
                    .id_salt("chem_zero_value")
                    .default_open(z_nsel > 0 || !f.is_empty())
                    .show(ui, |ui| {
                        for (n, peak, _) in &zero_sp {
                            render_row(ui, n, *peak);
                        }
                    });
                resp.header_response.on_hover_text(viewkit::ZERO_VALUE_HOVER);
            }
        });
    }

    fn reactor_combo(&mut self, ui: &mut egui::Ui, comps: &[String]) {
        if comps.len() < 2 {
            ui.label(RichText::new(format!("Reactor: {}", comps.first().cloned().unwrap_or_default())).small().weak());
            return;
        }
        ui.horizontal_wrapped(|ui| {
            ui.label("Reactor");
            egui::ComboBox::from_id_salt("chem_reactor").selected_text(self.comp.clone()).width(150.0).show_ui(
                ui,
                |ui| {
                    for c in comps {
                        ui.selectable_value(&mut self.comp, c.clone(), c);
                    }
                },
            );
        });
    }
}

fn sorted(m: BTreeMap<String, (f64, bool, bool)>) -> Vec<(String, f64, bool)> {
    let mut v: Vec<(String, f64, bool)> = m
        .into_iter()
        .filter(|(_, (x, _, _))| x.is_finite())
        .map(|(n, (x, any_finite, any_nonzero))| (n, x, any_finite && !any_nonzero))
        .collect();
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal).then_with(|| a.0.cmp(&b.0)));
    v
}

/// A mole / mass fraction curve of a sweep (equilibrium composition).
fn is_species_curve(c: &Curve) -> bool {
    c.unit == "-" && species_name(&c.name).is_some()
}

// ----------------------------------------------------------------------------------------------- show

impl ChemView {
    /// `now` is the shown playback time [s], marked on the time histories.
    pub fn show(&mut self, ui: &mut egui::Ui, results: &[CaseResult], on: &[bool], now: Option<f64>) {
        let dark = ui.visuals().dark_mode;
        let comps = reactors(results);
        let has_curves = results.iter().any(|r| r.curves.iter().any(|c| is_chem_curve(r, c)));
        let has_paths = results.iter().any(|r| !r.pathways.is_empty());
        if comps.is_empty() && !has_curves && !has_paths {
            super::mech_view::not_recorded_state(
                ui,
                ui_icons::PHYS_CHEMISTRY,
                "No chemistry results",
                "Run a chemistry study or a gas network with Cantera kinetics and species channels to inspect histories, composition, pathways and sweeps.",
            );
            return;
        }
        if !comps.contains(&self.comp) {
            self.comp = comps.first().cloned().unwrap_or_default();
        }
        if (matches!(self.sub, Sub::Hist | Sub::Comp) && comps.is_empty())
            || (self.sub == Sub::Sweep && !has_curves)
            || (self.sub == Sub::Path && !has_paths)
        {
            self.sub = if !comps.is_empty() {
                Sub::Hist
            } else if has_paths {
                Sub::Path
            } else {
                Sub::Sweep
            };
        }
        let mass_ok = !comps.is_empty() && self.mass_ok(results, on);
        let mass = self.mass && mass_ok;

        egui::Frame::new()
            .fill(theme::page_fill(dark))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                // Compact top navigation & global chemistry controls strip
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let mut tabs = vec![];
                    if !comps.is_empty() {
                        tabs.extend([(Sub::Hist, "Histories"), (Sub::Comp, "Composition")]);
                    }
                    if has_paths {
                        tabs.push((Sub::Path, "Pathways"));
                    }
                    if has_curves {
                        tabs.push((Sub::Sweep, "Sweeps"));
                    }
                    tabs.push((Sub::Over, "Overview"));
                    viewkit::segmented(ui, &mut self.sub, &tabs);

                    if comps.len() > 1 && matches!(self.sub, Sub::Hist | Sub::Comp) {
                        ui.separator();
                        egui::ComboBox::from_id_salt("chem_top_comp")
                            .selected_text(&self.comp)
                            .width(136.0)
                            .show_ui(ui, |ui| {
                                for c in &comps {
                                    ui.selectable_value(&mut self.comp, c.clone(), c);
                                }
                            });
                    }
                    if matches!(self.sub, Sub::Hist | Sub::Comp) {
                        ui.separator();
                        ui.add_enabled_ui(mass_ok, |ui| {
                            viewkit::segmented(ui, &mut self.mass, &[(false, "Mole fraction"), (true, "Mass fraction")])
                        })
                            .response
                            .on_hover_text(if mass_ok {
                                "Species mass fractions Y"
                            } else {
                                "This run recorded mole fractions only"
                            });
                        ui.separator();
                        self.ign_combo(ui);
                    }
                    match self.sub {
                        Sub::Path => {
                            ui.separator();
                            ui.label(
                                RichText::new("Net element flux between species (reaction-path diagram)")
                                    .small()
                                    .weak(),
                            );
                        }
                        Sub::Sweep => {
                            ui.separator();
                            ui.label(RichText::new("Species mole fractions across sweep curves").small().weak());
                        }
                        Sub::Over => {
                            ui.separator();
                            ui.label(
                                RichText::new("Ignition delays across criteria and run-wide peaks").small().weak(),
                            );
                        }
                        _ => {}
                    }
                });
                ui.add_space(6.0);
                let sep_r = ui.available_rect_before_wrap();
                ui.painter().hline(sep_r.x_range(), sep_r.top(), Stroke::new(1.0, theme::border_subtle(dark)));
                ui.add_space(8.0);

                egui::ScrollArea::vertical()
                    .id_salt(("chem_body", self.sub as u8))
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        self.render_kpi_strip(ui, results, on, mass);
                        let vis_charts = viewer_layout::is_visible(ui.ctx(), "chemistry", "charts", true);
                        match self.sub {
                            Sub::Hist if vis_charts => self.histories(ui, results, on, mass, now),
                            Sub::Sweep if vis_charts => self.sweeps(ui, results, on),
                            Sub::Hist | Sub::Sweep => {
                                ui.add_space(6.0);
                                ui.label(RichText::new("Chemistry charts are hidden — use Layout ▾ to restore.").small().weak());
                            }
                            Sub::Comp => self.composition(ui, results, on, mass),
                            Sub::Path => self.pathways(ui, results, on),
                            Sub::Over => self.overview(ui, results, on),
                        }
                    });
            });
    }

    /// Top KPI summary strip for the active reactor (or sweep metrics fallback).
    fn render_kpi_strip(&self, ui: &mut egui::Ui, results: &[CaseResult], on: &[bool], mass: bool) {
        let dark = ui.visuals().dark_mode;
        let cases: Vec<(usize, &CaseResult, Rx)> =
            enabled(results, on).into_iter().filter_map(|(i, r)| rx(r, &self.comp).map(|x| (i, r, x))).collect();
        if let Some((_, _, x)) = cases.first() {
            let u_t = UnitSel::get(ui.ctx(), "K");
            let u_p = UnitSel::get(ui.ctx(), "bar");
            let t_start = x.temp.iter().copied().find(|v| v.is_finite());
            let t_max = finite_max(&x.temp);
            let t_end = x.temp.last().copied().filter(|v| v.is_finite());
            let dt_note = match (t_start, t_max.is_finite()) {
                (Some(ts), true) => format!("ΔT = +{} K", fmt2((t_max - ts).max(0.0))),
                _ => String::new(),
            };
            let tau = ignition(x, self.ign);
            let tau_val = tau.map(viewkit::fmt_time).unwrap_or_else(|| "–".into());
            let tau_note = if tau.is_some() {
                format!("criterion: {}", self.ign.short())
            } else {
                "No ignition (ΔT < 100 K)".into()
            };
            let tau_col = if tau.is_some() { Some(theme::warn(dark)) } else { None };

            // Tile 3: peak pressure (or final temperature)
            let (t3_lbl, t3_val, t3_unit, t3_note) = if let Some((p, f)) = x.p.as_ref() {
                let p_max = finite_max(p) * *f;
                let p_end = p.last().copied().filter(|v| v.is_finite()).map(|v| v * *f);
                let note = p_end
                    .map(|pe| format!("final {} {}", fmt2(u_p.v(pe)), u_p.shown))
                    .unwrap_or_default();
                ("Peak pressure", fmt2(u_p.v(p_max)), u_p.shown.clone(), note)
            } else {
                let val = t_end.map(|v| fmt2(u_t.v(v))).unwrap_or_else(|| "–".into());
                ("Final temperature", val, u_t.shown.clone(), String::new())
            };

            // Tile 4: peak heat release rate (or species count / conversion)
            let (t4_lbl, t4_val, t4_unit, t4_note) = if let Some((q, u)) = x.hrr.as_ref() {
                let uq = UnitSel::get(ui.ctx(), native(u));
                let q_max = finite_max(q);
                ("Peak heat release", fmt2(uq.v(q_max)), uq.shown, String::new())
            } else {
                let peaks = self.peaks_reactor(results, on, mass);
                let plotted = self.select(&peaks);
                let basis = if mass { "mass frac." } else { "mole frac." };
                ("Tracked species", format!("{}", plotted.len()), String::new(), format!("{} total · {basis}", peaks.len()))
            };

            let t_max_str = if t_max.is_finite() { fmt2(u_t.v(t_max)) } else { "–".into() };
            let mut k1 = KpiItem::new("Peak temperature", t_max_str, &u_t.shown);
            if !dt_note.is_empty() {
                k1 = k1.with_note(&dt_note, None);
            }
            let k2 = KpiItem::new("Ignition delay", tau_val, "").with_note(&tau_note, tau_col);
            let mut k3 = KpiItem::new(t3_lbl, t3_val, &t3_unit);
            if !t3_note.is_empty() {
                k3 = k3.with_note(&t3_note, None);
            }
            let mut k4 = KpiItem::new(t4_lbl, t4_val, &t4_unit);
            if !t4_note.is_empty() {
                k4 = k4.with_note(&t4_note, None);
            }
            viewkit::kpi_strip(ui, &[k1, k2, k3, k4]);
            ui.add_space(4.0);
        } else {
            // Sweep-only fallback: promote up to 4 study metrics to KPI tiles
            let enabled_cases = enabled(results, on);
            let mut owned: Vec<(String, String, String)> = Vec::new();
            if let Some((_, r)) = enabled_cases.first() {
                for (c, n, v, u) in &r.metrics {
                    if owned.len() >= 4 {
                        break;
                    }
                    if v.is_finite() && r.curves.iter().any(|k| is_chem_curve(r, k) && &k.comp == c) {
                        let um = UnitSel::get(ui.ctx(), native(u));
                        owned.push((n.clone(), fmt2(um.v(*v)), um.shown));
                    }
                }
            }
            if !owned.is_empty() {
                let items: Vec<KpiItem<'_>> =
                    owned.iter().map(|(l, v, u)| KpiItem::new(l.as_str(), v.as_str(), u.as_str())).collect();
                viewkit::kpi_strip(ui, &items);
                ui.add_space(4.0);
            }
        }
    }

    fn ign_combo(&mut self, ui: &mut egui::Ui) {
        ui.label("Ignition:");
        egui::ComboBox::from_id_salt("chem_ign").selected_text(self.ign.name()).width(185.0).show_ui(ui, |ui| {
            for c in Ign::ALL {
                ui.selectable_value(&mut self.ign, c, c.name());
            }
        });
    }

    /// Color of case `ci` of `n` cases: species keep their color with one case, the case takes it with several.
    fn case_color(ci: usize, n: usize, otherwise: Color32, dark: bool) -> Color32 {
        if n > 1 { viewkit::pal_for(ci, dark) } else { otherwise }
    }

    // ------------------------------------------------------------------------------- histories

    fn histories(&mut self, ui: &mut egui::Ui, results: &[CaseResult], on: &[bool], mass: bool, now: Option<f64>) {
        let dark = ui.visuals().dark_mode;
        let cases: Vec<(usize, &CaseResult, Rx)> =
            enabled(results, on).into_iter().filter_map(|(i, r)| rx(r, &self.comp).map(|x| (i, r, x))).collect();
        if cases.is_empty() {
            viewkit::empty_state(
                ui,
                ui_icons::PHYS_CHEMISTRY,
                "No active case for this reactor",
                "Enable a case containing this reactor in the case list.",
            );
            return;
        }
        let n = cases.len();
        let peaks = self.peaks_reactor(results, on, mass);
        let plotted = self.select(&peaks);
        let comp = self.comp.clone();
        let ign = self.ign;
        let link = Some(egui::Id::unique(("chem_time_link", &comp)));
        let marks: Vec<VMark> = cases
            .iter()
            .filter_map(|(i, r, x)| {
                ignition(x, ign).map(|t| VMark {
                    x: t,
                    color: if n > 1 { viewkit::pal_for(*i, dark) } else { theme::warn(dark) },
                    label: if n > 1 {
                        format!("{}: τ = {}", r.case_name, viewkit::fmt_time(t))
                    } else {
                        format!("ignition τ = {}", viewkit::fmt_time(t))
                    },
                })
            })
            .collect();

        // Species series
        let mut sp_series: Vec<Series> = vec![];
        for (ci, (_, r, x)) in cases.iter().enumerate() {
            for (si, name) in plotted.iter().enumerate() {
                let Some(k) = x.index(name) else { continue };
                let Some(v) = x.vals(k, mass) else { continue };
                sp_series.push(Series {
                    label: if n > 1 { format!("{name} — {}", r.case_name) } else { name.clone() },
                    color: viewkit::pal_for(si, dark),
                    width: 1.9,
                    style: if n > 1 { (ci % 3) as u8 } else { 0 },
                    pts: x.time.iter().zip(v).map(|(t, y)| [*t, *y]).collect(),
                });
            }
        }
        let basis = if mass { "mass fraction" } else { "mole fraction" };

        // Thermal & state series
        let mut temp: Vec<Series> = vec![];
        let mut pres: Vec<Series> = vec![];
        let mut heat: Vec<Series> = vec![];
        let mut wall_heat: Vec<Series> = vec![];
        let mut dens: Vec<Series> = vec![];
        let mut q_unit = "W";
        for (ci, (_, r, x)) in cases.iter().enumerate() {
            let name = |base: &str| if n > 1 { format!("{base} — {}", r.case_name) } else { base.to_string() };
            temp.push(Series {
                label: name("T"),
                color: Self::case_color(ci, n, viewkit::pal_for(1, dark), dark),
                width: 2.0,
                style: 0,
                pts: x.time.iter().zip(x.temp.iter()).map(|(t, v)| [*t, *v]).collect(),
            });
            if let Some(tw) = x.t_wall.as_deref() {
                temp.push(Series {
                    label: name("wall temperature"),
                    color: Self::case_color(ci, n, viewkit::pal_for(4, dark), dark),
                    width: 1.6,
                    style: 1,
                    pts: x.time.iter().zip(tw).map(|(t, v)| [*t, *v]).collect(),
                });
            }
            if let Some((p, f)) = x.p.as_ref() {
                pres.push(Series {
                    label: name("p"),
                    color: Self::case_color(ci, n, viewkit::pal_for(0, dark), dark),
                    width: 2.0,
                    style: 0,
                    pts: x.time.iter().zip(p.iter()).map(|(t, v)| [*t, *v * *f]).collect(),
                });
            }
            if let Some((q, u)) = x.hrr.as_ref() {
                q_unit = u;
                heat.push(Series {
                    label: name("heat release"),
                    color: Self::case_color(ci, n, viewkit::pal_for(2, dark), dark),
                    width: 2.0,
                    style: 0,
                    pts: x.time.iter().zip(q.iter()).map(|(t, v)| [*t, *v]).collect(),
                });
                if let Some(wl) = x.wall.as_deref() {
                    if *u == "W" {
                        heat.push(Series {
                            label: name("wall heat flow"),
                            color: Self::case_color(ci, n, viewkit::pal_for(3, dark), dark),
                            width: 1.6,
                            style: 1,
                            pts: x.time.iter().zip(wl).map(|(t, v)| [*t, *v]).collect(),
                        });
                    } else {
                        wall_heat.push(Series {
                            label: name("wall heat flow"),
                            color: Self::case_color(ci, n, viewkit::pal_for(3, dark), dark),
                            width: 1.8,
                            style: 0,
                            pts: x.time.iter().zip(wl).map(|(t, v)| [*t, *v]).collect(),
                        });
                    }
                }
            } else if let Some(wl) = x.wall.as_deref() {
                wall_heat.push(Series {
                    label: name("wall heat flow"),
                    color: Self::case_color(ci, n, viewkit::pal_for(3, dark), dark),
                    width: 1.8,
                    style: 0,
                    pts: x.time.iter().zip(wl).map(|(t, v)| [*t, *v]).collect(),
                });
            }
            if let Some(rho) = x.rho.as_deref() {
                dens.push(Series {
                    label: name("ρ"),
                    color: Self::case_color(ci, n, viewkit::pal_for(7, dark), dark),
                    width: 2.0,
                    style: 0,
                    pts: x.time.iter().zip(rho).map(|(t, v)| [*t, *v]).collect(),
                });
            }
        }

        // Build dashboard card descriptors for a responsive 2×2 (or 2×N) grid
        enum HistCard<'a> {
            Species,
            Trace { salt: String, title: &'a str, yname: &'a str, yunit: &'a str, series: Vec<Series> },
            PathwayBars { title: String, sub: String, rows: Vec<BarRow> },
            NetChange { rows: Vec<BarRow> },
        }

        let mut cards: Vec<HistCard<'_>> = vec![
            HistCard::Species,
            HistCard::Trace {
                salt: format!("chem_T_{comp}"),
                title: "Temperature",
                yname: "temperature",
                yunit: "K",
                series: temp,
            },
        ];
        if !pres.is_empty() {
            cards.push(HistCard::Trace {
                salt: format!("chem_p_{comp}"),
                title: "Pressure",
                yname: "pressure",
                yunit: "bar",
                series: pres,
            });
        }
        if !heat.is_empty() {
            cards.push(HistCard::Trace {
                salt: format!("chem_q_{comp}"),
                title: "Heat release rate",
                yname: "heat release rate",
                yunit: q_unit,
                series: heat,
            });
        }
        if !wall_heat.is_empty() {
            cards.push(HistCard::Trace {
                salt: format!("chem_qw_{comp}"),
                title: "Wall heat flow",
                yname: "wall heat flow",
                yunit: "W",
                series: wall_heat,
            });
        }
        if !dens.is_empty() {
            cards.push(HistCard::Trace {
                salt: format!("chem_rho_{comp}"),
                title: "Density",
                yname: "density",
                yunit: "kg/m³",
                series: dens,
            });
        }

        // Add reaction pathway flux summary bar card if pathway graphs exist for this reactor
        if let Some((_, r0, _)) = cases.first() {
            let mut graphs: Vec<&PathGraph> = r0.pathways.iter().filter(|g| g.comp == comp).collect();
            if !graphs.is_empty() {
                graphs.sort_by(|a, b| a.time.partial_cmp(&b.time).unwrap_or(Ordering::Equal));
                let g = graphs
                    .iter()
                    .copied()
                    .find(|g| g.label.contains("ignition"))
                    .unwrap_or_else(|| *graphs.last().unwrap());
                let mut edges: Vec<(usize, usize, f64)> =
                    g.edges.iter().filter(|e| e.flux > 0.0).map(|e| (e.from as usize, e.to as usize, e.flux)).collect();
                edges.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(Ordering::Equal));
                let fmax = edges.first().map(|e| e.2).unwrap_or(1.0).max(1e-300);
                let rows: Vec<BarRow> = edges
                    .into_iter()
                    .take(6)
                    .enumerate()
                    .map(|(i, e)| BarRow {
                        name: format!("{} → {}", g.nodes[e.0].name, g.nodes[e.1].name),
                        value: e.2 / fmax,
                        color: viewkit::pal_for(i, dark),
                    })
                    .collect();
                if !rows.is_empty() {
                    cards.push(HistCard::PathwayBars {
                        title: format!("Top {} pathways", g.element),
                        sub: format!("{} · normalized flux", g.label),
                        rows,
                    });
                }
            }
        }

        // If fewer than 4 cards, include net species change (start → end) so the 2×2 grid stays rich and balanced
        if cards.len() < 4
            && let Some((_, _, x0)) = cases.first()
        {
            let last = x0.time.len().saturating_sub(1);
            let mut delta_rows: Vec<BarRow> = plotted
                .iter()
                .enumerate()
                .filter_map(|(si, name)| {
                    let k = x0.index(name)?;
                    let v = x0.vals(k, mass)?;
                    let dv = v[last] - v[0];
                    (dv.is_finite() && dv.abs() > 1e-12).then(|| BarRow {
                        name: name.clone(),
                        value: dv,
                        color: viewkit::pal_for(si, dark),
                    })
                })
                .collect();
            delta_rows.sort_by(|a, b| b.value.abs().partial_cmp(&a.value.abs()).unwrap_or(Ordering::Equal));
            delta_rows.truncate(8);
            if !delta_rows.is_empty() {
                cards.push(HistCard::NetChange { rows: delta_rows });
            }
        }

        let ctx = ui.ctx().clone();
        let avail = ui.available_width().max(220.0);
        let gap = 10.0;
        let cols: usize = viewer_layout::grid_columns(&ctx, "chemistry", cards.len(), avail, 740.0);
        let two_col = cols > 1;
        let col_w = ((avail - gap * (cols.saturating_sub(1) as f32)) / cols as f32).max(200.0);
        let plot_h = viewer_layout::scaled_height(&ctx, "chemistry", "hist_charts", 235.0, 140.0, 620.0);
        let mut jump_sub: Option<Sub> = None;

        for row in cards.chunks(cols) {
            let row_w = if row.len() == 1 && two_col { avail } else { col_w };
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for card in row {
                    let inner_w = (row_w - 22.0).max(160.0);
                    ui.allocate_ui(Vec2::new(row_w, plot_h + 52.0), |ui| match card {
                        HistCard::Species => {
                            let sp_title = format!("Species ({})", plotted.len());
                            let (cur_log_t, cur_log_y) = (self.log_t, self.log_y);
                            let (mut next_log_t, mut next_log_y) = (cur_log_t, cur_log_y);
                            viewkit::chart_card(
                                ui,
                                &sp_title,
                                Some(basis),
                                |ui| {
                                    series_menu(ui, &sp_title, ("time", "s"), "-", &sp_series);
                                    viewkit::log_chip(ui, &mut next_log_y, "Y");
                                    viewkit::log_chip(ui, &mut next_log_t, "X");
                                },
                                |ui| {
                                    if sp_series.is_empty() {
                                        viewkit::empty_state(
                                            ui,
                                            ui_icons::SEARCH,
                                            "No matching species",
                                            "Clear or adjust the species search in the selector on the left.",
                                        );
                                    } else {
                                        let (xa, ya) = (
                                            Axis { name: "t", unit: "s", log: cur_log_t, floor: 0.0 },
                                            Axis { name: basis, unit: "-", log: cur_log_y, floor: FLOOR },
                                        );
                                        line_plot(
                                            ui,
                                            &format!("chem_sp_{comp}"),
                                            plot_h,
                                            Some(inner_w),
                                            &sp_series,
                                            &xa,
                                            &ya,
                                            &marks,
                                            &[],
                                            link,
                                            now,
                                        );
                                    }
                                },
                            );
                            self.log_t = next_log_t;
                            self.log_y = next_log_y;
                        }
                        HistCard::Trace { salt, title, yname, yunit, series } => {
                            let u_disp = UnitSel::get(ui.ctx(), native(yunit));
                            let xa = Axis { name: "t", unit: "s", log: self.log_t, floor: 0.0 };
                            viewkit::chart_card(
                                ui,
                                title,
                                Some(&u_disp.shown),
                                |ui| series_menu(ui, title, ("time", "s"), yunit, series),
                                |ui| {
                                    line_plot(
                                        ui,
                                        salt,
                                        plot_h,
                                        Some(inner_w),
                                        series,
                                        &xa,
                                        &Axis { name: yname, unit: yunit, log: false, floor: 0.0 },
                                        &marks,
                                        &[],
                                        link,
                                        now,
                                    );
                                },
                            );
                        }
                        HistCard::PathwayBars { title, sub, rows } => {
                            viewkit::viz_card(
                                ui,
                                title,
                                Some(sub.as_str()),
                                |ui| {
                                    if ui.small_button("Open pathways").clicked() {
                                        jump_sub = Some(Sub::Path);
                                    }
                                },
                                |ui| {
                                    bar_block(ui, "", rows, false, false);
                                },
                            );
                        }
                        HistCard::NetChange { rows } => {
                            viewkit::viz_card(
                                ui,
                                "Net species change",
                                Some("start to end"),
                                |ui| {
                                    if ui.small_button("Open composition").clicked() {
                                        jump_sub = Some(Sub::Comp);
                                    }
                                },
                                |ui| {
                                    bar_block(ui, "", rows, false, true);
                                },
                            );
                        }
                    });
                }
            });
            ui.add_space(gap);
        }
        viewer_layout::resize_height_handle(ui, "chemistry", "hist_charts", plot_h, 235.0, 140.0, 620.0);

        if let Some(next) = jump_sub {
            self.sub = next;
        }
        if self.log_y {
            ui.label(RichText::new(format!("Values below {} are not drawn on log scale.", fmt2(FLOOR))).small().weak());
        }
        if marks.is_empty() {
            ui.label(
                RichText::new(
                    "No ignition detected: temperature rises by less than 100 K (or the chosen criterion has no channel).",
                )
                .small()
                .weak(),
            );
        }
    }

    // ----------------------------------------------------------------------------- composition

    fn composition(&mut self, ui: &mut egui::Ui, results: &[CaseResult], on: &[bool], mass: bool) {
        let dark = ui.visuals().dark_mode;
        let u_t = UnitSel::get(ui.ctx(), "K");
        let u_p = UnitSel::get(ui.ctx(), "bar");
        let cases: Vec<(usize, &CaseResult, Rx)> =
            enabled(results, on).into_iter().filter_map(|(i, r)| rx(r, &self.comp).map(|x| (i, r, x))).collect();
        if cases.is_empty() {
            viewkit::empty_state(
                ui,
                ui_icons::PHYS_CHEMISTRY,
                "No active case for this reactor",
                "Enable a case containing this reactor in the case list.",
            );
            return;
        }
        let ign = self.ign;
        let peaks = self.peaks_reactor(results, on, mass);
        let plotted = self.select(&peaks);
        let first = &cases[0].2;
        let (t0, t1) = (first.time[0], first.time[first.time.len() - 1]);
        let span = (t1 - t0).max(1e-30);
        let t_of = |frac: f64| t0 + frac.clamp(0.0, 1.0) * span;

        viewkit::viz_card(
            ui,
            "Sample instant",
            Some(if self.at_ign { "at ignition" } else { "slider or exact time" }),
            |ui| {
                viewkit::toggle_chip(
                    ui,
                    &mut self.delta,
                    "Change since start",
                    "Bars show species formed (right) and consumed (left) between the start of the run and the chosen time",
                );
                viewkit::toggle_chip(ui, &mut self.bars_log, "Log bars", "Logarithmic bar lengths");
            },
            |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label("Time");
                    if ui.add(egui::Slider::new(&mut self.at, 0.0..=1.0).show_value(false)).changed() {
                        self.at_ign = false;
                    }
                    let mut t_cur = if self.at_ign { ignition(first, ign).unwrap_or(t1) } else { t_of(self.at) };
                    if super::numfield::bounded_sci(ui, &mut t_cur, t0, t1, (span * 0.005).max(1e-12))
                        .on_hover_text("Exact time [s] to inspect species composition")
                        .changed()
                    {
                        self.at = ((t_cur - t0) / span).clamp(0.0, 1.0);
                        self.at_ign = false;
                    }
                    ui.label("s");
                    if ui.small_button("Start").clicked() {
                        self.at = 0.0;
                        self.at_ign = false;
                    }
                    if ui
                        .small_button("Ignition")
                        .on_hover_text("Jump to the ignition delay of every case (selected criterion)")
                        .clicked()
                    {
                        self.at_ign = true;
                    }
                    if ui.small_button("End").clicked() {
                        self.at = 1.0;
                        self.at_ign = false;
                    }
                    if !self.at_ign {
                        let tf = viewkit::TimeFormat::for_span(t_of(0.0), t_of(1.0), 200);
                        ui.label(RichText::new(format!("({})", tf.fmt_with_unit(t_of(self.at)))).monospace().weak());
                    } else {
                        ui.label(RichText::new("(at ignition)").color(theme::info(dark)));
                    }
                });
            },
        );
        ui.add_space(10.0);

        let basis = if mass { "mass fraction" } else { "mole fraction" };
        let n = cases.len();
        for (_, r, x) in &cases {
            let idx = if self.at_ign {
                match ignition(x, ign) {
                    Some(t) => nearest(&x.time, t),
                    None => x.time.len() - 1,
                }
            } else {
                nearest(&x.time, x.time[0] + self.at.clamp(0.0, 1.0) * (x.time[x.time.len() - 1] - x.time[0]))
            };
            let rows: Vec<BarRow> = plotted
                .iter()
                .enumerate()
                .filter_map(|(si, name)| {
                    let k = x.index(name)?;
                    let v = x.vals(k, mass)?;
                    let value = if self.delta { v[idx] - v[0] } else { v[idx] };
                    value.is_finite().then(|| BarRow { name: name.clone(), value, color: viewkit::pal_for(si, dark) })
                })
                .collect();
            let note = if self.at_ign && ignition(x, ign).is_none() { " · no ignition (end of run)" } else { "" };
            let title = format!(
                "{}{}: {}",
                if n > 1 { format!("{} — ", r.case_name) } else { String::new() },
                self.comp,
                if self.delta { format!("change in {basis}") } else { basis.to_string() },
            );
            let sub = format!(
                "t = {} · T = {} {}{}{}",
                viewkit::fmt_time(x.time[idx]),
                fmt2(u_t.v(x.temp[idx])),
                u_t.shown,
                x.p.as_ref().map(|(p, f)| format!(" · p = {} {}", fmt2(u_p.v(p[idx] * *f)), u_p.shown)).unwrap_or_default(),
                note
            );
            viewkit::viz_card(ui, &title, Some(&sub), |_| {}, |ui| {
                bar_block(ui, "", &rows, self.bars_log, self.delta);
            });
            ui.add_space(10.0);
        }
        ui.label(
            RichText::new("Change-since-start bars show net reaction effect (reactants left, products right); Pathways shows element fluxes between species.")
                .small()
                .weak(),
        );
    }

    // ---------------------------------------------------------------------------------- sweeps

    fn sweeps(&mut self, ui: &mut egui::Ui, results: &[CaseResult], on: &[bool]) {
        let dark = ui.visuals().dark_mode;
        let u_t = UnitSel::get(ui.ctx(), "K");
        let cases = enabled(results, on);
        let mut comps: Vec<String> = vec![];
        for (_, r) in &cases {
            for c in r.curves.iter().filter(|c| is_chem_curve(r, c)) {
                if !comps.contains(&c.comp) {
                    comps.push(c.comp.clone());
                }
            }
        }
        if comps.is_empty() {
            viewkit::empty_state(
                ui,
                ui_icons::CHART,
                "No sweep curves",
                "None of the enabled cases recorded chemistry sweep or equilibrium property curves.",
            );
            return;
        }
        let ncase = cases.len();
        let peaks = self.peaks_sweep(results, on, None);
        let plotted = self.select(&peaks);
        for comp in comps {
            // curves of this component: (case index, case, curve)
            let curves: Vec<(usize, &CaseResult, &Curve)> = cases
                .iter()
                .flat_map(|(i, r)| {
                    r.curves.iter().filter(|c| is_chem_curve(r, c) && c.comp == comp).map(move |c| (*i, *r, c))
                })
                .collect();
            egui::CollapsingHeader::new(RichText::new(&comp).strong())
                .id_salt(("chem_sweep", &comp))
                .default_open(true)
                .show(ui, |ui| {
                    // plots: (x name, x unit, y unit, species?) in order of appearance
                    let mut groups: Vec<(String, String, String, bool)> = vec![];
                    for (_, _, c) in &curves {
                        let sp = is_species_curve(c);
                        let g = (c.x_name.clone(), c.x_unit.clone(), c.unit.clone(), sp);
                        if !groups.contains(&g)
                            && (!sp || species_name(&c.name).is_some_and(|(_, s)| plotted.iter().any(|p| p == s)))
                        {
                            groups.push(g);
                        }
                    }
                    // species plots last
                    groups.sort_by_key(|g| g.3);
                    let ctx = ui.ctx().clone();
                    let avail_w = ui.available_width().max(220.0);
                    let gap = 10.0;
                    let cols: usize = viewer_layout::grid_columns(&ctx, "chemistry", groups.len(), avail_w, 740.0);
                    let two_col = cols > 1;
                    let col_w = ((avail_w - gap * (cols.saturating_sub(1) as f32)) / cols as f32).max(200.0);
                    let sw_h = viewer_layout::scaled_height(&ctx, "chemistry", "sweep_charts", 240.0, 140.0, 620.0);
                    let mut gi_base = 0usize;
                    for row in groups.chunks(cols) {
                        let row_w = if row.len() == 1 && two_col { avail_w } else { col_w };
                        ui.horizontal_top(|ui| {
                            ui.spacing_mut().item_spacing.x = gap;
                            for (offset, (xn, xu, unit, sp)) in row.iter().enumerate() {
                                let gi = gi_base + offset;
                                let members: Vec<&(usize, &CaseResult, &Curve)> = curves
                                    .iter()
                                    .filter(|(_, _, c)| {
                                        &c.x_name == xn
                                            && &c.x_unit == xu
                                            && &c.unit == unit
                                            && is_species_curve(c) == *sp
                                            && (!*sp
                                                || species_name(&c.name)
                                                    .is_some_and(|(_, s)| plotted.iter().any(|p| p == s)))
                                    })
                                    .collect();
                                if members.is_empty() {
                                    continue;
                                }
                                let ux = UnitSel::get(ui.ctx(), native(xu));
                                let uy = UnitSel::get(ui.ctx(), native(unit));
                                let key = format!("{comp}|{xn}|{unit}|{sp}");
                                let default = (
                                    members.iter().any(|m| m.2.log_x),
                                    members.iter().any(|m| m.2.log_y) || (*sp && spans_decades(&members)),
                                );
                                let (cur_lx, cur_ly) = *self.sweep_log.entry(key.clone()).or_insert(default);
                                let (mut next_lx, mut next_ly) = (cur_lx, cur_ly);
                                let card_title = if *sp {
                                    "Species".to_string()
                                } else if members.len() == 1 {
                                    members[0].2.name.clone()
                                } else if uy.shown.is_empty() {
                                    "Dimensionless".to_string()
                                } else {
                                    format!("Sweep ({})", uy.shown)
                                };
                                let unit_badge = if *sp { "mole fraction" } else { uy.shown.as_str() };
                                ui.allocate_ui(Vec2::new(row_w, sw_h + 48.0), |ui| {
                                    viewkit::chart_card(
                                        ui,
                                        &card_title,
                                        Some(unit_badge),
                                        |ui| {
                                            viewkit::chart_menu(ui, &card_title, (xn.as_str(), &ux.shown), || {
                                                members
                                                    .iter()
                                                    .map(|(_, r, c)| viewkit::ChartSeries {
                                                        name: format!("{} — {}", c.name, r.case_name),
                                                        unit: uy.shown.clone(),
                                                        pts: std::sync::Arc::new(
                                                            c.x.iter().zip(&c.y).map(|(x, y)| [ux.v(*x), uy.v(*y)]).collect(),
                                                        ),
                                                    })
                                                    .collect()
                                            });
                                            viewkit::log_chip(ui, &mut next_ly, "Y");
                                            viewkit::log_chip(ui, &mut next_lx, "X");
                                        },
                                        |ui| {
                                            let mut series: Vec<Series> = vec![];
                                            let mut peaks_m: Vec<PeakMark> = vec![];
                                            let mut names: Vec<&str> = vec![];
                                            for (ci, r, c) in members.iter().map(|m| (m.0, m.1, m.2)) {
                                                if !names.contains(&c.name.as_str()) {
                                                    names.push(&c.name);
                                                }
                                                let idx = names.iter().position(|n| *n == c.name).unwrap_or(0);
                                                let color = if *sp {
                                                    species_name(&c.name)
                                                        .and_then(|(_, s)| plotted.iter().position(|p| p == s))
                                                        .map(|i| viewkit::pal_for(i, dark))
                                                        .unwrap_or_else(|| theme::ink_muted(dark))
                                                } else if ncase > 1 {
                                                    viewkit::pal_for(ci, dark)
                                                } else {
                                                    viewkit::pal_for(idx, dark)
                                                };
                                                let pts: Vec<[f64; 2]> =
                                                    c.x.iter().zip(&c.y).map(|(x, y)| [*x, *y]).collect();
                                                series.push(Series {
                                                    label: if ncase > 1 {
                                                        format!("{} — {}", c.name, r.case_name)
                                                    } else {
                                                        c.name.clone()
                                                    },
                                                    color,
                                                    width: 2.0,
                                                    style: if ncase > 1 { (idx % 3) as u8 } else { 0 },
                                                    pts,
                                                });
                                                if !*sp {
                                                    if let Some(i) = interior_max(&c.x, &c.y) {
                                                        peaks_m.push(PeakMark {
                                                            x: c.x[i],
                                                            y: c.y[i],
                                                            color,
                                                            label: format!(
                                                                "max {} {} at {} {}",
                                                                fmt2(uy.v(c.y[i])),
                                                                uy.shown,
                                                                fmt2(ux.v(c.x[i])),
                                                                ux.shown
                                                            )
                                                            .trim_end()
                                                            .to_string(),
                                                        });
                                                    }
                                                }
                                            }
                                            let xa = Axis { name: xn.as_str(), unit: xu.as_str(), log: cur_lx, floor: 0.0 };
                                            let ya = Axis {
                                                name: if *sp { "mole fraction" } else { unit.as_str() },
                                                unit: unit.as_str(),
                                                log: cur_ly,
                                                floor: FLOOR,
                                            };
                                            line_plot(
                                                ui,
                                                &format!("chem_sw_{comp}_{gi}"),
                                                sw_h,
                                                Some((row_w - 22.0).max(160.0)),
                                                &series,
                                                &xa,
                                                &ya,
                                                &[],
                                                &peaks_m,
                                                None,
                                                None,
                                            );
                                        },
                                    );
                                });
                                self.sweep_log.insert(key, (next_lx, next_ly));
                            }
                        });
                        gi_base += row.len();
                        ui.add_space(gap);
                    }
                    viewer_layout::resize_height_handle(ui, "chemistry", "sweep_charts", sw_h, 240.0, 140.0, 620.0);
                    // equilibrium composition at one point of the sweep
                    let spc: Vec<&(usize, &CaseResult, &Curve)> =
                        curves.iter().filter(|(_, _, c)| is_species_curve(c)).collect();
                    if let Some(first) = spc.first() {
                        let c0 = first.2;
                        let n = c0.x.len();
                        if n >= 2 {
                            let ux = UnitSel::get(ui.ctx(), native(&c0.x_unit));
                            let (x_lo_n, x_hi_n) = (finite_min(&c0.x), finite_max(&c0.x));
                            let default = curves
                                .iter()
                                .find(|(_, _, c)| c.unit == "K" && c.x.len() == n)
                                .and_then(|(_, _, c)| interior_max(&c.x, &c.y))
                                .map(|i| i as f64 / (n - 1) as f64)
                                .unwrap_or(0.5);
                            let at = self.sweep_at.entry(comp.clone()).or_insert(default);
                            let mut idx = ((*at).clamp(0.0, 1.0) * (n - 1) as f64).round() as usize;
                            ui.horizontal_wrapped(|ui| {
                                ui.label(format!("{} =", c0.x_name));
                                if ui.add(egui::Slider::new(&mut *at, 0.0..=1.0).show_value(false)).changed() {
                                    idx = ((*at).clamp(0.0, 1.0) * (n - 1) as f64).round() as usize;
                                }
                                let (mut x_disp, dlo, dhi) = {
                                    let a = ux.v(x_lo_n);
                                    let b = ux.v(x_hi_n);
                                    (ux.v(c0.x[idx]), a.min(b), a.max(b))
                                };
                                let spd = ((dhi - dlo).abs() * 0.005).max(1e-6);
                                if super::numfield::bounded_sci(ui, &mut x_disp, dlo, dhi, spd)
                                    .on_hover_text(format!("Enter {} value along the sweep", c0.x_name))
                                    .changed()
                                {
                                    if let Some((best_i, _)) = c0.x.iter().enumerate().min_by(|a, b| {
                                        (ux.v(*a.1) - x_disp)
                                            .abs()
                                            .partial_cmp(&(ux.v(*b.1) - x_disp).abs())
                                            .unwrap_or(Ordering::Equal)
                                    }) {
                                        idx = best_i;
                                        *at = best_i as f64 / (n - 1) as f64;
                                    }
                                }
                                if !ux.shown.is_empty() {
                                    ui.label(&ux.shown);
                                }
                            });
                            let mut head = format!(
                                "{comp}: composition at {} = {} {}",
                                c0.x_name,
                                fmt2(ux.v(c0.x[idx])),
                                ux.shown
                            );
                            if let Some((_, _, t)) = curves.iter().find(|(_, _, c)| c.unit == "K" && c.x.len() == n) {
                                head.push_str(&format!(", {} = {} {}", t.name, fmt2(u_t.v(t.y[idx])), u_t.shown));
                            }
                            let rows: Vec<BarRow> = plotted
                                .iter()
                                .enumerate()
                                .filter_map(|(si, name)| {
                                    let c = spc.iter().find(|m| {
                                        species_name(&m.2.name).is_some_and(|(_, s)| s == name) && m.2.x.len() == n
                                    })?;
                                    let v = *c.2.y.get(idx)?;
                                    v.is_finite().then(|| BarRow {
                                        name: name.clone(),
                                        value: v,
                                        color: viewkit::pal_for(si, dark),
                                    })
                                })
                                .collect();
                            bar_block(ui, &head, &rows, self.bars_log, false);
                            viewkit::toggle_chip(ui, &mut self.bars_log, "Log bars", "Logarithmic bar lengths");
                        }
                    }
                    // metrics of the component
                    egui::ScrollArea::horizontal()
                        .id_salt(("chem_sweep_metrics_scroll", &comp))
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            let mut row_ys: Vec<f32> = Vec::new();
                            let grid_resp = egui::Grid::new(("chem_sweep_metrics", &comp)).spacing([14.0, 5.0]).show(
                                ui,
                                |ui| {
                                    let mut ridx = 0usize;
                                    for (_, r) in &cases {
                                        for (_, name, v, u) in r.metrics.iter().filter(|m| m.0 == comp) {
                                            if ridx > 0 {
                                                row_ys.push(ui.cursor().top() - 2.5);
                                            }
                                            let um = UnitSel::get(ui.ctx(), native(u));
                                            if ncase > 1 {
                                                ui.label(RichText::new(&r.case_name).weak());
                                            }
                                            ui.label(name);
                                            ui.label(format!("{} {}", fmt2(um.v(*v)), um.shown).trim_end().to_string());
                                            ui.end_row();
                                            ridx += 1;
                                        }
                                    }
                                },
                            );
                            let gr = grid_resp.response.rect;
                            for y in row_ys {
                                ui.painter().hline(gr.x_range(), y, Stroke::new(1.0, theme::border_subtle(dark)));
                            }
                        });
                });
        }
    }

    // --------------------------------------------------------------------------------- overview

    fn overview(&mut self, ui: &mut egui::Ui, results: &[CaseResult], on: &[bool]) {
        let dark = ui.visuals().dark_mode;
        let u_t = UnitSel::get(ui.ctx(), "K");
        let u_p = UnitSel::get(ui.ctx(), "bar");
        let u_s = UnitSel::get(ui.ctx(), "s");
        let cases = enabled(results, on);
        let comps = reactors(results);
        if !comps.is_empty() {
            viewkit::card(ui, "Reactors", None, |ui| {
                egui::ScrollArea::horizontal().id_salt("chem_over_scroll").auto_shrink([false, true]).show(ui, |ui| {
                    let hdr_bg = ui.painter().add(egui::Shape::Noop);
                    let mut hdr_y = (0.0f32, 0.0f32);
                    let mut row_ys: Vec<f32> = Vec::new();
                    let grid_resp = egui::Grid::new("chem_over_reactors").spacing([14.0, 5.0]).show(ui, |ui| {
                        let hdrs = [
                            "Case".to_string(),
                            "Reactor".to_string(),
                            format!("T start [{}]", u_t.shown),
                            format!("T max [{}]", u_t.shown),
                            format!("T end [{}]", u_t.shown),
                            format!("p max [{}]", u_p.shown),
                            "q max".to_string(),
                        ];
                        hdr_y.0 = ui.cursor().top() - 2.0;
                        for h in &hdrs {
                            ui.label(theme::semibold(h).size(11.5).color(theme::ink_secondary(dark)));
                        }
                        for c in Ign::ALL {
                            ui.label(theme::semibold(format!("τ {} [{}]", c.short(), u_s.shown)).size(11.5).color(theme::ink_secondary(dark)))
                                .on_hover_text(c.name());
                        }
                        ui.end_row();
                        hdr_y.1 = ui.cursor().top() - 2.0;
                        let mut ridx = 0usize;
                        for (_, r) in &cases {
                            for comp in &comps {
                                let Some(x) = rx(r, comp) else { continue };
                                if ridx > 0 {
                                    row_ys.push(ui.cursor().top() - 2.5);
                                }
                                ui.label(&r.case_name);
                                ui.label(comp);
                                let t_start =
                                    x.temp.iter().copied().find(|v| v.is_finite()).map(|v| u_t.v(v)).unwrap_or(f64::NAN);
                                let t_max = finite_max(&x.temp);
                                let t_end = x.temp.last().copied().map(|v| u_t.v(v)).unwrap_or(f64::NAN);
                                ui.label(fmt2(t_start));
                                ui.label(if t_max.is_finite() { fmt2(u_t.v(t_max)) } else { "–".into() });
                                ui.label(fmt2(t_end));
                                ui.label(x.p.as_ref().map(|(p, f)| fmt2(u_p.v(finite_max(p) * *f))).unwrap_or_else(|| "–".into()));
                                ui.label(
                                    x.hrr
                                        .as_ref()
                                        .map(|(q, u)| {
                                            let uq = UnitSel::get(ui.ctx(), native(u));
                                            format!("{} {}", fmt2(uq.v(finite_max(q))), uq.shown)
                                        })
                                        .unwrap_or_else(|| "–".into()),
                                );
                                for c in Ign::ALL {
                                    ui.label(ignition(&x, c).map(|t| fmt2(u_s.v(t))).unwrap_or_else(|| "–".into()));
                                }
                                ui.end_row();
                                ridx += 1;
                            }
                        }
                    });
                    let gr = grid_resp.response.rect;
                    let hdr_rect = Rect::from_min_max(Pos2::new(gr.left() - 4.0, hdr_y.0), Pos2::new(gr.right() + 4.0, hdr_y.1));
                    ui.painter().set(
                        hdr_bg,
                        egui::Shape::rect_filled(hdr_rect, CornerRadius::same(theme::r_sm()), theme::panel_alt_fill(dark)),
                    );
                    ui.painter().hline(hdr_rect.x_range(), hdr_y.1, Stroke::new(1.0, theme::border_default(dark)));
                    for y in row_ys {
                        ui.painter().hline(hdr_rect.x_range(), y, Stroke::new(1.0, theme::border_subtle(dark)));
                    }
                });
                ui.add_space(4.0);
                ui.label(
                    RichText::new("– : no ignition (temperature rise below 100 K) or the channel is missing")
                        .small()
                        .weak(),
                );
            });
            ui.add_space(8.0);
            // final composition of the shown reactor
            let mass = self.mass && self.mass_ok(results, on);
            let peaks = self.peaks_reactor(results, on, mass);
            let plotted = self.select(&peaks);
            let basis = if mass { "mass fraction" } else { "mole fraction" };
            let final_title = format!("{} at end of run, {basis}", self.comp);
            viewkit::card(ui, &final_title, Some("Species chosen in the selector on the left"), |ui| {
                egui::ScrollArea::horizontal().id_salt("chem_over_final_scroll").auto_shrink([false, true]).show(
                    ui,
                    |ui| {
                        let hdr_bg = ui.painter().add(egui::Shape::Noop);
                        let mut hdr_y = (0.0f32, 0.0f32);
                        let mut row_ys: Vec<f32> = Vec::new();
                        let grid_resp = egui::Grid::new("chem_over_final").spacing([14.0, 5.0]).show(ui, |ui| {
                            hdr_y.0 = ui.cursor().top() - 2.0;
                            ui.label(theme::semibold("Species").size(11.5).color(theme::ink_secondary(dark)));
                            for (_, r) in &cases {
                                ui.label(theme::semibold(&r.case_name).size(11.5).color(theme::ink_secondary(dark)));
                            }
                            ui.end_row();
                            hdr_y.1 = ui.cursor().top() - 2.0;
                            for (ridx, name) in plotted.iter().enumerate() {
                                if ridx > 0 {
                                    row_ys.push(ui.cursor().top() - 2.5);
                                }
                                ui.label(name);
                                for (_, r) in &cases {
                                    let v = rx(r, &self.comp).and_then(|x| {
                                        x.index(name).and_then(|k| x.vals(k, mass)).and_then(|v| v.last().copied())
                                    });
                                    ui.label(v.map(fmt2).unwrap_or_else(|| "–".into()));
                                }
                                ui.end_row();
                            }
                        });
                        let gr = grid_resp.response.rect;
                        let hdr_rect = Rect::from_min_max(Pos2::new(gr.left() - 4.0, hdr_y.0), Pos2::new(gr.right() + 4.0, hdr_y.1));
                        ui.painter().set(
                            hdr_bg,
                            egui::Shape::rect_filled(hdr_rect, CornerRadius::same(theme::r_sm()), theme::panel_alt_fill(dark)),
                        );
                        ui.painter().hline(hdr_rect.x_range(), hdr_y.1, Stroke::new(1.0, theme::border_default(dark)));
                        for y in row_ys {
                            ui.painter().hline(hdr_rect.x_range(), y, Stroke::new(1.0, theme::border_subtle(dark)));
                        }
                    },
                );
            });
            ui.add_space(8.0);
        }
        let mut rows: Vec<(String, String, String, f64, String)> = vec![];
        for (_, r) in &cases {
            for (c, n, v, u) in &r.metrics {
                if r.curves.iter().any(|k| is_chem_curve(r, k) && &k.comp == c) || comps.contains(c) {
                    rows.push((r.case_name.clone(), c.clone(), n.clone(), *v, u.clone()));
                }
            }
        }
        if !rows.is_empty() {
            viewkit::card(ui, "Study metrics", None, |ui| {
                egui::ScrollArea::horizontal().id_salt("chem_over_metrics_scroll").auto_shrink([false, true]).show(
                    ui,
                    |ui| {
                        let hdr_bg = ui.painter().add(egui::Shape::Noop);
                        let mut hdr_y = (0.0f32, 0.0f32);
                        let mut row_ys: Vec<f32> = Vec::new();
                        let grid_resp = egui::Grid::new("chem_over_metrics").spacing([14.0, 5.0]).show(ui, |ui| {
                            hdr_y.0 = ui.cursor().top() - 2.0;
                            if cases.len() > 1 {
                                ui.label(theme::semibold("Case").size(11.5).color(theme::ink_secondary(dark)));
                            }
                            ui.label(theme::semibold("Component").size(11.5).color(theme::ink_secondary(dark)));
                            ui.label(theme::semibold("Metric").size(11.5).color(theme::ink_secondary(dark)));
                            ui.label(theme::semibold("Value").size(11.5).color(theme::ink_secondary(dark)));
                            ui.end_row();
                            hdr_y.1 = ui.cursor().top() - 2.0;
                            for (ridx, (case, c, n, v, u)) in rows.iter().enumerate() {
                                if ridx > 0 {
                                    row_ys.push(ui.cursor().top() - 2.5);
                                }
                                let um = UnitSel::get(ui.ctx(), native(u));
                                if cases.len() > 1 {
                                    ui.label(RichText::new(case).weak());
                                }
                                ui.label(c);
                                ui.label(n);
                                ui.label(format!("{} {}", fmt2(um.v(*v)), um.shown).trim_end().to_string());
                                ui.end_row();
                            }
                        });
                        let gr = grid_resp.response.rect;
                        let hdr_rect = Rect::from_min_max(Pos2::new(gr.left() - 4.0, hdr_y.0), Pos2::new(gr.right() + 4.0, hdr_y.1));
                        ui.painter().set(
                            hdr_bg,
                            egui::Shape::rect_filled(hdr_rect, CornerRadius::same(theme::r_sm()), theme::panel_alt_fill(dark)),
                        );
                        ui.painter().hline(hdr_rect.x_range(), hdr_y.1, Stroke::new(1.0, theme::border_default(dark)));
                        for y in row_ys {
                            ui.painter().hline(hdr_rect.x_range(), y, Stroke::new(1.0, theme::border_subtle(dark)));
                        }
                    },
                );
            });
        }
    }
}

// ------------------------------------------------------------------------------------------ helpers

/// Index of the maximum of a curve when it lies strictly inside the sweep (a peak, not a monotone trend).
fn interior_max(x: &[f64], y: &[f64]) -> Option<usize> {
    let n = x.len().min(y.len());
    if n < 3 {
        return None;
    }
    let (i, v) = y[..n]
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(Ordering::Equal))?;
    let lo = finite_min(&y[..n]);
    (i > 0 && i < n - 1 && *v > lo + 1e-9 * v.abs().max(1.0)).then_some(i)
}

/// Whether the positive values of the curves span more than three decades.
fn spans_decades(members: &[&(usize, &CaseResult, &Curve)]) -> bool {
    let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
    for m in members {
        for v in m.2.y.iter().copied().filter(|v| v.is_finite() && *v > FLOOR) {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    hi > 0.0 && lo.is_finite() && hi / lo > 1e3
}

// ---------------------------------------------------------------------------------------------- pathways

/// Edges `(from, to, flux)` of a reaction-path graph that carry at least `thr` times the largest flux.
fn visible_edges(g: &PathGraph, thr: f64) -> Vec<(usize, usize, f64)> {
    let fmax = g.edges.iter().map(|e| e.flux).fold(0.0, f64::max);
    g.edges
        .iter()
        .filter(|e| e.flux > 0.0 && e.flux >= thr * fmax)
        .map(|e| (e.from as usize, e.to as usize, e.flux))
        .collect()
}

/// Layered placement of a reaction-path graph: the species run from the fuel on the left to the products on the right.
struct Placed {
    /// column of every node (nodes without an edge: 0)
    layer: Vec<usize>,
    /// nodes of every column, top to bottom
    rows: Vec<Vec<usize>>,
    /// per edge: it runs against the layering (a cycle of the net flux) or inside one column
    back: Vec<bool>,
}

/// Places the nodes `0..n` joined by `edges` (from, to, flux): the greedy cycle-breaking order of Eades, Lin and Smyth
/// (sources first, sinks last, else the node with the largest net outflow), the columns by the longest path, and the
/// order inside the columns by a few barycentre sweeps weighted by the fluxes, so the major paths run straight. Nodes
/// with a large `weight` come first in a column before the sweeps.
fn place(n: usize, edges: &[(usize, usize, f64)], weight: &[f64]) -> Placed {
    let mut alive = vec![false; n];
    for e in edges {
        alive[e.0] = true;
        alive[e.1] = true;
    }
    let mut left = alive.iter().filter(|a| **a).count();
    let (mut head, mut tail): (Vec<usize>, Vec<usize>) = (vec![], vec![]);
    while left > 0 {
        let mut moved = true;
        while moved && left > 0 {
            moved = false;
            for v in 0..n {
                if !alive[v] {
                    continue;
                }
                let out = edges.iter().any(|e| e.0 == v && e.1 != v && alive[e.1]);
                let inn = edges.iter().any(|e| e.1 == v && e.0 != v && alive[e.0]);
                if !out {
                    alive[v] = false;
                    tail.push(v);
                    left -= 1;
                    moved = true;
                } else if !inn {
                    alive[v] = false;
                    head.push(v);
                    left -= 1;
                    moved = true;
                }
            }
        }
        if left > 0 {
            let score = |v: usize| -> f64 {
                edges
                    .iter()
                    .map(|e| {
                        if e.0 == v && e.1 != v && alive[e.1] {
                            e.2
                        } else if e.1 == v && e.0 != v && alive[e.0] {
                            -e.2
                        } else {
                            0.0
                        }
                    })
                    .sum()
            };
            let best = (0..n)
                .filter(|v| alive[*v])
                .max_by(|a, b| score(*a).partial_cmp(&score(*b)).unwrap_or(Ordering::Equal));
            if let Some(v) = best {
                alive[v] = false;
                head.push(v);
                left -= 1;
            }
        }
    }
    let mut order = head;
    order.extend(tail.into_iter().rev());
    let mut pos = vec![usize::MAX; n];
    for (i, v) in order.iter().enumerate() {
        pos[*v] = i;
    }
    // columns: longest path over the edges that follow the order
    let mut layer = vec![0usize; n];
    for &v in &order {
        for e in edges {
            if e.1 == v && e.0 != v && pos[e.0] < pos[v] {
                layer[v] = layer[v].max(layer[e.0] + 1);
            }
        }
    }
    let back: Vec<bool> = edges.iter().map(|e| e.0 == e.1 || pos[e.0] > pos[e.1] || layer[e.0] == layer[e.1]).collect();
    let nl = order.iter().map(|v| layer[*v] + 1).max().unwrap_or(0);
    let mut rows: Vec<Vec<usize>> = vec![vec![]; nl];
    for &v in &order {
        rows[layer[v]].push(v);
    }
    for r in rows.iter_mut() {
        r.sort_by(|a, b| weight[*b].partial_cmp(&weight[*a]).unwrap_or(Ordering::Equal));
    }
    // barycentre sweeps, left to right and back
    for sweep in 0..8 {
        let down = sweep % 2 == 0;
        let cols: Vec<usize> = if down { (1..nl).collect() } else { (0..nl.saturating_sub(1)).rev().collect() };
        for l in cols {
            let other = if down { l - 1 } else { l + 1 };
            let idx: HashMap<usize, f64> = rows[other]
                .iter()
                .enumerate()
                .map(|(i, v)| (*v, (i as f64 + 0.5) / rows[other].len() as f64))
                .collect();
            let mut key: Vec<(usize, f64)> = rows[l]
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let (mut s, mut w) = (0.0, 0.0);
                    for e in edges {
                        let nb = if e.0 == *v {
                            e.1
                        } else if e.1 == *v {
                            e.0
                        } else {
                            continue;
                        };
                        if let Some(p) = idx.get(&nb) {
                            s += e.2 * p;
                            w += e.2;
                        }
                    }
                    (*v, if w > 0.0 { s / w } else { (i as f64 + 0.5) / rows[l].len() as f64 })
                })
                .collect();
            key.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
            rows[l] = key.into_iter().map(|k| k.0).collect();
        }
    }
    Placed { layer, rows, back }
}

/// Points of the cubic Bézier curve through the control points `p`.
fn bezier(p: [Pos2; 4], n: usize) -> Vec<Pos2> {
    (0..=n)
        .map(|i| {
            let t = i as f32 / n as f32;
            let u = 1.0 - t;
            let (a, b, c, d) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
            Pos2::new(
                a * p[0].x + b * p[1].x + c * p[2].x + d * p[3].x,
                a * p[0].y + b * p[1].y + c * p[2].y + d * p[3].y,
            )
        })
        .collect()
}

/// Draws one reaction-path graph: nodes (species) in columns from the fuel to the products, sized by the flux through
/// them and filled by their mole fraction (logarithmic), edges as curves whose width and colour follow the flux. The
/// pointer highlights a species with its edges or one edge, with the numbers in a box; clicking a species locks focus.
fn draw_graph(
    ui: &mut egui::Ui,
    g: &PathGraph,
    thr: f64,
    labels: bool,
    search: &str,
    locked: &mut Option<String>,
    cam: &mut viewkit::Cam,
) {
    let edges = visible_edges(g, thr);
    if edges.is_empty() {
        viewkit::empty_state(
            ui,
            ui_icons::PHYS_CHEMISTRY,
            "No edges above flux threshold",
            "Lower the flux threshold slider above to reveal weaker reaction pathways.",
        );
        return;
    }
    let n = g.nodes.len();
    let mut weight = vec![0.0; n];
    for e in &edges {
        weight[e.0] += e.2;
        weight[e.1] += e.2;
    }
    let wmax = weight.iter().copied().fold(0.0, f64::max).max(1e-300);
    let fmax = edges.iter().map(|e| e.2).fold(0.0, f64::max).max(1e-300);
    let pl = place(n, &edges, &weight);
    let nl = pl.rows.len().max(1);
    let kmax = pl.rows.iter().map(|r| r.len()).max().unwrap_or(1);
    let (w, h) = ((ui.available_width() - 8.0).max(240.0), (kmax as f32 * 44.0 + 70.0).clamp(340.0, 780.0));
    let (lay_w, lay_h) = ((nl as f32 * 135.0).max(w), (kmax as f32 * 44.0 + 70.0).max(340.0));
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::click_and_drag());
    cam.handle(ui, &resp, [0.0, 0.0], [lay_w, lay_h], 0.0);
    let (zoom, pan, origin) = (cam.zoom, cam.pan, rect.min);
    let to = |p: Pos2| origin + pan + p.to_vec2() * zoom;
    let zs = zoom.sqrt();
    let painter = ui.painter_at(rect);
    let dark = ui.visuals().dark_mode;
    let (bg, tc, outline) = viewkit::theme(dark);
    painter.rect_filled(rect, CornerRadius::same(4), bg);
    // node rectangles in screen coordinates via `cam`
    let sq = |v: usize| (weight[v] / wmax).sqrt() as f32;
    let node_font = |s: f32| FontId::proportional(((11.5 + 3.5 * s) * zs).max(theme::FONT_MIN));
    let mut rects: Vec<Option<Rect>> = vec![None; n];
    let col_w = (lay_w - 40.0) / nl as f32;
    for (l, row) in pl.rows.iter().enumerate() {
        let x = 20.0 + (l as f32 + 0.5) * col_w;
        for (i, v) in row.iter().enumerate() {
            let y = 28.0 + (i as f32 + 0.5) * (lay_h - 56.0) / row.len() as f32;
            let s = sq(*v);
            let gl = painter.layout_no_wrap(g.nodes[*v].name.clone(), node_font(s), tc);
            rects[*v] = Some(Rect::from_center_size(
                to(Pos2::new(x, y)),
                gl.size() + Vec2::new(14.0, 8.0 + 6.0 * s) * zs.max(0.85),
            ));
        }
    }
    // the geometry of every edge
    let mut curves: Vec<Vec<Pos2>> = Vec::with_capacity(edges.len());
    for (j, e) in edges.iter().enumerate() {
        let (Some(ra), Some(rb)) = (rects[e.0], rects[e.1]) else {
            curves.push(vec![]);
            continue;
        };
        let pts = if !pl.back[j] {
            let (a, b) = (ra.right_center(), rb.left_center());
            let dx = ((b.x - a.x) * 0.5).max(24.0 * zoom);
            bezier([a, a + Vec2::new(dx, 0.0), b - Vec2::new(dx, 0.0), b], 24)
        } else if pl.layer[e.0] == pl.layer[e.1] {
            // inside one column: an arc on the right
            let (a, b) = (ra.right_center(), rb.right_center());
            let out = (36.0 + 8.0 * (j % 3) as f32) * zoom;
            bezier([a, a + Vec2::new(out, 0.0), b + Vec2::new(out, 0.0), b], 24)
        } else {
            // against the flow of the layout: an arc over (even) or under (odd) the nodes
            let up = j % 2 == 0;
            let (a, b) = if up { (ra.center_top(), rb.center_top()) } else { (ra.center_bottom(), rb.center_bottom()) };
            let lift = (if up { -1.0 } else { 1.0 }) * (30.0 * zoom + 0.12 * (a.x - b.x).abs());
            bezier([a, a + Vec2::new(0.0, lift), b + Vec2::new(0.0, lift), b], 24)
        };
        curves.push(pts);
    }
    // what the pointer is on, plus click-to-lock node neighborhood
    let ptr = resp.hover_pos();
    let hover_node = ptr.and_then(|p| (0..n).find(|v| rects[*v].is_some_and(|r| r.expand(2.0).contains(p))));
    if resp.clicked() {
        if let Some(v) = hover_node {
            let nm = g.nodes[v].name.clone();
            if locked.as_deref() == Some(nm.as_str()) {
                *locked = None;
            } else {
                *locked = Some(nm);
            }
        } else {
            *locked = None;
        }
    }
    let locked_node = locked.as_deref().and_then(|nm| (0..n).find(|v| g.nodes[*v].name == nm && rects[*v].is_some()));
    let hover_edge = if hover_node.is_some() {
        None
    } else {
        ptr.and_then(|p| {
            (0..edges.len())
                .map(|j| (j, viewkit::poly_dist(p, &curves[j])))
                .filter(|(j, d)| *d < 4.0 + 3.5 * (edges[*j].2 / fmax).sqrt() as f32)
                .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal))
                .map(|x| x.0)
        })
    };
    let active_node = hover_node.or(locked_node);
    let focus = active_node.is_some() || hover_edge.is_some();
    let lit = |j: usize| -> bool {
        let e = &edges[j];
        !focus || hover_edge == Some(j) || active_node.is_some_and(|v| e.0 == v || e.1 == v)
    };
    let cool_base = viewkit::pal_for(0, dark);
    let hot_base = viewkit::pal_for(6, dark);
    let cool =
        Color32::from_rgba_unmultiplied(cool_base.r(), cool_base.g(), cool_base.b(), if dark { 165 } else { 185 });
    let hot = Color32::from_rgba_unmultiplied(hot_base.r(), hot_base.g(), hot_base.b(), 240);
    // edges, the weakest first so the major paths lie on top
    for j in (0..edges.len()).rev() {
        let pts = &curves[j];
        if pts.len() < 2 {
            continue;
        }
        let f = (edges[j].2 / fmax) as f32;
        let wd = (1.0 + 7.0 * f.sqrt()) * zs;
        let mut col = viewkit::mix(cool, hot, f.powf(0.4));
        if !lit(j) {
            col = col.gamma_multiply(0.22);
        }
        painter.add(egui::Shape::line(pts.clone(), Stroke::new(wd, col)));
        let tip_pt = pts[pts.len() - 1];
        let u = (tip_pt - pts[pts.len() - 3]).normalized();
        let hd = 7.0 * zs + 1.3 * wd;
        painter.add(egui::Shape::convex_polygon(
            vec![tip_pt, tip_pt - u * hd + viewkit::rot(u) * hd * 0.45, tip_pt - u * hd - viewkit::rot(u) * hd * 0.45],
            col,
            Stroke::NONE,
        ));
    }
    // flux labels of the strong edges and of the hovered one
    if labels {
        let edge_font = FontId::proportional((10.5 * zs).max(10.5));
        for j in 0..edges.len() {
            if !(edges[j].2 >= 0.3 * fmax || hover_edge == Some(j)) || !lit(j) || curves[j].len() < 3 {
                continue;
            }
            let mid = curves[j][curves[j].len() / 2];
            let gl = painter.layout_no_wrap(fmt2(edges[j].2), edge_font.clone(), tc);
            let r = Rect::from_center_size(mid, gl.size() + Vec2::new(6.0, 2.0));
            painter.rect_filled(r, CornerRadius::same(3), theme::scrim_fill(dark));
            painter.galley(r.min + Vec2::new(3.0, 1.0), gl, tc);
        }
    }
    // nodes
    let base = theme::panel_alt_fill(dark);
    let accent = theme::accent(dark);
    let q = search.trim().to_lowercase();
    for v in 0..n {
        let Some(r) = rects[v] else { continue };
        let s = sq(v);
        let tx = ((g.nodes[v].x.max(1e-12).log10() + 8.0) / 8.0).clamp(0.0, 1.0) as f32;
        let near = !focus
            || active_node == Some(v)
            || hover_edge.is_some_and(|j| edges[j].0 == v || edges[j].1 == v)
            || (active_node.is_some()
                && edges
                    .iter()
                    .any(|e| (e.0 == v && active_node == Some(e.1)) || (e.1 == v && active_node == Some(e.0))));
        let mut fill = viewkit::mix(base, accent, 0.7 * tx);
        let marked = (!q.is_empty() && g.nodes[v].name.to_lowercase().contains(&q)) || locked_node == Some(v);
        let mut border = if marked { theme::iface_active(dark) } else { outline };
        let mut text = theme::contrast_ink(fill);
        if !near {
            fill = fill.gamma_multiply(0.35);
            border = border.gamma_multiply(0.35);
            text = tc.gamma_multiply(0.45);
        }
        painter.rect_filled(r, CornerRadius::same(6), fill);
        painter.rect_stroke(
            r,
            CornerRadius::same(6),
            Stroke::new(1.0 + 1.5 * s + if marked { 1.8 } else { 0.0 }, border),
            StrokeKind::Inside,
        );
        let gl = painter.layout_no_wrap(g.nodes[v].name.clone(), node_font(s), text);
        painter.galley(r.center() - gl.size() * 0.5, gl, text);
    }
    // Mini colorbar legend decoding node log-mole-fraction & edge flux
    {
        let leg_w = 212.0_f32.min((rect.width() - 16.0).max(130.0));
        let leg_h = 48.0_f32;
        let leg =
            Rect::from_min_size(Pos2::new(rect.left() + 8.0, rect.bottom() - leg_h - 8.0), Vec2::new(leg_w, leg_h));
        painter.rect_filled(leg, CornerRadius::same(theme::R_SM), theme::scrim_fill(dark));
        painter.rect_stroke(
            leg,
            CornerRadius::same(theme::R_SM),
            Stroke::new(1.0, theme::popover_stroke(dark)),
            StrokeKind::Inside,
        );
        let lf = FontId::proportional(theme::FONT_MIN);
        let bar_x0 = leg.left() + 70.0;
        let bar_w = (leg.right() - 8.0 - bar_x0).max(48.0);
        let y1 = leg.top() + 13.0;
        painter.text(Pos2::new(leg.left() + 6.0, y1), Align2::LEFT_CENTER, "Node X:", lf.clone(), tc);
        for s in 0..16 {
            let t0 = s as f32 / 16.0;
            let t1 = (s + 1) as f32 / 16.0;
            let c = viewkit::mix(base, accent, 0.7 * (0.5 * (t0 + t1)));
            painter.rect_filled(
                Rect::from_min_max(Pos2::new(bar_x0 + t0 * bar_w, y1 - 6.0), Pos2::new(bar_x0 + t1 * bar_w, y1 + 6.0)),
                0.0,
                c,
            );
        }
        painter.text(Pos2::new(bar_x0 + 3.0, y1), Align2::LEFT_CENTER, "1e-8", lf.clone(), theme::contrast_ink(base));
        painter.text(
            Pos2::new(bar_x0 + bar_w - 3.0, y1),
            Align2::RIGHT_CENTER,
            "1",
            lf.clone(),
            theme::contrast_ink(viewkit::mix(base, accent, 0.7)),
        );
        let y2 = leg.top() + 34.0;
        painter.text(Pos2::new(leg.left() + 6.0, y2), Align2::LEFT_CENTER, "Edge flux:", lf.clone(), tc);
        for s in 0..16 {
            let t0 = s as f32 / 16.0;
            let t1 = (s + 1) as f32 / 16.0;
            let c = viewkit::mix(cool, hot, (0.5 * (t0 + t1)).powf(0.4));
            painter.rect_filled(
                Rect::from_min_max(Pos2::new(bar_x0 + t0 * bar_w, y2 - 6.0), Pos2::new(bar_x0 + t1 * bar_w, y2 + 6.0)),
                0.0,
                c,
            );
        }
        painter.text(
            Pos2::new(bar_x0 + 3.0, y2),
            Align2::LEFT_CENTER,
            "low",
            lf.clone(),
            theme::contrast_ink(cool_base),
        );
        painter.text(
            Pos2::new(bar_x0 + bar_w - 3.0, y2),
            Align2::RIGHT_CENTER,
            "max",
            lf,
            theme::contrast_ink(hot_base),
        );
    }
    // numbers of the species or the edge under the pointer
    if let (Some(p), true) = (ptr, resp.hovered()) {
        let text = if let Some(v) = hover_node {
            let nd = &g.nodes[v];
            let out: f64 = edges.iter().filter(|e| e.0 == v).map(|e| e.2).sum();
            let inn: f64 = edges.iter().filter(|e| e.1 == v).map(|e| e.2).sum();
            let lock_hint = if locked_node == Some(v) {
                "\n(locked — click to unlock)"
            } else {
                "\n(click node to lock neighborhood)"
            };
            Some(format!(
                "{}\nmole fraction {}\n{} atoms of {} per molecule\nflux out {}, in {} kmol/(m³·s)\nnet {} (formed when positive){lock_hint}",
                nd.name,
                fmt2(nd.x),
                fmt2(nd.atoms),
                g.element,
                fmt2(out),
                fmt2(inn),
                fmt2(inn - out)
            ))
        } else {
            hover_edge.map(|j| {
                let e = &edges[j];
                let out: f64 = edges.iter().filter(|x| x.0 == e.0).map(|x| x.2).sum();
                format!(
                    "{} → {}\nflux {} kmol/(m³·s)\n{} % of the largest flux\n{} % of the flux out of {}",
                    g.nodes[e.0].name,
                    g.nodes[e.1].name,
                    fmt2(e.2),
                    fmt2(100.0 * e.2 / fmax),
                    fmt2(100.0 * e.2 / out.max(1e-300)),
                    g.nodes[e.0].name
                )
            })
        };
        if let Some(t) = text {
            viewkit::tip(&painter, rect, p, &t, dark);
        }
    }
    ui.label(
        RichText::new(format!(
            "{} of {} edges shown; click a species node to lock its neighborhood, drag to pan, scroll to zoom, double-click to fit",
            edges.len(),
            g.n_edges_total.max(g.edges.len())
        ))
        .small()
        .weak(),
    );
    // the largest fluxes as a list
    ui.add_space(4.0);
    ui.label(RichText::new("largest fluxes").strong());
    for e in edges.iter().take(8) {
        ui.label(format!(
            "{} → {}: {} kmol/(m³·s), {} % of the largest",
            g.nodes[e.0].name,
            g.nodes[e.1].name,
            fmt2(e.2),
            fmt2(100.0 * e.2 / fmax)
        ));
    }
}

impl ChemView {
    /// Reaction-path diagrams of the shown reactor: element and instant selectors, flux threshold, the graph.
    fn pathways(&mut self, ui: &mut egui::Ui, results: &[CaseResult], on: &[bool]) {
        let u_t = UnitSel::get(ui.ctx(), "K");
        let u_p = UnitSel::get(ui.ctx(), "bar");
        let enabled_cases = enabled(results, on);
        let mut path_comps: Vec<String> = vec![];
        for (_, r) in &enabled_cases {
            for g in &r.pathways {
                if !path_comps.contains(&g.comp) {
                    path_comps.push(g.comp.clone());
                }
            }
        }
        let comp = if !self.comp.is_empty() && path_comps.contains(&self.comp) {
            self.comp.clone()
        } else {
            path_comps.first().cloned().unwrap_or_default()
        };
        let cases: Vec<(usize, &CaseResult)> =
            enabled_cases.into_iter().filter(|(_, r)| r.pathways.iter().any(|g| g.comp == comp)).collect();
        if cases.is_empty() {
            viewkit::empty_state(
                ui,
                ui_icons::PHYS_CHEMISTRY,
                "No reaction-path diagrams",
                "Reaction-path diagrams are computed for Cantera Reactor Time History studies at ignition, peak heat release and end of run.",
            );
            return;
        }
        if !cases.iter().any(|(i, _)| *i == self.path_case) {
            self.path_case = cases[0].0;
        }
        let r = cases.iter().find(|(i, _)| *i == self.path_case).map(|c| c.1).unwrap_or(cases[0].1);
        let graphs: Vec<&PathGraph> = r.pathways.iter().filter(|g| g.comp == comp).collect();
        let mut elements: Vec<&str> = vec![];
        for g in &graphs {
            if !elements.contains(&g.element.as_str()) {
                elements.push(g.element.as_str());
            }
        }
        if !elements.contains(&self.path_el.as_str()) {
            self.path_el = elements.first().map(|e| e.to_string()).unwrap_or_default();
        }
        let mut snaps: Vec<&PathGraph> = graphs.iter().copied().filter(|g| g.element == self.path_el).collect();
        snaps.sort_by(|a, b| a.time.partial_cmp(&b.time).unwrap_or(Ordering::Equal));
        if snaps.is_empty() {
            viewkit::empty_state(
                ui,
                ui_icons::PHYS_CHEMISTRY,
                "No flux for selected element",
                "Select another element above to inspect its reaction pathways.",
            );
            return;
        }
        // the instant: the nearest to the last choice, first the ignition
        let cur = match self.path_t {
            Some(t) => (0..snaps.len())
                .min_by(|a, b| {
                    (snaps[*a].time - t).abs().partial_cmp(&(snaps[*b].time - t).abs()).unwrap_or(Ordering::Equal)
                })
                .unwrap_or(0),
            None => snaps.iter().position(|g| g.label.contains("ignition")).unwrap_or(snaps.len() - 1),
        };
        let g = snaps[cur];
        let path_title = format!("{comp} — {} element pathways", g.element);
        let path_sub = format!(
            "{} · t = {} · T = {} {} · p = {} {}",
            g.label,
            viewkit::fmt_time(g.time),
            fmt2(u_t.v(g.temperature)),
            u_t.shown,
            fmt2(u_p.v(g.pressure * 1e-5)),
            u_p.shown,
        );
        let mut do_fit = false;
        let mut do_unlock = false;
        let mut hdr_labels = self.path_labels;
        let locked_lbl = self.path_locked.clone();
        let cur_labels = self.path_labels;
        viewkit::viz_card(
            ui,
            &path_title,
            Some(&path_sub),
            |ui| {
                if viewkit::fit_button(ui).on_hover_text("Fit the reaction-path graph to the view").clicked() {
                    do_fit = true;
                }
                if let Some(ref locked_nm) = locked_lbl
                    && ui.small_button(format!("Unlock {locked_nm}")).clicked()
                {
                    do_unlock = true;
                }
                ui.checkbox(&mut hdr_labels, "Flux labels")
                    .on_hover_text("Print the flux on the strong edges (kmol of atoms per m³ and s)");
            },
            |ui| {
                if path_comps.len() > 1 && reactors(results).is_empty() {
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Reactor");
                        egui::ComboBox::from_id_salt("chem_path_comp")
                            .selected_text(comp.clone())
                            .show_ui(ui, |ui| {
                                for c in &path_comps {
                                    ui.selectable_value(&mut self.comp, c.clone(), c);
                                }
                            });
                    });
                }
                if cases.len() > 1 {
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Case");
                        egui::ComboBox::from_id_salt("chem_path_case")
                            .selected_text(r.case_name.clone())
                            .show_ui(ui, |ui| {
                                for (i, c) in &cases {
                                    ui.selectable_value(&mut self.path_case, *i, c.case_name.clone());
                                }
                            });
                    });
                }
                ui.horizontal_wrapped(|ui| {
                    ui.label("Element");
                    for e in &elements {
                        if ui.selectable_label(self.path_el == *e, *e).clicked() {
                            self.path_el = e.to_string();
                        }
                    }
                    ui.separator();
                    ui.label("Instant");
                    for (i, snap) in snaps.iter().enumerate() {
                        if ui
                            .selectable_label(i == cur, format!("{} (t = {})", snap.label, viewkit::fmt_time(snap.time)))
                            .clicked()
                        {
                            self.path_t = Some(snap.time);
                        }
                    }
                    ui.separator();
                    ui.label("Flux threshold");
                    ui.spacing_mut().slider_width = 96.0;
                    ui.add(egui::Slider::new(&mut self.path_thr, 0.001..=0.5).logarithmic(true).show_value(false))
                        .on_hover_text("Edges below this fraction of the largest flux are hidden");
                    ui.label(RichText::new(format!("{} of max", fmt2(self.path_thr))).small().weak());
                });
                ui.add_space(6.0);
                draw_graph(
                    ui,
                    g,
                    self.path_thr,
                    cur_labels,
                    &self.search,
                    &mut self.path_locked,
                    &mut self.path_cam,
                );
            },
        );
        self.path_labels = hdr_labels;
        if do_fit {
            self.path_cam.fitted = false;
            ui.ctx().request_repaint();
        }
        if do_unlock {
            self.path_locked = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use omp::chem::{PathEdge, PathNode};

    #[test]
    fn chain_runs_left_to_right() {
        // A → B → C and a weaker B → D
        let edges = [(0, 1, 1.0), (1, 2, 0.8), (1, 3, 0.2)];
        let weight = [1.0, 2.0, 0.8, 0.2];
        let p = place(4, &edges, &weight);
        assert_eq!(p.layer, vec![0, 1, 2, 2]);
        assert!(p.back.iter().all(|b| !b));
        assert_eq!(p.rows.len(), 3);
        // the stronger branch comes first in its column
        assert_eq!(p.rows[2], vec![2, 3]);
    }

    #[test]
    fn a_cycle_is_broken_by_its_weaker_edge() {
        // A ⇄ B with a net flux A → B and a weaker B → A in a cycle through C
        let edges = [(0, 1, 1.0), (1, 2, 0.5), (2, 0, 0.1)];
        let p = place(3, &edges, &[1.1, 1.5, 0.6]);
        assert!(p.layer[0] < p.layer[1] && p.layer[1] < p.layer[2]);
        assert_eq!(p.back, vec![false, false, true]);
    }

    #[test]
    fn threshold_keeps_the_largest_edges() {
        let g = PathGraph {
            nodes: vec![PathNode::default(); 3],
            edges: vec![PathEdge { from: 0, to: 1, flux: 1.0 }, PathEdge { from: 1, to: 2, flux: 0.01 }],
            ..Default::default()
        };
        assert_eq!(visible_edges(&g, 0.05).len(), 1);
        assert_eq!(visible_edges(&g, 0.001).len(), 2);
    }
}

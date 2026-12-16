//! Thermal view: the heat transfer network and its coolant loops on the model-map layout.
//! Thermal masses, connection lines and pipes are colored by temperature (one scale for the whole
//! run); coolant flows are pipes (or a pump with a spinning impeller) with dots moving along them at
//! a speed that follows the flow rate and carrying the temperature of the fluid; conduction,
//! convection and radiation paths carry orange arrows for the heat flow (width ∝ √|Q|); heat sources
//! and electrical components with a heat interface show their dissipation as a glow. Below: the
//! temperature profile around the coolant ring at the shown frame (with the peak over the run) and
//! the checked quantities. The tree lists every part as a collapsible node with its quantities
//! (temperatures, heat flow, flow rate, power, node temperatures at its pins, ...) nested under it
//! (opened for the selected part or one with quantities checked). Transient runs plot them as traces
//! (one plot per unit); static (steady-state) runs show the schematic at the initial or steady state with a
//! value table and bars, and the base state of modal / frequency studies the same. Hovering a graph or a
//! part lists the values at the pointer.

use super::icons::{self, ui as ui_icons, views};
use super::theme as app_theme;
use super::viewkit::{
    self, Cam, ColorScaleCfg, QSel, Qty, StatRow, Trace, UnitSel, along, arrow, fmt_unit, fmt2, mix, poly_dist,
    poly_len, rot, theme, tip,
};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind, Vec2,
};
use egui_plot::{Line, LineStyle, PlotPoints, Points};
use omp::run::{CaseResult, Curve, CurveDomain};
use omp::thermviz::{ThermGeo, ThermLayout, ThermViz};
use std::f32::consts::TAU;

const K0: f32 = 273.15;
const DOT_GAP: f32 = 15.0;
const HEAT_CHS: &[&str] = &["heat flow", "heat absorbed", "heat rejected", "back-conduction heat flow"];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ThermTab {
    #[default]
    Schematic,
    Cycle,
}

struct Cache {
    key: (usize, usize, usize, usize, usize),
    /// temperature scale [°C]
    lo: f32,
    hi: f32,
    /// largest coolant flow rate [L/min], heat flow [W] and dissipation [W]
    q_max: f32,
    h_max: f32,
    p_max: f32,
    /// per thermal node: peak temperature over the run [°C]
    peak: Vec<f32>,
}

pub struct ThermView {
    qs: QSel,
    pub flows: bool,
    pub heat: bool,
    pub labels: bool,
    pub values: bool,
    pub panel: bool,
    pub sel: Option<usize>,
    pub tab: ThermTab,
    ring_idx: usize,
    cycle_idx: usize,
    scale: ColorScaleCfg,
    cam: Cam,
    cache: Option<Cache>,
    /// moving dots of every component: phase [gaps]
    phase: Vec<f32>,
}

impl Default for ThermView {
    fn default() -> Self {
        ThermView {
            qs: QSel::default(),
            flows: true,
            heat: true,
            labels: true,
            values: true,
            panel: true,
            sel: None,
            tab: ThermTab::Schematic,
            ring_idx: 0,
            cycle_idx: 0,
            scale: ColorScaleCfg { global_range: true, ..ColorScaleCfg::default() },
            cam: Cam::default(),
            cache: None,
            phase: vec![],
        }
    }
}

fn has_refrig_curves(r: &CaseResult) -> bool {
    r.curves.iter().any(|c| c.domain == CurveDomain::Refrig)
}

fn has_refrig(r: &CaseResult) -> bool {
    has_refrig_curves(r) || r.therm.as_ref().is_some_and(|t| t.layout.comps.iter().any(|g| g.role.starts_with("ref_")))
}

fn all_rings(l: &ThermLayout) -> Vec<&[usize]> {
    if !l.rings.is_empty() {
        l.rings.iter().map(|v| v.as_slice()).collect()
    } else if !l.ring.is_empty() {
        vec![l.ring.as_slice()]
    } else {
        vec![]
    }
}

pub fn has_data(r: &CaseResult) -> bool {
    r.therm.as_ref().is_some_and(|t| !t.layout.comps.is_empty() && !t.temp.is_empty()) || has_refrig_curves(r)
}

pub fn times(r: &CaseResult) -> Vec<f64> {
    r.time.clone()
}

/// Whether the case has a coolant ring (the Thermal view then opens by default).
pub fn has_loop(r: &CaseResult) -> bool {
    r.therm.as_ref().is_some_and(|t| !t.layout.rings.is_empty() || !t.layout.ring.is_empty())
}

fn ch(r: &CaseResult, g: &ThermGeo, name: &str, k: usize) -> Option<f32> {
    let i = g.ch.iter().find(|x| x.0 == name)?.1;
    r.data.get(i).and_then(|d| d.get(k)).map(|v| *v as f32).filter(|v| v.is_finite())
}

fn ch_max(r: &CaseResult, g: &ThermGeo, name: &str) -> f32 {
    let Some(i) = g.ch.iter().find(|x| x.0 == name).map(|x| x.1) else { return 0.0 };
    r.data
        .get(i)
        .map(|d| d.iter().fold(0.0f64, |m, v| if v.is_finite() { m.max(v.abs()) } else { m }) as f32)
        .unwrap_or(0.0)
}

fn ch_temp_c(r: &CaseResult, g: &ThermGeo, name: &str, k: usize) -> Option<f32> {
    let i = g.ch.iter().find(|x| x.0 == name)?.1;
    let v = r.data.get(i)?.get(k).copied()? as f32;
    if !v.is_finite() {
        return None;
    }
    let unit = r.channels.get(i).map(|c| c.unit.as_str()).unwrap_or("");
    Some(if unit.contains("°C") { v } else { v - K0 })
}

fn comp_heat(r: &CaseResult, g: &ThermGeo, k: usize) -> Option<f32> {
    HEAT_CHS.iter().find_map(|n| ch(r, g, n, k))
}

fn comp_heat_max(r: &CaseResult, g: &ThermGeo) -> f32 {
    HEAT_CHS.iter().map(|n| ch_max(r, g, n)).fold(0.0, f32::max)
}

/// Temperature of a thermal node at a frame [°C].
fn net_c(tv: &ThermViz, k: usize, net: Option<usize>) -> Option<f32> {
    net.and_then(|n| tv.temp.get(k).and_then(|r| r.get(n))).map(|t| t - K0)
}

/// Temperature at a pin [°C]: its node, or via `thermviz::pin_temp_channel` for open/fluid/refrigerant pins.
fn pin_c(r: &CaseResult, tv: &ThermViz, g: &ThermGeo, pin: &str, k: usize) -> Option<f32> {
    let p = g.pins.iter().find(|p| p.name == pin)?;
    net_c(tv, k, p.net).or_else(|| {
        let name = omp::thermviz::pin_temp_channel(&g.kind, pin)?;
        ch_temp_c(r, g, name, k)
    })
}

/// Temperature colormap on 0..1: blue → cyan → green → amber → red.
fn cm(t: f32) -> Color32 {
    const S: [(f32, [u8; 3]); 5] = [
        (0.0, [66, 105, 232]),
        (0.25, [46, 188, 226]),
        (0.5, [116, 208, 108]),
        (0.75, [250, 198, 66]),
        (1.0, [234, 64, 52]),
    ];
    let t = t.clamp(0.0, 1.0);
    for w in S.windows(2) {
        if t <= w[1].0 {
            let u = (t - w[0].0) / (w[1].0 - w[0].0);
            return mix(
                Color32::from_rgb(w[0].1[0], w[0].1[1], w[0].1[2]),
                Color32::from_rgb(w[1].1[0], w[1].1[1], w[1].1[2]),
                u,
            );
        }
    }
    Color32::from_rgb(234, 64, 52)
}

fn ink(bg: Color32) -> Color32 {
    app_theme::contrast_ink(bg)
}

fn heat_arrow_col(dark: bool) -> Color32 {
    app_theme::domain_color(omp::library::Domain::Heat, dark)
}

impl ThermView {
    pub fn refit(&mut self) {
        self.cam.fitted = false;
        self.sel = None;
        self.cache = None;
        self.ring_idx = 0;
        self.cycle_idx = 0;
        self.qs.reset();
    }

    pub fn refit_view(&mut self) {
        self.cam.fitted = false;
    }

    fn ensure_cache(&mut self, case: usize, r: &CaseResult, tv: &ThermViz) {
        let l = &tv.layout;
        let key = (case, tv.temp.len(), l.comps.len(), tv.temp.as_ptr() as usize, l.comps.as_ptr() as usize);
        if self.cache.as_ref().map(|c| c.key) == Some(key) {
            return;
        }
        let nn = l.nets.len();
        let mut peak = vec![f32::NEG_INFINITY; nn];
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        // only nodes that a pin sits on set the scale (an open fluid pin has no node)
        let mut used = vec![false; nn];
        for g in &l.comps {
            for p in &g.pins {
                if let Some(n) = p.net.filter(|n| *n < nn) {
                    used[n] = true;
                }
            }
        }
        for row in &tv.temp {
            for (n, t) in row.iter().enumerate() {
                if !used.get(n).copied().unwrap_or(false) {
                    continue;
                }
                let c = t - K0;
                lo = lo.min(c);
                hi = hi.max(c);
                if n < nn {
                    peak[n] = peak[n].max(c);
                }
            }
        }
        if !lo.is_finite() || !hi.is_finite() {
            (lo, hi) = (20.0, 60.0);
        }
        // round the scale to whole degrees, at least 5 K wide
        let (mut lo, mut hi) = (lo.floor(), hi.ceil());
        if hi - lo < 5.0 {
            hi = lo + 5.0;
        }
        lo = lo.min(hi - 5.0);
        let q_max = l
            .comps
            .iter()
            .filter(|g| matches!(g.kind.as_str(), "th_flow" | "th_pump"))
            .map(|g| ch_max(r, g, "flow rate"))
            .fold(0.0, f32::max);
        let h_max = l
            .comps
            .iter()
            .filter(|g| {
                matches!(
                    g.role.as_str(),
                    "conduction"
                        | "convection"
                        | "radiation"
                        | "heat_pipe"
                        | "peltier"
                        | "ref_cond"
                        | "ref_evap"
                        | "ref_ihx"
                )
            })
            .map(|g| comp_heat_max(r, g))
            .fold(0.0, f32::max)
            .max(1e-9);
        let p_max = l
            .comps
            .iter()
            .map(|g| match g.role.as_str() {
                "device" => ch_max(r, g, "power"),
                "ref_comp" => ch_max(r, g, "shaft power"),
                _ => comp_heat_max(r, g),
            })
            .fold(0.0, f32::max)
            .max(1e-9);
        if self.sel.is_none() {
            // pick an active coolant loop first, otherwise the hottest component
            let rings = all_rings(l);
            let active_ring = rings
                .iter()
                .position(|ring| ring.iter().any(|c| ch_max(r, &l.comps[*c], "flow rate") > 1e-9))
                .or((!rings.is_empty()).then_some(0));
            if let Some(ri) = active_ring {
                self.ring_idx = ri;
                self.sel = rings[ri].first().copied();
            } else {
                let comp_peak = |g: &ThermGeo| -> f32 {
                    let pin_p = g
                        .pins
                        .iter()
                        .filter_map(|p| p.net.and_then(|n| peak.get(n).copied()))
                        .fold(f32::NEG_INFINITY, f32::max);
                    if pin_p.is_finite() {
                        return pin_p;
                    }
                    [
                        "temperature (°C)",
                        "temperature",
                        "hot node temperature",
                        "evaporator temperature",
                        "discharge temperature",
                    ]
                    .iter()
                    .filter_map(|n| g.ch.iter().find(|x| x.0 == *n))
                    .filter_map(|(_, idx)| {
                        let off = if r.channels.get(*idx).is_some_and(|c| c.unit.contains("°C")) { 0.0 } else { -K0 };
                        r.data.get(*idx).map(|d| {
                            d.iter().filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, |m, v| m.max(*v as f32 + off))
                        })
                    })
                    .fold(f32::NEG_INFINITY, f32::max)
                };
                self.sel = (0..l.comps.len())
                    .max_by(|a, b| {
                        comp_peak(&l.comps[*a])
                            .partial_cmp(&comp_peak(&l.comps[*b]))
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .or((!l.comps.is_empty()).then_some(0));
            }
        }
        self.cache = Some(Cache { key, lo, hi, q_max, h_max, p_max, peak });
        if self.phase.len() != l.comps.len() {
            self.phase = vec![0.0; l.comps.len()];
        }
    }

    pub fn tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        let has_therm = r.therm.as_ref().is_some_and(|t| !t.layout.comps.is_empty() && !t.temp.is_empty());
        let refrig = has_refrig(r);
        if refrig && (!has_therm || self.tab == ThermTab::Cycle) {
            let loops = refrig_loop_names(r);
            if !loops.is_empty() {
                ui.label(RichText::new("Refrigerant loops").strong());
                if self.cycle_idx >= loops.len() {
                    self.cycle_idx = 0;
                }
                for (i, nm) in loops.iter().enumerate() {
                    if ui.selectable_label(self.cycle_idx == i, nm).clicked() {
                        self.cycle_idx = i;
                    }
                }
                ui.separator();
            }
            if !has_therm {
                ui.label(RichText::new("p–h and T–s thermodynamic cycle diagrams with saturation domes, cycle state points, and loop KPIs.").small().weak());
                return;
            }
        }
        let Some(tv) = &r.therm else { return };
        if !refrig || self.tab == ThermTab::Schematic {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Display").strong());
                icons::tool_button(
                    ui,
                    ui_icons::HELP,
                    14.0,
                    "Colors show temperature (click the colorbar to change colormap, per-frame/run-wide range, manual bounds or log scale).\nDots move along coolant pipes in the flow direction; arrows show heat flow (width ∝ √|Q|).\nClick a component and tick quantities to plot; drag to pan, scroll to zoom.",
                );
            });
            ui.checkbox(&mut self.flows, "coolant flow animation").on_hover_text(
                "Dots moving along the pipes at a speed that follows the flow rate; pump impellers spin",
            );
            ui.checkbox(&mut self.heat, "heat flow arrows")
                .on_hover_text("Arrows on heat transfer paths, width ∝ √|Q|");
            ui.checkbox(&mut self.labels, "labels");
            ui.checkbox(&mut self.values, "values")
                .on_hover_text("Temperature, flow rate and heat flow next to the parts");
            ui.checkbox(&mut self.panel, "graphs")
                .on_hover_text("Temperature profile around the coolant ring and the plots of the checked quantities");
            ui.separator();
        }
        let l = &tv.layout;
        let rings = all_rings(l);
        if !rings.is_empty() {
            for (ri, ring) in rings.iter().enumerate() {
                let title =
                    if rings.len() == 1 { "Coolant path".to_string() } else { format!("Coolant loop {}", ri + 1) };
                ui.label(RichText::new(title).strong());
                for (i, c) in ring.iter().enumerate() {
                    let g = &l.comps[*c];
                    let txt = format!("{}. {} — {}", i + 1, g.name, if g.role == "pump" { "pump" } else { "line" });
                    if ui.selectable_label(self.sel == Some(*c), txt).clicked() {
                        self.sel = Some(*c);
                        self.ring_idx = ri;
                    }
                }
                ui.separator();
            }
        }
        ui.label(RichText::new("Components").strong());
        if let Some(ci) = self.sel.filter(|c| *c < l.comps.len()) {
            self.qs.ensure_defaults(ci, &qtys(r, tv, ci));
        }
        self.qs.track(self.sel);
        self.qs.begin_tree(tv.temp.len().max(r.time.len()));
        for (i, g) in l.comps.iter().enumerate() {
            if self.qs.node(ui, i, &format!("{} — {}", g.name, g.kind), self.sel == Some(i), &|| qtys(r, tv, i)) {
                self.sel = Some(i);
            }
        }
        if let Some(ci) = self.qs.zero_section(ui) {
            self.sel = Some(ci);
        }
    }

    pub fn show(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, k: usize) {
        let has_therm = r.therm.as_ref().is_some_and(|t| !t.layout.comps.is_empty() && !t.temp.is_empty());
        let refrig = has_refrig(r);
        if !has_therm && !refrig {
            viewkit::empty_state(
                ui,
                ui_icons::PHYS_THERMAL,
                "No thermal states recorded",
                "Add thermal masses, heat transfer paths, coolant loops or refrigerant components and run the study to inspect temperatures and heat flows.",
            );
            return;
        }
        if refrig && has_therm {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut self.tab, ThermTab::Schematic, "Schematic");
                ui.selectable_value(&mut self.tab, ThermTab::Cycle, "Refrigeration Cycle");
            });
            ui.add_space(4.0);
        }
        if refrig && (!has_therm || self.tab == ThermTab::Cycle) {
            self.refrig_panel(ui, r, k);
            return;
        }
        let Some(tv) = &r.therm else { return };
        self.ensure_cache(case, r, tv);
        let k = k.min(tv.temp.len() - 1);
        if let Some(ci) = self.sel.filter(|c| *c < tv.layout.comps.len()) {
            self.qs.ensure_defaults(ci, &qtys(r, tv, ci));
        }
        let lay = &tv.layout;
        let rings = all_rings(lay);

        // dots move in real time, at a speed that follows the flow rate of the shown frame
        let dt = ui.ctx().input(|i| i.stable_dt).min(0.1);
        let q_max = self.cache.as_ref().map(|c| c.q_max).unwrap_or(0.0).max(1e-9);
        let mut moving = false;
        for (ci, g) in lay.comps.iter().enumerate() {
            if !matches!(g.kind.as_str(), "th_flow" | "th_pump") {
                continue;
            }
            let q = ch(r, g, "flow rate", k).unwrap_or(0.0).max(0.0);
            if q > 1e-9 {
                moving = true;
                self.phase[ci] += dt * (0.25 + 2.2 * (q / q_max).powf(0.7));
                if self.phase[ci] > 1e4 {
                    self.phase[ci] = 0.0;
                }
            }
        }
        if moving && self.flows {
            ui.ctx().request_repaint();
        }
        let phase = self.phase.clone();
        let cache = self.cache.as_ref().unwrap();

        let ts = UnitSel::get(ui.ctx(), "°C");
        let qs_u = UnitSel::get(ui.ctx(), "L/min");
        let ws = UnitSel::get(ui.ctx(), "W");
        let ps = UnitSel::get(ui.ctx(), "Pa");

        // Color scale range in displayed temperature units (global, per-frame, or manual)
        let (frame_lo_c, frame_hi_c) = if !self.scale.global_range && !self.scale.manual {
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for g in &lay.comps {
                for p in &g.pins {
                    if let Some(t) = net_c(tv, k, p.net) {
                        lo = lo.min(t);
                        hi = hi.max(t);
                    }
                }
            }
            if lo.is_finite() && hi.is_finite() {
                let lo = lo.floor();
                let hi = hi.ceil().max(lo + 5.0);
                (lo, hi)
            } else {
                (cache.lo, cache.hi)
            }
        } else {
            (cache.lo, cache.hi)
        };
        let (auto_lo_u, auto_hi_u) = (ts.v(frame_lo_c as f64) as f32, ts.v(frame_hi_c as f64) as f32);
        let (lo_u, hi_u) = if self.scale.manual
            && self.scale.min.is_finite()
            && self.scale.max.is_finite()
            && self.scale.min < self.scale.max
        {
            (self.scale.min as f32, self.scale.max as f32)
        } else {
            (auto_lo_u, auto_hi_u)
        };
        let log_scale = self.scale.log_scale && lo_u > 0.0 && hi_u > 0.0;
        let scale_cfg = self.scale;
        let eval_color_u = move |vu: f32| -> Color32 {
            let t01 = if log_scale {
                let l0 = lo_u.max(1e-30).log10();
                let l1 = hi_u.max(lo_u * 1.01).max(1e-30).log10();
                ((vu.max(1e-30).log10() - l0) / (l1 - l0).max(1e-9)).clamp(0.0, 1.0)
            } else {
                ((vu - lo_u) / (hi_u - lo_u).max(1e-9)).clamp(0.0, 1.0)
            };
            if scale_cfg.auto_cmap {
                cm(t01)
            } else {
                let c = scale_cfg.cmap.eval(t01 as f64);
                Color32::from_rgb(c[0], c[1], c[2])
            }
        };

        let panel_h = if self.panel { (ui.available_height() * 0.36).clamp(170.0, 300.0) } else { 0.0 };
        let avail = ui.available_size() - Vec2::new(0.0, panel_h + if panel_h > 0.0 { 6.0 } else { 0.0 });
        let (resp, painter) = ui.allocate_painter(avail.max(Vec2::new(200.0, 160.0)), Sense::click_and_drag());
        let rect = resp.rect;
        let dark = ui.visuals().dark_mode;
        let (bg, tc, wall) = theme(dark);
        painter.rect_filled(rect, 0.0, bg);
        self.cam.handle(ui, &resp, lay.lo, lay.hi, 100.0);
        let (zoom, pan, origin) = (self.cam.zoom, self.cam.pan, rect.min);
        let to = move |p: [f32; 2]| -> Pos2 { origin + pan + Vec2::new(p[0], p[1]) * zoom };
        let painter = painter.with_clip_rect(rect);
        let pointer = resp.hover_pos();
        let zs = zoom.sqrt();
        let small = FontId::proportional((10.5 * zs).clamp(10.5, 13.0));
        let font = FontId::proportional((11.5 * zs).clamp(11.0, 15.0));
        let col_of = |t_c: Option<f32>| {
            t_c.map(|tc_val| eval_color_u(ts.v(tc_val as f64) as f32)).unwrap_or(wall.gamma_multiply(0.6))
        };
        let flow_q = |ci: usize| ch(r, &lay.comps[ci], "flow rate", k).unwrap_or(0.0).max(0.0);
        let mut tips: Vec<(f32, String)> = vec![];

        // ------------------------------------------------------------ heat-interface connections (colored by the node temperature)
        for l in &lay.links {
            let pts: Vec<Pos2> = l.pts.iter().map(|p| to(*p)).collect();
            let t = net_c(tv, k, l.net);
            let base = col_of(t);
            let stream = l.stream.map(|(c, out)| (c, out, flow_q(c)));
            let flowing = stream.is_some_and(|s| s.2 > 1e-9);
            let w = if flowing {
                (3.0 + 4.5 * (stream.unwrap().2 / q_max).sqrt()) * zs.min(1.6)
            } else {
                (2.0 * zs).max(1.2)
            };
            if flowing {
                painter.add(Shape::line(pts.clone(), Stroke::new(w + 2.5, wall.gamma_multiply(0.55))));
            }
            painter.add(Shape::line(pts.clone(), Stroke::new(w, base)));
            if let (true, Some((c, is_out, _))) = (self.flows && flowing, stream) {
                let flow_at_start = l.a.0 == c;
                let rev = flow_at_start != is_out;
                dots(
                    &painter,
                    &pts,
                    phase[c],
                    (DOT_GAP * zoom).max(11.0),
                    rev,
                    (1.4 + 1.2 * (stream.unwrap().2 / q_max).sqrt()) * zs,
                    ink(base),
                );
            }
            let d = poly_dist(pointer.unwrap_or(Pos2::new(-1e5, -1e5)), &pts);
            if d < 6.0 {
                let nm = l.net.and_then(|n| lay.nets.get(n)).cloned().unwrap_or_default();
                let t_str = t.map(|v| format!("{} {}", fmt2(ts.v(v as f64)), ts.shown)).unwrap_or_default();
                let mut s = format!(
                    "{}.{} – {}.{}\nnode {nm}: {t_str}",
                    lay.comps[l.a.0].name,
                    lay.comps[l.a.0].pins[l.a.1].name,
                    lay.comps[l.b.0].name,
                    lay.comps[l.b.0].pins[l.b.1].name
                );
                if let Some((c, _, q)) = stream {
                    s += &format!("\ncoolant flow {} {} ({})", fmt2(qs_u.v(q as f64)), qs_u.shown, lay.comps[c].name);
                }
                tips.push((d + 4.0, s));
            }
        }

        // ------------------------------------------------------------ components
        let ctx = Ctx {
            p: &painter,
            zoom,
            dark,
            tc,
            wall,
            font: font.clone(),
            small: small.clone(),
            ts: &ts,
            qs: &qs_u,
            ws: &ws,
            ps: &ps,
        };
        let mut hit: Option<(usize, f32)> = None;
        for (ci, g) in lay.comps.iter().enumerate() {
            draw_comp(&ctx, r, tv, cache, ci, g, k, &to, phase[ci], self.flows, self.heat, &col_of);
            let c = to(g.pos);
            let box_ = Rect::from_center_size(c, Vec2::new(g.size[0], g.size[1]) * zoom);
            if self.sel == Some(ci) {
                painter.rect_stroke(
                    box_.expand(2.0),
                    CornerRadius::same(6),
                    Stroke::new(1.8, app_theme::iface_active(dark)),
                    StrokeKind::Outside,
                );
            }
            if let Some(p) = pointer
                && box_.contains(p)
            {
                let d = (p - c).length();
                if hit.is_none_or(|h| d < h.1) {
                    hit = Some((ci, d));
                }
            }
            if self.labels {
                let path = matches!(
                    g.role.as_str(),
                    "conduction" | "convection" | "radiation" | "heat_pipe" | "peltier" | "ref_valve" | "ref_ihx"
                );
                let mut t = if path && self.values { String::new() } else { g.name.clone() };
                if self.values {
                    t += &value_text(r, tv, g, k, &ts, &qs_u, &ws, &ps);
                    if path {
                        t = t.trim_start().to_string();
                    }
                }
                if !t.is_empty() {
                    let gl = painter.layout_no_wrap(t, small.clone(), tc);
                    let rr = Align2::CENTER_BOTTOM.anchor_size(Pos2::new(c.x, box_.top() - 2.0), gl.size());
                    painter.rect_filled(rr.expand(2.0), CornerRadius::same(3), app_theme::scrim_fill(dark));
                    painter.galley(rr.min, gl, tc);
                }
            }
        }
        if let Some((ci, _)) = hit {
            let g = &lay.comps[ci];
            let mut s = format!("{}  ({})", g.name, g.kind);
            for pin in &g.pins {
                if let Some(t) = pin_c(r, tv, g, &pin.name, k) {
                    s += &format!("\n{} temperature: {} {}", pin.name, fmt2(ts.v(t as f64)), ts.shown);
                }
            }
            let mut ch_lines: Vec<String> = vec![];
            for (n, i) in &g.ch {
                if n.contains("temperature") && !n.contains("(°C)") && r.channels[*i].unit == "K" {
                    continue;
                }
                if let Some(v) = r.data.get(*i).and_then(|d| d.get(k)) {
                    let u = &r.channels[*i].unit;
                    if u == "K" && n.contains("temperature") {
                        ch_lines.push(format!("{n}: {} {}", fmt2(ts.v(*v - K0 as f64)), ts.shown));
                    } else if u == "°C" {
                        ch_lines.push(format!("{n}: {} {}", fmt2(ts.v(*v)), ts.shown));
                    } else {
                        let us = UnitSel::get(ui.ctx(), u);
                        ch_lines.push(format!("{n}: {} {}", fmt2(us.v(*v)), us.shown));
                    }
                }
            }
            let total_ch = ch_lines.len();
            for line in ch_lines.into_iter().take(14) {
                s += &format!("\n{line}");
            }
            if total_ch > 14 {
                s += &format!("\n… +{} more", total_ch - 14);
            }
            tips.push((0.0, s));
            if resp.clicked() {
                self.sel = Some(ci);
                if let Some(ri) = rings.iter().position(|ring| ring.contains(&ci)) {
                    self.ring_idx = ri;
                }
            }
        } else if resp.clicked() && tips.is_empty() {
            self.sel = None;
        }

        // ------------------------------------------------------------ header, interactive legend, summary (with scrim pills)
        let title_str = state_title(r, k);
        let sum_str = summary(r, tv, k, &ts, &qs_u, &ws);
        let max_hdr_w = (rect.width() - 135.0).max(120.0);
        let g_title = painter.layout(title_str, FontId::proportional(13.0), tc, max_hdr_w);
        let g_sum = painter.layout(sum_str, FontId::proportional(11.5), tc.gamma_multiply(0.85), max_hdr_w);
        let hdr_w = g_title.size().x.max(g_sum.size().x);
        let hdr_h = g_title.size().y + 2.0 + g_sum.size().y;
        let hdr_pill =
            Rect::from_min_size(rect.left_top() + Vec2::new(8.0, 6.0), Vec2::new(hdr_w + 14.0, hdr_h + 10.0));
        painter.rect_filled(hdr_pill, CornerRadius::same(app_theme::R_MD), app_theme::scrim_fill(dark));
        painter.rect_stroke(
            hdr_pill,
            CornerRadius::same(app_theme::R_MD),
            Stroke::new(1.0, app_theme::popover_stroke(dark)),
            StrokeKind::Inside,
        );
        painter.galley(hdr_pill.min + Vec2::new(7.0, 5.0), g_title.clone(), tc);
        painter.galley(hdr_pill.min + Vec2::new(7.0, 5.0 + g_title.size().y + 2.0), g_sum, tc.gamma_multiply(0.85));

        let leg_title = if log_scale { format!("{} (log)", ts.shown) } else { ts.shown.clone() };
        viewkit::legend_interactive(
            ui,
            &painter,
            rect,
            ui.scope_id().with("therm_temp_legend"),
            &leg_title,
            lo_u,
            hi_u,
            &mut self.scale,
            &eval_color_u,
        );

        let g_heat =
            painter.layout_no_wrap("heat flow (width ∝ √|Q|)".into(), FontId::proportional(app_theme::FONT_MIN), tc);
        let g_cool = (!rings.is_empty()).then(|| {
            painter.layout_no_wrap(
                "coolant flow (speed ∝ flow rate)".into(),
                FontId::proportional(app_theme::FONT_MIN),
                tc,
            )
        });
        let leg_w = g_heat.size().x.max(g_cool.as_ref().map_or(0.0, |g| g.size().x)) + 34.0;
        let leg_h = if g_cool.is_some() { 38.0 } else { 22.0 };
        let leg_pill =
            Rect::from_min_size(Pos2::new(rect.left() + 8.0, rect.bottom() - leg_h - 8.0), Vec2::new(leg_w, leg_h));
        painter.rect_filled(leg_pill, CornerRadius::same(app_theme::R_SM), app_theme::scrim_fill(dark));
        painter.rect_stroke(
            leg_pill,
            CornerRadius::same(app_theme::R_SM),
            Stroke::new(1.0, app_theme::popover_stroke(dark)),
            StrokeKind::Inside,
        );
        if let Some(gc) = g_cool {
            let ly = leg_pill.top() + 10.0;
            painter.circle_filled(Pos2::new(leg_pill.left() + 14.0, ly), 3.0, tc);
            painter.galley(Pos2::new(leg_pill.left() + 26.0, ly - gc.size().y * 0.5), gc, tc);
        }
        let hy = leg_pill.bottom() - 10.0;
        arrow(
            &painter,
            Pos2::new(leg_pill.left() + 7.0, hy),
            Pos2::new(leg_pill.left() + 21.0, hy),
            heat_arrow_col(dark),
            2.0,
            7.0,
        );
        painter.galley(Pos2::new(leg_pill.left() + 26.0, hy - g_heat.size().y * 0.5), g_heat, tc);

        if let (Some(p), Some((_, t))) =
            (pointer, tips.iter().min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)))
        {
            tip(&painter, rect, p, t, dark);
        }

        if panel_h > 0.0 {
            ui.add_space(6.0);
            self.graph_panel(ui, r, tv, k, panel_h);
        }
    }

    /// Temperature profile around the coolant ring and the graphs of the selected component.
    fn graph_panel(&mut self, ui: &mut egui::Ui, r: &CaseResult, tv: &ThermViz, k: usize, h: f32) {
        let lay = &tv.layout;
        let cache = self.cache.as_ref().unwrap();
        let dark = ui.visuals().dark_mode;
        let rings = all_rings(lay);
        if !rings.is_empty() && self.ring_idx >= rings.len() {
            self.ring_idx = 0;
        }
        let cur_ring = rings.get(self.ring_idx).copied().unwrap_or(&[]);
        let ring_nets = ring_nets_for(tv, cur_ring);
        let gap = ui.spacing().item_spacing.x;
        let avail_w = ui.available_width();
        let has_prof = ring_nets.len() > 1;
        let stacked = has_prof && avail_w < 420.0;
        let w_prof = if !has_prof {
            0.0
        } else if stacked {
            avail_w.max(180.0)
        } else {
            (avail_w * 0.34).clamp(200.0, 520.0)
        };
        let wd = if stacked {
            avail_w.max(180.0)
        } else {
            (avail_w - w_prof - if has_prof { gap * 2.0 } else { 0.0 }).max(150.0)
        };
        let ph = if stacked { ((h - 10.0) * 0.45 - 26.0).max(80.0) } else { (h - 34.0).max(80.0) };
        let trace_h = if stacked { ((h - 10.0) * 0.55).max(110.0) } else { h - 6.0 };
        let t = &r.time;

        let draw_prof = |ui: &mut egui::Ui, ring_idx: &mut usize| {
            ui.vertical(|ui| {
                ui.set_width(w_prof);
                let q = cur_ring.first().and_then(|c| ch(r, &lay.comps[*c], "flow rate", k)).unwrap_or(0.0);
                let temps: Vec<f32> = ring_nets.iter().map(|n| net_c(tv, k, Some(*n)).unwrap_or(0.0)).collect();
                let dtl = temps.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
                    - temps.iter().cloned().fold(f32::INFINITY, f32::min);
                let ys = viewkit::UnitSel::get(ui.ctx(), "°C");
                let qs_u = viewkit::UnitSel::get(ui.ctx(), "L/min");
                let (dt_val, dt_unit) = if ys.shown == "°F" { (dtl as f64 * 1.8, "°F") } else { (dtl as f64, "K") };
                ui.horizontal_wrapped(|ui| {
                    if rings.len() > 1 {
                        for ri in 0..rings.len() {
                            if ui.selectable_label(*ring_idx == ri, format!("L{}", ri + 1)).clicked() {
                                *ring_idx = ri;
                            }
                        }
                    }
                    ui.label(
                        RichText::new(format!(
                            "Coolant loop: {} {}, ΔT {} {}",
                            fmt2(qs_u.v(q as f64)),
                            qs_u.shown,
                            fmt2(dt_val),
                            dt_unit
                        ))
                        .small()
                        .strong(),
                    );
                });
                let names: Vec<String> =
                    ring_nets.iter().map(|n| lay.nets.get(*n).cloned().unwrap_or_default()).collect();
                // axis labels must not overlap: long names are cut (the tooltip has the full name)
                let nm: Vec<String> = names
                    .iter()
                    .map(|n| {
                        if n.chars().count() > 9 {
                            format!("{}…", n.chars().take(8).collect::<String>())
                        } else {
                            n.clone()
                        }
                    })
                    .collect();
                let now: Vec<[f64; 2]> = temps.iter().enumerate().map(|(i, v)| [i as f64, ys.v(*v as f64)]).collect();
                let peak: Vec<[f64; 2]> = ring_nets
                    .iter()
                    .enumerate()
                    .map(|(i, n)| [i as f64, ys.v(cache.peak.get(*n).copied().unwrap_or(0.0) as f64)])
                    .collect();
                let t0: Vec<[f64; 2]> = ring_nets
                    .iter()
                    .enumerate()
                    .map(|(i, n)| [i as f64, ys.v(net_c(tv, 0, Some(*n)).unwrap_or(0.0) as f64)])
                    .collect();
                let n_pts = names.len() as f64;
                let n_nodes = names.len();
                let start_col = if dark { Color32::from_gray(145) } else { Color32::from_gray(105) };
                let peak_col = viewkit::pal_for(1, dark);
                let now_col = viewkit::pal_for(0, dark);
                let resp = viewkit::with_legend(
                    ui,
                    viewkit::plot(("therm_profile", *ring_idx, &ys.shown)).width(w_prof).height(ph),
                )
                .default_x_bounds(-0.5, n_pts - 0.5)
                .x_axis_formatter(|_, _| String::new())
                .x_grid_spacer(move |_| {
                    (0..n_nodes).map(|i| egui_plot::GridMark { value: i as f64, step_size: 1.0 }).collect()
                })
                .show(ui, |pu| {
                    pu.line(
                        Line::new("start of the run", PlotPoints::from(t0))
                            .color(start_col)
                            .style(LineStyle::dashed_dense())
                            .allow_hover(false),
                    );
                    pu.line(
                        Line::new("peak over the run", PlotPoints::from(peak.clone()))
                            .color(peak_col)
                            .style(LineStyle::dashed_loose())
                            .allow_hover(false),
                    );
                    pu.line(
                        Line::new(
                            format!("t = {}", viewkit::fmt_time(t.get(k).copied().unwrap_or(0.0))),
                            PlotPoints::from(now.clone()),
                        )
                        .color(now_col)
                        .width(2.2)
                        .allow_hover(false),
                    );
                    pu.points(
                        Points::new("", PlotPoints::from(now.clone()))
                            .color(now_col)
                            .radius(3.5)
                            .filled(true)
                            .allow_hover(false),
                    );
                    for (i, nme) in nm.iter().enumerate() {
                        pu.text(
                            egui_plot::Text::new(
                                "",
                                egui_plot::PlotPoint::new(i as f64, now[i][1]),
                                RichText::new(nme.clone()).small(),
                            )
                            .anchor(Align2::CENTER_BOTTOM)
                            .allow_hover(false),
                        );
                    }
                });
                // tooltip: node under the pointer with its temperature now, at the start and at its peak
                let frame = *resp.transform.frame();
                if let Some(p) = ui.input(|i| i.pointer.hover_pos()).filter(|p| frame.contains(*p)) {
                    let x = resp.transform.value_from_position(p).x;
                    let i = (x.round().max(0.0) as usize).min(names.len() - 1);
                    let painter = ui.painter_at(frame);
                    let px = resp.transform.position_from_point_x(i as f64);
                    let xhair = if dark { Color32::from_white_alpha(90) } else { Color32::from_black_alpha(75) };
                    painter.line_segment(
                        [Pos2::new(px, frame.top()), Pos2::new(px, frame.bottom())],
                        Stroke::new(1.0, xhair),
                    );
                    let un = &ys.shown;
                    let s = format!(
                        "{}\nnow {} {un}\npeak {} {un}\nstart {} {un}",
                        names[i],
                        fmt2(now[i][1]),
                        fmt2(peak[i][1]),
                        fmt2(ys.v(tv.temp[0].get(ring_nets[i]).map(|t| (t - K0) as f64).unwrap_or(0.0)))
                    );
                    tip(&painter, frame, p, &s, dark);
                }
                viewkit::axis_chips(ui, &resp.response, &resp.transform, None, Some(("", "°C")));
            });
        };

        let nc = lay.comps.len();
        let items: Vec<(usize, String)> = self.qs.items_for(self.sel).into_iter().filter(|(c, _)| *c < nc).collect();
        let info = |ci: usize, key: &str| -> (String, Qty) {
            let q = qtys(r, tv, ci).into_iter().find(|q| q.key == key).unwrap_or_else(|| Qty::new(key, key, ""));
            (format!("{}: {}", lay.comps[ci].name, q.name), q)
        };
        let draw_traces = |ui: &mut egui::Ui| {
            ui.vertical(|ui| {
                ui.set_width(wd);
                if r.kind != omp::model::StudyKind::Transient || tv.temp.len() < 2 {
                    let cols: &[&str] = match r.kind {
                        omp::model::StudyKind::Static => &["initial", "equilibrium"],
                        _ => &["base state"],
                    };
                    let rows: Vec<StatRow> = items
                        .iter()
                        .enumerate()
                        .map(|(n, (ci, key))| {
                            let (l, q) = info(*ci, key);
                            StatRow {
                                label: l,
                                unit: q.unit,
                                vals: series(r, tv, *ci, key).iter().map(|p| p[1]).collect(),
                                color: viewkit::pal_for(n, dark),
                            }
                        })
                        .collect();
                    viewkit::static_panel(ui, "therm_static", cols, &rows, trace_h);
                } else {
                    let traces: Vec<Trace> = items
                        .iter()
                        .enumerate()
                        .map(|(n, (ci, key))| {
                            let (l, q) = info(*ci, key);
                            Trace {
                                label: l,
                                unit: q.unit,
                                pts: series(r, tv, *ci, key),
                                color: viewkit::pal_for(n, dark),
                            }
                        })
                        .collect();
                    viewkit::trace_plots(ui, "therm_trace", &traces, ("time", "s"), t.get(k).copied(), trace_h);
                }
            });
        };

        if stacked {
            let mut ridx = self.ring_idx;
            egui::ScrollArea::vertical().id_salt("therm_graph_stack").max_height(h).show(ui, |ui| {
                draw_prof(ui, &mut ridx);
                ui.add_space(6.0);
                draw_traces(ui);
            });
            self.ring_idx = ridx;
        } else {
            let mut ridx = self.ring_idx;
            ui.horizontal_top(|ui| {
                if has_prof {
                    draw_prof(ui, &mut ridx);
                }
                draw_traces(ui);
            });
            self.ring_idx = ridx;
        }
    }

    fn refrig_panel(&mut self, ui: &mut egui::Ui, r: &CaseResult, k: usize) {
        let dark = ui.visuals().dark_mode;
        let loops = refrig_loop_names(r);
        if self.cycle_idx >= loops.len() {
            self.cycle_idx = 0;
        }
        let sel_label = loops.get(self.cycle_idx).cloned().unwrap_or_default();
        let comp_name = sel_label.split(" (").next().unwrap_or(&sel_label);
        ui.horizontal_wrapped(|ui| {
            if loops.len() > 1 {
                ui.label(RichText::new("Loop:").strong());
                for (i, nm) in loops.iter().enumerate() {
                    if ui.selectable_label(self.cycle_idx == i, nm).clicked() {
                        self.cycle_idx = i;
                    }
                }
                ui.separator();
            }
            if r.time.len() > 1 {
                let tk = r.time.get(k).copied().unwrap_or_else(|| r.time.last().copied().unwrap_or(0.0));
                let tf = r.time.last().copied().unwrap_or(tk);
                ui.label(
                    RichText::new(format!(
                        "KPIs at playback t = {} · p–h / T–s cycle curve recorded at final state t = {}",
                        viewkit::fmt_time(tk),
                        viewkit::fmt_time(tf),
                    ))
                    .small()
                    .color(app_theme::info(dark)),
                );
            }
        });
        ui.add_space(4.0);

        let ts = UnitSel::get(ui.ctx(), "°C");
        let ps = UnitSel::get(ui.ctx(), "Pa");
        let hs = UnitSel::get(ui.ctx(), "kJ/kg");
        let ws = UnitSel::get(ui.ctx(), "W");
        let ss = UnitSel::get(ui.ctx(), "kJ/(kg·K)");

        // ------------------------------------------------------------ KPI summary strip
        let kpis = collect_refrig_kpis(r, comp_name, k, &ts, &ps, &ws);
        if !kpis.is_empty() {
            egui::Frame::group(ui.style())
                .corner_radius(CornerRadius::same(6))
                .inner_margin(egui::Margin::symmetric(10, 6))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 14.0;
                        for (lbl, val) in &kpis {
                            ui.vertical(|ui| {
                                ui.label(RichText::new(lbl).small().weak());
                                ui.label(RichText::new(val).strong());
                            });
                        }
                    });
                });
            ui.add_space(6.0);
        }

        // ------------------------------------------------------------ p-h and T-s curves
        let curves: Vec<&Curve> = r
            .curves
            .iter()
            .filter(|c| c.domain == CurveDomain::Refrig && (sel_label.is_empty() || c.comp == sel_label))
            .collect();
        if curves.is_empty() {
            viewkit::empty_state(
                ui,
                ui_icons::CHART,
                "No p–h / T–s cycle curves",
                "No refrigeration cycle curves were recorded for this run.",
            );
            return;
        }
        let find_c = |pat: &str| curves.iter().copied().find(|c| c.name.contains(pat));
        let ph_cyc = find_c("p–h cycle");
        let ph_dome = find_c("p–h saturation");
        let ts_cyc = find_c("T–s cycle");
        let ts_dome = find_c("T–s saturation");
        let has_ph = ph_cyc.is_some() || ph_dome.is_some();
        let has_ts = ts_cyc.is_some() || ts_dome.is_some();

        let side_by_side = has_ph && has_ts && ui.available_width() >= 580.0;
        let plot_w = if side_by_side {
            ((ui.available_width() - 12.0) * 0.5).max(200.0)
        } else {
            ui.available_width().max(200.0)
        };
        let plot_h = if side_by_side {
            ui.available_height().max(220.0)
        } else {
            ((ui.available_height() - 10.0) * 0.5).max(180.0)
        };

        let draw_ph = |ui: &mut egui::Ui, w: f32, h: f32| {
            ui.vertical(|ui| {
                ui.set_width(w);
                ui.label(RichText::new(format!("p–h diagram ({})", sel_label)).strong());
                let dark = ui.visuals().dark_mode;
                let dome_col = if dark { Color32::from_gray(145) } else { Color32::from_gray(120) };
                let cyc_col = viewkit::pal_for(0, dark);
                let to_y = |p: f64| ps.v(p).max(1e-6).log10();
                let mut pts_raw: Vec<(usize, f64, f64)> = vec![];
                let resp = viewkit::with_legend(
                    ui,
                    viewkit::plot(("refrig_ph", self.cycle_idx, &hs.shown, &ps.shown))
                        .width(w)
                        .height((h - 22.0).max(120.0)),
                )
                .y_axis_formatter(|gm, _| viewkit::log_tick(gm.value))
                .show(ui, |pu| {
                    if let Some(d) = ph_dome {
                        let pts: Vec<[f64; 2]> =
                            d.x.iter()
                                .zip(&d.y)
                                .filter(|(x, y)| x.is_finite() && **y > 0.0)
                                .map(|(x, y)| [hs.v(*x), to_y(*y)])
                                .collect();
                        pu.line(
                            Line::new("saturation dome", PlotPoints::from(pts))
                                .color(dome_col)
                                .style(LineStyle::dashed_dense())
                                .allow_hover(false),
                        );
                    }
                    if let Some(c) = ph_cyc {
                        let pts: Vec<[f64; 2]> =
                            c.x.iter()
                                .zip(&c.y)
                                .filter(|(x, y)| x.is_finite() && **y > 0.0)
                                .map(|(x, y)| [hs.v(*x), to_y(*y)])
                                .collect();
                        pu.line(
                            Line::new("cycle", PlotPoints::from(pts.clone()))
                                .color(cyc_col)
                                .width(2.2)
                                .allow_hover(false),
                        );
                        let markers = unique_cycle_pts(&pts);
                        let mpts: Vec<[f64; 2]> = markers.iter().map(|(_, p)| *p).collect();
                        pu.points(
                            Points::new("state points", PlotPoints::from(mpts))
                                .color(cyc_col)
                                .radius(4.5)
                                .filled(true)
                                .allow_hover(false),
                        );
                        for (idx, pt) in markers {
                            pts_raw.push((idx, pt[0], pt[1]));
                            pu.text(
                                egui_plot::Text::new(
                                    "",
                                    egui_plot::PlotPoint::new(pt[0], pt[1]),
                                    RichText::new(format!(" {idx}")).small().strong(),
                                )
                                .anchor(Align2::LEFT_BOTTOM)
                                .allow_hover(false),
                            );
                        }
                    }
                });
                let frame = *resp.transform.frame();
                if let Some(p) = ui.input(|i| i.pointer.hover_pos()).filter(|p| frame.contains(*p))
                    && !pts_raw.is_empty()
                {
                    let near = pts_raw.iter().min_by(|a, b| {
                        let pa = resp.transform.position_from_point(&egui_plot::PlotPoint::new(a.1, a.2));
                        let pb = resp.transform.position_from_point(&egui_plot::PlotPoint::new(b.1, b.2));
                        (pa - p).length_sq().partial_cmp(&(pb - p).length_sq()).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    if let Some((idx, hx, py_log)) = near {
                        let sp = resp.transform.position_from_point(&egui_plot::PlotPoint::new(*hx, *py_log));
                        if (sp - p).length() < 32.0 {
                            let painter = ui.painter_at(frame);
                            let xhair =
                                if dark { Color32::from_white_alpha(90) } else { Color32::from_black_alpha(75) };
                            painter.circle_stroke(sp, 6.0, Stroke::new(1.5, xhair));
                            let pv = 10f64.powf(*py_log);
                            let s =
                                format!("State {idx}\nh = {} {}\np = {} {}", fmt2(*hx), hs.shown, fmt2(pv), ps.shown);
                            tip(&painter, frame, p, &s, dark);
                        }
                    }
                }
                viewkit::axis_chips(ui, &resp.response, &resp.transform, Some(("", "kJ/kg")), Some(("", "Pa")));
            });
        };

        let draw_ts = |ui: &mut egui::Ui, w: f32, h: f32| {
            ui.vertical(|ui| {
                ui.set_width(w);
                ui.label(RichText::new(format!("T–s diagram ({})", sel_label)).strong());
                let dark = ui.visuals().dark_mode;
                let dome_col = if dark { Color32::from_gray(145) } else { Color32::from_gray(120) };
                let cyc_col = viewkit::pal_for(1, dark);
                let to_t = |tk: f64| ts.v(tk - K0 as f64);
                let mut pts_raw: Vec<(usize, f64, f64)> = vec![];
                let resp = viewkit::with_legend(
                    ui,
                    viewkit::plot(("refrig_ts", self.cycle_idx, &ss.shown, &ts.shown))
                        .width(w)
                        .height((h - 22.0).max(120.0)),
                )
                .show(ui, |pu| {
                    if let Some(d) = ts_dome {
                        let pts: Vec<[f64; 2]> =
                            d.x.iter()
                                .zip(&d.y)
                                .filter(|(x, y)| x.is_finite() && y.is_finite())
                                .map(|(x, y)| [ss.v(*x), to_t(*y)])
                                .collect();
                        pu.line(
                            Line::new("saturation dome", PlotPoints::from(pts))
                                .color(dome_col)
                                .style(LineStyle::dashed_dense())
                                .allow_hover(false),
                        );
                    }
                    if let Some(c) = ts_cyc {
                        let pts: Vec<[f64; 2]> =
                            c.x.iter()
                                .zip(&c.y)
                                .filter(|(x, y)| x.is_finite() && y.is_finite())
                                .map(|(x, y)| [ss.v(*x), to_t(*y)])
                                .collect();
                        pu.line(
                            Line::new("cycle", PlotPoints::from(pts.clone()))
                                .color(cyc_col)
                                .width(2.2)
                                .allow_hover(false),
                        );
                        let markers = unique_cycle_pts(&pts);
                        let mpts: Vec<[f64; 2]> = markers.iter().map(|(_, p)| *p).collect();
                        pu.points(
                            Points::new("state points", PlotPoints::from(mpts))
                                .color(cyc_col)
                                .radius(4.5)
                                .filled(true)
                                .allow_hover(false),
                        );
                        for (idx, pt) in markers {
                            pts_raw.push((idx, pt[0], pt[1]));
                            pu.text(
                                egui_plot::Text::new(
                                    "",
                                    egui_plot::PlotPoint::new(pt[0], pt[1]),
                                    RichText::new(format!(" {idx}")).small().strong(),
                                )
                                .anchor(Align2::LEFT_BOTTOM)
                                .allow_hover(false),
                            );
                        }
                    }
                });
                let frame = *resp.transform.frame();
                if let Some(p) = ui.input(|i| i.pointer.hover_pos()).filter(|p| frame.contains(*p))
                    && !pts_raw.is_empty()
                {
                    let near = pts_raw.iter().min_by(|a, b| {
                        let pa = resp.transform.position_from_point(&egui_plot::PlotPoint::new(a.1, a.2));
                        let pb = resp.transform.position_from_point(&egui_plot::PlotPoint::new(b.1, b.2));
                        (pa - p).length_sq().partial_cmp(&(pb - p).length_sq()).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    if let Some((idx, sx, ty)) = near {
                        let sp = resp.transform.position_from_point(&egui_plot::PlotPoint::new(*sx, *ty));
                        if (sp - p).length() < 32.0 {
                            let painter = ui.painter_at(frame);
                            let xhair =
                                if dark { Color32::from_white_alpha(90) } else { Color32::from_black_alpha(75) };
                            painter.circle_stroke(sp, 6.0, Stroke::new(1.5, xhair));
                            let s =
                                format!("State {idx}\ns = {} {}\nT = {} {}", fmt2(*sx), ss.shown, fmt2(*ty), ts.shown);
                            tip(&painter, frame, p, &s, dark);
                        }
                    }
                }
                viewkit::axis_chips(ui, &resp.response, &resp.transform, Some(("", "kJ/(kg·K)")), Some(("", "°C")));
            });
        };

        if side_by_side {
            ui.horizontal_top(|ui| {
                draw_ph(ui, plot_w, plot_h);
                draw_ts(ui, plot_w, plot_h);
            });
        } else {
            if has_ph {
                draw_ph(ui, plot_w, plot_h);
            }
            if has_ts {
                draw_ts(ui, plot_w, plot_h);
            }
        }
    }
}

fn unique_cycle_pts(pts: &[[f64; 2]]) -> Vec<(usize, [f64; 2])> {
    let mut out: Vec<(usize, [f64; 2])> = vec![];
    for p in pts {
        if let Some(first) = out.first()
            && (p[0] - first.1[0]).abs() < 1e-6
            && (p[1] - first.1[1]).abs() < 1e-6
        {
            continue;
        }
        out.push((out.len() + 1, *p));
    }
    out
}

fn refrig_loop_names(r: &CaseResult) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    for c in r.curves.iter().filter(|c| c.domain == CurveDomain::Refrig) {
        if !c.comp.is_empty() && !out.contains(&c.comp) {
            out.push(c.comp.clone());
        }
    }
    if out.is_empty()
        && let Some(tv) = &r.therm
    {
        for g in &tv.layout.comps {
            if g.role == "ref_comp" && !out.contains(&g.name) {
                out.push(g.name.clone());
            }
        }
    }
    out
}

fn collect_refrig_kpis(
    r: &CaseResult,
    comp_name: &str,
    k: usize,
    ts: &UnitSel,
    ps: &UnitSel,
    ws: &UnitSel,
) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = vec![];
    let ch_val = |comp_match: Option<&str>, names: &[&str]| -> Option<f64> {
        for name in names {
            for (i, meta) in r.channels.iter().enumerate() {
                let comp_ok = match comp_match {
                    Some(c) if !c.is_empty() => meta.comp == c,
                    _ => true,
                };
                if comp_ok && meta.name == *name {
                    let row = r.data.get(i)?;
                    let v = row.get(k).or_else(|| row.last()).copied()?;
                    if v.is_finite() {
                        return Some(v);
                    }
                }
            }
        }
        None
    };
    let met_val = |names: &[&str]| -> Option<f64> {
        for name in names {
            if let Some(m) = r.metrics.iter().find(|m| {
                (comp_name.is_empty() || m.0 == comp_name || m.0 == "refrigerant") && m.1 == *name && m.2.is_finite()
            }) {
                return Some(m.2);
            }
        }
        None
    };
    let pick = |comp_match: Option<&str>, ch_names: &[&str], met_names: &[&str]| {
        ch_val(comp_match, ch_names).or_else(|| met_val(met_names))
    };
    let comp_opt = (!comp_name.is_empty()).then_some(comp_name);

    if let Some(v) = pick(comp_opt, &["COP cooling"], &["mean COP cooling", "COP cooling"]) {
        out.push(("COP cooling".into(), fmt2(v)));
    }
    if let Some(v) = pick(comp_opt, &["COP heating"], &["mean COP heating", "COP heating"]) {
        out.push(("COP heating".into(), fmt2(v)));
    }
    if let Some(v) = pick(comp_opt, &["cooling capacity"], &["cooling capacity"]) {
        out.push(("Cooling capacity".into(), fmt_unit(ws.v(v), &ws.shown)));
    }
    if let Some(v) = pick(comp_opt, &["heating capacity"], &["heating capacity"]) {
        out.push(("Heating capacity".into(), fmt_unit(ws.v(v), &ws.shown)));
    }
    if let Some(v) = pick(comp_opt, &["electrical power", "power input (shaft)", "shaft power"], &["power input"]) {
        out.push(("Power input".into(), fmt_unit(ws.v(v), &ws.shown)));
    }
    if let Some(v) = pick(comp_opt, &["pressure ratio"], &["pressure ratio"]) {
        let p_lo = pick(comp_opt, &["suction pressure"], &["suction pressure"]);
        let p_hi = pick(comp_opt, &["discharge pressure"], &["discharge pressure"]);
        let txt = match (p_lo, p_hi) {
            (Some(lo), Some(hi)) => format!("{} ({} / {})", fmt2(v), fmt2(ps.v(lo)), fmt_unit(ps.v(hi), &ps.shown)),
            _ => fmt2(v),
        };
        out.push(("Pressure ratio".into(), txt));
    }
    let dt_fmt = |dv: f64| {
        if ts.shown == "°F" { fmt_unit(dv * 1.8, "°F") } else { fmt_unit(dv, "K") }
    };
    if let Some(v) = ch_val(comp_opt, &["suction superheat"]).or_else(|| ch_val(None, &["outlet superheat"])) {
        out.push(("Superheat".into(), dt_fmt(v)));
    }
    if let Some(v) = ch_val(None, &["outlet subcooling", "inlet subcooling"]) {
        out.push(("Subcooling".into(), dt_fmt(v)));
    }
    if let Some(v) = ch_val(None, &["outlet quality"]) {
        out.push(("Vapor quality".into(), fmt2(v)));
    }
    if let Some(v) = ch_val(comp_opt, &["refrigerant charge", "refrigerant in heat exchangers"]) {
        out.push(("Charge".into(), fmt_unit(v, "kg")));
    }
    out
}

/// Thermal nodes around one coolant ring in flow order (the inlet of the pump first, then the outlet of every stream).
fn ring_nets_for(tv: &ThermViz, ring: &[usize]) -> Vec<usize> {
    let l = &tv.layout;
    let pin = |c: usize, n: &str| l.comps[c].pins.iter().find(|p| p.name == n).and_then(|p| p.net);
    let mut v: Vec<usize> = vec![];
    if let Some(n) = ring.first().and_then(|c| pin(*c, "in")) {
        v.push(n);
    }
    for c in ring {
        if let Some(n) = pin(*c, "out") {
            v.push(n);
        }
    }
    v
}

/// One-line summary of the shown frame: heat generated, coolant flow, hottest part.
fn summary(r: &CaseResult, tv: &ThermViz, k: usize, ts: &UnitSel, qs: &UnitSel, ws: &UnitSel) -> String {
    let l = &tv.layout;
    let heat: f32 = l
        .comps
        .iter()
        .map(|g| {
            if g.role == "device" {
                ch(r, g, "power", k).unwrap_or(0.0)
            } else if g.role == "source" {
                ch(r, g, "heat flow", k).unwrap_or(0.0)
            } else {
                0.0
            }
        })
        .sum();
    let mut s = format!("heat generated {} {}", fmt2(ws.v(heat as f64)), ws.shown);
    let rings = all_rings(l);
    if let Some(q) = rings.first().and_then(|rg| rg.first()).and_then(|c| ch(r, &l.comps[*c], "flow rate", k)) {
        s += &format!(" · coolant flow {} {}", fmt2(qs.v(q as f64)), qs.shown);
    }
    let hot = tv.temp[k].iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal));
    if let Some((n, t)) = hot {
        s += &format!(
            " · hottest node {} {} {}",
            l.nets.get(n).cloned().unwrap_or_default(),
            fmt2(ts.v((*t - K0) as f64)),
            ts.shown
        );
    }
    s
}

/// Short value text under a part's name.
fn value_text(
    r: &CaseResult,
    tv: &ThermViz,
    g: &ThermGeo,
    k: usize,
    ts: &UnitSel,
    qs: &UnitSel,
    ws: &UnitSel,
    ps: &UnitSel,
) -> String {
    let ft = |v: f32| fmt2(ts.v(v as f64));
    let fw = |v: f32| fmt2(ws.v(v as f64));
    let fq = |v: f32| fmt2(qs.v(v as f64));
    let fp = |v: f32| fmt2(ps.v(v as f64));
    match g.role.as_str() {
        "pump" | "pipe" => ch(r, g, "flow rate", k).map(|q| format!("\n{} {}", fq(q), qs.shown)).unwrap_or_default(),
        "conduction" | "convection" | "radiation" | "heat_pipe" | "ref_ihx" => {
            comp_heat(r, g, k).map(|q| format!("\n{} {}", fw(q), ws.shown)).unwrap_or_default()
        }
        "peltier" => {
            let q = comp_heat(r, g, k).or_else(|| ch(r, g, "heat transferred", k));
            q.map(|q| format!("\n{} {}", fw(q), ws.shown)).unwrap_or_default()
        }
        "ref_comp" => {
            let pr = ch(r, g, "pressure ratio", k);
            let pw = ch(r, g, "shaft power", k).or_else(|| ch(r, g, "electrical power", k));
            match (pr, pw) {
                (Some(r0), Some(w)) => format!("\nπ {} · {} {}", fmt2(r0 as f64), fw(w), ws.shown),
                (_, Some(w)) => format!("\n{} {}", fw(w), ws.shown),
                (Some(r0), None) => format!("\nπ {}", fmt2(r0 as f64)),
                _ => String::new(),
            }
        }
        "ref_cond" | "ref_evap" => comp_heat(r, g, k).map(|q| format!("\n{} {}", fw(q), ws.shown)).unwrap_or_default(),
        "ref_valve" => ch(r, g, "pressure drop", k)
            .map(|dp| format!("\nΔp {} {}", fp(dp), ps.shown))
            .or_else(|| ch(r, g, "mass flow", k).map(|m| format!("\n{} kg/s", fmt2(m as f64))))
            .unwrap_or_default(),
        "ref_vessel" => ch(r, g, "liquid level", k)
            .map(|lvl| format!("\n{}%", fmt2((lvl * 100.0) as f64)))
            .or_else(|| ch_temp_c(r, g, "temperature", k).map(|t| format!("\n{} {}", ft(t), ts.shown)))
            .unwrap_or_default(),
        "fe_solid" => g
            .pins
            .first()
            .and_then(|p| net_c(tv, k, p.net))
            .map(|t| format!("\n{} {}", ft(t), ts.shown))
            .unwrap_or_default(),
        "device" => {
            let t = g.pins.first().and_then(|p| net_c(tv, k, p.net));
            format!(
                "\n{} {} · {} {}",
                ch(r, g, "power", k).map(fw).unwrap_or_default(),
                ws.shown,
                t.map(ft).unwrap_or_default(),
                ts.shown
            )
        }
        "source" => ch(r, g, "heat flow", k).map(|q| format!("\n{} {}", fw(q), ws.shown)).unwrap_or_default(),
        "fixed" => g
            .pins
            .first()
            .and_then(|p| net_c(tv, k, p.net))
            .map(|t| format!("\n{} {}", ft(t), ts.shown))
            .unwrap_or_default(),
        _ => String::new(),
    }
}

/// Dots moving along a polyline (`phase` in gaps, `rev`: from the end to the start).
fn dots(p: &egui::Painter, pts: &[Pos2], phase: f32, gap: f32, rev: bool, rad: f32, col: Color32) {
    if pts.len() < 2 {
        return;
    }
    let len = poly_len(pts);
    let n = (len / gap).floor() as i32;
    let off = phase.rem_euclid(1.0);
    for j in -1..=n {
        let s = (j as f32 + off) * gap;
        if (0.0..=len).contains(&s) {
            let (q, _) = along(pts, if rev { len - s } else { s });
            p.circle_filled(q, rad.max(1.2), col);
        }
    }
}

struct Ctx<'a> {
    p: &'a egui::Painter,
    zoom: f32,
    dark: bool,
    tc: Color32,
    wall: Color32,
    font: FontId,
    small: FontId,
    ts: &'a UnitSel,
    qs: &'a UnitSel,
    ws: &'a UnitSel,
    ps: &'a UnitSel,
}

fn draw_comp(
    ctx: &Ctx,
    r: &CaseResult,
    tv: &ThermViz,
    cache: &Cache,
    ci: usize,
    g: &ThermGeo,
    k: usize,
    to: &dyn Fn([f32; 2]) -> Pos2,
    phase: f32,
    flows: bool,
    heat: bool,
    col_of: &dyn Fn(Option<f32>) -> Color32,
) {
    let _ = (ci, ctx.qs, ctx.ws, ctx.ps);
    let p = ctx.p;
    let z = ctx.zoom;
    let zs = z.sqrt();
    let c = to(g.pos);
    let stroke = Stroke::new((1.8 * zs).clamp(1.2, 3.4), ctx.tc);
    let fill = if ctx.dark { Color32::from_gray(44) } else { Color32::from_rgb(228, 232, 242) };
    let half = Vec2::new(g.size[0], g.size[1]) * 0.5 * z;
    let pin_pos = |name: &str| g.pins.iter().find(|x| x.name == name).map(|x| to(x.pos));
    let pc = |n: &str| pin_c(r, tv, g, n, k);
    let ft = |t: f32| format!("{} {}", fmt2(ctx.ts.v(t as f64)), ctx.ts.shown);
    match g.role.as_str() {
        "mass" | "fe_solid" => {
            let temps: Vec<f32> = g.pins.iter().filter_map(|pn| net_c(tv, k, pn.net)).collect();
            let t = (!temps.is_empty()).then(|| temps.iter().sum::<f32>() / temps.len() as f32);
            let col = col_of(t);
            let rr = Rect::from_center_size(c, half * 1.75);
            if g.role == "fe_solid" {
                for pn in &g.pins {
                    p.line_segment([c, to(pn.pos)], Stroke::new(1.2 * zs.max(1.0), ctx.wall.gamma_multiply(0.7)));
                }
                p.rect(rr, CornerRadius::same(3), col, stroke, StrokeKind::Inside);
                // subtle FEM mesh cross lines inside the solid block
                let mc = ink(col).gamma_multiply(0.28);
                p.line_segment([rr.left_center(), rr.right_center()], Stroke::new(1.0, mc));
                p.line_segment([rr.center_top(), rr.center_bottom()], Stroke::new(1.0, mc));
            } else {
                p.rect(rr, CornerRadius::same(7), col, stroke, StrokeKind::Inside);
            }
            let tcol = ink(col);
            if let Some(t) = t {
                p.text(c, Align2::CENTER_CENTER, ft(t), ctx.font.clone(), tcol);
            }
            for pn in &g.pins {
                p.circle_filled(to(pn.pos), 2.2 * zs, ctx.wall);
            }
        }
        "pipe" | "pump" => {
            let (Some(a), Some(b)) = (pin_pos("in"), pin_pos("out")) else { return };
            let q = ch(r, g, "flow rate", k).unwrap_or(0.0).max(0.0);
            let qa = (q / cache.q_max.max(1e-9)).sqrt().min(1.0);
            let (ti, to_) = (pc("in"), pc("out"));
            let wd = (6.0 + 8.0 * qa) * zs.min(1.6);
            let n = 14;
            let seg = |i: usize| -> (Pos2, Pos2, Color32) {
                let (u0, u1) = (i as f32 / n as f32, (i + 1) as f32 / n as f32);
                let mixc = |u: f32| match (ti, to_) {
                    (Some(x), Some(y)) => Some(x + (y - x) * u),
                    (x, None) => x,
                    (None, y) => y,
                };
                (a + (b - a) * u0, a + (b - a) * u1, col_of(mixc(0.5 * (u0 + u1))))
            };
            // outline, then the gradient pipe
            p.line_segment([a, b], Stroke::new(wd + 3.0, ctx.wall.gamma_multiply(0.7)));
            for i in 0..n {
                let (s0, s1, col) = seg(i);
                p.line_segment([s0, s1], Stroke::new(wd, col));
            }
            let u = (b - a) / (b - a).length().max(1.0);
            if g.role == "pump" {
                // pump: a casing at the middle with a spinning impeller
                let rad = 17.0 * z.min(2.2);
                let col = col_of(to_.or(ti));
                p.circle(c, rad, col, stroke);
                let th = phase * 1.6;
                for j in 0..4 {
                    let ang = th + TAU * j as f32 / 4.0;
                    let d = Vec2::new(ang.cos(), ang.sin());
                    p.line_segment([c, c + d * rad * 0.85], Stroke::new(2.2 * zs.min(1.5), ink(col)));
                }
                p.circle_filled(c, rad * 0.16, ink(col));
                // discharge nozzle marker toward the outlet
                arrow(p, c + u * rad * 0.9, c + u * rad * 1.9, ctx.tc, 1.8, 8.0 * zs.min(1.4));
            } else if q > 1e-9 {
                let m = a + (b - a) * 0.5;
                arrow(p, m - u * 6.0 * zs, m + u * 6.0 * zs, ink(col_of(to_.or(ti))), 1.8, 8.0 * zs.min(1.4));
            }
            if flows && q > 1e-9 {
                let pts = [a, b];
                dots(p, &pts, phase, (DOT_GAP * z).max(11.0), false, (1.4 + 1.2 * qa) * zs, ink(col_of(ti.or(to_))));
            }
        }
        "heat_pipe" => {
            let Some(a) = pin_pos("evap").or_else(|| g.pins.first().map(|pn| to(pn.pos))) else { return };
            let Some(b) = pin_pos("cond").or_else(|| g.pins.get(1).map(|pn| to(pn.pos))) else { return };
            let (te, tc_) = (pc("evap"), pc("cond"));
            let wd = (9.0 * zs).clamp(6.0, 14.0);
            let n = 10;
            p.line_segment([a, b], Stroke::new(wd + 3.0, ctx.tc));
            for i in 0..n {
                let (u0, u1) = (i as f32 / n as f32, (i + 1) as f32 / n as f32);
                let tm = match (te, tc_) {
                    (Some(x), Some(y)) => Some(x + (y - x) * 0.5 * (u0 + u1)),
                    (x, None) => x,
                    (None, y) => y,
                };
                p.line_segment([a + (b - a) * u0, a + (b - a) * u1], Stroke::new(wd, col_of(tm)));
            }
            p.circle(a, 5.0 * zs.min(1.6), col_of(te), stroke);
            p.circle(b, 5.0 * zs.min(1.6), col_of(tc_), stroke);
            let q = comp_heat(r, g, k).unwrap_or(0.0);
            let qa = (q.abs() / cache.h_max).sqrt().min(1.0);
            if heat && qa > 0.02 {
                let u = (b - a) / (b - a).length().max(1.0);
                let nvec = rot(u) * 9.0 * zs;
                let (s, e) = if q >= 0.0 { (a, b) } else { (b, a) };
                arrow(
                    p,
                    s + nvec + (e - s) * 0.14,
                    e + nvec - (e - s) * 0.14,
                    heat_arrow_col(ctx.dark),
                    1.5 + 4.0 * qa,
                    8.5 * zs.min(1.5) + 3.5 * qa,
                );
            }
        }
        "peltier" => {
            let Some(a) = pin_pos("hot").or_else(|| g.pins.first().map(|pn| to(pn.pos))) else { return };
            let Some(b) = pin_pos("cold").or_else(|| g.pins.get(1).map(|pn| to(pn.pos))) else { return };
            p.line_segment([a, b], Stroke::new(1.5 * zs.max(1.0), ctx.wall));
            let (th, tc_) = (pc("hot"), pc("cold"));
            let rr = Rect::from_center_size(c, Vec2::new(30.0, 22.0) * z.clamp(0.75, 2.0));
            // top half colored by cold/hot side, bottom half opposite
            let top = Rect::from_min_max(rr.min, Pos2::new(rr.right(), rr.center().y));
            let bot = Rect::from_min_max(Pos2::new(rr.left(), rr.center().y), rr.max);
            let ch_col = col_of(th);
            let cc_col = col_of(tc_);
            p.rect_filled(top, CornerRadius::same(2), ch_col);
            p.rect_filled(bot, CornerRadius::same(2), cc_col);
            p.rect_stroke(rr, CornerRadius::same(4), stroke, StrokeKind::Inside);
            let tec_ink = app_theme::contrast_ink(mix(ch_col, cc_col, 0.5));
            // semiconductor leg bars
            for dx in [-6.0, 6.0] {
                let x = c.x + dx * z.clamp(0.75, 2.0);
                p.line_segment(
                    [Pos2::new(x, rr.top() + 3.0), Pos2::new(x, rr.bottom() - 3.0)],
                    Stroke::new(2.0 * zs, tec_ink),
                );
            }
            p.text(c, Align2::CENTER_CENTER, "TEC", ctx.small.clone(), tec_ink);
        }
        "ref_comp" => {
            let (Some(a), Some(b)) = (
                pin_pos("in").or_else(|| g.pins.first().map(|pn| to(pn.pos))),
                pin_pos("out").or_else(|| g.pins.get(1).map(|pn| to(pn.pos))),
            ) else {
                return;
            };
            p.line_segment([a, b], Stroke::new(2.2 * zs, ctx.wall.gamma_multiply(0.85)));
            let rad = 16.0 * z.clamp(0.8, 2.0);
            let td = pc("out").or_else(|| ch_temp_c(r, g, "discharge temperature", k));
            let col = col_of(td);
            p.circle(c, rad, col, stroke);
            // standard compressor converging triangle lines toward discharge pin
            let u = (b - a) / (b - a).length().max(1.0);
            let nvec = rot(u);
            let ic = ink(col);
            p.line_segment([c - u * rad * 0.55 + nvec * rad * 0.72, c + u * rad * 0.85], Stroke::new(1.8 * zs, ic));
            p.line_segment([c - u * rad * 0.55 - nvec * rad * 0.72, c + u * rad * 0.85], Stroke::new(1.8 * zs, ic));
        }
        "ref_cond" | "ref_evap" => {
            for pn in &g.pins {
                p.line_segment([c, to(pn.pos)], Stroke::new(1.6 * zs.max(1.0), ctx.wall.gamma_multiply(0.8)));
            }
            let t = pc("out")
                .or_else(|| ch_temp_c(r, g, "saturation temperature", k))
                .or_else(|| ch_temp_c(r, g, "refrigerant outlet temperature", k));
            let col = col_of(t);
            let rr = Rect::from_center_size(c, Vec2::new(40.0, 26.0) * z.clamp(0.75, 2.0));
            p.rect(rr, CornerRadius::same(4), col, stroke, StrokeKind::Inside);
            // serpentine coil inside heat exchanger box
            let ic = ink(col);
            let x0 = rr.left() + rr.width() * 0.16;
            let x1 = rr.right() - rr.width() * 0.16;
            let y0 = rr.top() + rr.height() * 0.25;
            let ym = rr.center().y;
            let y1 = rr.bottom() - rr.height() * 0.25;
            p.add(Shape::line(
                vec![
                    Pos2::new(x0, y0),
                    Pos2::new(x1, y0),
                    Pos2::new(x0, ym),
                    Pos2::new(x1, ym),
                    Pos2::new(x0, y1),
                    Pos2::new(x1, y1),
                ],
                Stroke::new(1.5 * zs, ic),
            ));
            let q = comp_heat(r, g, k).unwrap_or(0.0);
            let qa = (q.abs() / cache.h_max).sqrt().min(1.0);
            if heat
                && qa > 0.02
                && let Some(hp) = pin_pos("heat")
            {
                let (s, e) = if g.role == "ref_cond" { (c, hp) } else { (hp, c) };
                arrow(
                    p,
                    s + (e - s) * 0.18,
                    e - (e - s) * 0.18,
                    heat_arrow_col(ctx.dark),
                    1.5 + 3.5 * qa,
                    8.0 * zs.min(1.5),
                );
            }
        }
        "ref_valve" => {
            let (Some(a), Some(b)) = (
                pin_pos("in").or_else(|| g.pins.first().map(|pn| to(pn.pos))),
                pin_pos("out").or_else(|| g.pins.get(1).map(|pn| to(pn.pos))),
            ) else {
                return;
            };
            p.line_segment([a, b], Stroke::new(2.0 * zs, ctx.wall.gamma_multiply(0.85)));
            let u = (b - a) / (b - a).length().max(1.0);
            let nvec = rot(u);
            let s = 11.0 * z.clamp(0.75, 2.0);
            let h = 8.0 * z.clamp(0.75, 2.0);
            let col = col_of(ch_temp_c(r, g, "inlet temperature", k));
            p.add(Shape::convex_polygon(vec![c - u * s + nvec * h, c - u * s - nvec * h, c], col, stroke));
            p.add(Shape::convex_polygon(vec![c + u * s + nvec * h, c + u * s - nvec * h, c], col, stroke));
        }
        "ref_vessel" => {
            for pn in &g.pins {
                p.line_segment([c, to(pn.pos)], Stroke::new(1.5 * zs.max(1.0), ctx.wall));
            }
            let rr = Rect::from_center_size(c, Vec2::new(22.0, 34.0) * z.clamp(0.75, 2.0));
            let t = ch_temp_c(r, g, "temperature", k);
            let col = col_of(t);
            p.rect(rr, CornerRadius::same(8), fill, stroke, StrokeKind::Inside);
            if let Some(lvl) = ch(r, g, "liquid level", k) {
                let f = lvl.clamp(0.05, 0.95);
                let liq = Rect::from_min_max(
                    Pos2::new(rr.left() + 2.0, rr.bottom() - (rr.height() - 4.0) * f),
                    rr.max - Vec2::splat(2.0),
                );
                p.rect_filled(liq, CornerRadius::same(5), col);
            }
            p.rect_stroke(rr, CornerRadius::same(8), stroke, StrokeKind::Inside);
        }
        "ref_ihx" => {
            for pn in &g.pins {
                p.line_segment([c, to(pn.pos)], Stroke::new(1.5 * zs.max(1.0), ctx.wall));
            }
            let rr = Rect::from_center_size(c, Vec2::new(34.0, 22.0) * z.clamp(0.75, 2.0));
            p.rect(rr, CornerRadius::same(4), fill, stroke, StrokeKind::Inside);
            p.line_segment([rr.left_center(), rr.right_center()], Stroke::new(1.3 * zs, ctx.tc));
            arrow(
                p,
                Pos2::new(rr.left() + 5.0, rr.top() + rr.height() * 0.25),
                Pos2::new(rr.right() - 5.0, rr.top() + rr.height() * 0.25),
                ctx.tc,
                1.3,
                5.0 * zs,
            );
            arrow(
                p,
                Pos2::new(rr.right() - 5.0, rr.bottom() - rr.height() * 0.25),
                Pos2::new(rr.left() + 5.0, rr.bottom() - rr.height() * 0.25),
                ctx.tc,
                1.3,
                5.0 * zs,
            );
        }
        "conduction" | "convection" | "radiation" => {
            let (pa, pb) = match g.role.as_str() {
                "conduction" => ("a", "b"),
                "convection" => ("surface", "fluid"),
                _ => ("surface", "env"),
            };
            let (Some(a), Some(b)) = (pin_pos(pa), pin_pos(pb)) else { return };
            p.line_segment([a, b], Stroke::new(1.3 * zs.max(1.0), ctx.wall.gamma_multiply(0.8)));
            let rr = Rect::from_center_size(c, Vec2::new(30.0, 18.0) * z.clamp(0.7, 2.0));
            p.rect(rr, CornerRadius::same(4), fill, stroke, StrokeKind::Inside);
            let sym = match g.role.as_str() {
                "conduction" => views::CONDUCTION,
                "convection" => views::CONVECTION,
                _ => views::RADIATION,
            };
            icons::paint(p, Rect::from_center_size(c, Vec2::splat(14.0 * z.clamp(0.7, 2.0))), sym, ctx.tc);
            let q = ch(r, g, "heat flow", k).unwrap_or(0.0);
            let qa = (q.abs() / cache.h_max).sqrt().min(1.0);
            if heat && qa > 0.02 {
                let u = (b - a) / (b - a).length().max(1.0);
                let n = rot(u) * 9.0 * zs;
                let (s, e) = if q >= 0.0 { (a, b) } else { (b, a) };
                arrow(
                    p,
                    s + n + (e - s) * 0.12,
                    e + n - (e - s) * 0.12,
                    heat_arrow_col(ctx.dark),
                    1.5 + 4.5 * qa,
                    9.0 * zs.min(1.5) + 4.0 * qa,
                );
            }
            // open pins: fluid / environment temperature as a tag
            for pn in &g.pins {
                if pn.net.is_none()
                    && let Some(t) = pc(&pn.name)
                {
                    let q = to(pn.pos) + Vec2::new(pn.dir[0], pn.dir[1]) * 12.0 * zs;
                    let col = col_of(Some(t));
                    let al = if pn.dir[0] > 0.5 {
                        Align2::LEFT_CENTER
                    } else if pn.dir[0] < -0.5 {
                        Align2::RIGHT_CENTER
                    } else {
                        Align2::CENTER_CENTER
                    };
                    let tx = format!("{} {}", if g.role == "radiation" { "env" } else { "air" }, ft(t));
                    let gl = p.layout_no_wrap(tx, ctx.small.clone(), ink(col));
                    let rr = al.anchor_size(q, gl.size());
                    p.rect_filled(rr.expand(3.0), CornerRadius::same(4), col);
                    p.galley(rr.min, gl, ink(col));
                }
            }
        }
        "fixed" => {
            let t = g.pins.first().and_then(|pn| net_c(tv, k, pn.net));
            let col = col_of(t);
            let rr = Rect::from_center_size(c, half * 1.2);
            for pn in &g.pins {
                p.line_segment([c, to(pn.pos)], Stroke::new(1.3 * zs.max(1.0), ctx.wall));
            }
            p.rect(rr, CornerRadius::same(4), col, stroke, StrokeKind::Inside);
            p.text(c, Align2::CENTER_CENTER, "T", ctx.font.clone(), ink(col));
        }
        _ => {
            // heat source or electrical component with a heat interface: colored by its temperature, glow ∝ dissipation
            let t = g.pins.first().and_then(|pn| net_c(tv, k, pn.net));
            let hcol = heat_arrow_col(ctx.dark);
            let col = if g.role == "device" { col_of(t) } else { mix(fill, hcol, 0.4) };
            let pw = if g.role == "device" { ch(r, g, "power", k) } else { ch(r, g, "heat flow", k) }.unwrap_or(0.0);
            let a = (pw.max(0.0) / cache.p_max).sqrt().min(1.0);
            for pn in &g.pins {
                p.line_segment([c, to(pn.pos)], Stroke::new(1.3 * zs.max(1.0), ctx.wall));
            }
            let rr = Rect::from_center_size(c, half * 1.3);
            if a > 0.02 {
                let glow_a = if ctx.dark { (40.0 + 90.0 * a) as u8 } else { (55.0 + 100.0 * a) as u8 };
                p.rect_filled(
                    rr.expand((3.0 + 8.0 * a) * zs),
                    CornerRadius::same(8),
                    Color32::from_rgba_unmultiplied(hcol.r(), hcol.g(), hcol.b(), glow_a),
                );
            }
            p.rect(rr, CornerRadius::same(4), col, stroke, StrokeKind::Inside);
            if g.role == "device" {
                p.text(c, Align2::CENTER_CENTER, "Ω", ctx.font.clone(), ink(col));
            } else {
                icons::paint(
                    p,
                    Rect::from_center_size(c, Vec2::splat(rr.width().min(rr.height()) * 0.8)),
                    views::HEAT_SOURCE,
                    ink(col),
                );
            }
        }
    }
}

/// Title of the shown state.
fn state_title(r: &CaseResult, k: usize) -> String {
    match r.kind {
        omp::model::StudyKind::Static => {
            format!("{} · {}", r.case_name, if k == 0 { "initial state" } else { "equilibrium" })
        }
        omp::model::StudyKind::Transient => {
            format!("{} · t = {}", r.case_name, viewkit::fmt_time(r.time.get(k).copied().unwrap_or(0.0)))
        }
        _ => format!("{} · base state", r.case_name),
    }
}

/// Channels worth a graph per glyph class, in the order they are listed (the others follow).
fn preferred(g: &ThermGeo) -> &'static [&'static str] {
    match g.role.as_str() {
        "mass" | "fe_solid" => &["temperature (°C)", "temperature", "heat flow"],
        "pump" => {
            &["flow rate", "speed", "shaft power", "temperature in", "temperature out", "enthalpy flow (rel. 0 °C)"]
        }
        "pipe" => &["flow rate", "temperature in", "temperature out", "enthalpy flow (rel. 0 °C)"],
        "heat_pipe" => &["heat flow", "evaporator temperature", "condenser temperature"],
        "peltier" => {
            &["heat transferred", "back-conduction heat flow", "hot node temperature", "cold node temperature"]
        }
        "ref_comp" => &[
            "COP cooling",
            "cooling capacity",
            "heating capacity",
            "shaft power",
            "electrical power",
            "suction pressure",
            "discharge pressure",
            "mass flow",
        ],
        "ref_cond" => &[
            "heat rejected",
            "saturation temperature",
            "refrigerant outlet temperature",
            "outlet subcooling",
            "secondary inlet temperature",
        ],
        "ref_evap" => &[
            "heat absorbed",
            "saturation temperature",
            "refrigerant outlet temperature",
            "outlet superheat",
            "secondary inlet temperature",
        ],
        "ref_valve" => &["mass flow", "pressure drop", "outlet quality", "opening", "inlet subcooling"],
        "ref_vessel" => &["pressure", "temperature", "liquid level", "refrigerant mass"],
        "ref_ihx" => &["heat flow"],
        "conduction" => &["heat flow", "temperature a", "temperature b"],
        "convection" | "radiation" => {
            &["heat flow", "surface temperature", "fluid temperature", "environment temperature"]
        }
        "source" => &["heat flow", "temperature"],
        "fixed" => &["heat flow out"],
        _ => &["power", "temperature", "current", "resistance"],
    }
}

/// Quantities of part `ci`: its recorded channels (temperatures in °C) and the temperature of the thermal
/// node at each of its pins; the first two of the preferred list are the defaults.
fn qtys(r: &CaseResult, tv: &ThermViz, ci: usize) -> Vec<Qty> {
    let g = &tv.layout.comps[ci];
    let unit = |n: &str| -> String {
        let u =
            g.ch.iter()
                .find(|x| x.0 == n)
                .and_then(|x| r.channels.get(x.1))
                .map(|c| c.unit.clone())
                .unwrap_or_default();
        if (u == "K" && n.contains("temperature")) || u.contains("°C") { "°C".to_string() } else { u }
    };
    let mut names: Vec<&str> = preferred(g).iter().copied().filter(|n| g.ch.iter().any(|c| c.0 == *n)).collect();
    let rest: Vec<&str> = g.ch.iter().map(|c| c.0.as_str()).filter(|n| !names.contains(n)).collect();
    names.extend(rest);
    // a kelvin channel with a °C twin is listed once
    let all: Vec<&str> = names.clone();
    names.retain(|n| {
        !(unit(n) == "°C" && r.channels.iter().any(|c| c.comp == g.name && c.name == format!("{n} (°C)")))
            || all.is_empty()
    });
    let mut out: Vec<Qty> = names.into_iter().map(|n| Qty::new(n, n, unit(n))).collect();
    for p in g.pins.iter().filter(|p| p.net.is_some()) {
        out.push(Qty::new(format!("@net:{}", p.name), format!("node temperature at {}", p.name), "°C"));
    }
    for q in out.iter_mut().take(2) {
        q.primary = true;
    }
    for q in &mut out {
        let pts = series(r, tv, ci, &q.key);
        q.near_zero = viewkit::is_near_zero_iter(pts.iter().map(|p| p[1]));
    }
    out
}

/// Samples `[t, value]` of quantity `key` of part `ci` (temperatures in °C).
fn series(r: &CaseResult, tv: &ThermViz, ci: usize, key: &str) -> Vec<[f64; 2]> {
    let g = &tv.layout.comps[ci];
    if let Some(pin) = key.strip_prefix("@net:") {
        let net = g.pins.iter().find(|p| p.name == pin).and_then(|p| p.net);
        return tv
            .temp
            .iter()
            .zip(&r.time)
            .filter_map(|(row, t)| net.and_then(|n| row.get(n)).map(|v| [*t, (*v - K0) as f64]))
            .collect();
    }
    let Some(i) = g.ch.iter().find(|x| x.0 == key).map(|x| x.1) else { return vec![] };
    let off = if r.channels[i].unit == "K" && r.channels[i].name.contains("temperature") { -273.15 } else { 0.0 };
    r.time.iter().zip(r.data.get(i).map(|d| d.as_slice()).unwrap_or(&[])).map(|(t, y)| [*t, *y + off]).collect()
}

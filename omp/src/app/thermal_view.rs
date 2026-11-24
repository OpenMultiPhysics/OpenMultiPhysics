//! Thermal view: the heat transfer network and its coolant loops on the model-map layout.
//! Thermal masses, connection lines and pipes are colored by temperature (one scale for the whole
//! run); coolant flows are pipes (or a pump with a spinning impeller) with dots moving along them at
//! a speed that follows the flow rate and carrying the temperature of the fluid; conduction,
//! convection and radiation paths carry orange arrows for the heat flow (width ∝ √|Q|); heat sources
//! and electrical components with a heat port show their dissipation as a glow. Below: the
//! temperature profile around the coolant ring at the shown frame (with the peak over the run) and
//! the checked quantities. The tree lists every part as a collapsible node with its quantities
//! (temperatures, heat flow, flow rate, power, node temperatures at its pins, ...) nested under it
//! (opened for the selected part or one with quantities checked). Transient runs plot them as traces
//! (one plot per unit); static (steady-state) runs show the schematic at the initial or steady state with a
//! value table and bars, and the base state of modal / frequency studies the same. Hovering a graph or a
//! part lists the values at the pointer.

use super::icons::{self, views};
use super::viewkit::{self, along, arrow, legend, mix, poly_dist, poly_len, rot, theme, tip, Cam, QSel, Qty, StatRow, Trace};
use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind, Vec2};
use egui_plot::{Line, LineStyle, PlotPoints, Points};
use omp::model::fmt_num;
use omp::run::CaseResult;
use omp::thermviz::{ThermGeo, ThermViz};
use std::f32::consts::TAU;

const K0: f32 = 273.15;
const DOT_GAP: f32 = 15.0;

struct Cache {
    key: (usize, usize, usize),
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
    cam: Cam,
    cache: Option<Cache>,
    /// moving dots of every component: phase [gaps]
    phase: Vec<f32>,
}

impl Default for ThermView {
    fn default() -> Self {
        ThermView { qs: QSel::default(), flows: true, heat: true, labels: true, values: true, panel: true, sel: None, cam: Cam::default(), cache: None, phase: vec![] }
    }
}

pub fn has_data(r: &CaseResult) -> bool {
    r.therm.as_ref().is_some_and(|t| !t.layout.comps.is_empty() && !t.temp.is_empty())
}

pub fn times(r: &CaseResult) -> Vec<f64> {
    r.time.clone()
}

/// Whether the case has a coolant ring (the Thermal view then opens by default).
pub fn has_loop(r: &CaseResult) -> bool {
    r.therm.as_ref().is_some_and(|t| !t.layout.ring.is_empty())
}

fn ch(r: &CaseResult, g: &ThermGeo, name: &str, k: usize) -> Option<f32> {
    let i = g.ch.iter().find(|x| x.0 == name)?.1;
    r.data.get(i).and_then(|d| d.get(k)).map(|v| *v as f32).filter(|v| v.is_finite())
}

fn ch_max(r: &CaseResult, g: &ThermGeo, name: &str) -> f32 {
    let Some(i) = g.ch.iter().find(|x| x.0 == name).map(|x| x.1) else { return 0.0 };
    r.data.get(i).map(|d| d.iter().fold(0.0f64, |m, v| if v.is_finite() { m.max(v.abs()) } else { m }) as f32).unwrap_or(0.0)
}

/// Temperature of a thermal node at a frame [°C].
fn net_c(tv: &ThermViz, k: usize, net: Option<usize>) -> Option<f32> {
    net.and_then(|n| tv.temp.get(k).and_then(|r| r.get(n))).map(|t| t - K0)
}

/// Temperature at a pin [°C]: its node, or for an open convection / radiation pin the fluid / environment temperature.
fn pin_c(r: &CaseResult, tv: &ThermViz, g: &ThermGeo, pin: &str, k: usize) -> Option<f32> {
    let p = g.pins.iter().find(|p| p.name == pin)?;
    net_c(tv, k, p.net).or_else(|| match (g.kind.as_str(), pin) {
        ("th_convection", "fluid") => ch(r, g, "fluid temperature", k),
        ("th_radiation", "env") => ch(r, g, "environment temperature", k),
        _ => None,
    }
    .map(|t| t - K0))
}

/// Temperature colormap on 0..1: blue → cyan → green → amber → red.
fn cm(t: f32) -> Color32 {
    const S: [(f32, [u8; 3]); 5] = [(0.0, [66, 105, 232]), (0.25, [46, 188, 226]), (0.5, [116, 208, 108]), (0.75, [250, 198, 66]), (1.0, [234, 64, 52])];
    let t = t.clamp(0.0, 1.0);
    for w in S.windows(2) {
        if t <= w[1].0 {
            let u = (t - w[0].0) / (w[1].0 - w[0].0);
            return mix(Color32::from_rgb(w[0].1[0], w[0].1[1], w[0].1[2]), Color32::from_rgb(w[1].1[0], w[1].1[1], w[1].1[2]), u);
        }
    }
    Color32::from_rgb(234, 64, 52)
}

fn ink(bg: Color32) -> Color32 {
    let l = 0.299 * bg.r() as f32 + 0.587 * bg.g() as f32 + 0.114 * bg.b() as f32;
    if l > 135.0 { Color32::from_gray(20) } else { Color32::from_gray(245) }
}

impl ThermView {
    pub fn refit(&mut self) {
        self.cam.fitted = false;
        self.sel = None;
        self.cache = None;
        self.qs.reset();
    }

    pub fn refit_view(&mut self) {
        self.cam.fitted = false;
    }

    fn ensure_cache(&mut self, case: usize, r: &CaseResult, tv: &ThermViz) {
        let key = (case, tv.temp.len(), tv.layout.comps.len());
        if self.cache.as_ref().map(|c| c.key) == Some(key) {
            return;
        }
        let nn = tv.layout.nets.len();
        let mut peak = vec![f32::NEG_INFINITY; nn];
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        // only nodes that a pin sits on set the scale (an open fluid pin has no node)
        let mut used = vec![false; nn];
        for g in &tv.layout.comps {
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
        let l = &tv.layout;
        let q_max = l.comps.iter().filter(|g| g.kind == "th_flow").map(|g| ch_max(r, g, "flow rate")).fold(0.0, f32::max);
        let h_max = l.comps.iter().filter(|g| matches!(g.role.as_str(), "conduction" | "convection" | "radiation")).map(|g| ch_max(r, g, "heat flow")).fold(0.0, f32::max).max(1e-9);
        let p_max = l.comps.iter().map(|g| ch_max(r, g, if g.role == "device" { "power" } else { "heat flow" })).fold(0.0, f32::max).max(1e-9);
        self.cache = Some(Cache { key, lo, hi, q_max, h_max, p_max, peak });
        if self.sel.is_none() {
            // the hottest component is shown until another one is picked
            self.sel = l.ring.first().copied().or(Some(0));
        }
        if self.phase.len() != l.comps.len() {
            self.phase = vec![0.0; l.comps.len()];
        }
    }

    pub fn tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        let Some(tv) = &r.therm else { return };
        ui.label(RichText::new("Display").strong());
        ui.checkbox(&mut self.flows, "coolant flow animation").on_hover_text("Dots moving along the pipes at a speed that follows the flow rate; pump impellers spin");
        ui.checkbox(&mut self.heat, "heat flow arrows").on_hover_text("Orange arrows on conduction, convection and radiation paths, width ∝ √|Q|");
        ui.checkbox(&mut self.labels, "labels");
        ui.checkbox(&mut self.values, "values").on_hover_text("Temperature, flow rate and heat flow next to the parts");
        ui.checkbox(&mut self.panel, "graphs").on_hover_text("Temperature profile around the coolant ring and the plots of the checked quantities");
        ui.separator();
        let l = &tv.layout;
        if !l.ring.is_empty() {
            ui.label(RichText::new("Coolant path").strong());
            for (i, c) in l.ring.iter().enumerate() {
                let g = &l.comps[*c];
                let txt = format!("{}. {} — {}", i + 1, g.name, if g.role == "pump" { "pump" } else { "line" });
                if ui.selectable_label(self.sel == Some(*c), txt).clicked() {
                    self.sel = Some(*c);
                }
            }
            ui.separator();
        }
        ui.label(RichText::new("Components").strong());
        if let Some(ci) = self.sel.filter(|c| *c < l.comps.len()) {
            self.qs.ensure_defaults(ci, &qtys(r, tv, ci));
        }
        self.qs.track(self.sel);
        for (i, g) in l.comps.iter().enumerate() {
            if self.qs.node(ui, i, &format!("{} — {}", g.name, g.kind), self.sel == Some(i), &|| qtys(r, tv, i)) {
                self.sel = Some(i);
            }
        }
        ui.separator();
        ui.label(
            RichText::new(
                "Colors show the temperature (one scale for the whole run). Dots move along the coolant pipes in the direction of the flow, faster for a higher flow rate; orange arrows show the heat flowing through conduction, convection and radiation paths. Click a part (or open its node) and tick quantities to plot them, hover the schematic and the graphs for values, drag to pan, scroll to zoom.",
            )
            .small()
            .weak(),
        );
    }

    pub fn show(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, k: usize) {
        let Some(tv) = &r.therm else { return };
        if !has_data(r) {
            ui.label(RichText::new("No thermal states were stored for this run.").weak());
            return;
        }
        self.ensure_cache(case, r, tv);
        let k = k.min(tv.temp.len() - 1);
        if let Some(ci) = self.sel.filter(|c| *c < tv.layout.comps.len()) {
            self.qs.ensure_defaults(ci, &qtys(r, tv, ci));
        }
        let lay = &tv.layout;

        // dots move in real time, at a speed that follows the flow rate of the shown frame
        let dt = ui.ctx().input(|i| i.stable_dt).min(0.1);
        let q_max = self.cache.as_ref().map(|c| c.q_max).unwrap_or(0.0).max(1e-9);
        let mut moving = false;
        for (ci, g) in lay.comps.iter().enumerate() {
            if g.kind != "th_flow" {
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

        let panel_h = if self.panel { (ui.available_height() * 0.36).clamp(170.0, 300.0) } else { 0.0 };
        let avail = ui.available_size() - Vec2::new(0.0, panel_h + if panel_h > 0.0 { 6.0 } else { 0.0 });
        let (resp, painter) = ui.allocate_painter(avail.max(Vec2::new(200.0, 160.0)), Sense::click_and_drag());
        let rect = resp.rect;
        let dark = ui.visuals().dark_mode;
        let (bg, tc, wall) = theme(dark);
        painter.rect_filled(rect, 0.0, bg);
        self.cam.handle(ui, &resp, lay.lo, lay.hi, 70.0);
        let (zoom, pan, origin) = (self.cam.zoom, self.cam.pan, rect.min);
        let to = move |p: [f32; 2]| -> Pos2 { origin + pan + Vec2::new(p[0], p[1]) * zoom };
        let painter = painter.with_clip_rect(rect);
        let pointer = resp.hover_pos();
        let zs = zoom.sqrt();
        let small = FontId::proportional((9.5 * zs).clamp(8.0, 12.0));
        let font = FontId::proportional((11.0 * zs).clamp(9.0, 14.0));
        let col_of = |t: Option<f32>| t.map(|t| cm((t - cache.lo) / (cache.hi - cache.lo))).unwrap_or(wall.gamma_multiply(0.6));
        let flow_q = |ci: usize| ch(r, &lay.comps[ci], "flow rate", k).unwrap_or(0.0).max(0.0);
        let mut tips: Vec<(f32, String)> = vec![];

        // ------------------------------------------------------------ heat-port connections (colored by the node temperature)
        for l in &lay.links {
            let pts: Vec<Pos2> = l.pts.iter().map(|p| to(*p)).collect();
            let t = net_c(tv, k, l.net);
            let base = col_of(t);
            let stream = l.stream.map(|(c, out)| (c, out, flow_q(c)));
            let flowing = stream.is_some_and(|s| s.2 > 1e-9);
            let w = if flowing { (3.0 + 4.5 * (stream.unwrap().2 / q_max).sqrt()) * zs.min(1.6) } else { (2.0 * zs).max(1.2) };
            if flowing {
                painter.add(Shape::line(pts.clone(), Stroke::new(w + 2.5, wall.gamma_multiply(0.55))));
            }
            painter.add(Shape::line(pts.clone(), Stroke::new(w, base)));
            if let (true, Some((c, is_out, _))) = (self.flows && flowing, stream) {
                let flow_at_start = l.a.0 == c;
                let rev = flow_at_start != is_out;
                dots(&painter, &pts, phase[c], (DOT_GAP * zoom).max(11.0), rev, (1.4 + 1.2 * (stream.unwrap().2 / q_max).sqrt()) * zs, ink(base));
            }
            let d = poly_dist(pointer.unwrap_or(Pos2::new(-1e5, -1e5)), &pts);
            if d < 6.0 {
                let nm = l.net.and_then(|n| lay.nets.get(n)).cloned().unwrap_or_default();
                let mut s = format!("{}.{} – {}.{}\nnode {nm}: {} °C", lay.comps[l.a.0].name, lay.comps[l.a.0].pins[l.a.1].name, lay.comps[l.b.0].name, lay.comps[l.b.0].pins[l.b.1].name, t.map(|t| fmt_num((t * 10.0).round() as f64 / 10.0)).unwrap_or_default());
                if let Some((c, _, q)) = stream {
                    s += &format!("\ncoolant flow {} L/min ({})", fmt_num((q * 100.0).round() as f64 / 100.0), lay.comps[c].name);
                }
                tips.push((d + 4.0, s));
            }
        }

        // ------------------------------------------------------------ components
        let ctx = Ctx { p: &painter, zoom, dark, tc, wall, font: font.clone(), small: small.clone() };
        let mut hit: Option<(usize, f32)> = None;
        for (ci, g) in lay.comps.iter().enumerate() {
            draw_comp(&ctx, r, tv, cache, ci, g, k, &to, phase[ci], self.flows, self.heat, &col_of);
            let c = to(g.pos);
            let box_ = Rect::from_center_size(c, Vec2::new(g.size[0], g.size[1]) * zoom);
            if self.sel == Some(ci) {
                painter.rect_stroke(box_.expand(2.0), CornerRadius::same(6), Stroke::new(1.5, Color32::from_rgb(255, 210, 60)), StrokeKind::Outside);
            }
            if let Some(p) = pointer
                && box_.contains(p) {
                    let d = (p - c).length();
                    if hit.is_none_or(|h| d < h.1) {
                        hit = Some((ci, d));
                    }
                }
            if self.labels {
                let path = matches!(g.role.as_str(), "conduction" | "convection" | "radiation");
                let mut t = if path && self.values { String::new() } else { g.name.clone() };
                if self.values {
                    t += &value_text(r, tv, g, k);
                    if path {
                        t = t.trim_start().to_string();
                    }
                }
                let gl = painter.layout_no_wrap(t, small.clone(), tc);
                let rr = Align2::CENTER_BOTTOM.anchor_size(Pos2::new(c.x, box_.top() - 2.0), gl.size());
                painter.rect_filled(rr.expand(2.0), CornerRadius::same(3), if dark { Color32::from_rgba_unmultiplied(24, 26, 30, 205) } else { Color32::from_rgba_unmultiplied(246, 247, 249, 205) });
                painter.galley(rr.min, gl, tc);
            }
        }
        if let Some((ci, _)) = hit {
            let g = &lay.comps[ci];
            let mut s = format!("{}  ({})", g.name, g.kind);
            for pin in &g.pins {
                if let Some(t) = pin_c(r, tv, g, &pin.name, k) {
                    s += &format!("\n{} temperature: {} °C", pin.name, fmt_num((t * 10.0).round() as f64 / 10.0));
                }
            }
            for (n, i) in g.ch.iter().take(14) {
                if n.contains("temperature") && !n.contains("(°C)") && r.channels[*i].unit == "K" {
                    continue;
                }
                if let Some(v) = r.data.get(*i).and_then(|d| d.get(k)) {
                    s += &format!("\n{n}: {} {}", fmt_num(*v), r.channels[*i].unit);
                }
            }
            tips.push((0.0, s));
            if resp.clicked() {
                self.sel = Some(ci);
            }
        } else if resp.clicked() && tips.is_empty() {
            self.sel = None;
        }

        // ------------------------------------------------------------ header, legends, summary
        painter.text(rect.left_top() + Vec2::new(10.0, 8.0), Align2::LEFT_TOP, state_title(r, k), FontId::proportional(13.0), tc);
        painter.text(rect.left_top() + Vec2::new(10.0, 26.0), Align2::LEFT_TOP, summary(r, tv, k), FontId::proportional(11.5), tc.gamma_multiply(0.85));
        let (lo, hi) = (cache.lo, cache.hi);
        legend(&painter, rect, "°C", lo, hi, tc, &move |v| cm((v - lo) / (hi - lo)));
        let ly = rect.bottom() - 40.0;
        painter.circle_filled(Pos2::new(rect.left() + 18.0, ly), 3.0, tc);
        painter.text(Pos2::new(rect.left() + 28.0, ly), Align2::LEFT_CENTER, "coolant flow (speed ∝ flow rate)", FontId::proportional(11.0), tc);
        arrow(&painter, Pos2::new(rect.left() + 11.0, ly + 16.0), Pos2::new(rect.left() + 25.0, ly + 16.0), Color32::from_rgb(255, 150, 50), 2.0, 7.0);
        painter.text(Pos2::new(rect.left() + 30.0, ly + 16.0), Align2::LEFT_CENTER, "heat flow (width ∝ √|Q|)", FontId::proportional(11.0), tc);
        if let (Some(p), Some((_, t))) = (pointer, tips.iter().min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))) {
            tip(&painter, rect, p, t, dark);
        }

        if panel_h > 0.0 {
            ui.add_space(6.0);
            self.graph_panel(ui, r, tv, k, panel_h);
        }
    }

    /// Temperature profile around the coolant ring and the graphs of the selected component.
    fn graph_panel(&self, ui: &mut egui::Ui, r: &CaseResult, tv: &ThermViz, k: usize, h: f32) {
        let lay = &tv.layout;
        let cache = self.cache.as_ref().unwrap();
        let ring_nets = ring_nets(tv);
        let gap = ui.spacing().item_spacing.x;
        let w_prof = if ring_nets.len() > 1 { (ui.available_width() * 0.34).clamp(220.0, 520.0) } else { 0.0 };
        let wd = (ui.available_width() - w_prof - gap * 2.0).max(150.0);
        let ph = (h - 30.0).max(80.0);
        let t = &r.time;
        ui.horizontal_top(|ui| {
            if w_prof > 0.0 {
                ui.vertical(|ui| {
                    ui.set_width(w_prof);
                    let q = lay.ring.first().and_then(|c| ch(r, &lay.comps[*c], "flow rate", k)).unwrap_or(0.0);
                    let temps: Vec<f32> = ring_nets.iter().map(|n| net_c(tv, k, Some(*n)).unwrap_or(0.0)).collect();
                    let dtl = temps.iter().cloned().fold(f32::NEG_INFINITY, f32::max) - temps.iter().cloned().fold(f32::INFINITY, f32::min);
                    ui.label(RichText::new(format!("Coolant loop: {} L/min, ΔT around the loop {} K", fmt_num((q * 100.0).round() as f64 / 100.0), fmt_num((dtl * 10.0).round() as f64 / 10.0))).small().strong());
                    let names: Vec<String> = ring_nets.iter().map(|n| lay.nets.get(*n).cloned().unwrap_or_default()).collect();
                    // axis labels must not overlap: long names are cut (the tooltip has the full name)
                    let nm: Vec<String> = names.iter().map(|n| if n.chars().count() > 9 { format!("{}…", n.chars().take(8).collect::<String>()) } else { n.clone() }).collect();
                    // temperatures in the unit chosen on the axis chip (native: °C)
                    let ys = viewkit::UnitSel::get(ui.ctx(), "°C");
                    let now: Vec<[f64; 2]> = temps.iter().enumerate().map(|(i, v)| [i as f64, ys.v(*v as f64)]).collect();
                    let peak: Vec<[f64; 2]> = ring_nets.iter().enumerate().map(|(i, n)| [i as f64, ys.v(cache.peak.get(*n).copied().unwrap_or(0.0) as f64)]).collect();
                    let t0: Vec<[f64; 2]> = ring_nets.iter().enumerate().map(|(i, n)| [i as f64, ys.v(net_c(tv, 0, Some(*n)).unwrap_or(0.0) as f64)]).collect();
                    let n_pts = names.len() as f64;
                    let n_nodes = names.len();
                    let resp = viewkit::with_legend(ui, viewkit::plot(("therm_profile", &ys.shown)).width(w_prof).height(ph))
                        .x_axis_formatter(|_, _| String::new())
                        .x_grid_spacer(move |_| (0..n_nodes).map(|i| egui_plot::GridMark { value: i as f64, step_size: 1.0 }).collect())
                        .show(ui, |pu| {
                            pu.line(Line::new("start of the run", PlotPoints::from(t0)).color(Color32::from_gray(130)).style(LineStyle::dashed_dense()).allow_hover(false));
                            pu.line(Line::new("peak over the run", PlotPoints::from(peak.clone())).color(Color32::from_rgb(236, 128, 72)).style(LineStyle::dashed_loose()).allow_hover(false));
                            pu.line(Line::new(format!("t = {} s", fmt_num(t[k])), PlotPoints::from(now.clone())).color(Color32::from_rgb(86, 156, 236)).width(2.2).allow_hover(false));
                            pu.points(Points::new("", PlotPoints::from(now.clone())).color(Color32::from_rgb(86, 156, 236)).radius(3.5).filled(true).allow_hover(false));
                            for (i, nme) in nm.iter().enumerate() {
                                pu.text(egui_plot::Text::new("", egui_plot::PlotPoint::new(i as f64, now[i][1]), RichText::new(nme.clone()).small()).anchor(Align2::CENTER_BOTTOM).allow_hover(false));
                            }
                            pu.set_plot_bounds_x(-0.5..=n_pts - 0.5);
                        });
                    // tooltip: node under the pointer with its temperature now, at the start and at its peak
                    let frame = *resp.transform.frame();
                    if let Some(p) = ui.input(|i| i.pointer.hover_pos()).filter(|p| frame.contains(*p)) {
                        let x = resp.transform.value_from_position(p).x;
                        let i = (x.round().max(0.0) as usize).min(names.len() - 1);
                        let painter = ui.painter_at(frame);
                        let px = resp.transform.position_from_point_x(i as f64);
                        painter.line_segment([Pos2::new(px, frame.top()), Pos2::new(px, frame.bottom())], Stroke::new(1.0, Color32::from_white_alpha(80)));
                        let un = &ys.shown;
                        let s = format!("{}\nnow {} {un}\npeak {} {un}\nstart {} {un}", names[i], fmt_num((now[i][1] * 10.0).round() / 10.0), fmt_num((peak[i][1] * 10.0).round() / 10.0), fmt_num((ys.v(tv.temp[0].get(ring_nets[i]).map(|t| (t - K0) as f64).unwrap_or(0.0)) * 10.0).round() / 10.0));
                        tip(&painter, frame, p, &s, ui.visuals().dark_mode);
                    }
                    viewkit::axis_chips(ui, &resp.response, &resp.transform, None, Some(("", "°C")));
                });
            }
            let nc = lay.comps.len();
            let items: Vec<(usize, String)> = self.qs.items_for(self.sel).into_iter().filter(|(c, _)| *c < nc).collect();
            let info = |ci: usize, key: &str| -> (String, Qty) {
                let q = qtys(r, tv, ci, ).into_iter().find(|q| q.key == key).unwrap_or_else(|| Qty::new(key, key, ""));
                (format!("{}: {}", lay.comps[ci].name, q.name), q)
            };
            ui.vertical(|ui| {
                ui.set_width(wd);
                if r.kind != omp::model::StudyKind::Transient || tv.temp.len() < 2 {
                    let cols: &[&str] = match r.kind {
                        omp::model::StudyKind::Static => &["initial", "steady state"],
                        _ => &["base state"],
                    };
                    let rows: Vec<StatRow> = items
                        .iter()
                        .enumerate()
                        .map(|(n, (ci, key))| {
                            let (l, q) = info(*ci, key);
                            StatRow { label: l, unit: q.unit, vals: series(r, tv, *ci, key).iter().map(|p| p[1]).collect(), color: viewkit::pal(n) }
                        })
                        .collect();
                    viewkit::static_panel(ui, "therm_static", cols, &rows, h - 6.0);
                } else {
                    let traces: Vec<Trace> = items
                        .iter()
                        .enumerate()
                        .map(|(n, (ci, key))| {
                            let (l, q) = info(*ci, key);
                            Trace { label: l, unit: q.unit, pts: series(r, tv, *ci, key), color: viewkit::pal(n) }
                        })
                        .collect();
                    viewkit::trace_plots(ui, "therm_trace", &traces, ("time", "s"), t.get(k).copied(), h - 6.0);
                }
            });
        });
    }
}

/// Thermal nodes around the coolant ring in flow order (the inlet of the pump first, then the outlet of every stream).
fn ring_nets(tv: &ThermViz) -> Vec<usize> {
    let l = &tv.layout;
    let pin = |c: usize, n: &str| l.comps[c].pins.iter().find(|p| p.name == n).and_then(|p| p.net);
    let mut v: Vec<usize> = vec![];
    if let Some(n) = l.ring.first().and_then(|c| pin(*c, "in")) {
        v.push(n);
    }
    for c in &l.ring {
        if let Some(n) = pin(*c, "out") {
            v.push(n);
        }
    }
    v
}

/// One-line summary of the shown frame: heat generated, coolant flow, hottest part.
fn summary(r: &CaseResult, tv: &ThermViz, k: usize) -> String {
    let l = &tv.layout;
    let heat: f32 = l.comps.iter().map(|g| if g.role == "device" { ch(r, g, "power", k).unwrap_or(0.0) } else if g.role == "source" { ch(r, g, "heat flow", k).unwrap_or(0.0) } else { 0.0 }).sum();
    let mut s = format!("heat generated {} W", fmt_num(heat.round() as f64));
    if let Some(q) = l.ring.first().and_then(|c| ch(r, &l.comps[*c], "flow rate", k)) {
        s += &format!(" · coolant flow {} L/min", fmt_num((q * 100.0).round() as f64 / 100.0));
    }
    let hot = tv.temp[k].iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal));
    if let Some((n, t)) = hot {
        s += &format!(" · hottest node {} {} °C", l.nets.get(n).cloned().unwrap_or_default(), fmt_num(((t - K0) * 10.0).round() as f64 / 10.0));
    }
    s
}

/// Short value text under a part's name.
fn value_text(r: &CaseResult, tv: &ThermViz, g: &ThermGeo, k: usize) -> String {
    let f1 = |v: f32| fmt_num((v as f64 * 10.0).round() / 10.0);
    match g.role.as_str() {
        "pump" | "pipe" => format!("\n{} L/min", ch(r, g, "flow rate", k).map(|q| fmt_num((q as f64 * 100.0).round() / 100.0)).unwrap_or_default()),
        "conduction" | "convection" | "radiation" => ch(r, g, "heat flow", k).map(|q| format!("\n{} W", f1(q))).unwrap_or_default(),
        "device" => {
            let t = g.pins.first().and_then(|p| net_c(tv, k, p.net));
            format!("\n{} W · {} °C", ch(r, g, "power", k).map(|p| fmt_num((p as f64 * 10.0).round() / 10.0)).unwrap_or_default(), t.map(f1).unwrap_or_default())
        }
        "source" => ch(r, g, "heat flow", k).map(|q| format!("\n{} W", f1(q))).unwrap_or_default(),
        "fixed" => g.pins.first().and_then(|p| net_c(tv, k, p.net)).map(|t| format!("\n{} °C", f1(t))).unwrap_or_default(),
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
}

#[allow(clippy::too_many_arguments)]
fn draw_comp(ctx: &Ctx, r: &CaseResult, tv: &ThermViz, cache: &Cache, ci: usize, g: &ThermGeo, k: usize, to: &dyn Fn([f32; 2]) -> Pos2, phase: f32, flows: bool, heat: bool, col_of: &dyn Fn(Option<f32>) -> Color32) {
    let _ = ci;
    let p = ctx.p;
    let z = ctx.zoom;
    let zs = z.sqrt();
    let c = to(g.pos);
    let stroke = Stroke::new((1.8 * zs).clamp(1.2, 3.4), ctx.tc);
    let fill = if ctx.dark { Color32::from_rgb(38, 42, 52) } else { Color32::from_rgb(228, 232, 242) };
    let half = Vec2::new(g.size[0], g.size[1]) * 0.5 * z;
    let pin_pos = |name: &str| g.pins.iter().find(|x| x.name == name).map(|x| to(x.pos));
    let pc = |n: &str| pin_c(r, tv, g, n, k);
    match g.role.as_str() {
        "mass" => {
            let t = g.pins.first().and_then(|pn| net_c(tv, k, pn.net));
            let col = col_of(t);
            let rr = Rect::from_center_size(c, half * 1.75);
            p.rect(rr, CornerRadius::same(7), col, stroke, StrokeKind::Inside);
            let tcol = ink(col);
            if let Some(t) = t {
                p.text(c, Align2::CENTER_CENTER, format!("{} °C", fmt_num((t as f64 * 10.0).round() / 10.0)), ctx.font.clone(), tcol);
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
                let col = col_of(to_);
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
            let _ = rot;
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
                arrow(p, s + n + (e - s) * 0.12, e + n - (e - s) * 0.12, Color32::from_rgb(255, 150, 50), 1.5 + 4.5 * qa, 9.0 * zs.min(1.5) + 4.0 * qa);
            }
            // open pins: fluid / environment temperature as a tag
            for pn in &g.pins {
                if pn.net.is_none()
                    && let Some(t) = pc(&pn.name) {
                        let q = to(pn.pos) + Vec2::new(pn.dir[0], pn.dir[1]) * 12.0 * zs;
                        let col = col_of(Some(t));
                        let al = if pn.dir[0] > 0.5 { Align2::LEFT_CENTER } else if pn.dir[0] < -0.5 { Align2::RIGHT_CENTER } else { Align2::CENTER_CENTER };
                        let tx = format!("{} {} °C", if g.role == "radiation" { "env" } else { "air" }, fmt_num((t as f64 * 10.0).round() / 10.0));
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
            // heat source or electrical component with a heat port: colored by its temperature, glow ∝ dissipation
            let t = g.pins.first().and_then(|pn| net_c(tv, k, pn.net));
            let col = if g.role == "device" { col_of(t) } else { mix(fill, Color32::from_rgb(255, 150, 50), 0.4) };
            let pw = if g.role == "device" { ch(r, g, "power", k) } else { ch(r, g, "heat flow", k) }.unwrap_or(0.0);
            let a = (pw.max(0.0) / cache.p_max).sqrt().min(1.0);
            for pn in &g.pins {
                p.line_segment([c, to(pn.pos)], Stroke::new(1.3 * zs.max(1.0), ctx.wall));
            }
            let rr = Rect::from_center_size(c, half * 1.3);
            if a > 0.02 {
                p.rect_filled(rr.expand((3.0 + 8.0 * a) * zs), CornerRadius::same(8), Color32::from_rgba_unmultiplied(255, 120, 40, (40.0 + 90.0 * a) as u8));
            }
            p.rect(rr, CornerRadius::same(4), col, stroke, StrokeKind::Inside);
            if g.role == "device" {
                p.text(c, Align2::CENTER_CENTER, "Ω", ctx.font.clone(), ink(col));
            } else {
                icons::paint(p, Rect::from_center_size(c, Vec2::splat(rr.width().min(rr.height()) * 0.8)), views::HEAT_SOURCE, ink(col));
            }
        }
    }
}

/// Title of the shown state.
fn state_title(r: &CaseResult, k: usize) -> String {
    match r.kind {
        omp::model::StudyKind::Static => format!("{} · {}", r.case_name, if k == 0 { "initial state" } else { "steady state" }),
        omp::model::StudyKind::Transient => format!("{} · t = {} s", r.case_name, fmt_num(r.time.get(k).copied().unwrap_or(0.0))),
        _ => format!("{} · base state", r.case_name),
    }
}

/// Channels worth a graph per glyph class, in the order they are listed (the others follow).
fn preferred(g: &ThermGeo) -> &'static [&'static str] {
    match g.role.as_str() {
        "mass" => &["temperature (°C)", "temperature", "heat flow"],
        "pump" | "pipe" => &["flow rate", "temperature in", "temperature out", "enthalpy flow (rel. 0 °C)"],
        "conduction" => &["heat flow", "temperature a", "temperature b"],
        "convection" | "radiation" => &["heat flow", "surface temperature", "fluid temperature", "environment temperature"],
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
        let u = g.ch.iter().find(|x| x.0 == n).and_then(|x| r.channels.get(x.1)).map(|c| c.unit.clone()).unwrap_or_default();
        if u == "K" || u.contains("°C") { "°C".to_string() } else { u }
    };
    let mut names: Vec<&str> = preferred(g).iter().copied().filter(|n| g.ch.iter().any(|c| c.0 == *n)).collect();
    let rest: Vec<&str> = g.ch.iter().map(|c| c.0.as_str()).filter(|n| !names.contains(n)).collect();
    names.extend(rest);
    // a kelvin channel with a °C twin is listed once
    let all: Vec<&str> = names.clone();
    names.retain(|n| !(unit(n) == "°C" && r.channels.iter().any(|c| c.comp == g.name && c.name == format!("{n} (°C)"))) || all.is_empty());
    let mut out: Vec<Qty> = names.into_iter().map(|n| Qty::new(n, n, unit(n))).collect();
    for p in g.pins.iter().filter(|p| p.net.is_some()) {
        out.push(Qty::new(format!("@net:{}", p.name), format!("node temperature at {}", p.name), "°C"));
    }
    for q in out.iter_mut().take(2) {
        q.primary = true;
    }
    out
}

/// Samples `[t, value]` of quantity `key` of part `ci` (temperatures in °C).
fn series(r: &CaseResult, tv: &ThermViz, ci: usize, key: &str) -> Vec<[f64; 2]> {
    let g = &tv.layout.comps[ci];
    if let Some(pin) = key.strip_prefix("@net:") {
        let net = g.pins.iter().find(|p| p.name == pin).and_then(|p| p.net);
        return tv.temp.iter().zip(&r.time).filter_map(|(row, t)| net.and_then(|n| row.get(n)).map(|v| [*t, (*v - K0) as f64])).collect();
    }
    let Some(i) = g.ch.iter().find(|x| x.0 == key).map(|x| x.1) else { return vec![] };
    let off = if r.channels[i].unit == "K" { -273.15 } else { 0.0 };
    r.time.iter().zip(r.data.get(i).map(|d| d.as_slice()).unwrap_or(&[])).map(|(t, y)| [*t, *y + off]).collect()
}

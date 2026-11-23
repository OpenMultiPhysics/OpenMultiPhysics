//! Circuit view of electrical results: the schematic on the model-map layout with component
//! symbols (resistor, capacitor, inductor, sources, diode, switch / MOSFET / IGBT with their on-off
//! state, transformer, converters with their leg states, machines, controllers), wires and nodes
//! colored by voltage (diverging around ground), dots moving along the wires with the current,
//! dissipation tint on resistors, and a bottom panel with the traces of the selected component
//! (transient) or its phasor diagram and frequency response (AC sweep).

use super::viewkit::{self, along, arrow, legend, max_abs, mix, phasor_text, poly_dist, poly_len, rot, theme, tip, Cam, Hover};
use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind, Vec2};
use egui_plot::{Legend, Plot, VLine};
use omp::circuit::viz::{CircGeo, CircuitViz, CompSt};
use omp::model::fmt_num;
use omp::run::CaseResult;
use wbm::render::Colormap;

/// Spacing of the current dots along the wires [canvas units].
const DOT_GAP: f32 = 15.0;
/// Dot displacement over a whole run at full current [spacings].
const DOT_TRAVEL: f32 = 14.0;
/// Scale of the symbols against the pin distance of their box.
const GS: f32 = 1.35;

struct Cache {
    key: (usize, usize, usize),
    /// largest |voltage| / |current| over the run (AC: amplitudes)
    vmax: f32,
    imax: f32,
    /// per component: largest |power|
    pmax: Vec<f32>,
    /// per frame and wire: dot displacement [spacings] (transient)
    phase: Vec<Vec<f32>>,
}

pub struct CircuitView {
    pub cmap: Colormap,
    /// color range over the whole run (stable colors) instead of the shown frame
    pub global_range: bool,
    pub dots: bool,
    pub labels: bool,
    pub values: bool,
    pub heat: bool,
    pub panel: bool,
    pub sel: Option<usize>,
    cam: Cam,
    cache: Option<Cache>,
}

impl Default for CircuitView {
    fn default() -> Self {
        CircuitView { cmap: Colormap::Diverging, global_range: true, dots: true, labels: true, values: true, heat: true, panel: true, sel: None, cam: Cam::default(), cache: None }
    }
}

impl CircuitView {
    pub fn refit(&mut self) {
        self.cam.fitted = false;
        self.sel = None;
    }

    pub fn refit_view(&mut self) {
        self.cam.fitted = false;
    }
}

/// Whether the result carries a circuit schematic with data.
pub fn has_data(r: &CaseResult) -> bool {
    r.circ.as_ref().is_some_and(|c| !c.layout.comps.is_empty() && (!c.frames.is_empty() || !c.ac.is_empty()))
}

/// Frame times (transient) or frequencies (AC sweep) of the schematic states.
pub fn times(r: &CaseResult) -> Vec<f64> {
    match &r.circ {
        Some(c) if !c.frames.is_empty() => c.frames.iter().map(|f| f.t).collect(),
        Some(c) => c.ac.iter().map(|f| f.f).collect(),
        None => vec![],
    }
}

/// One frame ready to draw (AC: the instantaneous value at the animation angle).
struct Draw {
    v: Vec<f32>,
    wi: Vec<f32>,
    ph: Vec<f32>,
    cs: Vec<CompSt>,
    /// phasors at the shown frequency (AC)
    ac: Option<usize>,
}

fn comp_main_node_v(g: &CircGeo, d: &Draw, pin: usize) -> f32 {
    g.pins.get(pin).map(|p| if p.node >= 0 { d.v.get(p.node as usize).copied().unwrap_or(0.0) } else { 0.0 }).unwrap_or(0.0)
}

impl CircuitView {
    fn ensure_cache(&mut self, case: usize, c: &CircuitViz) {
        let key = (case, c.frames.len().max(c.ac.len()), c.frames.as_ptr() as usize ^ c.ac.as_ptr() as usize);
        if self.cache.as_ref().map(|x| x.key) == Some(key) {
            return;
        }
        let nc = c.layout.comps.len();
        let mut pmax = vec![0.0f32; nc];
        let (vmax, imax, phase);
        if !c.frames.is_empty() {
            vmax = c.frames.iter().map(|f| max_abs(f.v.iter().copied())).fold(0.0, f32::max).max(1e-9);
            imax = c.frames.iter().map(|f| max_abs(f.w.iter().copied())).fold(0.0, f32::max).max(1e-12);
            for f in &c.frames {
                for (i, s) in f.c.iter().enumerate() {
                    pmax[i] = pmax[i].max(s.p.abs());
                }
            }
            let span = (c.frames.last().map(|f| f.t).unwrap_or(1.0) - c.frames[0].t).max(1e-12) as f32;
            let nw = c.layout.wires.len();
            let a = |i: f32| i.signum() * (i.abs() / imax).sqrt();
            let mut ph: Vec<Vec<f32>> = Vec::with_capacity(c.frames.len());
            for (k, f) in c.frames.iter().enumerate() {
                if k == 0 {
                    ph.push(vec![0.0; nw]);
                    continue;
                }
                let dt = (f.t - c.frames[k - 1].t) as f32;
                let prev = &c.frames[k - 1];
                let row: Vec<f32> = (0..nw).map(|w| ph[k - 1][w] + DOT_TRAVEL * 0.5 * (a(f.w.get(w).copied().unwrap_or(0.0)) + a(prev.w.get(w).copied().unwrap_or(0.0))) * dt / span).collect();
                ph.push(row);
            }
            phase = ph;
        } else {
            let amp = |z: &[f32; 2]| z[0].hypot(z[1]);
            vmax = c.ac.iter().map(|f| f.v.iter().map(amp).fold(0.0, f32::max)).fold(0.0, f32::max).max(1e-9);
            imax = c.ac.iter().map(|f| f.w.iter().map(amp).fold(0.0, f32::max)).fold(0.0, f32::max).max(1e-12);
            phase = vec![];
            for f in &c.ac {
                for (i, z) in f.c.iter().enumerate() {
                    pmax[i] = pmax[i].max(0.5 * z[0][0].hypot(z[0][1]) * z[1][0].hypot(z[1][1]));
                }
            }
        }
        // the component dissipating most (a load) is shown until another one is picked
        let best = (0..nc).filter(|i| !matches!(c.layout.comps[*i].kind.as_str(), "el_vsource" | "el_isource" | "el_pwm" | "el_ground" | "el_voltmeter" | "el_ammeter" | "el_zprobe")).max_by(|a, b| pmax[*a].partial_cmp(&pmax[*b]).unwrap_or(std::cmp::Ordering::Equal));
        if self.sel.is_none() {
            self.sel = best;
        }
        self.cache = Some(Cache { key, vmax, imax, pmax, phase });
    }

    /// Settings in the tree on the left.
    pub fn tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        let Some(c) = &r.circ else { return };
        ui.label(RichText::new("Display").strong());
        ui.horizontal(|ui| {
            ui.label("Colormap");
            egui::ComboBox::from_id_salt("circ_cmap").selected_text(self.cmap.name()).width(110.0).show_ui(ui, |ui| {
                for m in Colormap::ALL {
                    ui.selectable_value(&mut self.cmap, m, m.name());
                }
            });
        });
        ui.checkbox(&mut self.global_range, "range over the whole run").on_hover_text("stable colors over the animation; off: the range of the shown frame");
        ui.checkbox(&mut self.dots, "current dots").on_hover_text("dots moving along the wires: speed ∝ √|i|, direction = sign of the current (positive from the first to the second end of the wire)");
        ui.checkbox(&mut self.heat, "dissipation tint").on_hover_text("resistors glow with their dissipated power relative to the largest in the run");
        ui.checkbox(&mut self.labels, "labels");
        ui.checkbox(&mut self.values, "values").on_hover_text("voltage and current next to the components");
        ui.checkbox(&mut self.panel, if c.frames.is_empty() { "phasors and frequency response" } else { "traces of the selected component" });
        ui.separator();
        ui.label(RichText::new("Components").strong());
        egui::ScrollArea::vertical().id_salt("circ_comps").max_height(300.0).show(ui, |ui| {
            for (i, g) in c.layout.comps.iter().enumerate() {
                if g.kind == "el_ground" {
                    continue;
                }
                let txt = if g.label.is_empty() { g.name.clone() } else { format!("{} — {}", g.name, g.label) };
                if ui.selectable_label(self.sel == Some(i), txt).clicked() {
                    self.sel = Some(i);
                }
            }
        });
        ui.separator();
        ui.label(RichText::new("Wire and node colors show the voltage against ground; dots show the current. Hover for values, click a component for its traces, drag to pan, scroll to zoom.").small().weak());
    }

    /// The schematic at frame `k` (AC: frequency index) of `r`; `theta` is the animation phase of
    /// an AC sweep.
    pub fn show(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, k: usize) {
        let Some(circ) = &r.circ else { return };
        if !has_data(r) {
            ui.label(RichText::new("No circuit states were stored for this run.").weak());
            return;
        }
        self.ensure_cache(case, circ);
        let ac_mode = circ.frames.is_empty();
        let nf = if ac_mode { circ.ac.len() } else { circ.frames.len() };
        let k = k.min(nf - 1);
        let theta = if ac_mode {
            ui.ctx().request_repaint();
            ui.input(|i| i.time) as f32 * std::f32::consts::TAU * 0.35
        } else {
            0.0
        };
        let cache = self.cache.as_ref().unwrap();
        let lay = &circ.layout;
        // frame values
        let draw = if !ac_mode {
            let f = &circ.frames[k];
            Draw { v: f.v.clone(), wi: f.w.clone(), ph: cache.phase.get(k).cloned().unwrap_or_default(), cs: f.c.clone(), ac: None }
        } else {
            let f = &circ.ac[k];
            let (s, c) = theta.sin_cos();
            let inst = |z: &[f32; 2]| z[0] * c - z[1] * s;
            // charge displaced: Im(I e^{jθ}) — the integral of the current
            let q = |z: &[f32; 2]| z[0] * s + z[1] * c;
            Draw {
                v: f.v.iter().map(inst).collect(),
                wi: f.w.iter().map(inst).collect(),
                ph: f.w.iter().map(|z| 1.2 * q(z) / cache.imax).collect(),
                cs: f.c.iter().map(|z| CompSt { v: inst(&z[0]), i: inst(&z[1]), p: inst(&z[0]) * inst(&z[1]), ..Default::default() }).collect(),
                ac: Some(k),
            }
        };
        let vr = if self.global_range { cache.vmax } else { max_abs(draw.v.iter().copied()).max(1e-9) };
        let cmap = self.cmap;
        // dark ends of the map are hard to see on a dark background: use the inner part
        let cm = move |v: f32| -> Color32 {
            let t = (0.5 + 0.5 * (v / vr).clamp(-1.0, 1.0)) as f64;
            let t = if cmap == Colormap::Diverging { 0.08 + 0.84 * t } else { t };
            let c = cmap.eval(t);
            Color32::from_rgb(c[0], c[1], c[2])
        };

        let panel_h = if self.panel && self.sel.is_some() { (ui.available_height() * 0.36).clamp(170.0, 300.0) } else { 0.0 };
        let avail = ui.available_size() - Vec2::new(0.0, panel_h + if panel_h > 0.0 { 6.0 } else { 0.0 });
        let (resp, painter) = ui.allocate_painter(avail.max(Vec2::new(200.0, 160.0)), Sense::click_and_drag());
        let rect = resp.rect;
        let dark = ui.visuals().dark_mode;
        let (bg, tc, wall) = theme(dark);
        painter.rect_filled(rect, 0.0, bg);
        self.cam.handle(ui, &resp, lay.lo, lay.hi, 110.0);
        let (zoom, pan, origin) = (self.cam.zoom, self.cam.pan, rect.min);
        let to = move |p: [f32; 2]| -> Pos2 { origin + pan + Vec2::new(p[0], p[1]) * zoom };
        let painter = painter.with_clip_rect(rect);
        let pointer = resp.hover_pos();
        let font = FontId::proportional((11.0 * zoom.sqrt()).clamp(9.0, 14.0));
        let small = FontId::proportional((9.5 * zoom.sqrt()).clamp(8.0, 12.0));
        let lw = (2.2 * zoom.sqrt()).clamp(1.6, 4.0);
        let mut tips: Vec<(f32, String)> = vec![];
        let mut hit_comp: Option<usize> = None;
        let mut hit_d = f32::INFINITY;

        // ------------------------------------------------------------ wires
        let mut ends: std::collections::HashMap<(usize, usize), usize> = std::collections::HashMap::new();
        for w in &lay.wires {
            *ends.entry(w.a).or_default() += 1;
            *ends.entry(w.b).or_default() += 1;
        }
        let signal_col = if dark { Color32::from_rgb(150, 170, 210) } else { Color32::from_rgb(70, 90, 150) };
        for (wi, w) in lay.wires.iter().enumerate() {
            let pts: Vec<Pos2> = w.pts.iter().map(|p| to(*p)).collect();
            if w.node < 0 {
                for s in Shape::dashed_line(&pts, Stroke::new((1.2 * zoom.sqrt()).max(1.0), signal_col), 6.0, 4.0) {
                    painter.add(s);
                }
                continue;
            }
            let v = draw.v.get(w.node as usize).copied().unwrap_or(0.0);
            let col = cm(v);
            painter.add(Shape::line(pts.clone(), Stroke::new(lw + 2.0, if dark { Color32::from_black_alpha(140) } else { Color32::from_white_alpha(160) })));
            painter.add(Shape::line(pts.clone(), Stroke::new(lw, col)));
            let d = poly_dist(pointer.unwrap_or(Pos2::new(-1e5, -1e5)), &pts);
            if d < 6.0 {
                let i = draw.wi.get(wi).copied().unwrap_or(0.0);
                let txt = if let Some(a) = draw.ac.map(|a| &circ.ac[a]) {
                    format!("wire {} – {}  (node {})\nV = {}\nI = {}", lay.comps[w.a.0].name, lay.comps[w.b.0].name, w.node, phasor_text(a.v.get(w.node as usize).copied().unwrap_or([0.0; 2]), "V"), phasor_text(a.w.get(wi).copied().unwrap_or([0.0; 2]), "A"))
                } else {
                    format!("wire {} – {}  (node {})\nV = {} V\nI = {} A", lay.comps[w.a.0].name, lay.comps[w.b.0].name, w.node, fmt_num(v as f64), fmt_num(i as f64))
                };
                tips.push((d + 4.0, txt));
            }
            // moving dots
            if self.dots && pts.len() >= 2 {
                let len = poly_len(&pts);
                let gap = (DOT_GAP * zoom).max(10.0);
                let n = (len / gap).floor() as i32;
                let i = draw.wi.get(wi).copied().unwrap_or(0.0);
                let a = (i.abs() / cache.imax).sqrt().min(1.0);
                if n >= 1 && (a > 0.03 || draw.ac.is_some()) {
                    let off = draw.ph.get(wi).copied().unwrap_or(0.0);
                    let strength = if draw.ac.is_some() { (cache.imax.recip() * circ.ac[draw.ac.unwrap()].w.get(wi).map(|z| z[0].hypot(z[1])).unwrap_or(0.0)).sqrt().min(1.0) } else { a };
                    if strength > 0.03 {
                        let r = (1.3 + 1.1 * strength) * zoom.sqrt();
                        let dc = if dark { Color32::from_rgba_unmultiplied(255, 255, 255, (110.0 + 140.0 * strength) as u8) } else { Color32::from_rgba_unmultiplied(20, 20, 20, (110.0 + 140.0 * strength) as u8) };
                        for j in 0..=n {
                            let s = (j as f32 + off.rem_euclid(1.0)) * gap - if off < 0.0 { 0.0 } else { 0.0 };
                            if s < 0.0 || s > len {
                                continue;
                            }
                            let (p, _) = along(&pts, s);
                            painter.circle_filled(p, r, dc);
                        }
                    }
                }
            }
        }
        // junctions
        for (key, n) in &ends {
            if *n >= 2 {
                let g = &lay.comps[key.0];
                if let Some(p) = g.pins.get(key.1) {
                    let v = comp_main_node_v(g, &draw, key.1);
                    painter.circle_filled(to(p.pos), (2.6 + 0.8 * (*n as f32 - 2.0).min(2.0)) * zoom.sqrt(), cm(v));
                }
            }
        }

        // ------------------------------------------------------------ components
        let ctx = Ctx { painter: &painter, zoom, dark, tc, wall, lw, font: font.clone(), small: small.clone() };
        for (ci, g) in lay.comps.iter().enumerate() {
            let st = draw.cs.get(ci).cloned().unwrap_or_default();
            let heat = if self.heat && cache.pmax[ci] > 0.0 && g.kind == "el_resistor" { (st.p.abs() / cache.pmax[ci]).clamp(0.0, 1.0) } else { 0.0 };
            draw_glyph(&ctx, g, &st, &to, &draw, &cm, heat, ac_mode);
            let c = to(g.pos);
            let half = Vec2::new(g.size[0], g.size[1]) * 0.5 * zoom;
            let hit = Rect::from_center_size(c, half * 2.0);
            if self.sel == Some(ci) {
                painter.rect_stroke(hit.expand(2.0), CornerRadius::same(6), Stroke::new(1.5, Color32::from_rgb(255, 210, 60)), StrokeKind::Outside);
            }
            if let Some(p) = pointer
                && hit.contains(p) {
                    let d = (p - c).length();
                    if d < hit_d {
                        hit_d = d;
                        hit_comp = Some(ci);
                    }
                }
            // name and parameter text
            if self.labels && g.kind != "el_ground" {
                label(&ctx, g, &st, self.values, &to, ac_mode, draw.ac.map(|a| &circ.ac[a].c[ci]));
            }
        }
        if let Some(ci) = hit_comp {
            let g = &lay.comps[ci];
            let st = draw.cs.get(ci).cloned().unwrap_or_default();
            tips.push((0.0, comp_tip(r, circ, g, ci, &st, k, draw.ac)));
            if resp.clicked() {
                self.sel = Some(ci);
            }
        } else if resp.clicked() && tips.is_empty() {
            self.sel = None;
        }

        // overlay: title, legend
        let title = if ac_mode { format!("{} · f = {} Hz (steady state, amplitude animated)", r.case_name, fmt_num((circ.ac[k].f * 100.0).round() / 100.0)) } else { format!("{} · t = {} s", r.case_name, fmt_num(circ.frames[k].t)) };
        painter.text(rect.left_top() + Vec2::new(10.0, 8.0), Align2::LEFT_TOP, title, FontId::proportional(13.0), tc);
        legend(&painter, rect, "node voltage [V]", -vr, vr, tc, &cm);
        if let (Some(p), Some((_, t))) = (pointer, tips.iter().min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))) {
            tip(&painter, rect, p, t, dark);
        }

        // ------------------------------------------------------------ bottom panel
        if panel_h > 0.0
            && let Some(ci) = self.sel.filter(|c| *c < lay.comps.len()) {
                ui.add_space(6.0);
                if ac_mode {
                    self.ac_panel(ui, circ, ci, k, theta, panel_h);
                } else {
                    self.trace_panel(ui, circ, ci, k, panel_h);
                }
            }
    }

    fn trace_panel(&self, ui: &mut egui::Ui, circ: &CircuitViz, ci: usize, k: usize, h: f32) {
        let g = &circ.layout.comps[ci];
        let pick = |f: &dyn Fn(&CompSt) -> f32| -> Vec<[f64; 2]> { circ.frames.iter().map(|fr| [fr.t, fr.c.get(ci).map(f).unwrap_or(0.0) as f64]).collect() };
        let (v, i, p) = (pick(&|s| s.v), pick(&|s| s.i), pick(&|s| s.p));
        let stats = |x: &[[f64; 2]]| -> (f64, f64) {
            // time-weighted mean and RMS
            let (mut m, mut q, mut t) = (0.0, 0.0, 0.0);
            for w in x.windows(2) {
                let dt = w[1][0] - w[0][0];
                m += 0.5 * (w[0][1] + w[1][1]) * dt;
                q += 0.5 * (w[0][1] * w[0][1] + w[1][1] * w[1][1]) * dt;
                t += dt;
            }
            if t > 0.0 { (m / t, (q / t).sqrt()) } else { (0.0, 0.0) }
        };
        let (vs, is, ps) = (stats(&v), stats(&i), stats(&p));
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("{} ({})", g.name, g.kind.trim_start_matches("el_"))).strong());
            ui.label(format!("V: mean {} V, RMS {} V   I: mean {} A, RMS {} A   P: mean {} W", fmt_num(vs.0), fmt_num(vs.1), fmt_num(is.0), fmt_num(is.1), fmt_num(ps.0)));
        });
        let t = circ.frames[k].t;
        let w = (ui.available_width() - 16.0) / 3.0;
        ui.horizontal(|ui| {
            for (name, unit, data, col) in [("voltage", "V", &v, Color32::from_rgb(86, 156, 236)), ("current", "A", &i, Color32::from_rgb(236, 150, 72)), ("power absorbed", "W", &p, Color32::from_rgb(110, 200, 110))] {
                let resp = viewkit::quiet(Plot::new(format!("circ_trace_{name}_{ci}")).width(w).height(h - 26.0).y_axis_label(format!("{name} [{unit}]")).link_axis(egui::Id::unique("circ_trace_axis"), [true, false])).show(ui, |pu| {
                    let mut hv = Hover::begin(pu, Some(egui::Id::unique("circ_trace_axis")));
                    hv.line(pu, name, col, 1.8, egui_plot::LineStyle::Solid, unit, data.clone());
                    pu.vline(VLine::new("now", t).color(Color32::from_rgba_unmultiplied(255, 210, 60, 120)));
                    hv
                });
                resp.inner.paint(ui, &resp.transform, "t", "s");
            }
        });
    }

    fn ac_panel(&self, ui: &mut egui::Ui, circ: &CircuitViz, ci: usize, k: usize, theta: f32, h: f32) {
        let g = &circ.layout.comps[ci];
        let z = circ.ac[k].c.get(ci).copied().unwrap_or_default();
        let (vm, im) = (z[0][0].hypot(z[0][1]), z[1][0].hypot(z[1][1]));
        let (vp, ip) = (z[0][1].atan2(z[0][0]), z[1][1].atan2(z[1][0]));
        let mut dphi = (vp - ip).to_degrees();
        dphi = (dphi + 180.0).rem_euclid(360.0) - 180.0;
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("{} ({}) at {} Hz", g.name, g.kind.trim_start_matches("el_"), fmt_num(circ.ac[k].f))).strong());
            ui.label(format!("V = {}   I = {}   φ(V) − φ(I) = {}°   cos φ = {}   |S|/2 = {} VA", phasor_text(z[0], "V"), phasor_text(z[1], "A"), fmt_num((dphi as f64 * 10.0).round() / 10.0), fmt_num((dphi as f64).to_radians().cos()), fmt_num(0.5 * (vm * im) as f64)));
        });
        let ph_w = (h - 24.0).min(ui.available_width() * 0.35);
        ui.horizontal(|ui| {
            let (resp, painter) = ui.allocate_painter(Vec2::new(ph_w, h - 24.0), Sense::hover());
            let dark = ui.visuals().dark_mode;
            let (bg, tc, wall) = theme(dark);
            painter.rect_filled(resp.rect, 4.0, bg);
            let c = resp.rect.center();
            let rad = 0.5 * resp.rect.size().min_elem() - 10.0;
            painter.circle_stroke(c, rad, Stroke::new(1.0, wall.gamma_multiply(0.5)));
            painter.line_segment([c - Vec2::new(rad, 0.0), c + Vec2::new(rad, 0.0)], Stroke::new(1.0, wall.gamma_multiply(0.4)));
            painter.line_segment([c - Vec2::new(0.0, rad), c + Vec2::new(0.0, rad)], Stroke::new(1.0, wall.gamma_multiply(0.4)));
            let (vcol, icol) = (Color32::from_rgb(86, 156, 236), Color32::from_rgb(236, 150, 72));
            // each phasor drawn against its own full scale (V and I are not comparable)
            for (zz, m, col, name, scale) in [(z[0], vm, vcol, "V", 0.92), (z[1], im, icol, "I", 0.68)] {
                if m <= 0.0 {
                    continue;
                }
                let tip_ = c + Vec2::new(zz[0], -zz[1]) / m * rad * scale;
                arrow(&painter, c, tip_, col, 2.0, 9.0);
                painter.text(tip_ + Vec2::new(4.0, -4.0), Align2::LEFT_BOTTOM, name, FontId::proportional(12.0), col);
                // the instantaneous value: projection on the real axis rotates with θ
                let (s, cs) = theta.sin_cos();
                let inst = zz[0] * cs - zz[1] * s;
                let pp = c + Vec2::new(inst / m * rad * scale, 0.0);
                painter.circle_filled(pp, 3.0, col);
                painter.line_segment([tip_, pp], Stroke::new(0.8, col.gamma_multiply(0.5)));
            }
            painter.text(resp.rect.left_top() + Vec2::new(6.0, 4.0), Align2::LEFT_TOP, "phasors (own scales)", FontId::proportional(10.5), tc);
            // |V| and |I| over the frequency
            let w = ui.available_width();
            let logf = circ.ac.len() > 1 && circ.ac[circ.ac.len() - 1].f > 20.0 * circ.ac[0].f.max(1e-9);
            let fx = move |f: f64| if logf { f.max(1e-9).log10() } else { f };
            let unf = move |x: f64| if logf { 10f64.powf(x) } else { x };
            let resp = viewkit::quiet(Plot::new(format!("circ_ac_{ci}")).width(w).height(h - 24.0).legend(Legend::default()).x_axis_label("frequency [Hz]").y_axis_label("amplitude (relative to the sweep maximum)").x_axis_formatter(move |m, _| fmt_num(unf(m.value)))).show(ui, |pu| {
                // each amplitude relative to its own maximum over the sweep (V and I differ in scale)
                let mag = |sel: usize| -> (Vec<[f64; 2]>, f64) {
                    let v: Vec<[f64; 2]> = circ.ac.iter().map(|f| [fx(f.f), f.c.get(ci).map(|z| z[sel][0].hypot(z[sel][1])).unwrap_or(0.0) as f64]).collect();
                    let m = v.iter().fold(1e-30f64, |a, p| a.max(p[1]));
                    (v.into_iter().map(|p| [p[0], p[1] / m]).collect(), m)
                };
                let mut hv = Hover::begin(pu, None);
                let (mv, vm_) = mag(0);
                let (mi, im_) = mag(1);
                hv.line(pu, format!("|V| / {} V", fmt_num(vm_)), vcol, 1.8, egui_plot::LineStyle::Solid, "", mv);
                hv.line(pu, format!("|I| / {} A", fmt_num(im_)), icol, 1.8, egui_plot::LineStyle::Solid, "", mi);
                pu.vline(VLine::new("", fx(circ.ac[k].f)).color(Color32::from_rgba_unmultiplied(255, 210, 60, 120)));
                hv
            });
            // the hovered x is a (log) axis value: the box shows the frequency
            resp.inner.paint_with(ui, &resp.transform, "f", "Hz", &unf, &|y| y);
        });
    }
}

fn comp_tip(r: &CaseResult, circ: &CircuitViz, g: &CircGeo, ci: usize, st: &CompSt, k: usize, ac: Option<usize>) -> String {
    let mut s = format!("{}  ({})", g.name, g.kind.trim_start_matches("el_"));
    if !g.label.is_empty() {
        s += &format!("\n{}", g.label);
    }
    if let Some(a) = ac {
        let z = circ.ac[a].c.get(ci).copied().unwrap_or_default();
        s += &format!("\nV = {}\nI = {}", phasor_text(z[0], "V"), phasor_text(z[1], "A"));
    } else if g.kind != "el_ground" {
        s += &format!("\nV = {} V\nI = {} A\nP = {} W{}", fmt_num(st.v as f64), fmt_num(st.i as f64), fmt_num(st.p as f64), if st.p < -1e-9 { " (delivers)" } else { " (absorbs)" });
        match g.kind.as_str() {
            "el_mosfet" | "el_igbt" | "el_switch" | "el_diode" => {
                s += match st.on {
                    0 => "\nstate: off",
                    1 => "\nstate: on (channel)",
                    2 => "\nstate: conducting (diode)",
                    _ => "\nstate: on (channel and diode)",
                };
            }
            _ => {}
        }
    }
    if let Some(t) = st.temp {
        s += &format!("\ntemperature {} °C", fmt_num(t as f64));
    }
    // the component's recorded channels at this frame
    if ac.is_none() {
        let mut n = 0;
        for (i, ch) in r.channels.iter().enumerate().filter(|(_, c)| c.comp == g.name) {
            if n == 0 {
                s += "\n──────────";
            }
            if n >= 14 {
                s += "\n…";
                break;
            }
            let v = r.data.get(i).and_then(|d| d.get(k)).copied().unwrap_or(0.0);
            s += &format!("\n{}: {} {}", ch.name, fmt_num(v), ch.unit);
            n += 1;
        }
    }
    s
}

struct Ctx<'a> {
    painter: &'a egui::Painter,
    zoom: f32,
    dark: bool,
    tc: Color32,
    wall: Color32,
    lw: f32,
    font: FontId,
    small: FontId,
}

/// Local frame of a glyph: origin, axis and perpendicular (screen), scale pixels per canvas unit.
struct Fr {
    o: Pos2,
    u: Vec2,
    v: Vec2,
    s: f32,
}

impl Fr {
    fn p(&self, a: f32, b: f32) -> Pos2 {
        self.o + self.u * (a * self.s) + self.v * (b * self.s)
    }
}

const GREEN: Color32 = Color32::from_rgb(70, 200, 110);

fn label(ctx: &Ctx, g: &CircGeo, st: &CompSt, values: bool, to: &dyn Fn([f32; 2]) -> Pos2, ac: bool, acz: Option<&[[f32; 2]; 2]>) {
    let c = to(g.pos);
    let two = g.pins.iter().filter(|p| p.node >= 0).count() == 2;
    let vertical = two && g.pins.len() >= 2 && (g.pins[0].pos[1] - g.pins[1].pos[1]).abs() > (g.pins[0].pos[0] - g.pins[1].pos[0]).abs();
    let mut text = g.name.clone();
    if !g.label.is_empty() {
        text += &format!("\n{}", g.label);
    }
    if values && !matches!(g.kind.as_str(), "el_foc" | "el_vhz" | "el_dc_ctrl") {
        if ac {
            if let Some(z) = acz {
                text += &format!("\n{} V  {} A", fmt_num(z[0][0].hypot(z[0][1]) as f64), fmt_num(z[1][0].hypot(z[1][1]) as f64));
            }
        } else if matches!(g.kind.as_str(), "el_resistor" | "el_capacitor" | "el_inductor" | "el_vsource" | "el_isource" | "el_pwm" | "el_diode" | "el_switch" | "el_mosfet" | "el_igbt" | "el_dc_motor" | "el_ammeter" | "el_voltmeter") {
            text += &format!("\n{} V  {} A", fmt_num(st.v as f64), fmt_num(st.i as f64));
        }
    }
    let (pos, al) = if vertical {
        (c + Vec2::new((g.size[0] * 0.5 + 4.0) * ctx.zoom * 0.5 + 14.0 * ctx.zoom, 0.0), Align2::LEFT_CENTER)
    } else {
        (Pos2::new(c.x, c.y - (g.size[1] * 0.5 + 2.0) * ctx.zoom), Align2::CENTER_BOTTOM)
    };
    let g_ = ctx.painter.layout_no_wrap(text, ctx.small.clone(), ctx.tc);
    let r = al.anchor_size(pos, g_.size());
    ctx.painter.rect_filled(r.expand(2.0), CornerRadius::same(3), if ctx.dark { Color32::from_rgba_unmultiplied(24, 26, 30, 205) } else { Color32::from_rgba_unmultiplied(246, 247, 249, 205) });
    ctx.painter.galley(r.min, g_, ctx.tc);
}

#[allow(clippy::too_many_arguments)]
fn draw_glyph(ctx: &Ctx, g: &CircGeo, st: &CompSt, to: &dyn Fn([f32; 2]) -> Pos2, d: &Draw, cm: &dyn Fn(f32) -> Color32, heat: f32, ac: bool) {
    let p = ctx.painter;
    let zr = ctx.zoom;
    let z = ctx.zoom * GS;
    let stroke = Stroke::new(ctx.lw, ctx.tc);
    let pin = |name: &str| g.pins.iter().position(|x| x.name == name);
    let pos_of = |name: &str| pin(name).map(|i| to(g.pins[i].pos));
    let volt = |name: &str| pin(name).map(|i| comp_main_node_v(g, d, i)).unwrap_or(0.0);
    let c = to(g.pos);
    let lead = |a: Pos2, b: Pos2, v: f32| {
        p.line_segment([a, b], Stroke::new(ctx.lw, cm(v)));
    };
    // two-terminal frame between the named pins
    let two = |a: &str, b: &str| -> Option<(Fr, f32)> {
        let (pa, pb) = (pos_of(a)?, pos_of(b)?);
        let dv = pb - pa;
        let l = dv.length();
        if l < 1.0 {
            return None;
        }
        let u = dv / l;
        Some((Fr { o: pa + dv * 0.5, u, v: rot(u), s: z }, l / z))
    };
    let on_col = |on: bool| if on { GREEN } else { ctx.tc.gamma_multiply(0.45) };
    let pin_dots = |names: &[&str]| {
        for n in names {
            if let (Some(pp), Some(i)) = (pos_of(n), pin(n)) {
                p.circle_filled(pp, (2.4 * z.sqrt()).max(2.0), cm(comp_main_node_v(g, d, i)));
            }
        }
    };
    match g.kind.as_str() {
        "el_ground" => {
            let Some(pi) = g.pins.first() else { return };
            let a = to(pi.pos);
            let dir = Vec2::new(-pi.dir[0], -pi.dir[1]);
            let n = rot(dir);
            p.line_segment([a, a + dir * 8.0 * z], Stroke::new(ctx.lw, cm(0.0)));
            for (k, w) in [10.0, 6.5, 3.0].iter().enumerate() {
                let q = a + dir * (8.0 + 3.6 * k as f32) * z;
                p.line_segment([q - n * *w * z, q + n * *w * z], stroke);
            }
        }
        "el_resistor" | "el_capacitor" | "el_inductor" | "el_diode" | "el_vsource" | "el_isource" | "el_pwm" | "el_ammeter" | "el_voltmeter" | "el_zprobe" | "el_dc_motor" => {
            let Some((f, l)) = two("p", "n") else { return };
            let h = match g.kind.as_str() {
                "el_vsource" | "el_isource" | "el_pwm" | "el_ammeter" | "el_voltmeter" | "el_zprobe" | "el_dc_motor" => 12.0,
                "el_capacitor" => 3.0,
                "el_diode" => 7.0,
                _ => 15.0,
            };
            lead(f.p(-l / 2.0, 0.0), f.p(-h, 0.0), volt("p"));
            lead(f.p(h, 0.0), f.p(l / 2.0, 0.0), volt("n"));
            match g.kind.as_str() {
                "el_resistor" => {
                    let mut pts = vec![f.p(-h, 0.0)];
                    for i in 0..6 {
                        let a = -h + (i as f32 + 0.5) * 2.0 * h / 6.0;
                        pts.push(f.p(a, if i % 2 == 0 { -5.0 } else { 5.0 }));
                    }
                    pts.push(f.p(h, 0.0));
                    if heat > 0.0 {
                        let col = Color32::from_rgba_unmultiplied(255, (170.0 - 120.0 * heat) as u8, 40, (60.0 + 170.0 * heat) as u8);
                        p.add(Shape::line(pts.clone(), Stroke::new(ctx.lw + 5.0 * heat * z.sqrt(), col)));
                    }
                    p.add(Shape::line(pts, stroke));
                }
                "el_capacitor" => {
                    // plate tint: positive plate warm, negative cool (charge)
                    let q = (st.v / d.v.iter().fold(1e-9f32, |m, x| m.max(x.abs())).max(1e-9)).clamp(-1.0, 1.0);
                    let col = |s: f32| mix(ctx.tc, if s > 0.0 { Color32::from_rgb(240, 110, 80) } else { Color32::from_rgb(80, 140, 240) }, q.abs().sqrt().min(1.0));
                    p.line_segment([f.p(-h, -9.0), f.p(-h, 9.0)], Stroke::new(ctx.lw + 1.0, col(1.0)));
                    p.line_segment([f.p(h, -9.0), f.p(h, 9.0)], Stroke::new(ctx.lw + 1.0, col(-1.0)));
                }
                "el_inductor" => {
                    let mut pts = vec![];
                    for j in 0..4 {
                        for t in 0..=10 {
                            let ph = std::f32::consts::PI * t as f32 / 10.0;
                            let a = -h + (2.0 * h) * (j as f32 + 0.5 - 0.5 * ph.cos()) / 4.0;
                            pts.push(f.p(a, -6.0 * ph.sin()));
                        }
                    }
                    p.add(Shape::line(pts, stroke));
                }
                "el_diode" => {
                    let fill = if st.on > 0 { GREEN.gamma_multiply(0.85) } else { Color32::TRANSPARENT };
                    p.add(Shape::convex_polygon(vec![f.p(-6.0, -7.0), f.p(-6.0, 7.0), f.p(7.0, 0.0)], fill, stroke));
                    p.line_segment([f.p(7.0, -7.0), f.p(7.0, 7.0)], stroke);
                }
                "el_vsource" | "el_isource" | "el_pwm" | "el_ammeter" | "el_voltmeter" | "el_zprobe" | "el_dc_motor" => {
                    let fill = if g.kind == "el_dc_motor" { mix(ctx.tc, Color32::TRANSPARENT, 0.9) } else { Color32::TRANSPARENT };
                    p.circle(f.o, 12.0 * z, fill, stroke);
                    match g.kind.as_str() {
                        "el_vsource" => match g.wave.as_str() {
                            "sine" => {
                                let pts: Vec<Pos2> = (0..=16).map(|i| f.p(-7.0 + 14.0 * i as f32 / 16.0, -4.5 * (std::f32::consts::TAU * i as f32 / 16.0).sin())).collect();
                                p.add(Shape::line(pts, stroke));
                            }
                            _ => {
                                p.text(f.p(-6.0, 0.0), Align2::CENTER_CENTER, "+", ctx.font.clone(), ctx.tc);
                                p.text(f.p(6.0, 0.0), Align2::CENTER_CENTER, "−", ctx.font.clone(), ctx.tc);
                            }
                        },
                        "el_isource" => {
                            // delivers out of p: arrow toward p
                            arrow(p, f.p(7.0, 0.0), f.p(-7.0, 0.0), ctx.tc, ctx.lw, 6.0 * z);
                        }
                        "el_pwm" => {
                            let pts = [(-8.0, 3.0), (-8.0, -3.0), (-3.0, -3.0), (-3.0, 3.0), (2.0, 3.0), (2.0, -3.0), (8.0, -3.0)];
                            p.add(Shape::line(pts.iter().map(|q| f.p(q.0 * 0.85, q.1)).collect(), stroke));
                        }
                        "el_ammeter" => {
                            p.text(f.o, Align2::CENTER_CENTER, "A", ctx.font.clone(), ctx.tc);
                        }
                        "el_voltmeter" => {
                            p.text(f.o, Align2::CENTER_CENTER, "V", ctx.font.clone(), ctx.tc);
                        }
                        "el_zprobe" => {
                            p.text(f.o, Align2::CENTER_CENTER, "Z", ctx.font.clone(), ctx.tc);
                        }
                        _ => {
                            p.text(f.o, Align2::CENTER_CENTER, "M", ctx.font.clone(), ctx.tc);
                            // armature angle
                            let th = st.x.get(1).copied().unwrap_or(0.0);
                            p.line_segment([f.o, f.o + Vec2::new(th.cos(), th.sin()) * 8.5 * z], Stroke::new(1.2, Color32::from_rgb(255, 190, 60)));
                        }
                    }
                }
                _ => {}
            }
            pin_dots(&["p", "n"]);
        }
        "el_switch" => {
            let (Some(pd), Some(ps)) = (pos_of("d"), pos_of("s")) else { return };
            let dv = ps - pd;
            let l = dv.length();
            let u = dv / l.max(1.0);
            let f = Fr { o: pd + dv * 0.5, u, v: rot(u), s: z };
            let l = l / z;
            lead(f.p(-l / 2.0, 0.0), f.p(-11.0, 0.0), volt("d"));
            lead(f.p(11.0, 0.0), f.p(l / 2.0, 0.0), volt("s"));
            let on = st.on & 1 != 0;
            // the gate side
            let side = pos_of("g").map(|gp| if (gp - f.o).dot(f.v) < 0.0 { -1.0 } else { 1.0 }).unwrap_or(-1.0);
            let col = on_col(on);
            let tip_ = if on { f.p(11.0, 0.0) } else { f.p(8.0, 9.0 * side) };
            p.line_segment([f.p(-11.0, 0.0), tip_], Stroke::new(ctx.lw + 0.6, col));
            p.circle_filled(f.p(-11.0, 0.0), 2.2 * z.sqrt(), ctx.tc);
            p.circle_filled(f.p(11.0, 0.0), 2.2 * z.sqrt(), ctx.tc);
            if let Some(gp) = pos_of("g") {
                for s in Shape::dashed_line(&[f.p(-2.0, 4.0 * side), gp], Stroke::new(1.0, ctx.tc.gamma_multiply(0.6)), 3.0, 3.0) {
                    p.add(s);
                }
                p.circle_filled(gp, (2.4 * z.sqrt()).max(2.0), cm(volt("g")));
            }
            pin_dots(&["d", "s"]);
        }
        "el_mosfet" | "el_igbt" => {
            let (a, b) = if g.kind == "el_mosfet" { ("d", "s") } else { ("c", "e") };
            let (Some(pd), Some(ps)) = (pos_of(a), pos_of(b)) else { return };
            let dv = ps - pd;
            let l = dv.length();
            let u = dv / l.max(1.0);
            let mut v = rot(u);
            if let Some(gp) = pos_of("g") {
                // v points to the gate side
                if (gp - (pd + dv * 0.5)).dot(v) < 0.0 {
                    v = -v;
                }
            }
            let f = Fr { o: pd + dv * 0.5, u, v, s: z * 1.35 };
            let l = l / (z * 1.35);
            lead(f.p(-l / 2.0, 0.0), f.p(-9.0, 0.0), volt(a));
            lead(f.p(9.0, 0.0), f.p(l / 2.0, 0.0), volt(b));
            let ch_on = st.on & 1 != 0;
            let col = on_col(ch_on);
            p.line_segment([f.p(-9.0, 0.0), f.p(-9.0, 3.0)], stroke);
            p.line_segment([f.p(9.0, 0.0), f.p(9.0, 3.0)], stroke);
            for (x0, x1) in [(-9.0, -4.5), (-2.5, 2.5), (4.5, 9.0)] {
                p.line_segment([f.p(x0, 3.0), f.p(x1, 3.0)], Stroke::new(ctx.lw + 1.0, col));
            }
            p.line_segment([f.p(-8.0, 6.5), f.p(8.0, 6.5)], Stroke::new(ctx.lw, if ch_on { GREEN } else { ctx.tc }));
            // gate lead
            if let Some(gp) = pos_of("g") {
                let ag = (gp - f.o).dot(f.u) / z;
                let bg = (gp - f.o).dot(f.v) / z;
                let pts = vec![f.p(0.0, 6.5), f.p(0.0, bg.max(8.0)), f.p(ag, bg.max(8.0)), gp];
                p.add(Shape::line(pts, Stroke::new(ctx.lw, cm(volt("g")))));
                p.circle_filled(gp, (2.4 * z.sqrt()).max(2.0), cm(volt("g")));
            }
            // body / free-wheeling diode on the other side
            let dd = st.on & 2 != 0;
            p.line_segment([f.p(-9.0, 0.0), f.p(-9.0, -8.0)], stroke);
            p.line_segment([f.p(9.0, 0.0), f.p(9.0, -8.0)], stroke);
            p.line_segment([f.p(-9.0, -8.0), f.p(-3.5, -8.0)], stroke);
            p.line_segment([f.p(3.5, -8.0), f.p(9.0, -8.0)], stroke);
            // anode = source side (b), cathode = drain side
            p.add(Shape::convex_polygon(vec![f.p(3.5, -11.5), f.p(3.5, -4.5), f.p(-3.0, -8.0)], if dd { GREEN } else { Color32::TRANSPARENT }, Stroke::new(1.0, ctx.tc)));
            p.line_segment([f.p(-3.0, -11.5), f.p(-3.0, -4.5)], Stroke::new(1.0, ctx.tc));
            pin_dots(&[a, b]);
        }
        "el_vcvs" | "el_vccs" | "el_ccvs" | "el_cccs" => {
            let Some((f, l)) = two("p", "n") else { return };
            lead(f.p(-l / 2.0, 0.0), f.p(-11.0, 0.0), volt("p"));
            lead(f.p(11.0, 0.0), f.p(l / 2.0, 0.0), volt("n"));
            let pts = vec![f.p(-11.0, 0.0), f.p(0.0, -11.0), f.p(11.0, 0.0), f.p(0.0, 11.0)];
            p.add(Shape::closed_line(pts, stroke));
            let cur = matches!(g.kind.as_str(), "el_vccs" | "el_cccs");
            if cur {
                arrow(p, f.p(5.0, 0.0), f.p(-5.0, 0.0), ctx.tc, ctx.lw, 5.0 * z);
            } else {
                p.text(f.p(-5.0, 0.0), Align2::CENTER_CENTER, "+", ctx.small.clone(), ctx.tc);
                p.text(f.p(5.0, 0.0), Align2::CENTER_CENTER, "−", ctx.small.clone(), ctx.tc);
            }
            for nm in ["cp", "cn"] {
                if let Some(pp) = pos_of(nm) {
                    p.line_segment([pp, f.o + (pp - f.o).normalized() * 11.0 * z], Stroke::new(ctx.lw, cm(volt(nm))));
                }
            }
            pin_dots(&["p", "n", "cp", "cn"]);
        }
        "el_transformer" | "el_ideal_transformer" | "el_coupled_inductors" => {
            let (Some(a1), Some(b1), Some(a2), Some(b2)) = (pos_of("p1"), pos_of("n1"), pos_of("p2"), pos_of("n2")) else { return };
            let m1 = a1 + (b1 - a1) * 0.5;
            let m2 = a2 + (b2 - a2) * 0.5;
            let cen = m1 + (m2 - m1) * 0.5;
            for (pa, pb, m, na, nb) in [(a1, b1, m1, "p1", "n1"), (a2, b2, m2, "p2", "n2")] {
                let dv = pb - pa;
                let l = dv.length() / z;
                let u = dv / (l * z).max(1.0);
                let mut v = rot(u);
                // the coil bulges toward the core
                if (cen - m).dot(v) < 0.0 {
                    v = -v;
                }
                let f = Fr { o: m, u, v, s: z };
                let h = (l * 0.5 - 4.0).max(6.0).min(18.0);
                lead(f.p(-l / 2.0, 0.0), f.p(-h, 0.0), volt(na));
                lead(f.p(h, 0.0), f.p(l / 2.0, 0.0), volt(nb));
                let mut pts = vec![];
                for j in 0..4 {
                    for t in 0..=10 {
                        let ph = std::f32::consts::PI * t as f32 / 10.0;
                        let a = -h + (2.0 * h) * (j as f32 + 0.5 - 0.5 * ph.cos()) / 4.0;
                        pts.push(f.p(a, 5.5 * ph.sin()));
                    }
                }
                p.add(Shape::line(pts, stroke));
                // polarity dot at p
                p.circle_filled(f.p(-h, 9.0), 1.8 * z.sqrt(), ctx.tc);
            }
            // core
            let dir = (b1 - a1).normalized();
            for off in [-1.5f32, 1.5] {
                let o = cen + (m2 - m1).normalized() * off * z;
                p.line_segment([o - dir * 17.0 * z, o + dir * 17.0 * z], Stroke::new(1.2, ctx.tc));
            }
            pin_dots(&["p1", "n1", "p2", "n2"]);
        }
        "el_half_bridge" | "el_hbridge" | "el_inverter3" => {
            let z = zr;
            let r = Rect::from_center_size(c, Vec2::new(g.size[0] * 0.56, g.size[1] * 0.9) * z);
            p.rect(r, CornerRadius::same(4), if ctx.dark { Color32::from_rgb(34, 38, 46) } else { Color32::from_rgb(232, 236, 244) }, stroke, StrokeKind::Inside);
            for pn in &g.pins {
                let pp = to(pn.pos);
                let inner = Pos2::new(pp.x.clamp(r.left(), r.right()), pp.y.clamp(r.top(), r.bottom()));
                let vlt = if pn.node >= 0 { d.v.get(pn.node as usize).copied().unwrap_or(0.0) } else { 0.0 };
                if pn.node >= 0 {
                    p.line_segment([pp, inner], Stroke::new(ctx.lw, cm(vlt)));
                    p.circle_filled(pp, (2.4 * z.sqrt()).max(2.0), cm(vlt));
                }
            }
            let nleg = st.x.len() / 3;
            let n = match g.kind.as_str() {
                "el_inverter3" => 3,
                "el_hbridge" => 2,
                _ => 1,
            };
            let _ = nleg;
            for k in 0..n {
                let cx = r.left() + r.width() * (k as f32 + 0.5) / n as f32;
                let (duty, hi, lo) = (st.x.get(3 * k).copied().unwrap_or(0.0), st.x.get(3 * k + 1).copied().unwrap_or(0.0), st.x.get(3 * k + 2).copied().unwrap_or(0.0));
                let bw = (r.width() / n as f32 * 0.5).min(14.0 * z);
                let bh = r.height() * 0.2;
                let top = r.top() + r.height() * 0.1;
                let boxes = [(Rect::from_min_size(Pos2::new(cx - bw / 2.0, top), Vec2::new(bw, bh)), hi), (Rect::from_min_size(Pos2::new(cx - bw / 2.0, top + bh * 1.2), Vec2::new(bw, bh)), lo)];
                if st.x.len() >= 3 * (k + 1) && !(hi == 0.0 && lo == 0.0 && duty > 0.0 && st.x.len() == 3 * n && false) {
                    for (rc, on) in boxes {
                        p.rect_filled(rc, 2.0, if on > 0.5 { GREEN } else { ctx.tc.gamma_multiply(0.18) });
                    }
                }
                // duty bar
                let bar = Rect::from_min_size(Pos2::new(cx - bw / 2.0, top + bh * 2.5), Vec2::new(bw, 4.0 * z.max(0.8)));
                p.rect_filled(bar, 1.0, ctx.tc.gamma_multiply(0.2));
                p.rect_filled(Rect::from_min_size(bar.min, Vec2::new(bar.width() * duty.clamp(0.0, 1.0), bar.height())), 1.0, Color32::from_rgb(90, 160, 240));
            }
            p.text(Pos2::new(r.center().x, r.bottom() - 3.0 * z), Align2::CENTER_BOTTOM, match g.kind.as_str() { "el_inverter3" => "3~", "el_hbridge" => "H", _ => "½H" }, ctx.small.clone(), ctx.tc);
        }
        "el_pmsm" | "el_induction" => {
            let z = zr;
            let rad = 19.0 * z;
            for pn in g.pins.iter().filter(|x| x.node >= 0) {
                let pp = to(pn.pos);
                let dir = (c - pp).normalized();
                let vlt = d.v.get(pn.node as usize).copied().unwrap_or(0.0);
                p.line_segment([pp, c - dir * rad], Stroke::new(ctx.lw, cm(vlt)));
                p.circle_filled(pp, (2.4 * z.sqrt()).max(2.0), cm(vlt));
            }
            p.circle(c, rad, if ctx.dark { Color32::from_rgb(34, 38, 46) } else { Color32::from_rgb(232, 236, 244) }, stroke);
            p.text(c - Vec2::new(0.0, 5.0 * z), Align2::CENTER_CENTER, if g.kind == "el_pmsm" { "PM" } else { "IM" }, ctx.font.clone(), ctx.tc);
            p.text(c + Vec2::new(0.0, 7.0 * z), Align2::CENTER_CENTER, "3~", ctx.small.clone(), ctx.tc);
            let th = st.x.get(1).copied().unwrap_or(0.0);
            p.line_segment([c + Vec2::new(th.cos(), th.sin()) * rad * 0.55, c + Vec2::new(th.cos(), th.sin()) * rad * 0.95], Stroke::new(2.0, Color32::from_rgb(255, 190, 60)));
            if let Some(sp) = pos_of("sense") {
                let _ = sp;
            }
        }
        "el_foc" | "el_vhz" | "el_dc_ctrl" => {
            let z = zr;
            let r = Rect::from_center_size(c, Vec2::new(g.size[0], g.size[1] * 0.9) * z);
            p.rect(r, CornerRadius::same(5), if ctx.dark { Color32::from_rgb(40, 44, 58) } else { Color32::from_rgb(226, 230, 244) }, stroke, StrokeKind::Inside);
            for pn in &g.pins {
                let pp = to(pn.pos);
                p.circle_filled(pp, (2.4 * z.sqrt()).max(2.0), Color32::from_rgb(150, 170, 210));
                let _ = pn;
            }
            let x = |i: usize| st.x.get(i).copied().unwrap_or(0.0) as f64;
            let txt = match g.kind.as_str() {
                "el_foc" => format!("n* {} rpm\nid* {}  iq* {} A", fmt_num(x(0).round()), fmt_num((x(2) * 10.0).round() / 10.0), fmt_num((x(3) * 10.0).round() / 10.0)),
                "el_vhz" => format!("f = {} Hz\nV̂ = {} V", fmt_num((x(0) * 10.0).round() / 10.0), fmt_num((x(1) * 10.0).round() / 10.0)),
                _ => format!("n* {} rpm\ni* {} A", fmt_num(x(0).round()), fmt_num((x(1) * 100.0).round() / 100.0)),
            };
            p.text(r.center(), Align2::CENTER_CENTER, txt, ctx.small.clone(), ctx.tc);
            let _ = ac;
        }
        _ => {
            let z = zr;
            let r = Rect::from_center_size(c, Vec2::new(g.size[0] * 0.7, g.size[1] * 0.7) * z);
            p.rect_stroke(r, CornerRadius::same(4), stroke, StrokeKind::Inside);
            p.text(c, Align2::CENTER_CENTER, g.kind.trim_start_matches("el_"), ctx.small.clone(), ctx.tc);
            for pn in &g.pins {
                p.circle_filled(to(pn.pos), 2.4 * z.sqrt(), ctx.wall);
            }
        }
    }
    let _ = viewkit::theme;
}

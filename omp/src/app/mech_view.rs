//! Mechanics view: the mechanical system on the model-map layout as a schematic of its parts.
//! Shafts turn with their angle, springs stretch and compress with their deflection (zigzag
//! length) next to a dashpot, gears spin with the shafts they connect, clutches close with their
//! engagement, sources and loads carry torque / force arrows. The connections carry the POWER
//! flow: line width ∝ √|P|, dots moving in the direction of the energy transfer. Below: the most
//! interesting quantities of the selected component over time (reaction forces of joints, speed /
//! acceleration of rigid bodies and shafts, forces of springs, torque of sources, ...) with the
//! shown frame marked; hovering a graph marks the values of its curves at the pointer.

use super::viewkit::{self, along, arrow, legend, mix, poly_dist, poly_len, rot, theme, tip, Cam, Hover};
use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind, Vec2};
use egui_plot::{Legend, Line, Plot, PlotPoints, VLine};
use omp::mechviz::{MechGeo, MechViz};
use omp::model::fmt_num;
use omp::run::CaseResult;
use std::f32::consts::{PI, TAU};

const DOT_GAP: f32 = 16.0;
const DOT_TRAVEL: f32 = 12.0;

struct Cache {
    key: (usize, usize, usize, usize),
    p_max: f32,
    /// per frame and link: dot displacement [gaps]
    phase: Vec<Vec<f32>>,
    /// largest |deflection| of every spring, largest |speed| of every shaft, largest |v| of bodies
    defl_max: Vec<f32>,
    w_max: Vec<f32>,
    f_max: f32,
}

pub struct MechView {
    pub flows: bool,
    pub dots: bool,
    pub labels: bool,
    pub values: bool,
    pub panel: bool,
    pub sel: Option<usize>,
    cam: Cam,
    cache: Option<Cache>,
}

impl Default for MechView {
    fn default() -> Self {
        MechView { flows: true, dots: true, labels: true, values: true, panel: true, sel: None, cam: Cam::default(), cache: None }
    }
}

pub fn has_data(r: &CaseResult) -> bool {
    r.mech.as_ref().is_some_and(|m| !m.layout.comps.is_empty() && m.energy.len() > 1)
}

pub fn times(r: &CaseResult) -> Vec<f64> {
    r.time.clone()
}

fn ch(r: &CaseResult, g: &MechGeo, name: &str, k: usize) -> Option<f32> {
    let i = g.ch.iter().find(|x| x.0 == name)?.1;
    r.data.get(i).and_then(|d| d.get(k)).map(|v| *v as f32).filter(|v| v.is_finite())
}

fn ch_max(r: &CaseResult, g: &MechGeo, name: &str) -> f32 {
    let Some(i) = g.ch.iter().find(|x| x.0 == name).map(|x| x.1) else { return 0.0 };
    r.data.get(i).map(|d| d.iter().fold(0.0f64, |m, v| if v.is_finite() { m.max(v.abs()) } else { m }) as f32).unwrap_or(0.0)
}

impl MechView {
    pub fn refit(&mut self) {
        self.cam.fitted = false;
        self.sel = None;
    }

    pub fn refit_view(&mut self) {
        self.cam.fitted = false;
    }

    fn ensure_cache(&mut self, case: usize, r: &CaseResult, mv: &MechViz) {
        let key = (case, mv.energy.len(), mv.layout.comps.len(), mv.layout.links.len());
        if self.cache.as_ref().map(|c| c.key) == Some(key) {
            return;
        }
        let p_max = mv.flow.iter().flat_map(|f| f.iter()).fold(0.0f32, |m, x| m.max(x.abs())).max(mv.power.iter().flat_map(|f| f.iter()).fold(0.0f32, |m, x| m.max(x.abs()))).max(1e-9);
        let nl = mv.layout.links.len();
        let span = (r.time.last().copied().unwrap_or(1.0) - r.time[0]).max(1e-12) as f32;
        let a = |p: f32| p.signum() * (p.abs() / p_max).sqrt();
        let mut phase: Vec<Vec<f32>> = Vec::with_capacity(mv.flow.len());
        for (k, f) in mv.flow.iter().enumerate() {
            if k == 0 {
                phase.push(vec![0.0; nl]);
                continue;
            }
            let dt = (r.time[k] - r.time[k - 1]) as f32;
            let row: Vec<f32> = (0..nl).map(|l| phase[k - 1][l] + DOT_TRAVEL * 0.5 * (a(f.get(l).copied().unwrap_or(0.0)) + a(mv.flow[k - 1].get(l).copied().unwrap_or(0.0))) * dt / span).collect();
            phase.push(row);
        }
        let defl_max = mv.layout.comps.iter().map(|g| ch_max(r, g, "deflection").max(ch_max(r, g, "angle")).max(ch_max(r, g, "twist angle"))).collect();
        let w_max = mv.layout.comps.iter().map(|g| ch_max(r, g, "speed").max(ch_max(r, g, "speed |v|"))).collect();
        let f_max = mv.layout.comps.iter().map(|g| ch_max(r, g, "applied force").max(ch_max(r, g, "motor torque")).max(ch_max(r, g, "applied torque")).max(ch_max(r, g, "torque")).max(ch_max(r, g, "force"))).fold(0.0, f32::max).max(1e-9);
        // the part exchanging most power is shown until another one is picked (without power flow: the first body or joint)
        if self.sel.is_none() {
            let nc = mv.layout.comps.len();
            let peak = |c: usize| mv.power.iter().map(|p| p.get(c).copied().unwrap_or(0.0).abs()).fold(0.0f32, f32::max);
            let best = (0..nc).filter(|c| !matches!(mv.layout.comps[*c].role.as_str(), "ground" | "body")).max_by(|a, b| peak(*a).partial_cmp(&peak(*b)).unwrap_or(std::cmp::Ordering::Equal));
            self.sel = best.filter(|c| peak(*c) > 1e-12).or_else(|| (0..nc).find(|c| mv.layout.comps[*c].role != "ground"));
        }
        self.cache = Some(Cache { key, p_max, phase, defl_max, w_max, f_max });
    }

    pub fn tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        let Some(m) = &r.mech else { return };
        ui.label(RichText::new("Display").strong());
        ui.checkbox(&mut self.flows, "power flow on the connections").on_hover_text("line width ∝ √|P| of the power carried, arrow in the direction of the energy transfer");
        ui.checkbox(&mut self.dots, "energy dots").on_hover_text("dots moving with the power flow (speed ∝ √|P|)");
        ui.checkbox(&mut self.labels, "labels");
        ui.checkbox(&mut self.values, "values").on_hover_text("angle / deflection / speed next to the parts");
        ui.checkbox(&mut self.panel, "component quantities").on_hover_text("graphs of the most interesting quantities of the selected part: reaction forces of joints, speed and acceleration of bodies, ...");
        ui.separator();
        ui.label(RichText::new("Components").strong());
        egui::ScrollArea::vertical().id_salt("mech_comps").max_height(300.0).show(ui, |ui| {
            for (i, g) in m.layout.comps.iter().enumerate() {
                if ui.selectable_label(self.sel == Some(i), format!("{} — {}", g.name, g.kind)).clicked() {
                    self.sel = Some(i);
                }
            }
        });
        ui.separator();
        ui.label(
            RichText::new(
                "Each part absorbs power (inertias J·ω·ω̇, springs −F·v̇, dampers and clutches their dissipation) or delivers it (sources); the rest goes to the rigid bodies. The power is routed along a spanning tree of the connections. Click a part to graph its key quantities, hover for values.",
            )
            .small()
            .weak(),
        );
    }

    pub fn show(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, k: usize) {
        let Some(mv) = &r.mech else { return };
        if !has_data(r) {
            ui.label(RichText::new("No mechanical states were stored for this run.").weak());
            return;
        }
        self.ensure_cache(case, r, mv);
        let k = k.min(mv.energy.len() - 1);
        let lay = &mv.layout;
        let cache = self.cache.as_ref().unwrap();
        let panel_h = if self.panel { (ui.available_height() * 0.34).clamp(160.0, 280.0) } else { 0.0 };
        let avail = ui.available_size() - Vec2::new(0.0, panel_h + if panel_h > 0.0 { 6.0 } else { 0.0 });
        let (resp, painter) = ui.allocate_painter(avail.max(Vec2::new(200.0, 160.0)), Sense::click_and_drag());
        let rect = resp.rect;
        let dark = ui.visuals().dark_mode;
        let (bg, tc, wall) = theme(dark);
        painter.rect_filled(rect, 0.0, bg);
        self.cam.handle(ui, &resp, lay.lo, lay.hi, 20.0);
        let (zoom, pan, origin) = (self.cam.zoom, self.cam.pan, rect.min);
        let to = move |p: [f32; 2]| -> Pos2 { origin + pan + Vec2::new(p[0], p[1]) * zoom };
        let painter = painter.with_clip_rect(rect);
        let pointer = resp.hover_pos();
        let small = FontId::proportional((9.5 * zoom.sqrt()).clamp(8.0, 12.0));
        let font = FontId::proportional((11.0 * zoom.sqrt()).clamp(9.0, 14.0));
        let mut tips: Vec<(f32, String)> = vec![];
        let flow = mv.flow.get(k).cloned().unwrap_or_default();
        let power = mv.power.get(k).cloned().unwrap_or_default();

        // ------------------------------------------------------------ connections with power flow
        for (li, l) in lay.links.iter().enumerate() {
            let pts: Vec<Pos2> = l.pts.iter().map(|p| to(*p)).collect();
            let p = flow.get(li).copied().unwrap_or(0.0);
            let a = (p.abs() / cache.p_max).sqrt().min(1.0);
            let base = if l.shaft { Color32::from_rgb(255, 170, 60) } else { Color32::from_rgb(120, 150, 200) };
            let (wd, col) = if self.flows && a > 0.02 { ((1.6 + 7.0 * a) * zoom.sqrt().min(1.6), mix(wall, base, 0.35 + 0.65 * a)) } else { ((1.4 * zoom.sqrt()).max(1.0), wall.gamma_multiply(0.55)) };
            painter.add(Shape::line(pts.clone(), Stroke::new(wd, col)));
            if self.flows && a > 0.02 && pts.len() >= 2 {
                let len = poly_len(&pts);
                // direction mark at the middle
                let (mid, t) = along(&pts, len * 0.5);
                let dir = if p >= 0.0 { t } else { -t };
                arrow(&painter, mid - dir * 7.0 * zoom.sqrt(), mid + dir * 7.0 * zoom.sqrt(), if dark { Color32::WHITE } else { Color32::BLACK }, 1.6, 8.0 * zoom.sqrt());
                if self.dots {
                    let gap = (DOT_GAP * zoom).max(10.0);
                    let n = (len / gap).floor() as i32;
                    let off = cache.phase.get(k).and_then(|f| f.get(li)).copied().unwrap_or(0.0).rem_euclid(1.0);
                    for j in 0..=n {
                        let s = (j as f32 + off) * gap;
                        if s <= len {
                            let (q, _) = along(&pts, s);
                            painter.circle_filled(q, (1.3 + 1.5 * a) * zoom.sqrt(), if dark { Color32::WHITE } else { Color32::from_gray(30) });
                        }
                    }
                }
            }
            let d = poly_dist(pointer.unwrap_or(Pos2::new(-1e5, -1e5)), &pts);
            if d < 6.0 {
                let (na, nb) = (&lay.comps[l.a.0].name, &lay.comps[l.b.0].name);
                let (from, tow) = if p >= 0.0 { (na, nb) } else { (nb, na) };
                tips.push((d + 4.0, format!("{na}.{} – {nb}.{}\npower {} W  {from} → {tow}\n{}", lay.comps[l.a.0].pins[l.a.1].name, lay.comps[l.b.0].pins[l.b.1].name, fmt_num(p.abs() as f64), if l.shaft { "rotational (shaft) connection" } else { "frame connection" })));
            }
        }

        // ------------------------------------------------------------ components
        let ctx = Ctx { p: &painter, zoom, dark, tc, wall, font: font.clone(), small: small.clone() };
        let mut hit: Option<(usize, f32)> = None;
        for (ci, g) in lay.comps.iter().enumerate() {
            self.draw_comp(&ctx, r, mv, cache, ci, g, k, &to);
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
            // power badge: delivering (red, up) or absorbing (blue) as a dot growing with √|P|
            let pw = power.get(ci).copied().unwrap_or(0.0);
            let a = (pw.abs() / cache.p_max).sqrt().min(1.0);
            if self.flows && a > 0.03 && g.role != "ground" {
                let col = if pw < 0.0 { Color32::from_rgb(240, 110, 80) } else { Color32::from_rgb(90, 150, 240) };
                painter.circle_filled(box_.right_top() + Vec2::new(-4.0, 4.0), (3.0 + 5.0 * a) * zoom.sqrt(), col.gamma_multiply(0.9));
            }
            if self.labels {
                let mut t = g.name.clone();
                if self.values {
                    t += &value_text(r, g, k);
                }
                let gl = painter.layout_no_wrap(t, small.clone(), tc);
                let pos = Pos2::new(c.x, box_.top() - 2.0);
                let rr = Align2::CENTER_BOTTOM.anchor_size(pos, gl.size());
                painter.rect_filled(rr.expand(2.0), CornerRadius::same(3), if dark { Color32::from_rgba_unmultiplied(24, 26, 30, 205) } else { Color32::from_rgba_unmultiplied(246, 247, 249, 205) });
                painter.galley(rr.min, gl, tc);
            }
        }
        if let Some((ci, _)) = hit {
            let g = &lay.comps[ci];
            let mut s = format!("{}  ({})", g.name, g.kind);
            let pw = power.get(ci).copied().unwrap_or(0.0);
            if !matches!(g.role.as_str(), "ground" | "joint" | "other") || pw != 0.0 {
                s += &format!("\npower {} W ({})", fmt_num(pw.abs() as f64), if pw < 0.0 { "delivers" } else { "absorbs" });
            }
            for (n, i) in g.ch.iter().take(14) {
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
        painter.text(rect.left_top() + Vec2::new(10.0, 8.0), Align2::LEFT_TOP, format!("{} · t = {} s", r.case_name, fmt_num(r.time[k])), FontId::proportional(13.0), tc);
        // legend of the power marks
        let ly = rect.bottom() - 40.0;
        painter.circle_filled(Pos2::new(rect.left() + 18.0, ly), 5.0, Color32::from_rgb(240, 110, 80));
        painter.text(Pos2::new(rect.left() + 28.0, ly), Align2::LEFT_CENTER, "delivers power (source)", FontId::proportional(11.0), tc);
        painter.circle_filled(Pos2::new(rect.left() + 18.0, ly + 16.0), 5.0, Color32::from_rgb(90, 150, 240));
        painter.text(Pos2::new(rect.left() + 28.0, ly + 16.0), Align2::LEFT_CENTER, "absorbs power (storage / dissipation)", FontId::proportional(11.0), tc);
        let _ = legend;
        if let (Some(p), Some((_, t))) = (pointer, tips.iter().min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))) {
            tip(&painter, rect, p, t, dark);
        }

        // ------------------------------------------------------------ quantities of the selected part
        if panel_h > 0.0 {
            ui.add_space(6.0);
            self.quantity_panel(ui, r, mv, k, panel_h);
        }
    }

    /// Graphs of the key quantities of the selected component, side by side.
    fn quantity_panel(&self, ui: &mut egui::Ui, r: &CaseResult, mv: &MechViz, k: usize, h: f32) {
        let t = &r.time;
        let Some(ci) = self.sel.filter(|c| *c < mv.layout.comps.len()) else {
            ui.label(RichText::new("Select a part (click it on the schematic or in the tree) to graph its key quantities.").weak());
            return;
        };
        let g = &mv.layout.comps[ci];
        let groups = key_groups(r, mv, ci, k);
        ui.horizontal(|ui| {
            ui.label(RichText::new(&g.name).strong());
            ui.label(RichText::new(format!("({})", g.kind)).weak());
            if groups.is_empty() {
                ui.label(RichText::new("no recorded quantities").weak());
            }
        });
        if groups.is_empty() {
            return;
        }
        let n = groups.len();
        let gap = ui.spacing().item_spacing.x;
        let wd = ((ui.available_width() - gap * (n as f32 - 1.0)) / n as f32).max(120.0);
        let ph = (h - 52.0).max(70.0);
        ui.horizontal_top(|ui| {
            for (gi, grp) in groups.iter().enumerate() {
                ui.vertical(|ui| {
                    ui.set_width(wd);
                    let head = grp.series.first().and_then(|s| s.now).map(|v| format!("{}: {} {}", grp.title, fmt_num(v), grp.unit)).unwrap_or_else(|| grp.title.clone());
                    ui.label(RichText::new(head).small().strong());
                    let legend = grp.series.len() > 1;
                    let mut plot = Plot::new(format!("mech_q_{ci}_{gi}")).width(wd).height(ph).y_axis_label(grp.unit.clone()).show_crosshair(false).show_x(false).show_y(false).cursor_color(Color32::TRANSPARENT).link_axis(egui::Id::unique("mech_axis"), [true, false]);
                    if legend {
                        plot = plot.legend(Legend::default());
                    }
                    let resp = plot.show(ui, |pu| {
                        let mut hv = Hover::begin(pu, Some(egui::Id::unique("mech_cursor")));
                        for (si, s) in grp.series.iter().enumerate() {
                            let col = PAL[si % PAL.len()];
                            pu.line(Line::new(s.name.clone(), PlotPoints::from(s.pts.clone())).color(col).width(if si == 0 { 2.0 } else { 1.4 }));
                            hv.track(pu, &s.name, col, &grp.unit, &s.pts);
                        }
                        pu.vline(VLine::new("", t[k]).color(Color32::from_rgba_unmultiplied(255, 210, 60, 120)));
                        hv
                    });
                    resp.inner.paint(ui, &resp.transform, "t", "s");
                });
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_comp(&self, ctx: &Ctx, r: &CaseResult, mv: &MechViz, cache: &Cache, ci: usize, g: &MechGeo, k: usize, to: &dyn Fn([f32; 2]) -> Pos2) {
        let p = ctx.p;
        let z = ctx.zoom;
        let c = to(g.pos);
        let stroke = Stroke::new((1.8 * z.sqrt()).clamp(1.2, 3.4), ctx.tc);
        let v = |n: &str| ch(r, g, n, k);
        let pin_pos = |name: &str| g.pins.iter().find(|x| x.name == name).map(|x| to(x.pos));
        let fill = if ctx.dark { Color32::from_rgb(38, 42, 52) } else { Color32::from_rgb(228, 232, 242) };
        let w_max = cache.w_max.get(ci).copied().unwrap_or(0.0);
        let defl_max = cache.defl_max.get(ci).copied().unwrap_or(0.0);
        let w_frac = |n: &str| -> f32 { (v(n).unwrap_or(0.0).abs() / w_max.max(1e-9)).clamp(0.0, 1.0) };
        let half = Vec2::new(g.size[0], g.size[1]) * 0.5 * z;
        // leads from the center to every pin of the compact glyphs
        let leads = |from: Pos2, skip: &[&str]| {
            for pn in &g.pins {
                if skip.contains(&pn.name.as_str()) {
                    continue;
                }
                let q = to(pn.pos);
                p.line_segment([from, q], Stroke::new(1.2 * z.sqrt().max(1.0), ctx.wall.gamma_multiply(0.8)));
                p.circle_filled(q, 2.2 * z.sqrt(), ctx.wall);
            }
        };
        match g.role.as_str() {
            "ground" => {
                // hatched wall under the (top) pin
                let pin = g.pins.first().map(|x| (to(x.pos), x.dir)).unwrap_or((c, [0.0, -1.0]));
                let dir = Vec2::new(-pin.1[0], -pin.1[1]);
                let n = rot(dir);
                let a = pin.0 + dir * 4.0 * z;
                p.line_segment([pin.0, a], stroke);
                p.line_segment([a - n * 16.0 * z, a + n * 16.0 * z], stroke);
                for j in -3..=3 {
                    let q = a + n * (j as f32 * 5.0 * z);
                    p.line_segment([q, q + dir * 6.0 * z + n * 4.0 * z], Stroke::new(1.0, ctx.tc.gamma_multiply(0.8)));
                }
            }
            "shaft" => {
                let rad = 17.0 * z;
                let th = v("angle").unwrap_or(0.0);
                let a = w_frac("speed");
                leads(c, &[]);
                p.circle(c, rad, mix(fill, Color32::from_rgb(255, 170, 60), 0.15 + 0.6 * a), stroke);
                for j in 0..6 {
                    let ang = th + TAU * j as f32 / 6.0;
                    p.line_segment([c + Vec2::new(ang.cos(), ang.sin()) * rad * 0.3, c + Vec2::new(ang.cos(), ang.sin()) * rad * 0.92], Stroke::new(1.3, ctx.tc.gamma_multiply(0.8)));
                }
                p.circle_filled(c, rad * 0.16, ctx.tc);
                // speed arrow around the disk
                if let Some(w) = v("speed") {
                    let sgn = if w >= 0.0 { 1.0 } else { -1.0 };
                    let a0 = -0.6 * sgn;
                    let pts: Vec<Pos2> = (0..=10).map(|i| c + Vec2::new((a0 + sgn * 1.4 * i as f32 / 10.0).cos(), -(a0 + sgn * 1.4 * i as f32 / 10.0).sin()) * rad * 1.22).collect();
                    p.add(Shape::line(pts.clone(), Stroke::new(1.5, Color32::from_rgb(255, 190, 60))));
                    if let (Some(l), Some(b)) = (pts.last(), pts.get(pts.len().saturating_sub(2))) {
                        arrow(p, *b, *l, Color32::from_rgb(255, 190, 60), 1.5, 6.0 * z.sqrt());
                    }
                }
            }
            "body" => {
                let r_ = Rect::from_center_size(c, half * 1.5);
                let a = w_frac("speed |v|");
                leads(c, &[]);
                p.rect(r_, CornerRadius::same(5), mix(fill, Color32::from_rgb(90, 160, 240), 0.1 + 0.6 * a), stroke, StrokeKind::Inside);
                if let Some(s) = v("speed |v|") {
                    let l = (s / w_max.max(1e-9)).clamp(0.0, 1.0) * r_.width() * 0.4;
                    if l > 2.0 {
                        arrow(p, c - Vec2::new(l * 0.5, 0.0), c + Vec2::new(l * 0.5, 0.0), Color32::from_rgb(90, 170, 255), 2.0, 8.0 * z.sqrt());
                    }
                }
                p.text(c + Vec2::new(0.0, half.y * 0.5), Align2::CENTER_CENTER, "m", ctx.small.clone(), ctx.tc.gamma_multiply(0.6));
            }
            "spring" => {
                let (Some(pa), Some(pb)) = (pin_pos("A"), pin_pos("B")) else { return };
                let dv = pb - pa;
                let l = dv.length();
                let u = dv / l.max(1.0);
                let n = rot(u);
                let x = (v("deflection").unwrap_or(0.0) / defl_max.max(1e-9)).clamp(-1.0, 1.0);
                let col = if x > 0.0 { mix(ctx.tc, Color32::from_rgb(90, 150, 255), x.abs()) } else { mix(ctx.tc, Color32::from_rgb(255, 110, 80), x.abs()) };
                // spring on one side: coil length follows the deflection
                let off = 9.0 * z;
                let cl = l * (0.55 + 0.3 * x);
                let (s0, s1) = (0.5 * (l - cl), 0.5 * (l + cl));
                let amp = (6.0 - 3.0 * x) * z;
                let mut pts = vec![pa + n * off, pa + n * off + u * s0];
                let nn = 9;
                for j in 0..nn {
                    let s = s0 + (j as f32 + 0.5) * cl / nn as f32;
                    pts.push(pa + n * off + u * s + n * (if j % 2 == 0 { amp } else { -amp }));
                }
                pts.push(pa + n * off + u * s1);
                pts.push(pb + n * off);
                p.add(Shape::line(pts, Stroke::new(stroke.width, col)));
                // dashpot on the other side: cylinder fixed to B, piston to A
                let dl = l * 0.5;
                let piston = (0.5 * (l - dl)) + dl * (0.5 + 0.35 * x);
                let o = -off;
                p.line_segment([pa + n * o, pa + n * o + u * piston], stroke);
                let cyl0 = 0.5 * (l + dl) - dl;
                let cyl = [pa + n * (o + 5.0 * z) + u * (0.5 * l - 0.5 * dl), pa + n * (o - 5.0 * z) + u * (0.5 * l - 0.5 * dl)];
                let _ = (cyl0, cyl);
                let (c0, c1) = (0.5 * (l - dl), 0.5 * (l + dl));
                p.add(Shape::line(vec![pa + n * (o + 5.0 * z) + u * c1, pa + n * (o + 5.0 * z) + u * c0, pa + n * (o - 5.0 * z) + u * c0, pa + n * (o - 5.0 * z) + u * c1], stroke));
                p.line_segment([pa + n * (o + 3.5 * z) + u * piston, pa + n * (o - 3.5 * z) + u * piston], Stroke::new(stroke.width + 1.0, ctx.tc));
                p.line_segment([pa + n * o + u * c1, pb + n * o], stroke);
                p.circle_filled(pa, 2.4 * z.sqrt(), ctx.wall);
                p.circle_filled(pb, 2.4 * z.sqrt(), ctx.wall);
            }
            "rspring" => {
                let rad = 15.0 * z;
                leads(c, &[]);
                p.circle(c, rad * 1.15, fill, Stroke::new(1.0, ctx.wall));
                // spiral spring
                let a = v("angle").or(v("twist angle")).unwrap_or(0.0);
                let pts: Vec<Pos2> = (0..60).map(|i| {
                    let s = i as f32 / 59.0;
                    let ang = s * 3.0 * TAU;
                    c + Vec2::new(ang.cos(), -ang.sin()) * rad * (0.15 + 0.7 * s)
                }).collect();
                p.add(Shape::line(pts, Stroke::new(stroke.width, ctx.tc.gamma_multiply(0.9))));
                let x = (a / defl_max.max(1e-9)).clamp(-1.0, 1.0);
                let ang = 1.2 * x + PI * 0.5;
                arrow(p, c, c + Vec2::new(ang.cos(), -ang.sin()) * rad * 1.1, if x >= 0.0 { Color32::from_rgb(90, 150, 255) } else { Color32::from_rgb(255, 110, 80) }, 2.0, 7.0 * z.sqrt());
            }
            "gear" => {
                leads(c, &[]);
                let ratio = g.par.iter().find(|x| x.0 == "ratio").map(|x| x.1.abs() as f32).filter(|x| *x > 1e-6).unwrap_or(1.0);
                let (r1, r2) = (15.0 * z * (1.0 / ratio).clamp(0.6, 1.6).sqrt(), 15.0 * z * ratio.clamp(0.6, 1.6).sqrt());
                let c1 = c - Vec2::new(r1 * 0.95, 0.0);
                let c2 = c + Vec2::new(r2 * 0.95, 0.0);
                let th = neighbor_angle(r, mv, ci, k);
                for (cc, rr, a0, teeth) in [(c1, r1, th.0, (r1 / z * 0.8).round() as i32), (c2, r2, th.1, (r2 / z * 0.8).round() as i32)] {
                    let n = teeth.max(6) as usize;
                    let mut pts = vec![];
                    for j in 0..n * 4 {
                        let ang = a0 + TAU * j as f32 / (n * 4) as f32;
                        let rt = if (j / 2) % 2 == 0 { rr } else { rr * 0.84 };
                        pts.push(cc + Vec2::new(ang.cos(), -ang.sin()) * rt);
                    }
                    p.add(Shape::closed_line(pts, stroke));
                    p.circle_filled(cc, 2.0 * z.sqrt(), ctx.tc);
                }
            }
            "clutch" => {
                leads(c, &[]);
                let eng = v("engagement").map(|e| e.clamp(0.0, 1.0)).unwrap_or(if g.kind == "freewheel" { 1.0 } else { 0.5 });
                let gap = (1.0 - eng) * 9.0 * z + 1.5;
                let hh = half.y * 0.7;
                let hot = v("dissipated power").map(|d| (d.abs() / ch_max(r, g, "dissipated power").max(1e-9)).clamp(0.0, 1.0)).unwrap_or(0.0);
                for s in [-1.0f32, 1.0] {
                    let r_ = Rect::from_center_size(c + Vec2::new(s * (gap * 0.5 + 3.0 * z), 0.0), Vec2::new(6.0 * z, hh * 2.0));
                    p.rect(r_, CornerRadius::same(2), mix(fill, Color32::from_rgb(255, 90, 50), hot), stroke, StrokeKind::Inside);
                }
                p.text(c + Vec2::new(0.0, hh + 8.0 * z), Align2::CENTER_CENTER, g.kind.as_str(), ctx.small.clone(), ctx.tc.gamma_multiply(0.7));
            }
            "source" | "load" => {
                leads(c, &[]);
                let rad = 15.0 * z;
                p.circle(c, rad, mix(fill, Color32::from_rgb(255, 150, 70), 0.18), stroke);
                let q = v("motor torque").or(v("applied torque")).or(v("torque")).or(v("engine torque")).or(v("force")).or(v("applied force")).unwrap_or(0.0);
                let a = (q.abs() / cache.f_max).clamp(0.0, 1.0);
                let lin = matches!(g.kind.as_str(), "force" | "motor_lin" | "lin_actuator" | "motor_driveline_lin" | "hydraulic_actuator" | "pressure");
                if lin {
                    let l = (0.3 + 0.7 * a) * rad * 1.6;
                    let d = if q >= 0.0 { 1.0 } else { -1.0 };
                    arrow(p, c - Vec2::new(l * 0.5 * d, 0.0), c + Vec2::new(l * 0.5 * d, 0.0), Color32::from_rgb(255, 170, 70), 2.4, 9.0 * z.sqrt());
                } else {
                    let sgn = if q >= 0.0 { 1.0 } else { -1.0 };
                    let a0 = -sgn;
                    let pts: Vec<Pos2> = (0..=12).map(|i| {
                        let ang = a0 + sgn * 2.1 * i as f32 / 12.0 + PI * 0.5;
                        c + Vec2::new(ang.cos(), -ang.sin()) * rad * (0.35 + 0.5 * a)
                    }).collect();
                    p.add(Shape::line(pts.clone(), Stroke::new(2.4, Color32::from_rgb(255, 170, 70))));
                    if pts.len() > 2 {
                        arrow(p, pts[pts.len() - 2], pts[pts.len() - 1], Color32::from_rgb(255, 170, 70), 2.4, 8.0 * z.sqrt());
                    }
                }
                p.text(c + Vec2::new(0.0, rad + 7.0 * z), Align2::CENTER_CENTER, g.kind.as_str(), ctx.small.clone(), ctx.tc.gamma_multiply(0.7));
            }
            "joint" => {
                leads(c, &[]);
                let rad = 9.0 * z;
                let f = v("reaction |F|").unwrap_or(0.0);
                let a = (f / ch_max(r, g, "reaction |F|").max(1e-9)).clamp(0.0, 1.0);
                match g.kind.as_str() {
                    "revolute" | "rev_sph" | "rev_trans" => {
                        p.circle(c, rad, fill, stroke);
                        p.circle_filled(c, rad * 0.35, ctx.tc);
                    }
                    "prismatic" => {
                        p.rect(Rect::from_center_size(c, Vec2::new(rad * 3.2, rad * 1.4)), CornerRadius::same(2), fill, stroke, StrokeKind::Inside);
                        p.rect_filled(Rect::from_center_size(c, Vec2::new(rad * 1.1, rad * 1.0)), 1.0, ctx.tc);
                    }
                    "spherical" => {
                        p.circle_filled(c, rad, mix(fill, ctx.tc, 0.5));
                        p.circle_stroke(c, rad, stroke);
                    }
                    _ => {
                        p.rect(Rect::from_center_size(c, Vec2::splat(rad * 1.8)), CornerRadius::same(3), fill, stroke, StrokeKind::Inside);
                    }
                }
                // reaction force as a ring that glows with the load
                p.circle_stroke(c, rad * 1.5, Stroke::new(1.0 + 2.5 * a, Color32::from_rgb(240, 130, 70).gamma_multiply(0.2 + 0.8 * a)));
                p.text(c + Vec2::new(0.0, rad * 2.6), Align2::CENTER_CENTER, g.kind.as_str(), ctx.small.clone(), ctx.tc.gamma_multiply(0.7));
            }
            _ => {
                leads(c, &[]);
                let r_ = Rect::from_center_size(c, half * 1.4);
                p.rect(r_, CornerRadius::same(4), fill, stroke, StrokeKind::Inside);
                p.text(c, Align2::CENTER_CENTER, g.kind.as_str(), ctx.small.clone(), ctx.tc.gamma_multiply(0.8));
            }
        }
        let _ = (viewkit::theme, ctx.font.clone(), ctx.wall);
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

/// Angles of the shafts at the first two shaft pins of a gear-like part (through the links).
fn neighbor_angle(r: &CaseResult, mv: &MechViz, ci: usize, k: usize) -> (f32, f32) {
    let mut out = vec![];
    for l in &mv.layout.links {
        for (me, other) in [(l.a, l.b), (l.b, l.a)] {
            if me.0 == ci
                && mv.layout.comps[ci].pins[me.1].shaft
                && let Some(a) = ch(r, &mv.layout.comps[other.0], "angle", k) {
                    out.push((me.1, a));
                }
        }
    }
    out.sort_by_key(|x| x.0);
    (out.first().map(|x| x.1).unwrap_or(0.0), out.get(1).map(|x| x.1).unwrap_or(0.0))
}

/// Short value text under a part's name.
fn value_text(r: &CaseResult, g: &MechGeo, k: usize) -> String {
    let f = |v: f32| fmt_num(((v as f64) * 1000.0).round() / 1000.0);
    match g.role.as_str() {
        "shaft" => ch(r, g, "speed (rpm)", k).map(|w| format!("\n{} rpm", fmt_num(w.round() as f64))).unwrap_or_default(),
        "body" => ch(r, g, "speed |v|", k).map(|s| format!("\n|v| {} m/s", f(s))).unwrap_or_default(),
        "spring" => format!("\nΔl {} m, F {} N", ch(r, g, "deflection", k).map(f).unwrap_or_default(), ch(r, g, "force", k).map(|x| fmt_num(x as f64)).unwrap_or_default()),
        "rspring" => format!("\n{} rad, {} N·m", ch(r, g, "angle", k).or(ch(r, g, "twist angle", k)).map(f).unwrap_or_default(), ch(r, g, "torque", k).map(|x| fmt_num(x as f64)).unwrap_or_default()),
        "source" | "load" => ch(r, g, "power", k).map(|p| format!("\ndelivers {} W", fmt_num(p.round() as f64))).or_else(|| ch(r, g, "applied force", k).map(|p| format!("\n{} N", fmt_num(p as f64)))).unwrap_or_default(),
        "clutch" => ch(r, g, "engagement", k).map(|p| format!("\nengaged {}", f(p))).unwrap_or_default(),
        _ => String::new(),
    }
}

const PAL: [Color32; 4] = [Color32::from_rgb(86, 156, 236), Color32::from_rgb(236, 128, 72), Color32::from_rgb(110, 200, 110), Color32::from_rgb(214, 100, 200)];

struct Series {
    name: String,
    pts: Vec<[f64; 2]>,
    /// value at the shown frame
    now: Option<f64>,
}

struct Group {
    title: String,
    unit: String,
    series: Vec<Series>,
}

/// (title, channel names, only the first of the names that exist): the quantities worth a graph per glyph class.
type Spec = (&'static str, &'static [&'static str], bool);

fn specs(g: &MechGeo) -> Vec<Spec> {
    match g.role.as_str() {
        "body" => vec![
            ("Velocity", &["speed |v|", "velocity x", "velocity y", "velocity z"], false),
            ("Acceleration", &["acceleration x", "acceleration y", "acceleration z"], false),
            ("Angular velocity", &["angular speed |ω|", "angular velocity x", "angular velocity y", "angular velocity z"], false),
            ("Contact force", &["contact force |F|", "contact force x", "contact force y", "contact force z"], false),
            ("Position", &["position x", "position y", "position z"], false),
        ],
        "joint" => vec![
            ("Reaction force", &["reaction |F|", "reaction Fx", "reaction Fy", "reaction Fz"], false),
            ("Reaction moment", &["reaction |T|", "reaction Tx", "reaction Ty", "reaction Tz"], false),
            ("Relative displacement", &["relative displacement x (joint frame)", "relative displacement y (joint frame)", "relative displacement z (joint frame)"], false),
            ("Relative rotation", &["relative rotation x (joint frame)", "relative rotation y (joint frame)", "relative rotation z (joint frame)"], false),
        ],
        "shaft" => vec![("Speed", &["speed"], true), ("Acceleration", &["acceleration"], true), ("Angle", &["angle"], true)],
        "spring" => vec![("Force", &["force"], true), ("Deflection", &["deflection"], true), ("Length rate", &["length rate"], true)],
        "rspring" => vec![("Torque", &["torque"], true), ("Angle", &["angle", "twist angle"], true), ("Angular rate", &["angular rate", "twist rate"], true)],
        "clutch" => vec![
            ("Transmitted torque", &["transmitted torque"], true),
            ("Slip speed", &["slip speed", "relative speed"], true),
            ("Engagement", &["engagement"], true),
            ("Dissipated power", &["dissipated power"], true),
        ],
        "source" | "load" => vec![
            ("Torque / force", &["motor torque", "applied torque", "engine torque", "torque", "actuator force", "applied force", "force"], true),
            ("Speed", &["speed", "engine speed", "relative speed"], true),
            ("Power delivered", &["power"], true),
            ("Position / angle", &["angle", "position", "relative angle"], true),
        ],
        "gear" => vec![
            ("Torque", &["torque on input", "torque on output", "torque on carrier", "torque on ring", "torque on sun", "impeller torque", "turbine torque", "contact force"], false),
            ("Speed ratio", &["speed ratio"], true),
        ],
        _ => vec![],
    }
}

/// The graphs of a component: the preferred quantities of its glyph class that were recorded and are not
/// identically zero (a contact force graph of a body that never touches anything would only be noise), plus
/// the absorbed power of the storage / dissipation parts; for unknown parts the recorded channels by unit.
fn key_groups(r: &CaseResult, mv: &MechViz, ci: usize, k: usize) -> Vec<Group> {
    let g = &mv.layout.comps[ci];
    let series = |name: &str| -> Option<Series> {
        let i = g.ch.iter().find(|x| x.0 == name)?.1;
        let d = r.data.get(i)?;
        let pts: Vec<[f64; 2]> = r.time.iter().zip(d.iter()).filter(|(_, y)| y.is_finite()).map(|(t, y)| [*t, *y]).collect();
        Some(Series { name: name.to_string(), pts, now: d.get(k).copied().filter(|v| v.is_finite()) })
    };
    let unit_of = |name: &str| g.ch.iter().find(|x| x.0 == name).and_then(|x| r.channels.get(x.1)).map(|c| c.unit.clone()).unwrap_or_default();
    let nonzero = |s: &Series| s.pts.iter().any(|p| p[1].is_finite() && p[1].abs() > 1e-12);
    let mut out: Vec<Group> = vec![];
    for (title, names, first) in specs(g) {
        let mut ser: Vec<Series> = vec![];
        for n in names {
            if let Some(s) = series(n) {
                ser.push(s);
                if first {
                    break;
                }
            }
        }
        if ser.is_empty() || !ser.iter().any(nonzero) {
            continue;
        }
        let unit = unit_of(&ser[0].name);
        out.push(Group { title: title.to_string(), unit, series: ser });
    }
    if matches!(g.role.as_str(), "shaft" | "spring" | "rspring" | "clutch") && out.len() < 4 {
        let pts: Vec<[f64; 2]> = (0..mv.power.len().min(r.time.len())).map(|i| [r.time[i], mv.power[i].get(ci).copied().unwrap_or(0.0) as f64]).collect();
        out.push(Group { title: "Absorbed power".into(), unit: "W".into(), series: vec![Series { name: "absorbed power".into(), pts, now: mv.power.get(k).and_then(|p| p.get(ci)).map(|v| *v as f64) }] });
    }
    if out.is_empty() {
        // unknown part: the recorded channels grouped by unit
        let mut units: Vec<String> = vec![];
        for (n, _) in &g.ch {
            let u = unit_of(n);
            if !units.contains(&u) {
                units.push(u);
            }
        }
        for u in units.into_iter().take(4) {
            let ser: Vec<Series> = g.ch.iter().filter(|(n, _)| unit_of(n) == u).take(4).filter_map(|(n, _)| series(n)).collect();
            if ser.iter().any(nonzero) {
                out.push(Group { title: if u.is_empty() || u == "-" { "Value".into() } else { format!("Quantity [{u}]") }, unit: u, series: ser });
            }
        }
    }
    out.truncate(4);
    out
}

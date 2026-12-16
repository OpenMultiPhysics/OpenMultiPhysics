//! PDE field view: the nodal fields of the 2D finite-element PDE components (`pde_field_2d`,
//! `CaseResult::pde_fields`, `omp::pde::field2d::PdeFieldViz`) on their triangle mesh, colored per
//! node. One frame per time step (Transient), mode (Modal), frequency (Frequency) or a single
//! frame (Static). Reads stored results only; nothing is recomputed.

use super::icons;
use super::theme;
use super::viewkit::{self, Cam, fmt2};
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2};
use omp::pde::field2d::PdeFieldViz;
use omp::run::CaseResult;
use std::collections::HashMap;
use wbm::render::Colormap;

/// True when the case has a usable PDE field.
pub fn has_data(r: &CaseResult) -> bool {
    r.pde_fields.iter().any(usable)
}

fn usable(f: &PdeFieldViz) -> bool {
    !f.frames.is_empty()
        && f.nodes.len() >= 3
        && !f.tris.is_empty()
        && f.frames.iter().all(|fr| fr.values.len() == f.nodes.len())
}

/// Frame axis of a field: "t", "mode", "f" or "" (static).
pub fn axis_name(axis: &str) -> &'static str {
    match axis {
        "t" => "time",
        "mode" => "mode",
        "f" => "frequency",
        _ => "static",
    }
}

#[derive(Default)]
pub struct PdeView {
    /// index into `CaseResult::pde_fields`
    pub comp: usize,
    pub cmap: Option<Colormap>,
    /// color scale over the whole run (else per frame)
    pub fixed: bool,
    pub cam: Cam,
    /// (case, field, bounds lo, bounds hi) of the mesh nodes
    bounds: Option<(usize, usize, [f32; 2], [f32; 2])>,
    /// (case, field) -> value range over all frames
    ranges: HashMap<(usize, usize), (f32, f32)>,
    /// sidebar filter query for PDE fields
    search: String,
}

impl PdeView {
    pub fn reset(&mut self) {
        self.comp = 0;
        self.bounds = None;
        self.ranges.clear();
        self.cam.fitted = false;
    }

    /// The selected field (the first usable one when the selection is stale).
    pub fn dom<'a>(&self, r: &'a CaseResult) -> Option<&'a PdeFieldViz> {
        r.pde_fields.get(self.comp).filter(|f| usable(f)).or_else(|| r.pde_fields.iter().find(|f| usable(f)))
    }

    /// Frame values of the shared slider (times, mode numbers or frequencies).
    pub fn frame_axis(&self, r: &CaseResult) -> Vec<f64> {
        self.dom(r).map(|f| f.frames.iter().map(|x| x.t).collect()).unwrap_or_default()
    }

    pub fn tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        ui.label(RichText::new("PDE Field").strong());
        let mut names: Vec<(usize, String)> = r
            .pde_fields
            .iter()
            .enumerate()
            .filter(|(_, f)| usable(f))
            .map(|(i, f)| (i, format!("{} — {} [{}]", f.comp, f.field, f.unit)))
            .collect();
        names.sort_by(|a, b| a.1.cmp(&b.1));
        let total = names.len();
        if total > 1 {
            let q = self.search.trim().to_ascii_lowercase();
            let matched = if q.is_empty() {
                total
            } else {
                names.iter().filter(|(_, n)| n.to_ascii_lowercase().contains(&q)).count()
            };
            let badge = (!q.is_empty()).then(|| format!("{matched}/{total}"));
            viewkit::search_box(
                ui,
                ui.make_persistent_id("pde_field_search"),
                &mut self.search,
                "Filter fields…",
                badge.as_deref(),
            );
            ui.add_space(theme::SP_XS);
        }
        let q = self.search.trim().to_ascii_lowercase();
        let mut shown = 0usize;
        for (i, n) in names {
            if !q.is_empty() && !n.to_ascii_lowercase().contains(&q) {
                continue;
            }
            shown += 1;
            if ui.selectable_label(self.comp == i, n).clicked() {
                self.comp = i;
                self.bounds = None;
                self.cam.fitted = false;
            }
        }
        if shown == 0 && !q.is_empty() {
            ui.label(RichText::new("No matching fields.").small().weak());
        }
        ui.separator();
        ui.label(RichText::new("Display").strong());
        ui.horizontal_wrapped(|ui| {
            ui.label("Colormap");
            let cur = self.cmap.map(|c| c.name()).unwrap_or("Default");
            egui::ComboBox::from_id_salt("pde_cmap").selected_text(cur).width(110.0).show_ui(ui, |ui| {
                ui.selectable_value(&mut self.cmap, None, "Default");
                for c in Colormap::ALL {
                    ui.selectable_value(&mut self.cmap, Some(c), c.name());
                }
            });
        });
        ui.checkbox(&mut self.fixed, "One color scale for the whole run");
    }

    fn range(&mut self, case: usize, f: &PdeFieldViz, fi: usize) -> (f32, f32) {
        let key = (case, self.comp);
        let minmax = |it: &mut dyn Iterator<Item = f32>| {
            it.filter(|v| v.is_finite()).fold((f32::INFINITY, f32::NEG_INFINITY), |a, v| (a.0.min(v), a.1.max(v)))
        };
        let (mut lo, mut hi) = if self.fixed {
            *self.ranges.entry(key).or_insert_with(|| {
                f.frames
                    .iter()
                    .map(|fr| minmax(&mut fr.values.iter().copied()))
                    .fold((f32::INFINITY, f32::NEG_INFINITY), |a, b| (a.0.min(b.0), a.1.max(b.1)))
            })
        } else {
            minmax(&mut f.frames[fi].values.iter().copied())
        };
        if !lo.is_finite() || !hi.is_finite() {
            (lo, hi) = (0.0, 1.0);
        }
        if hi - lo < 1e-30 * hi.abs().max(1.0) {
            let m = 1e-6_f32.max(hi.abs() * 1e-3);
            (lo, hi) = (lo - m, hi + m);
        }
        (lo, hi)
    }

    pub fn show(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, frame: usize) {
        let Some(f) = self.dom(r) else {
            viewkit::empty_state(
                ui,
                icons::ui::CHART,
                "No 2D PDE Field Data",
                "Run a model with a 2D PDE field component to inspect nodal contours here.",
            );
            return;
        };
        // keep the selection index in step with the field actually shown
        if let Some(i) = r.pde_fields.iter().position(|g| std::ptr::eq(g, f)) {
            self.comp = i;
        }
        let fi = frame.min(f.frames.len() - 1);
        let fr = &f.frames[fi];
        let (lo, hi) = self.range(case, f, fi);
        let signed = lo < 0.0 && hi > 0.0 && f.axis != "t";
        let cmap = self.cmap.unwrap_or(if signed { Colormap::Diverging } else { Colormap::Turbo });
        let col = |v: f32| {
            let c = cmap.eval(((v - lo) / (hi - lo)).clamp(0.0, 1.0) as f64);
            Color32::from_rgb(c[0], c[1], c[2])
        };
        let (b_lo, b_hi) = match self.bounds {
            Some((c, i, a, b)) if c == case && i == self.comp => (a, b),
            _ => {
                let mut a = [f32::INFINITY; 2];
                let mut b = [f32::NEG_INFINITY; 2];
                for p in &f.nodes {
                    for k in 0..2 {
                        a[k] = a[k].min(p[k]);
                        b[k] = b[k].max(p[k]);
                    }
                }
                self.bounds = Some((case, self.comp, a, b));
                self.cam.fitted = false;
                (a, b)
            }
        };
        let caption = if !fr.label.is_empty() {
            fr.label.clone()
        } else {
            match f.axis.as_str() {
                "t" => format!("t = {}", viewkit::fmt_time(fr.t)),
                "mode" => format!("mode {}", fr.t as i64),
                "f" => format!("f = {} Hz", fmt2(fr.t)),
                _ => "static".into(),
            }
        };
        ui.horizontal_wrapped(|ui| {
            if ui.small_button("Fit").on_hover_text("Reset zoom and center").clicked() {
                self.cam.fitted = false;
            }
            ui.label(
                RichText::new(format!(
                    "{} — {} [{}], {} ({} {} of {}), {} nodes",
                    f.comp,
                    f.field,
                    f.unit,
                    caption,
                    axis_name(&f.axis),
                    fi + 1,
                    f.frames.len(),
                    f.nodes.len()
                ))
                .small()
                .weak(),
            );
        });
        let dark = ui.visuals().dark_mode;
        let (bg, tc, border) = viewkit::theme(dark);
        let (resp, painter) = ui.allocate_painter(
            Vec2::new(ui.available_width(), ui.available_height().max(200.0)),
            Sense::click_and_drag(),
        );
        let rect = resp.rect;
        painter.rect_filled(rect, 0.0, bg);
        let (w, h) = ((b_hi[0] - b_lo[0]).max(1e-12), (b_hi[1] - b_lo[1]).max(1e-12));
        let k = 560.0 / w.max(h);
        let (cw, ch) = (w * k, h * k);
        self.cam.handle(ui, &resp, [0.0, 0.0], [cw, ch], 100.0);
        let cp = painter.with_clip_rect(rect);
        let org = rect.min + self.cam.pan;
        let z = self.cam.zoom;
        let to_screen = |p: [f32; 2]| Pos2::new(org.x + (p[0] - b_lo[0]) * k * z, org.y + (b_hi[1] - p[1]) * k * z);
        let mut mesh = egui::Mesh::default();
        mesh.vertices.reserve(f.nodes.len());
        for (p, v) in f.nodes.iter().zip(&fr.values) {
            mesh.colored_vertex(to_screen(*p), if v.is_finite() { col(*v) } else { Color32::TRANSPARENT });
        }
        let n = f.nodes.len() as u32;
        for t in f.tris.iter().filter(|t| t.iter().all(|i| *i < n)) {
            mesh.add_triangle(t[0], t[1], t[2]);
        }
        cp.add(egui::Shape::mesh(mesh));
        let plane = Rect::from_min_size(org, Vec2::new(cw, ch) * z);
        cp.rect_stroke(plane, 0.0, Stroke::new(1.0, border), StrokeKind::Outside);
        let edge = if dark { Color32::from_gray(235) } else { Color32::from_gray(25) };
        for s in &f.outline {
            cp.line_segment([to_screen(s[0]), to_screen(s[1])], Stroke::new(1.6, edge));
        }
        let lbl_font = FontId::proportional(theme::FONT_MIN);
        cp.text(
            plane.left_bottom() + Vec2::new(0.0, 4.0),
            Align2::LEFT_TOP,
            format!("x = {} m", fmt2(b_lo[0] as f64)),
            lbl_font.clone(),
            tc,
        );
        cp.text(
            plane.right_bottom() + Vec2::new(0.0, 4.0),
            Align2::RIGHT_TOP,
            format!("{} m", fmt2(b_hi[0] as f64)),
            lbl_font.clone(),
            tc,
        );
        cp.text(
            plane.left_top() + Vec2::new(-4.0, 0.0),
            Align2::RIGHT_TOP,
            format!("y = {} m", fmt2(b_hi[1] as f64)),
            lbl_font.clone(),
            tc,
        );
        cp.text(
            plane.left_bottom() + Vec2::new(-4.0, 0.0),
            Align2::RIGHT_BOTTOM,
            format!("y = {} m", fmt2(b_lo[1] as f64)),
            lbl_font.clone(),
            tc,
        );
        // Scale bar at bottom-left of viewport
        let px_per_m = (k * z) as f64;
        if px_per_m.is_finite() && px_per_m > 1e-9 {
            let target_m = 90.0 / px_per_m;
            let bar_m = viewkit::nice_length(target_m);
            let bar_px = (bar_m * px_per_m) as f32;
            if bar_px.is_finite() && bar_px >= 18.0 && bar_px <= (rect.width() * 0.45).max(20.0) {
                let lbl = viewkit::fmt_length(bar_m);
                let g = painter.layout_no_wrap(lbl, lbl_font, tc);
                let pad_x = 8.0;
                let pad_y = 5.0;
                let pill_w = bar_px.max(g.size().x) + 2.0 * pad_x;
                let pill_h = g.size().y + 10.0 + 2.0 * pad_y;
                let pill = Rect::from_min_size(
                    Pos2::new(rect.left() + 10.0, rect.bottom() - 10.0 - pill_h),
                    Vec2::new(pill_w, pill_h),
                );
                painter.rect_filled(pill, egui::CornerRadius::same(theme::R_SM), theme::scrim_fill(dark));
                painter.rect_stroke(
                    pill,
                    egui::CornerRadius::same(theme::R_SM),
                    Stroke::new(1.0, theme::popover_stroke(dark)),
                    StrokeKind::Inside,
                );
                let bx0 = pill.left() + pad_x;
                let bx1 = bx0 + bar_px;
                let by = pill.bottom() - pad_y - 3.0;
                let st = Stroke::new(2.0, tc);
                painter.line_segment([Pos2::new(bx0, by), Pos2::new(bx1, by)], st);
                painter.line_segment([Pos2::new(bx0, by - 3.5), Pos2::new(bx0, by + 3.5)], st);
                painter.line_segment([Pos2::new(bx1, by - 3.5), Pos2::new(bx1, by + 3.5)], st);
                painter.galley(Pos2::new(bx0, pill.top() + pad_y), g, tc);
            }
        }
        viewkit::legend(&painter, rect, &format!("{} [{}]", f.field, f.unit), lo, hi, tc, &col);
        if let Some(p) = resp.hover_pos().filter(|p| plane.contains(*p)) {
            let wx = b_lo[0] + (p.x - org.x) / (k * z);
            let wy = b_hi[1] - (p.y - org.y) / (k * z);
            if let Some((i, _)) = f
                .nodes
                .iter()
                .enumerate()
                .map(|(i, q)| (i, (q[0] - wx).powi(2) + (q[1] - wy).powi(2)))
                .min_by(|a, b| a.1.total_cmp(&b.1))
            {
                let q = f.nodes[i];
                let text = format!(
                    "x = {} m, y = {} m (node {i})\n{} = {} {}",
                    fmt2(q[0] as f64),
                    fmt2(q[1] as f64),
                    f.field,
                    fmt2(fr.values[i] as f64),
                    f.unit
                );
                viewkit::tip(&painter, rect, p, &text, dark);
            }
        }
    }
}

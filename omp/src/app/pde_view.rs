//! PDE field view: the nodal fields of the 2D finite-element PDE components (`pde_field_2d`,
//! `CaseResult::pde_fields`, `omp::pde::field2d::PdeFieldViz`) on their triangle mesh, colored per
//! node. One frame per time step (Transient), mode (Modal), frequency (Frequency) or a single
//! frame (Static). Reads stored results only; nothing is recomputed.

use super::icons;
use super::viewer_layout;
use super::theme;
use super::viewkit::{self, Cam, ChartSeries, Hover, KpiItem, UnitSel, fmt2};
use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2};
use egui_plot::LineStyle;
use omp::colormap::{self, Colormap};
use omp::pde::field2d::PdeFieldViz;
use omp::run::CaseResult;
use std::collections::HashMap;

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
    /// line slice orientation (`false`: horizontal y = const, `true`: vertical x = const)
    slice_vertical: bool,
    /// normalized line slice position across the perpendicular extent (`0.0..=1.0`)
    slice_frac: f32,
    /// user-pinned probe node index (`None`: track peak-magnitude node)
    probe_node: Option<usize>,
}

impl Default for PdeView {
    fn default() -> Self {
        Self {
            comp: 0,
            cmap: None,
            fixed: false,
            cam: Cam::default(),
            bounds: None,
            ranges: HashMap::new(),
            search: String::new(),
            slice_vertical: false,
            slice_frac: 0.5,
            probe_node: None,
        }
    }
}

impl PdeView {
    /// Refits the 2D PDE mesh camera to its data bounds.
    pub fn reset_views(&mut self) {
        self.cam.fitted = false;
    }

    pub fn reset(&mut self) {
        self.comp = 0;
        self.bounds = None;
        self.ranges.clear();
        self.cam.fitted = false;
        self.probe_node = None;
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
        viewkit::section_header(ui, "PDE field", None);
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
        let dark = ui.visuals().dark_mode;
        let Some(f) = self.dom(r) else {
            viewkit::empty_state(
                ui,
                icons::ui::CHART,
                "No 2D PDE field data",
                "Run a model with a 2D PDE field component to inspect nodal contours here.",
            );
            return;
        };
        // keep the selection index in step with the field actually shown
        if let Some(i) = r.pde_fields.iter().position(|g| std::ptr::eq(g, f)) {
            if self.comp != i {
                self.comp = i;
                self.probe_node = None;
            }
        }
        let fi = frame.min(f.frames.len() - 1);
        let fr = &f.frames[fi];
        let (lo, hi) = self.range(case, f, fi);
        let signed = lo < 0.0 && hi > 0.0 && f.axis != "t";
        let cmap = self.cmap.unwrap_or(if signed { Colormap::Coolwarm } else { Colormap::Viridis });
        let col = |v: f32| {
            let c = colormap::eval_rgb(cmap, ((v - lo) / (hi - lo)).clamp(0.0, 1.0) as f64);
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
                "t" => {
                    let tf = viewkit::TimeFormat::for_span(
                        f.frames.first().map_or(0.0, |x| x.t),
                        f.frames.last().map_or(0.0, |x| x.t),
                        f.frames.len(),
                    );
                    format!("t = {}", tf.fmt_with_unit(fr.t))
                }
                "mode" => format!("mode {}", fr.t as i64),
                "f" => format!("f = {} Hz", fmt2(fr.t)),
                _ => "static".into(),
            }
        };

        // Per-frame nodal statistics for KPI strip and default peak probe
        let (mut f_min, mut f_max, mut f_sum, mut f_sq, mut f_cnt) = (f64::INFINITY, f64::NEG_INFINITY, 0.0_f64, 0.0_f64, 0usize);
        let mut peak_node = 0usize;
        let mut peak_abs = -1.0_f64;
        for (idx, &v) in fr.values.iter().enumerate() {
            let vf = v as f64;
            if !vf.is_finite() {
                continue;
            }
            f_min = f_min.min(vf);
            f_max = f_max.max(vf);
            f_sum += vf;
            f_sq += vf * vf;
            f_cnt += 1;
            if vf.abs() > peak_abs {
                peak_abs = vf.abs();
                peak_node = idx;
            }
        }
        let f_mean = if f_cnt > 0 { f_sum / f_cnt as f64 } else { f64::NAN };
        let f_rms = if f_cnt > 0 { (f_sq / f_cnt as f64).sqrt() } else { f64::NAN };
        let active_probe = self.probe_node.filter(|&n| n < f.nodes.len()).unwrap_or(peak_node);

        let u_field = UnitSel::get(ui.ctx(), if f.unit == "-" { "" } else { f.unit.as_str() });
        let u_len = UnitSel::get(ui.ctx(), "m");
        let usable_fields: Vec<(usize, String)> = r
            .pde_fields
            .iter()
            .enumerate()
            .filter(|(_, g)| usable(g))
            .map(|(i, g)| (i, format!("{} — {}", g.comp, g.field)))
            .collect();

        let ctx = ui.ctx().clone();
        let vis_field = viewer_layout::is_visible(&ctx, "pde", "field", true);
        let vis_slice = viewer_layout::is_visible(&ctx, "pde", "slice", true);
        let vis_hist = viewer_layout::is_visible(&ctx, "pde", "history", true);
        let vp_h = ui.available_height();
        let base_field_h = (vp_h * 0.48).clamp(240.0, 440.0);
        let field_h = viewer_layout::scaled_height(&ctx, "pde", "field", base_field_h, 160.0, 900.0);
        let chart_h = viewer_layout::scaled_height(&ctx, "pde", "bottom", 200.0, 120.0, 620.0);
        egui::Frame::new()
            .fill(theme::page_fill(dark))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("pde_dash_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        // ------------------------------------------------ KPI strip
                        let rms_note = format!("RMS {} {}", fmt2(u_field.v(f_rms)), u_field.shown);
                        let mesh_note = format!("{} tris · {}", f.tris.len(), caption);
                        let kpis = [
                            KpiItem::new("Field min", fmt2(u_field.v(f_min)), &u_field.shown),
                            KpiItem::new("Field max", fmt2(u_field.v(f_max)), &u_field.shown),
                            KpiItem::new("Field mean", fmt2(u_field.v(f_mean)), &u_field.shown)
                                .with_note(&rms_note, None),
                            KpiItem::new("Mesh", format!("{} nodes", f.nodes.len()), "")
                                .with_note(&mesh_note, None),
                        ];
                        viewkit::kpi_strip(ui, &kpis);
                        ui.add_space(4.0);

                        // ------------------------------------------------ Top wide 2D PDE spatial field card
                        let card_title = format!("{} — {}", f.comp, f.field);
                        let card_sub = format!(
                            "{} · {} {}",
                            caption,
                            axis_name(&f.axis),
                            viewkit::fmt_frame_progress(fi, f.frames.len()),
                        );
                        let mut next_comp: Option<usize> = None;
                        let mut do_fit = false;
                        let mut hdr_fixed = self.fixed;
                        let mut hdr_cmap = self.cmap;
                        let cur_comp = self.comp;
                        if vis_field {
                        viewkit::viz_card(
                            ui,
                            &card_title,
                            Some(&card_sub),
                            |ui| {
                                if viewkit::fit_button(ui).clicked() {
                                    do_fit = true;
                                }
                                viewkit::toggle_chip(ui, &mut hdr_fixed, "Global scale", "One color scale for all frames");
                                viewkit::colormap_option_combo(ui, "pde_hdr_cmap", 96.0, "Auto", &mut hdr_cmap);
                                if usable_fields.len() > 1 {
                                    let cur_lbl = usable_fields
                                        .iter()
                                        .find(|(i, _)| *i == cur_comp)
                                        .map(|(_, s)| s.as_str())
                                        .unwrap_or(&card_title);
                                    egui::ComboBox::from_id_salt("pde_hdr_field")
                                        .selected_text(cur_lbl)
                                        .width(150.0)
                                        .show_ui(ui, |ui| {
                                            for (i, lbl) in &usable_fields {
                                                if ui.selectable_label(cur_comp == *i, lbl).clicked() {
                                                    next_comp = Some(*i);
                                                }
                                            }
                                        });
                                }
                            },
                            |ui| {
                                let (_bg, tc, border) = viewkit::theme(dark);
                                let canvas_h = field_h;
                                let (resp, painter) = ui.allocate_painter(
                                    Vec2::new(ui.available_width(), canvas_h),
                                    Sense::click_and_drag(),
                                );
                                let rect = resp.rect;
                                viewkit::paint_viewport_backdrop(&painter, rect, dark);
                                let (w, h) = ((b_hi[0] - b_lo[0]).max(1e-12), (b_hi[1] - b_lo[1]).max(1e-12));
                                let k = 560.0 / w.max(h);
                                let (cw, ch) = (w * k, h * k);
                                // the room below holds the x labels
                                self.cam.handle(ui, &resp, [0.0, 0.0], [cw, ch + 60.0], 100.0);
                                let cp = painter.with_clip_rect(rect);
                                let org = rect.min + self.cam.pan;
                                let z = self.cam.zoom;
                                let to_screen = |p: [f32; 2]| {
                                    Pos2::new(org.x + (p[0] - b_lo[0]) * k * z, org.y + (b_hi[1] - p[1]) * k * z)
                                };
                                let mut mesh = egui::Mesh::default();
                                mesh.vertices.reserve(f.nodes.len());
                                for (p, v) in f.nodes.iter().zip(&fr.values) {
                                    mesh.colored_vertex(
                                        to_screen(*p),
                                        if v.is_finite() { col(*v) } else { Color32::TRANSPARENT },
                                    );
                                }
                                let n = f.nodes.len() as u32;
                                for t in f.tris.iter().filter(|t| t.iter().all(|i| *i < n)) {
                                    mesh.add_triangle(t[0], t[1], t[2]);
                                }
                                cp.add(egui::Shape::mesh(mesh));
                                let plane = Rect::from_min_size(org, Vec2::new(cw, ch) * z);
                                cp.rect_stroke(plane, 0.0, Stroke::new(1.0, border), StrokeKind::Outside);
                                let edge = theme::ink_primary(dark);
                                for s in &f.outline {
                                    cp.line_segment([to_screen(s[0]), to_screen(s[1])], Stroke::new(1.6, edge));
                                }

                                // Slice guide line across the 2D domain
                                let slice_col = theme::accent(dark);
                                let (sa, sb) = if self.slice_vertical {
                                    let xs = b_lo[0] + self.slice_frac.clamp(0.0, 1.0) * (b_hi[0] - b_lo[0]);
                                    (to_screen([xs, b_lo[1]]), to_screen([xs, b_hi[1]]))
                                } else {
                                    let ys = b_lo[1] + self.slice_frac.clamp(0.0, 1.0) * (b_hi[1] - b_lo[1]);
                                    (to_screen([b_lo[0], ys]), to_screen([b_hi[0], ys]))
                                };
                                for seg in egui::Shape::dashed_line(&[sa, sb], Stroke::new(1.5, slice_col), 6.0, 4.0) {
                                    cp.add(seg);
                                }

                                // Active probe marker
                                if let Some(&pp) = f.nodes.get(active_probe) {
                                    let sp = to_screen(pp);
                                    let p_col = theme::iface_active(dark);
                                    cp.circle_filled(sp, 5.5, theme::scrim_fill(dark));
                                    cp.circle_stroke(sp, 5.5, Stroke::new(1.8, p_col));
                                    cp.circle_filled(sp, 2.2, p_col);
                                }

                                let lbl_font = FontId::proportional(theme::FONT_MIN);
                                cp.text(
                                    plane.left_bottom() + Vec2::new(0.0, 4.0),
                                    Align2::LEFT_TOP,
                                    format!("x = {} {}", fmt2(u_len.v(b_lo[0] as f64)), u_len.shown),
                                    lbl_font.clone(),
                                    tc,
                                );
                                cp.text(
                                    plane.right_bottom() + Vec2::new(0.0, 4.0),
                                    Align2::RIGHT_TOP,
                                    format!("{} {}", fmt2(u_len.v(b_hi[0] as f64)), u_len.shown),
                                    lbl_font.clone(),
                                    tc,
                                );
                                cp.text(
                                    plane.left_top() + Vec2::new(-4.0, 0.0),
                                    Align2::RIGHT_TOP,
                                    format!("y = {} {}", fmt2(u_len.v(b_hi[1] as f64)), u_len.shown),
                                    lbl_font.clone(),
                                    tc,
                                );
                                cp.text(
                                    plane.left_bottom() + Vec2::new(-4.0, 0.0),
                                    Align2::RIGHT_BOTTOM,
                                    format!("y = {} {}", fmt2(u_len.v(b_lo[1] as f64)), u_len.shown),
                                    lbl_font.clone(),
                                    tc,
                                );

                                // Scale bar at bottom-left of viewport
                                let px_per_m = (k * z) as f64;
                                if px_per_m.is_finite() && px_per_m > 1e-9 {
                                    let target_m = 90.0 / px_per_m;
                                    let bar_m = viewkit::nice_length(target_m);
                                    let bar_px = (bar_m * px_per_m) as f32;
                                    if bar_px.is_finite()
                                        && bar_px >= 18.0
                                        && bar_px <= (rect.width() * 0.45).max(20.0)
                                    {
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
                                        painter.rect_filled(
                                            pill,
                                            CornerRadius::same(theme::r_sm()),
                                            theme::scrim_fill(dark),
                                        );
                                        painter.rect_stroke(
                                            pill,
                                            CornerRadius::same(theme::r_sm()),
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
                                let leg_lbl = if u_field.shown.is_empty() {
                                    f.field.clone()
                                } else {
                                    format!("{} [{}]", f.field, u_field.shown)
                                };
                                viewkit::legend(
                                    &painter,
                                    rect,
                                    &leg_lbl,
                                    u_field.v(lo as f64) as f32,
                                    u_field.v(hi as f64) as f32,
                                    tc,
                                    &|vd| {
                                        let c = colormap::eval_rgb(
                                            cmap,
                                            ((vd - u_field.v(lo as f64) as f32)
                                                / (u_field.v(hi as f64) as f32 - u_field.v(lo as f64) as f32)
                                                    .max(1e-30))
                                            .clamp(0.0, 1.0) as f64,
                                        );
                                        Color32::from_rgb(c[0], c[1], c[2])
                                    },
                                );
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
                                        if resp.clicked() {
                                            self.probe_node = Some(i);
                                        }
                                        let q = f.nodes[i];
                                        let text = format!(
                                            "x = {} {}, y = {} {} (node {i})\n{} = {} {}\nClick to pin probe",
                                            fmt2(u_len.v(q[0] as f64)),
                                            u_len.shown,
                                            fmt2(u_len.v(q[1] as f64)),
                                            u_len.shown,
                                            f.field,
                                            fmt2(u_field.v(fr.values[i] as f64)),
                                            u_field.shown
                                        );
                                        viewkit::tip(&painter, rect, p, &text, dark);
                                    }
                                }
                            },
                        );
                        viewer_layout::resize_height_handle(ui, "pde", "field", field_h, base_field_h, 160.0, 900.0);
                        }
                        if do_fit {
                            self.cam.fitted = false;
                            ui.ctx().request_repaint();
                        }
                        self.fixed = hdr_fixed;
                        self.cmap = hdr_cmap;
                        if let Some(i) = next_comp {
                            self.comp = i;
                            self.bounds = None;
                            self.cam.fitted = false;
                            self.probe_node = None;
                        }

                        ui.add_space(6.0);

                        // ------------------------------------------------ Bottom 2-column chart_card grid
                        let avail_w = ui.available_width();
                        let mut slice_vert_loc = self.slice_vertical;
                        let mut slice_frac_loc = self.slice_frac;
                        let mut probe_node_loc = self.probe_node;
                        let cur_comp_loc = self.comp;

                        let draw_slice_card = |ui: &mut egui::Ui, slice_vertical: &mut bool, slice_frac: &mut f32, card_w: f32| {
                            let cur_vert = *slice_vertical;
                            let cur_comp = cur_comp_loc;
                            let slice_pos = if cur_vert {
                                b_lo[0] + slice_frac.clamp(0.0, 1.0) * (b_hi[0] - b_lo[0])
                            } else {
                                b_lo[1] + slice_frac.clamp(0.0, 1.0) * (b_hi[1] - b_lo[1])
                            };
                            let slice_lbl = if cur_vert {
                                format!("Slice at x = {} {}", fmt2(u_len.v(slice_pos as f64)), u_len.shown)
                            } else {
                                format!("Slice at y = {} {}", fmt2(u_len.v(slice_pos as f64)), u_len.shown)
                            };
                            let mut next_frac = *slice_frac;
                            let mut next_vert = cur_vert;
                            viewkit::chart_card(
                                ui,
                                &slice_lbl,
                                Some(&u_field.shown),
                                |ui| {
                                    ui.spacing_mut().slider_width = 76.0;
                                    ui.add(egui::Slider::new(&mut next_frac, 0.0..=1.0).show_value(false))
                                        .on_hover_text("Move slice position across the domain");
                                    viewkit::segmented(ui, &mut next_vert, &[(false, "Y"), (true, "X")]);
                                    viewkit::chart_menu(ui, "PDE slice", (if cur_vert { "y" } else { "x" }, &u_len.shown), || {
                                        let pts = sample_mesh_slice(f, &fr.values, cur_vert, slice_pos)
                                            .iter()
                                            .map(|&[s, v]| [u_len.v(s), u_field.v(v)])
                                            .collect();
                                        vec![series(f.field.clone(), &u_field.shown, pts)]
                                    });
                                },
                                |ui| {
                                    let pts = sample_mesh_slice(f, &fr.values, cur_vert, slice_pos);
                                    if pts.len() < 2 {
                                        ui.label(
                                            RichText::new("No mesh cells intersect this slice line.")
                                                .small()
                                                .weak(),
                                        );
                                        return;
                                    }
                                    let axis_lbl = if cur_vert { "y" } else { "x" };
                                    let plot_w = (card_w - 22.0).max(160.0);
                                    let resp = viewkit::with_legend(
                                        ui,
                                        viewkit::plot((
                                            "pde_slice",
                                            case,
                                            cur_comp,
                                            cur_vert,
                                            &u_len.shown,
                                            &u_field.shown,
                                        ))
                                        .width(plot_w)
                                        .height(chart_h),
                                    )
                                    .show(ui, |pu| {
                                        let mut hv = Hover::begin(pu, None);
                                        let mapped: Vec<[f64; 2]> =
                                            pts.iter().map(|&[s, v]| [u_len.v(s), u_field.v(v)]).collect();
                                        hv.line(
                                            pu,
                                            f.field.clone(),
                                            theme::series_line(0, dark),
                                            1.8,
                                            LineStyle::Solid,
                                            &u_field.shown,
                                            mapped,
                                        );
                                        hv
                                    });
                                    resp.inner.paint(ui, &resp.transform, axis_lbl, &u_len.shown);
                                    viewkit::axis_chips(
                                        ui,
                                        &resp.response,
                                        &resp.transform,
                                        Some((axis_lbl, "m")),
                                        Some((f.field.as_str(), if f.unit == "-" { "" } else { f.unit.as_str() })),
                                    );
                                },
                            );
                            *slice_frac = next_frac;
                            *slice_vertical = next_vert;
                        };

                        let draw_history_card = |ui: &mut egui::Ui, probe_node: &mut Option<usize>, card_w: f32| {
                            if f.frames.len() > 1 {
                                let title = format!("Probe & field over {}", axis_name(&f.axis));
                                let x_unit = match f.axis.as_str() {
                                    "t" => "s",
                                    "f" => "Hz",
                                    _ => "",
                                };
                                let ux = UnitSel::get(ui.ctx(), x_unit);
                                viewkit::chart_card(
                                    ui,
                                    &title,
                                    Some(&u_field.shown),
                                    |ui| {
                                        let x = (axis_name(&f.axis), ux.shown.as_str());
                                        viewkit::chart_menu(ui, &title, x, || {
                                            let node: Vec<[f64; 2]> = f
                                                .frames
                                                .iter()
                                                .filter_map(|g| {
                                                    let v = *g.values.get(active_probe)?;
                                                    v.is_finite().then(|| [ux.v(g.t), u_field.v(v as f64)])
                                                })
                                                .collect();
                                            vec![series(format!("Node {active_probe}"), &u_field.shown, node)]
                                        });
                                        if probe_node.is_some()
                                            && ui
                                                .small_button("Peak node")
                                                .on_hover_text("Track the peak-magnitude node")
                                                .clicked()
                                        {
                                            *probe_node = None;
                                        }
                                        ui.label(
                                            RichText::new(format!("node {active_probe}"))
                                                .monospace()
                                                .size(11.0)
                                                .color(theme::ink_muted(dark)),
                                        );
                                    },
                                    |ui| {
                                        let mut probe_pts = Vec::with_capacity(f.frames.len());
                                        let mut max_pts = Vec::with_capacity(f.frames.len());
                                        let mut mean_pts = Vec::with_capacity(f.frames.len());
                                        for f_item in &f.frames {
                                            let xv = ux.v(f_item.t);
                                            if let Some(&pv) = f_item.values.get(active_probe)
                                                && pv.is_finite()
                                            {
                                                probe_pts.push([xv, u_field.v(pv as f64)]);
                                            }
                                            let (mut mx, mut sm, mut cn) = (f64::NEG_INFINITY, 0.0_f64, 0usize);
                                            for &v in &f_item.values {
                                                let vf = v as f64;
                                                if vf.is_finite() {
                                                    mx = mx.max(vf);
                                                    sm += vf;
                                                    cn += 1;
                                                }
                                            }
                                            if mx.is_finite() {
                                                max_pts.push([xv, u_field.v(mx)]);
                                            }
                                            if cn > 0 {
                                                mean_pts.push([xv, u_field.v(sm / cn as f64)]);
                                            }
                                        }
                                        let plot_w = (card_w - 22.0).max(160.0);
                                        let resp = viewkit::with_legend(
                                            ui,
                                            viewkit::plot((
                                                "pde_hist",
                                                case,
                                                cur_comp_loc,
                                                active_probe,
                                                &ux.shown,
                                                &u_field.shown,
                                            ))
                                            .width(plot_w)
                                            .height(chart_h),
                                        )
                                        .show(ui, |pu| {
                                            let mut hv = Hover::begin(pu, None);
                                            hv.line(
                                                pu,
                                                format!("Node {active_probe}"),
                                                theme::series_line(0, dark),
                                                2.0,
                                                LineStyle::Solid,
                                                &u_field.shown,
                                                probe_pts,
                                            );
                                            hv.line(
                                                pu,
                                                "Domain max",
                                                theme::series_line(1, dark),
                                                1.5,
                                                LineStyle::dashed_dense(),
                                                &u_field.shown,
                                                max_pts,
                                            );
                                            hv.line(
                                                pu,
                                                "Domain mean",
                                                theme::series_line(2, dark),
                                                1.5,
                                                LineStyle::dotted_dense(),
                                                &u_field.shown,
                                                mean_pts,
                                            );
                                            hv
                                        });
                                        viewkit::now_line(ui, &resp.transform, ux.v(fr.t), theme::cursor_now(dark));
                                        resp.inner.paint(ui, &resp.transform, axis_name(&f.axis), &ux.shown);
                                        viewkit::axis_chips(
                                            ui,
                                            &resp.response,
                                            &resp.transform,
                                            Some((axis_name(&f.axis), x_unit)),
                                            Some((f.field.as_str(), if f.unit == "-" { "" } else { f.unit.as_str() })),
                                        );
                                    },
                                );
                            } else {
                                // Static single-frame field: show nodal value distribution (CDF) + probe readout
                                viewkit::chart_card(
                                    ui,
                                    "Nodal field distribution",
                                    Some("% of nodes"),
                                    |ui| {
                                        viewkit::chart_menu(ui, "Nodal values", ("node", ""), || {
                                            let pts = fr
                                                .values
                                                .iter()
                                                .enumerate()
                                                .filter(|(_, v)| v.is_finite())
                                                .map(|(i, &v)| [i as f64, u_field.v(v as f64)])
                                                .collect();
                                            vec![series(f.field.clone(), &u_field.shown, pts)]
                                        });
                                        if let Some(&pv) = fr.values.get(active_probe) {
                                            ui.label(
                                                RichText::new(format!(
                                                    "Node {active_probe}: {} {}",
                                                    fmt2(u_field.v(pv as f64)),
                                                    u_field.shown
                                                ))
                                                .monospace()
                                                .size(11.0)
                                                .color(theme::ink_muted(dark)),
                                            );
                                        }
                                    },
                                    |ui| {
                                        let mut sorted: Vec<f64> = fr
                                            .values
                                            .iter()
                                            .copied()
                                            .filter(|v| v.is_finite())
                                            .map(|v| u_field.v(v as f64))
                                            .collect();
                                        sorted.sort_by(|a, b| a.total_cmp(b));
                                        if sorted.len() < 2 {
                                            ui.label(RichText::new("Not enough finite nodes.").small().weak());
                                            return;
                                        }
                                        let stride = (sorted.len() / 160).max(1);
                                        let denom = (sorted.len() - 1) as f64;
                                        let mut cdf_pts: Vec<[f64; 2]> = Vec::with_capacity(162);
                                        let mut i = 0;
                                        while i < sorted.len() {
                                            cdf_pts.push([sorted[i], 100.0 * i as f64 / denom]);
                                            if i + stride >= sorted.len() && i + 1 < sorted.len() {
                                                i = sorted.len() - 1;
                                            } else {
                                                i += stride;
                                            }
                                        }
                                        let plot_w = (card_w - 22.0).max(160.0);
                                        let resp = viewkit::with_legend(
                                            ui,
                                            viewkit::plot(("pde_cdf", case, cur_comp_loc, &u_field.shown))
                                                .width(plot_w)
                                                .height(chart_h),
                                        )
                                        .show(ui, |pu| {
                                            let mut hv = Hover::begin(pu, None);
                                            hv.line(
                                                pu,
                                                "Cumulative share",
                                                theme::series_line(0, dark),
                                                1.8,
                                                LineStyle::Solid,
                                                "%",
                                                cdf_pts,
                                            );
                                            hv
                                        });
                                        if let Some(&pv) = fr.values.get(active_probe)
                                            && pv.is_finite()
                                        {
                                            viewkit::now_line(
                                                ui,
                                                &resp.transform,
                                                u_field.v(pv as f64),
                                                theme::iface_active(dark),
                                            );
                                        }
                                        resp.inner.paint(ui, &resp.transform, &f.field, &u_field.shown);
                                        viewkit::axis_chips(
                                            ui,
                                            &resp.response,
                                            &resp.transform,
                                            Some((f.field.as_str(), if f.unit == "-" { "" } else { f.unit.as_str() })),
                                            Some(("Cumulative nodes", "%")),
                                        );
                                    },
                                );
                            }
                        };

                        if vis_slice || vis_hist {
                            viewer_layout::split_horizontal(
                                ui,
                                "pde",
                                "bottom",
                                avail_w,
                                740.0,
                                0.50,
                                260.0,
                                260.0,
                                vis_slice,
                                vis_hist,
                                |ui, w| {
                                    draw_slice_card(ui, &mut slice_vert_loc, &mut slice_frac_loc, w);
                                },
                                |ui, w| {
                                    draw_history_card(ui, &mut probe_node_loc, w);
                                },
                            );
                            viewer_layout::resize_height_handle(ui, "pde", "bottom", chart_h, 200.0, 120.0, 620.0);
                        } else if !vis_field {
                            ui.label(RichText::new("All PDE panels are hidden — use Layout ▾ to restore.").small().weak());
                        }
                        self.slice_vertical = slice_vert_loc;
                        self.slice_frac = slice_frac_loc;
                        self.probe_node = probe_node_loc;
                    });
            });
    }
}

/// One series of a chart card's export menu.
fn series(name: String, unit: &str, pts: Vec<[f64; 2]>) -> ChartSeries {
    ChartSeries { name, unit: unit.to_string(), pts: std::sync::Arc::new(pts) }
}

/// Samples nodal scalar `values` along a horizontal (`vertical == false`, `y = coord`) or vertical
/// (`vertical == true`, `x = coord`) line across the 2D triangle mesh using exact edge intersections.
fn sample_mesh_slice(f: &PdeFieldViz, values: &[f32], vertical: bool, coord: f32) -> Vec<[f64; 2]> {
    let perp = if vertical { 0 } else { 1 };
    let para = 1 - perp;
    let n = f.nodes.len();
    let mut hits: Vec<(f64, f64)> = Vec::new();
    for &[a, b, c] in &f.tris {
        let (ia, ib, ic) = (a as usize, b as usize, c as usize);
        if ia >= n || ib >= n || ic >= n {
            continue;
        }
        let (pa, pb, pc) = (f.nodes[ia], f.nodes[ib], f.nodes[ic]);
        let (va, vb, vc) = (values[ia], values[ib], values[ic]);
        if !va.is_finite() || !vb.is_finite() || !vc.is_finite() {
            continue;
        }
        let (ca, cb, cc) = (pa[perp], pb[perp], pc[perp]);
        let lo = ca.min(cb).min(cc);
        let hi = ca.max(cb).max(cc);
        if coord < lo || coord > hi {
            continue;
        }
        let edges = [((pa, va), (pb, vb)), ((pb, vb), (pc, vc)), ((pc, vc), (pa, va))];
        for ((p0, v0), (p1, v1)) in edges {
            let (c0, c1) = (p0[perp], p1[perp]);
            if (c0 <= coord && c1 > coord) || (c1 <= coord && c0 > coord) {
                let t = ((coord - c0) / (c1 - c0)) as f64;
                let s = p0[para] as f64 + t * (p1[para] as f64 - p0[para] as f64);
                let v = v0 as f64 + t * (v1 as f64 - v0 as f64);
                hits.push((s, v));
            }
        }
    }
    if hits.is_empty() {
        return Vec::new();
    }
    hits.sort_by(|a, b| a.0.total_cmp(&b.0));
    let span = (hits.last().unwrap().0 - hits[0].0).abs().max(1e-12);
    let tol = span * 1e-4;
    let mut out: Vec<[f64; 2]> = Vec::with_capacity(hits.len());
    let mut i = 0;
    while i < hits.len() {
        let mut s_sum = hits[i].0;
        let mut v_sum = hits[i].1;
        let mut cnt = 1usize;
        while i + 1 < hits.len() && (hits[i + 1].0 - hits[i].0).abs() <= tol {
            i += 1;
            s_sum += hits[i].0;
            v_sum += hits[i].1;
            cnt += 1;
        }
        out.push([s_sum / cnt as f64, v_sum / cnt as f64]);
        i += 1;
    }
    out
}

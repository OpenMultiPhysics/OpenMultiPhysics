//! Interactive magnetics canvases: the 0D reluctance schematic and the devices view. The field
//! of 2D and 3D domains is drawn in the Results 3D scene.

use super::paint::{
    format_branch_tip, format_device_tip, paint_device_schematic, paint_mag_net_symbol,
};
use super::state::*;
use crate::app::theme as app_theme;
use crate::app::viewkit::{self, UnitSel, fmt2, legend_interactive, theme, tip};
use eframe::egui::{
    self, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Shape, Stroke, Vec2,
};
use omp::mag::viz::{MagViz, ReluctanceBranchViz};
use omp::run::CaseResult;
use std::collections::HashMap;
use omp::colormap::Colormap;

impl MagView {
    // =============================================================================================
    // Canvas 1: 0D Reluctance Network Interactive Schematic
    // =============================================================================================

    pub(super) fn show_0d_canvas(
        &mut self,
        ui: &mut egui::Ui,
        r: &CaseResult,
        mag: &MagViz,
        k: usize,
        canvas_h: f32,
        stamp: &str,
    ) {
        let Some(layout) = &mag.layout else {
            self.show_islands_table(ui, mag, k, canvas_h);
            return;
        };

        let dark = ui.visuals().dark_mode;
        let (bg, tc, wall) = theme(dark);
        let pill_bg = app_theme::scrim_fill(dark);
        let ctx = ui.ctx().clone();
        let u_b = UnitSel::get(&ctx, "T");
        let u_wb = UnitSel::get(&ctx, "Wb");
        let u_h = UnitSel::get(&ctx, "A/m");
        let u_f = UnitSel::get(&ctx, "N");

        // Gather live branch states across all islands at frame k
        let mut branch_map: HashMap<&str, &ReluctanceBranchViz> = HashMap::new();
        let mut max_b = 1e-6f64;
        let mut max_flux = 1e-12f64;
        let mut any_nonzero_flux = false;
        for isl in &mag.islands {
            if let Some(fr) = isl.frames.get(k).or_else(|| isl.frames.last()) {
                for br in &fr.branches {
                    branch_map.insert(br.comp.as_str(), br);
                    max_b = max_b.max(br.b_t.abs());
                    let fm = br.flux_wb.hypot(br.flux_im_wb);
                    max_flux = max_flux.max(fm);
                    if fm > 1e-12 {
                        any_nonzero_flux = true;
                    }
                }
            }
        }

        if let Some(c) = self.cmap {
            self.scale_0d.auto_cmap = false;
            if let Some(w) = c.as_wbm() {
                self.scale_0d.cmap = w;
            }
        } else {
            self.scale_0d.auto_cmap = true;
        }
        let cmap = self.cmap.unwrap_or(Colormap::Viridis);
        let (auto_lo, auto_hi, u_scale, scale_prefix) = match self.net_color_by {
            NetColorBy::BField => (0.0f32, max_b as f32, &u_b, "|B|"),
            NetColorBy::Flux => (0.0f32, max_flux as f32, &u_wb, "|Φ|"),
        };
        let (scale_lo, scale_hi) = apply_scale_bounds(&self.scale_0d, auto_lo, auto_hi, u_scale);
        let log_0d = self.scale_0d.log_scale;
        let cm = |val: f32| map_color(cmap, val, scale_lo, scale_hi, log_0d, false);

        let canvas_sz = Vec2::new(ui.available_width(), canvas_h);
        let (resp, painter) = ui.allocate_painter(canvas_sz, Sense::click_and_drag());
        let rect = resp.rect;
        painter.rect_filled(rect, 0.0, bg);
        let painter = painter.with_clip_rect(rect);

        self.cam_0d.handle(ui, &resp, layout.lo, layout.hi, 110.0);
        let zoom = self.cam_0d.zoom;
        let pan = self.cam_0d.pan;
        let to_scr = |p: [f32; 2]| -> Pos2 { rect.min + pan + Vec2::new(p[0], p[1]) * zoom };

        let dot_phase_of = |comp: &str| -> f32 {
            for isl in &mag.islands {
                let end = k.min(isl.frames.len().saturating_sub(1));
                if !isl.frames.get(end).is_some_and(|f| f.branches.iter().any(|b| b.comp == comp)) {
                    continue;
                }
                let n_frames = isl.frames.len().max(1) as f32;
                let travel_per_step = 180.0 / n_frames.max(12.0);
                let mut acc = 0.0f32;
                for j in 0..=end {
                    if let Some(br) = isl.frames[j].branches.iter().find(|b| b.comp == comp) {
                        acc += (br.flux_wb / max_flux).clamp(-1.0, 1.0) as f32 * travel_per_step;
                    }
                }
                return acc;
            }
            0.0
        };
        let _ = any_nonzero_flux;
        let any_ac_freq = mag
            .islands
            .iter()
            .any(|isl| isl.frames.get(k).or_else(|| isl.frames.last()).is_some_and(|f| f.freq.is_some()));
        let harm_sc = if self.animate_harmonic && any_ac_freq {
            ui.ctx().request_repaint();
            Some((ui.input(|i| i.time) as f32 * std::f32::consts::TAU * 0.35).sin_cos())
        } else {
            None
        };

        let mut hover_tip: Option<(Pos2, String)> = None;
        let hover_pos = resp.hover_pos().filter(|p| rect.contains(*p));

        // 1. Routed magnetic wires + frame-driven flux dots
        for link in &layout.links {
            let br = link
                .branch_comp
                .as_deref()
                .and_then(|n| branch_map.get(n).copied())
                .or_else(|| layout.comps.get(link.a.0).and_then(|c| branch_map.get(c.name.as_str()).copied()))
                .or_else(|| layout.comps.get(link.b.0).and_then(|c| branch_map.get(c.name.as_str()).copied()));

            let spts: Vec<Pos2> = link.pts.iter().map(|&p| to_scr(p)).collect();
            if spts.len() < 2 {
                continue;
            }
            let (metric_val, flux_val, flux_mag) = if let Some(b) = br {
                let fm = b.flux_wb.hypot(b.flux_im_wb);
                let mv = match self.net_color_by {
                    NetColorBy::BField => b.b_t.abs() as f32,
                    NetColorBy::Flux => fm as f32,
                };
                let inst_flux = if let Some((s, c)) = harm_sc
                    && b.flux_im_wb.abs() > 1e-18
                {
                    b.flux_wb * c as f64 - b.flux_im_wb * s as f64
                } else {
                    b.flux_wb
                };
                (mv, inst_flux, fm)
            } else {
                (0.0, 0.0, 0.0)
            };

            let col = if br.is_some() { cm(metric_val) } else { wall };
            let frac = (flux_mag / max_flux).clamp(0.0, 1.0) as f32;
            let width = (1.8 + 2.2 * frac) * zoom.clamp(0.65, 1.5);
            for w in spts.windows(2) {
                painter.line_segment([w[0], w[1]], Stroke::new(width, col));
            }

            // Flux dots along wire (advance with frame index k, stationary when paused)
            if self.net_dots && flux_mag > 1e-12 {
                let total_len = viewkit::poly_len(&spts);
                if total_len > 14.0 {
                    let spacing = 30.0f32;
                    let phase = br.map(|b| dot_phase_of(&b.comp).rem_euclid(spacing)).unwrap_or(0.0);
                    let mut d = phase;
                    let dot_col = app_theme::ink_primary(dark);
                    while d < total_len {
                        let (pos, tang) = viewkit::along(&spts, d);
                        painter.circle_filled(pos, (2.6 + 1.0 * frac).min(4.0), dot_col.gamma_multiply(0.92));
                        let dir = if flux_val >= 0.0 { tang } else { -tang };
                        let nrm = viewkit::rot(dir);
                        let tip_p = pos + dir * 4.5;
                        painter.add(Shape::convex_polygon(
                            vec![tip_p, pos - dir * 2.0 + nrm * 2.8, pos - dir * 2.0 - nrm * 2.8],
                            col,
                            Stroke::NONE,
                        ));
                        d += spacing;
                    }
                }
            }

            // Wire hover check
            if let Some(hp) = hover_pos
                && hover_tip.is_none()
                && viewkit::poly_dist(hp, &spts) < 7.0
                && let Some(b) = br
            {
                hover_tip = Some((hp, format_branch_tip(&ctx, b)));
            }
        }

        // 2. Magnetic component symbols
        let mut clicked_comp: Option<String> = None;
        for c in &layout.comps {
            let center = to_scr(c.pos);
            let sz = Vec2::new((c.size[0] * zoom).max(26.0), (c.size[1] * zoom).max(22.0));
            let crect = Rect::from_center_size(center, sz);
            let br = branch_map.get(c.name.as_str()).copied();
            let selected = self.selected_comp.as_deref() == Some(c.name.as_str());

            paint_mag_net_symbol(&painter, c, crect, br, &cm, dark, selected, zoom);

            // Pins
            for pin in &c.pins {
                let pp = to_scr(pin.pos);
                painter.circle_filled(pp, (3.0 * zoom.clamp(0.7, 1.3)).max(2.0), wall);
            }

            // Labels & live readouts
            if self.net_labels {
                let g = painter.layout_no_wrap(c.name.clone(), FontId::proportional(11.0), tc);
                let lpos = Pos2::new(crect.center().x - 0.5 * g.size().x, crect.top() - g.size().y - 4.0);
                let lrect = Rect::from_min_size(lpos, g.size());
                painter.rect_filled(lrect.expand2(Vec2::new(3.0, 1.0)), CornerRadius::same(3), pill_bg);
                painter.galley(lpos, g, tc);
            }
            if self.net_values
                && let Some(b) = br
            {
                let readout = match c.kind.as_str() {
                    "mag_reluctance" => {
                        if b.force_n.abs() > 1e-6 {
                            format!(
                                "B={} · F={}",
                                viewkit::fmt_unit(u_b.v(b.b_t), &u_b.shown),
                                viewkit::fmt_unit(u_f.v(b.force_n), &u_f.shown)
                            )
                        } else {
                            format!(
                                "B={} · Φ={}",
                                viewkit::fmt_unit(u_b.v(b.b_t), &u_b.shown),
                                viewkit::fmt_unit(u_wb.v(b.flux_wb), &u_wb.shown)
                            )
                        }
                    }
                    "mag_core" => format!(
                        "B={} · H={}",
                        viewkit::fmt_unit(u_b.v(b.b_t), &u_b.shown),
                        viewkit::fmt_unit(u_h.v(b.h_am), &u_h.shown)
                    ),
                    "mag_pm" => {
                        if b.demagnetized {
                            format!("B={} · DEMAG!", viewkit::fmt_unit(u_b.v(b.b_t), &u_b.shown))
                        } else {
                            format!(
                                "B={} · m={}%",
                                viewkit::fmt_unit(u_b.v(b.b_t), &u_b.shown),
                                fmt2(b.demag_margin_pct)
                            )
                        }
                    }
                    _ => format!(
                        "Φ={} · B={}",
                        viewkit::fmt_unit(u_wb.v(b.flux_wb), &u_wb.shown),
                        viewkit::fmt_unit(u_b.v(b.b_t), &u_b.shown)
                    ),
                };
                let rcol = if b.demagnetized { app_theme::error(dark) } else { tc };
                let g = painter.layout_no_wrap(readout, FontId::proportional(app_theme::FONT_MIN), rcol);
                let rpos = Pos2::new(crect.center().x - 0.5 * g.size().x, crect.bottom() + 3.0);
                let rrect = Rect::from_min_size(rpos, g.size());
                painter.rect_filled(rrect.expand2(Vec2::new(3.0, 1.0)), CornerRadius::same(app_theme::R_SM), pill_bg);
                painter.galley(rpos, g, rcol);
            }

            if let Some(hp) = hover_pos
                && crect.expand(4.0).contains(hp)
            {
                let txt =
                    if let Some(b) = br { format_branch_tip(&ctx, b) } else { format!("{} ({})", c.name, c.kind) };
                hover_tip = Some((hp, txt));
            }
            if resp.clicked()
                && let Some(cp) = resp.interact_pointer_pos()
                && crect.expand(4.0).contains(cp)
            {
                clicked_comp = Some(c.name.clone());
            }
        }
        if let Some(cname) = clicked_comp {
            self.selected_comp = Some(cname);
        }

        if let Some((hp, txt)) = hover_tip {
            tip(&painter, rect, hp, &txt, dark);
        }

        let scale_lbl = if log_0d {
            format!("{scale_prefix} [{}] (log)", u_scale.shown)
        } else {
            format!("{scale_prefix} [{}]", u_scale.shown)
        };
        let lo_disp = u_scale.v(scale_lo as f64) as f32;
        let hi_disp = u_scale.v(scale_hi as f64) as f32;
        let s_sc = u_scale.v(1.0);
        let inv_sc = if s_sc.is_finite() && s_sc.abs() > 1e-30 { 1.0 / s_sc } else { 1.0 };
        let cm_disp = |disp_val: f32| cm((disp_val as f64 * inv_sc) as f32);
        if legend_interactive(
            ui,
            &painter,
            rect,
            ui.scope_id().with("mag_legend_0d"),
            &scale_lbl,
            lo_disp,
            hi_disp,
            &mut self.scale_0d,
            &cm_disp,
        ) {
            self.cmap = if self.scale_0d.auto_cmap { None } else { Some(self.scale_0d.cmap.into()) };
        }

        let title = format!("{} · 0D reluctance network · {stamp}", r.case_name);
        let tg = painter.layout_no_wrap(title, FontId::proportional(13.0), tc);
        let trect = Rect::from_min_size(rect.left_top() + Vec2::new(10.0, 8.0), tg.size());
        painter.rect_filled(trect.expand2(Vec2::new(6.0, 3.0)), CornerRadius::same(app_theme::r_sm()), pill_bg);
        painter.galley(trect.min, tg, tc);
    }

    pub(super) fn show_islands_table(&self, ui: &mut egui::Ui, mag: &MagViz, k: usize, h: f32) {
        let dark = ui.visuals().dark_mode;
        egui::ScrollArea::both().id_salt("mag_islands_fallback").max_height(h).show(ui, |ui| {
            for (ii, isl) in mag.islands.iter().enumerate() {
                let Some(fr) = isl.frames.get(k).or_else(|| isl.frames.last()) else { continue };
                let sub = format!(
                    "W_m = {} · B_peak = {}",
                    viewkit::fmt_unit(fr.stored_energy_j, "J"),
                    viewkit::fmt_unit(fr.peak_b_t, "T")
                );
                viewkit::card(ui, &isl.name, Some(&sub), |ui| {
                    if !fr.branches.is_empty() {
                        clean_grid(
                            ui,
                            ("mag_isl_fb_tbl", ii),
                            &["Branch", "Kind", "Flux Φ", "|B| [T]", "|H| [A/m]", "Force [N]", "Energy [J]"],
                            dark,
                            |ui, row_ys| {
                                for (ri, br) in fr.branches.iter().enumerate() {
                                    if ri > 0 {
                                        row_ys.push(ui.cursor().top() - 2.0);
                                    }
                                    ui.label(&br.comp);
                                    ui.label(&br.kind);
                                    let flux_txt = if br.flux_im_wb.abs() > 1e-18 {
                                        viewkit::phasor_text([br.flux_wb as f32, br.flux_im_wb as f32], "Wb")
                                    } else {
                                        viewkit::fmt_unit(br.flux_wb, "Wb")
                                    };
                                    ui.label(flux_txt);
                                    ui.label(fmt2(br.b_t));
                                    ui.label(fmt2(br.h_am));
                                    ui.label(fmt2(br.force_n));
                                    ui.label(fmt2(br.energy_j));
                                    ui.end_row();
                                }
                            },
                        );
                    }
                });
                ui.add_space(6.0);
            }
        });
    }

    // =============================================================================================
    // Canvas 2D: Circuit-Native Magnetic Devices View
    // =============================================================================================

    pub(super) fn show_devices_canvas(
        &mut self,
        ui: &mut egui::Ui,
        mag: &MagViz,
        k: usize,
        canvas_h: f32,
        stamp: &str,
    ) {
        if mag.devices.is_empty() {
            return;
        }
        self.device_idx = self.device_idx.min(mag.devices.len() - 1);
        let dark = ui.visuals().dark_mode;
        let total_w = ui.available_width();
        let left_w = (total_w * 0.58).min((total_w - 180.0).max(160.0)).max(160.0);
        let right_w = (total_w - left_w - 8.0).max(140.0);

        ui.horizontal_top(|ui| {
            // Left: Animated cross-section schematic of selected device with hover readout
            let ctx = ui.ctx().clone();
            let dev = &mag.devices[self.device_idx];
            let fr = dev.frames.get(k).or_else(|| dev.frames.last()).cloned().unwrap_or_default();
            let (resp, painter) = ui.allocate_painter(Vec2::new(left_w, canvas_h), Sense::hover());
            paint_device_schematic(&ctx, &painter, resp.rect, dev, &fr, stamp, dark);
            if let Some(hp) = resp.hover_pos()
                && resp.rect.contains(hp)
            {
                let txt = format_device_tip(&ctx, dev, &fr);
                tip(&painter, resp.rect, hp, &txt, dark);
            }

            // Right: All magnetic devices summary table (click row to select)
            ui.allocate_ui_with_layout(Vec2::new(right_w, canvas_h), egui::Layout::top_down(egui::Align::LEFT), |ui| {
                viewkit::card(ui, "Magnetic devices summary", None, |ui| {
                    egui::ScrollArea::both()
                        .id_salt("mag_dev_summary_scroll")
                        .max_height((canvas_h - 46.0).max(100.0))
                        .show(ui, |ui| {
                            let mut picked = None;
                            clean_grid(
                                ui,
                                "mag_dev_summary_grid",
                                &["Device", "Kind", "I [A]", "ψ [Wb]", "|B| [T]", "L [H]", "F / T", "W_m [J]"],
                                dark,
                                |ui, row_ys| {
                                    for (di, d) in mag.devices.iter().enumerate() {
                                        if di > 0 {
                                            row_ys.push(ui.cursor().top() - 2.0);
                                        }
                                        let f = d.frames.get(k).or_else(|| d.frames.last());
                                        if ui.selectable_label(self.device_idx == di, &d.comp).clicked() {
                                            picked = Some(di);
                                        }
                                        ui.label(RichText::new(d.kind.trim_start_matches("el_")).small().weak());
                                        if let Some(f) = f {
                                            ui.label(fmt2(f.current_a));
                                            ui.label(fmt2(f.flux_wb));
                                            ui.label(fmt2(f.b_t));
                                            ui.label(fmt2(f.inductance_h));
                                            let ft = if f.torque_nm.abs() > 1e-12 {
                                                viewkit::fmt_unit(f.torque_nm, "N·m")
                                            } else if f.force_n.abs() > 1e-12 {
                                                viewkit::fmt_unit(f.force_n, "N")
                                            } else {
                                                "–".into()
                                            };
                                            ui.label(ft);
                                            ui.label(fmt2(f.energy_j));
                                        } else {
                                            for _ in 0..6 {
                                                ui.label("–");
                                            }
                                        }
                                        ui.end_row();
                                    }
                                },
                            );
                            if let Some(di) = picked {
                                self.device_idx = di;
                                self.selected_comp = Some(mag.devices[di].comp.clone());
                            }
                        });
                });
            });
        });
    }
}

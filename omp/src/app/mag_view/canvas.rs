//! Interactive magnetics canvases: 2D FE, 3D cut-plane slice, 0D reluctance schematic, and devices.

use super::paint::{
    dashed_segment, format_branch_tip, format_device_tip, paint_device_schematic, paint_mag_net_symbol,
    paint_projected_coil3d,
};
use super::state::*;
use crate::app::theme as app_theme;
use crate::app::viewkit::{self, UnitSel, fmt2, legend_interactive, theme, tip};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Mesh, Pos2, Rect, RichText, Sense, Shape, Stroke, Vec2,
};
use omp::mag::viz::{Mag3dViz, MagDomainViz, MagFrame, MagViz, ReluctanceBranchViz};
use omp::run::CaseResult;
use std::collections::{BTreeSet, HashMap};
use wbm::render::Colormap;

impl MagView {
    // =============================================================================================
    // Canvas 2A: 2D Planar & Axisymmetric FE
    // =============================================================================================

    pub(super) fn show_2d_canvas(
        &mut self,
        ui: &mut egui::Ui,
        r: &CaseResult,
        groups: &[DomainGroup<'_>],
        k: usize,
        canvas_h: f32,
    ) {
        let dark = ui.visuals().dark_mode;
        let (bg, tc, _wall) = theme(dark);
        let pill_bg = app_theme::scrim_fill(dark);

        self.domain = self.domain.min(groups.len() - 1);
        let group_label = groups[self.domain].label.clone();
        let axi = groups[self.domain].axisymmetric;
        let members: Vec<&MagDomainViz> = groups[self.domain].members.clone();
        let frames: Vec<&MagFrame> =
            members.iter().filter_map(|d| d.frames.get(k).or_else(|| d.frames.last())).collect();
        let mut harm_phase: Option<(f32, f32)> = None;
        if let Some(fr0) = frames.first() {
            if !self.field.available(fr0) {
                self.field = MagField::BMag;
            }
            if self.animate_harmonic
                && fr0.freq.is_some()
                && (!fr0.potential_im.is_empty() || !fr0.bx_im.is_empty() || !fr0.by_im.is_empty())
            {
                ui.ctx().request_repaint();
                let theta = ui.input(|i| i.time) as f32 * std::f32::consts::TAU * 0.35;
                harm_phase = Some(theta.sin_cos());
            }
        }
        self.ensure_geom_cache(r.case, self.domain, &members);

        // Sync ColorScaleCfg with public fields
        self.scale_2d.global_range = self.fixed_range;
        self.scale_2d.log_scale = self.log_scale;
        if let Some(c) = self.cmap {
            self.scale_2d.auto_cmap = false;
            self.scale_2d.cmap = c;
        } else {
            self.scale_2d.auto_cmap = true;
        }

        let ctx = ui.ctx().clone();
        let unit = self.field.unit(axi);
        let u_field = UnitSel::get(&ctx, unit);
        let (auto_lo, auto_hi) = self.group_range(r.case, self.domain, &members, k);
        let (lo_v, hi_v) = apply_scale_bounds(&self.scale_2d, auto_lo, auto_hi, &u_field);
        let signed = self.field.signed();
        let cmap = if self.scale_2d.auto_cmap {
            if signed { Colormap::Diverging } else { Colormap::Turbo }
        } else {
            self.scale_2d.cmap
        };
        let log_on = self.scale_2d.log_scale && !signed;
        let cm = |val: f32| -> Color32 { map_color(cmap, val, lo_v, hi_v, log_on, signed) };

        let canvas_sz = Vec2::new(ui.available_width(), canvas_h);
        let (resp, painter) = ui.allocate_painter(canvas_sz, Sense::click_and_drag());
        let rect = resp.rect;
        painter.rect_filled(rect, 0.0, bg);
        let painter = painter.with_clip_rect(rect);

        let (wlo, whi) = self.geom_cache.as_ref().map(|g| (g.lo, g.hi)).unwrap_or(([-0.05, -0.05], [0.05, 0.05]));

        // Handle interactive endpoint dragging & cursor feedback on cut line before panning camera
        let mut dragged_cut = false;
        if self.cut_on && self.fitted {
            let to_scr = |w: [f32; 2]| -> Pos2 {
                Pos2::new(rect.left() + self.pan.x + w[0] * self.zoom, rect.top() + self.pan.y - w[1] * self.zoom)
            };
            let to_wld = |s: Pos2| -> [f32; 2] {
                [(s.x - rect.left() - self.pan.x) / self.zoom, -(s.y - rect.top() - self.pan.y) / self.zoom]
            };
            let (ca, cb) = self.active_cut_endpoints(wlo, whi, axi);
            let sa = to_scr(ca);
            let sb = to_scr(cb);
            if let Some(hp) = resp.hover_pos()
                && (hp.distance(sa) < 14.0 || hp.distance(sb) < 14.0)
            {
                ui.ctx().set_cursor_icon(if self.cut_dragging.is_some() {
                    egui::CursorIcon::Grabbing
                } else {
                    egui::CursorIcon::Grab
                });
            }
            if resp.drag_started()
                && let Some(p) = resp.interact_pointer_pos()
            {
                if p.distance(sa) < 14.0 {
                    self.cut_start = ca;
                    self.cut_end = cb;
                    self.cut_orient = CutOrientation::Custom;
                    self.cut_dragging = Some(0);
                } else if p.distance(sb) < 14.0 {
                    self.cut_start = ca;
                    self.cut_end = cb;
                    self.cut_orient = CutOrientation::Custom;
                    self.cut_dragging = Some(1);
                }
            }
            if let Some(which) = self.cut_dragging {
                if resp.dragged()
                    && let Some(p) = resp.interact_pointer_pos()
                {
                    let wp = to_wld(p);
                    if which == 0 {
                        self.cut_start = wp;
                    } else {
                        self.cut_end = wp;
                    }
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                    dragged_cut = true;
                } else if !resp.dragged() {
                    self.cut_dragging = None;
                }
            }
        } else {
            self.cut_dragging = None;
        }

        if !dragged_cut {
            Self::handle_world_cam(&mut self.pan, &mut self.zoom, &mut self.fitted, ui, &resp, wlo, whi, 128.0);
        }

        let to_screen = |w: [f32; 2]| -> Pos2 {
            Pos2::new(rect.left() + self.pan.x + w[0] * self.zoom, rect.top() + self.pan.y - w[1] * self.zoom)
        };
        let to_world = |s: Pos2| -> [f32; 2] {
            [(s.x - rect.left() - self.pan.x) / self.zoom, -(s.y - rect.top() - self.pan.y) / self.zoom]
        };

        if frames.len() == members.len() {
            // 1. Colored triangle mesh
            for (mi, (&d, &fr)) in members.iter().zip(frames.iter()).enumerate() {
                let is_sliding_rotor = mi > 0 || d.comp.ends_with(" (rotor)");
                let has_motion = fr.rotor_angle.abs() > 1e-12 || fr.translation.abs() > 1e-12;
                let mut mesh = Mesh::default();
                if self.field == MagField::Az && fr.potential.len() == d.nodes.len() {
                    if !has_motion && harm_phase.is_none() {
                        for (ni, &nd) in d.nodes.iter().enumerate() {
                            mesh.colored_vertex(to_screen(nd), cm(fr.potential[ni]));
                        }
                        for tri in &d.tris {
                            mesh.add_triangle(tri[0], tri[1], tri[2]);
                        }
                    } else {
                        for (ei, tri) in d.tris.iter().enumerate() {
                            let moving = has_motion && is_moving_elem(d, ei, is_sliding_rotor);
                            let base = mesh.vertices.len() as u32;
                            for &ni in tri {
                                let idx = ni as usize;
                                let wp = transform_pt(d.nodes[idx], fr, moving);
                                let val = phasor_eval(&fr.potential, &fr.potential_im, idx, harm_phase);
                                mesh.colored_vertex(to_screen(wp), cm(val));
                            }
                            mesh.add_triangle(base, base + 1, base + 2);
                        }
                    }
                } else {
                    for (ei, tri) in d.tris.iter().enumerate() {
                        let moving = has_motion && is_moving_elem(d, ei, is_sliding_rotor);
                        let col = cm(elem_val(self.field, fr, ei, harm_phase));
                        let base = mesh.vertices.len() as u32;
                        for &ni in tri {
                            let wp = transform_pt(d.nodes[ni as usize], fr, moving);
                            mesh.colored_vertex(to_screen(wp), col);
                        }
                        mesh.add_triangle(base, base + 1, base + 2);
                    }
                }
                painter.add(Shape::mesh(mesh));
            }

            // 2. Wireframe overlay
            if self.wireframe {
                let wstroke = Stroke::new(0.6, tc.gamma_multiply(0.22));
                for (mi, (&d, &fr)) in members.iter().zip(frames.iter()).enumerate() {
                    let is_sliding_rotor = mi > 0 || d.comp.ends_with(" (rotor)");
                    let has_motion = fr.rotor_angle.abs() > 1e-12 || fr.translation.abs() > 1e-12;
                    for (ei, tri) in d.tris.iter().enumerate() {
                        let moving = has_motion && is_moving_elem(d, ei, is_sliding_rotor);
                        let p0 = to_screen(transform_pt(d.nodes[tri[0] as usize], fr, moving));
                        let p1 = to_screen(transform_pt(d.nodes[tri[1] as usize], fr, moving));
                        let p2 = to_screen(transform_pt(d.nodes[tri[2] as usize], fr, moving));
                        painter.line_segment([p0, p1], wstroke);
                        painter.line_segment([p1, p2], wstroke);
                        painter.line_segment([p2, p0], wstroke);
                    }
                }
            }

            // 3. Iso-potential flux lines
            if self.contours {
                let phase_q = harm_phase
                    .map(|(s, c)| ((s.atan2(c) * 180.0 / std::f32::consts::PI).round() as i32) as usize)
                    .unwrap_or(usize::MAX);
                let ckey = (r.case, self.domain, k, self.n_contours ^ (phase_q << 10));
                if harm_phase.is_some() || self.contour_cache.as_ref().is_none_or(|c| c.key != ckey) {
                    let (mut alo, mut ahi) = (f32::INFINITY, f32::NEG_INFINITY);
                    for &fr in &frames {
                        for (ni, &v) in fr.potential.iter().enumerate() {
                            let val = if harm_phase.is_some() {
                                v.hypot(fr.potential_im.get(ni).copied().unwrap_or(0.0))
                            } else {
                                v
                            };
                            if val.is_finite() {
                                if harm_phase.is_some() {
                                    alo = alo.min(-val);
                                    ahi = ahi.max(val);
                                } else {
                                    alo = alo.min(val);
                                    ahi = ahi.max(val);
                                }
                            }
                        }
                    }
                    let levels: Vec<f32> = if alo.is_finite() && ahi - alo > 1e-20 {
                        (1..=self.n_contours)
                            .map(|i| alo + (i as f32) * (ahi - alo) / ((self.n_contours + 1) as f32))
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let per_member: Vec<Vec<[[f32; 2]; 2]>> = members
                        .iter()
                        .zip(frames.iter())
                        .enumerate()
                        .map(|(mi, (&d, &fr))| {
                            let is_sliding_rotor = mi > 0 || d.comp.ends_with(" (rotor)");
                            iso_contours(d, fr, is_sliding_rotor, &levels, harm_phase)
                        })
                        .collect();
                    if harm_phase.is_none() {
                        self.contour_cache = Some(ContourCache { key: ckey, per_member });
                    } else {
                        let lcol = if dark { Color32::from_white_alpha(190) } else { Color32::from_black_alpha(180) };
                        let lstroke = Stroke::new(1.0, lcol);
                        for segs in &per_member {
                            for &[a, b] in segs {
                                painter.line_segment([to_screen(a), to_screen(b)], lstroke);
                            }
                        }
                    }
                }
                if harm_phase.is_none()
                    && let Some(cc) = &self.contour_cache
                {
                    let lcol = if dark { Color32::from_white_alpha(190) } else { Color32::from_black_alpha(180) };
                    let lstroke = Stroke::new(1.0, lcol);
                    for segs in &cc.per_member {
                        for &[a, b] in segs {
                            painter.line_segment([to_screen(a), to_screen(b)], lstroke);
                        }
                    }
                }
            }

            // 4. Region boundaries
            if self.boundaries {
                let bcol = if dark { Color32::from_rgb(245, 245, 250) } else { Color32::from_rgb(25, 28, 36) };
                let bstroke = Stroke::new(1.3, bcol.gamma_multiply(0.85));
                for (mi, (&d, &fr)) in members.iter().zip(frames.iter()).enumerate() {
                    let is_sliding_rotor = mi > 0 || d.comp.ends_with(" (rotor)");
                    for &[a, b] in &d.boundary_edges {
                        let pa = to_screen(transform_pt(a, fr, is_sliding_rotor));
                        let pb = to_screen(transform_pt(b, fr, is_sliding_rotor));
                        painter.line_segment([pa, pb], bstroke);
                    }
                }
            }

            // 5. B or H vector arrows
            if self.vectors {
                let nx = self.vector_density.max(6);
                let span_x = (whi[0] - wlo[0]).max(1e-6);
                let span_y = (whi[1] - wlo[1]).max(1e-6);
                let cell = (span_x / nx as f32).max(span_y / nx as f32);
                let mut occ: BTreeSet<(i32, i32)> = BTreeSet::new();
                let mut vmax = 1e-12f32;
                for (&d, &fr) in members.iter().zip(frames.iter()) {
                    let (vx_re, vx_im, vy_re, vy_im) = if self.vector_h {
                        (&fr.hx, &fr.hx_im, &fr.hy, &fr.hy_im)
                    } else {
                        (&fr.bx, &fr.bx_im, &fr.by, &fr.by_im)
                    };
                    for ei in 0..d.tris.len() {
                        let vm =
                            phasor_eval(vx_re, vx_im, ei, harm_phase).hypot(phasor_eval(vy_re, vy_im, ei, harm_phase));
                        vmax = vmax.max(vm);
                    }
                }
                let arrow_len_px = (rect.width().min(rect.height()) / nx as f32 * 0.72).clamp(8.0, 26.0);
                let acol = if self.vector_h {
                    app_theme::info(dark)
                } else if dark {
                    Color32::from_rgb(255, 245, 200)
                } else {
                    Color32::from_rgb(20, 20, 30)
                };
                if let Some(gc) = &self.geom_cache {
                    for (mi, (&d, &fr)) in members.iter().zip(frames.iter()).enumerate() {
                        let is_sliding_rotor = mi > 0 || d.comp.ends_with(" (rotor)");
                        let has_motion = fr.rotor_angle.abs() > 1e-12 || fr.translation.abs() > 1e-12;
                        let (vx_re, vx_im, vy_re, vy_im) = if self.vector_h {
                            (&fr.hx, &fr.hx_im, &fr.hy, &fr.hy_im)
                        } else {
                            (&fr.bx, &fr.bx_im, &fr.by, &fr.by_im)
                        };
                        let Some(cents) = gc.centroids.get(mi) else { continue };
                        for (ei, &lc) in cents.iter().enumerate() {
                            let moving = has_motion && is_moving_elem(d, ei, is_sliding_rotor);
                            let wc = transform_pt(lc, fr, moving);
                            let gx = ((wc[0] - wlo[0]) / cell).floor() as i32;
                            let gy = ((wc[1] - wlo[1]) / cell).floor() as i32;
                            if !occ.insert((gx, gy)) {
                                continue;
                            }
                            let fv = transform_vec(
                                [phasor_eval(vx_re, vx_im, ei, harm_phase), phasor_eval(vy_re, vy_im, ei, harm_phase)],
                                fr,
                                moving,
                            );
                            let fm = fv[0].hypot(fv[1]);
                            if fm < 1e-4 * vmax {
                                continue;
                            }
                            let dir = Vec2::new(fv[0] / fm, -fv[1] / fm);
                            let sc = (0.35 + 0.65 * (fm / vmax).sqrt()) * arrow_len_px;
                            let p0 = to_screen(wc);
                            let p1 = p0 + dir * sc;
                            viewkit::arrow(&painter, p0, p1, acol.gamma_multiply(0.9), 1.2, 4.5);
                        }
                    }
                }
            }

            // 6. Probes (de-overlapped labels)
            if self.probes
                && let Some(d0) = members.first()
            {
                let mut placed_labels: Vec<Rect> = Vec::new();
                let p_dot = app_theme::iface_active(dark);
                for pr in &d0.probes {
                    let sp = to_screen([pr.pos[0] as f32, pr.pos[1] as f32]);
                    painter.circle_stroke(sp, 5.5, Stroke::new(1.5, app_theme::contrast_ink(p_dot)));
                    painter.circle_filled(sp, 3.0, p_dot);
                    let g = painter.layout_no_wrap(pr.name.clone(), FontId::proportional(app_theme::FONT_MIN), tc);
                    let desired = Rect::from_min_size(Pos2::new(sp.x + 7.0, sp.y - 7.0 - g.size().y), g.size());
                    let pr_rect = place_label_rect(desired, rect, &mut placed_labels);
                    painter.rect_filled(
                        pr_rect.expand2(Vec2::new(4.0, 2.0)),
                        CornerRadius::same(app_theme::R_SM),
                        pill_bg,
                    );
                    painter.galley(pr_rect.min, g, tc);
                }
            }

            // 7. Axisymmetric axis line (r = 0)
            if axi {
                let a0 = to_screen([0.0, wlo[1]]);
                let a1 = to_screen([0.0, whi[1]]);
                painter.line_segment([a0, a1], Stroke::new(1.2, app_theme::info(dark).gamma_multiply(0.75)));
            }

            // 8. Interactive Line Profile Cut overlay
            if self.cut_on {
                let (ca, cb) = self.active_cut_endpoints(wlo, whi, axi);
                let sa = to_screen(ca);
                let sb = to_screen(cb);
                let cut_col = app_theme::iface_active(dark);
                let cut_ink = app_theme::contrast_ink(cut_col);
                dashed_segment(&painter, sa, sb, Stroke::new(2.2, cut_col), 8.0, 5.0);
                for (pt, lbl) in [(sa, "A"), (sb, "B")] {
                    painter.circle_filled(pt, 5.0, cut_col);
                    painter.circle_stroke(pt, 5.5, Stroke::new(1.2, cut_ink));
                    let g = painter.layout_no_wrap(lbl.to_string(), FontId::proportional(app_theme::FONT_MIN), cut_col);
                    let lr = Rect::from_min_size(pt + Vec2::new(7.0, -7.0 - g.size().y), g.size());
                    painter.rect_filled(lr.expand2(Vec2::new(3.0, 1.0)), CornerRadius::same(app_theme::R_SM), pill_bg);
                    painter.galley(lr.min, g, cut_col);
                }
            }

            // 9. Hover readout (UnitSel-aware)
            if let Some(pos) = resp.hover_pos()
                && rect.contains(pos)
            {
                let wp = to_world(pos);
                if let Some(hit) = sample_at_point(&members, &frames, wp, harm_phase) {
                    let u_m = UnitSel::get(&ctx, "m");
                    let u_b = UnitSel::get(&ctx, "T");
                    let u_h = UnitSel::get(&ctx, "A/m");
                    let u_j = UnitSel::get(&ctx, "A/m²");
                    let u_l = UnitSel::get(&ctx, "W/m³");
                    let u_e = UnitSel::get(&ctx, "J/m³");
                    let bmag = hit.b_mag_override.unwrap_or_else(|| hit.bx.hypot(hit.by));
                    let hmag = hit.hx.hypot(hit.hy);
                    let mur = if hmag > 1e-6 { (bmag as f64) / (MU0 * hmag as f64) } else { 1.0 };
                    let (ax_a, ax_b) = if axi { ("r", "z") } else { ("x", "y") };
                    let pot_lbl = if axi { "r·A_φ" } else { "A_z" };
                    let mut txt = format!(
                        "{} ({:?})\n({ax_a}, {ax_b}) = ({}, {}) {}\n|B| = {}  (B_{ax_a}={}, B_{ax_b}={})\n|H| = {}  (H_{ax_a}={}, H_{ax_b}={}, μ_r ≈ {})\n{pot_lbl} = {} {}  |J| = {}",
                        hit.region,
                        hit.kind,
                        fmt2(u_m.v(wp[0] as f64)),
                        fmt2(u_m.v(wp[1] as f64)),
                        u_m.shown,
                        viewkit::fmt_unit(u_b.v(bmag as f64), &u_b.shown),
                        fmt2(u_b.v(hit.bx as f64)),
                        fmt2(u_b.v(hit.by as f64)),
                        viewkit::fmt_unit(u_h.v(hmag as f64), &u_h.shown),
                        fmt2(u_h.v(hit.hx as f64)),
                        fmt2(u_h.v(hit.hy as f64)),
                        fmt2(mur),
                        fmt2(hit.az as f64),
                        if axi { "Wb/(2π)" } else { "Wb/m" },
                        viewkit::fmt_unit(u_j.v(hit.jz as f64), &u_j.shown),
                    );
                    if let Some(p_loss) = hit.loss {
                        txt.push_str(&format!(
                            "\nloss density = {}",
                            viewkit::fmt_unit(u_l.v(p_loss as f64), &u_l.shown)
                        ));
                    }
                    if let Some(w_m) = hit.energy {
                        txt.push_str(&format!(
                            "\nenergy density = {}",
                            viewkit::fmt_unit(u_e.v(w_m as f64), &u_e.shown)
                        ));
                    }
                    tip(&painter, rect, pos, &txt, dark);
                }
            }
        }

        // Interactive plated legend & title pill
        let lbl = if log_on {
            format!("{} [{}] (log)", self.field.name(axi), u_field.shown)
        } else {
            format!("{} [{}]", self.field.name(axi), u_field.shown)
        };
        let lo_disp = u_field.v(lo_v as f64) as f32;
        let hi_disp = u_field.v(hi_v as f64) as f32;
        let s_scale = u_field.v(1.0);
        let inv_scale = if s_scale.is_finite() && s_scale.abs() > 1e-30 { 1.0 / s_scale } else { 1.0 };
        let cm_disp = |disp_val: f32| cm((disp_val as f64 * inv_scale) as f32);
        if legend_interactive(
            ui,
            &painter,
            rect,
            ui.scope_id().with("mag_legend_2d"),
            &lbl,
            lo_disp,
            hi_disp,
            &mut self.scale_2d,
            &cm_disp,
        ) {
            self.fixed_range = self.scale_2d.global_range;
            self.log_scale = self.scale_2d.log_scale;
            self.cmap = if self.scale_2d.auto_cmap { None } else { Some(self.scale_2d.cmap) };
            self.range_cache = None;
        }

        let mut title = format!("{} · {}", r.case_name, group_label);
        if let Some(fr_r) = frames.get(1).or(frames.first()) {
            if fr_r.rotor_angle.abs() > 1e-6 {
                title.push_str(&format!(" · θ = {}°", fmt2(fr_r.rotor_angle.to_degrees())));
            }
            if fr_r.translation.abs() > 1e-9 {
                title.push_str(&format!(" · Δx = {}", viewkit::fmt_length(fr_r.translation)));
            }
        }
        let tg = painter.layout_no_wrap(title, FontId::proportional(13.0), tc);
        let trect = Rect::from_min_size(rect.left_top() + Vec2::new(10.0, 8.0), tg.size());
        painter.rect_filled(trect.expand2(Vec2::new(6.0, 3.0)), CornerRadius::same(app_theme::R_SM), pill_bg);
        painter.galley(trect.min, tg, tc);
    }

    // =============================================================================================
    // Canvas 2B: 3D Magnetic Domain Cross-Section Cut-Plane
    // =============================================================================================

    pub(super) fn show_3d_slice_canvas(
        &mut self,
        ui: &mut egui::Ui,
        r: &CaseResult,
        m3d: &Mag3dViz,
        k: usize,
        canvas_h: f32,
        stamp: &str,
    ) {
        if m3d.domains.is_empty() {
            return;
        }
        self.domain_3d = self.domain_3d.min(m3d.domains.len() - 1);
        let dom = &m3d.domains[self.domain_3d];
        self.ensure_slice3d_cache(r.case, self.domain_3d, dom, k);

        // Sync ColorScaleCfg with 3D slice fields
        self.scale_3d.global_range = self.slice_fixed_range;
        self.scale_3d.log_scale = self.slice_log_scale;
        if let Some(c) = self.cmap {
            self.scale_3d.auto_cmap = false;
            self.scale_3d.cmap = c;
        } else {
            self.scale_3d.auto_cmap = true;
        }

        let ctx = ui.ctx().clone();
        let u_field = UnitSel::get(&ctx, self.slice_field.unit());
        let (auto_lo, auto_hi) = if self.slice_fixed_range {
            self.range_3d(r.case, self.domain_3d, dom)
        } else if let Some(sc) = &self.slice3d_cache {
            (sc.val_lo, sc.val_hi)
        } else {
            (0.0, 1.0)
        };
        let (lo_v, hi_v) = apply_scale_bounds(&self.scale_3d, auto_lo, auto_hi, &u_field);

        let dark = ui.visuals().dark_mode;
        let (bg, tc, _wall) = theme(dark);
        let pill_bg = app_theme::scrim_fill(dark);

        let signed = self.slice_field.signed();
        let log_on = self.scale_3d.log_scale && !signed;
        let cmap = if self.scale_3d.auto_cmap {
            if signed { Colormap::Diverging } else { Colormap::Turbo }
        } else {
            self.scale_3d.cmap
        };
        let cm = |val: f32| map_color(cmap, val, lo_v, hi_v, log_on, signed);

        let canvas_sz = Vec2::new(ui.available_width(), canvas_h);
        let (resp, painter) = ui.allocate_painter(canvas_sz, Sense::click_and_drag());
        let rect = resp.rect;
        painter.rect_filled(rect, 0.0, bg);
        let painter = painter.with_clip_rect(rect);

        let (wlo, whi, plane_val, ua, va, axis_span) = if let Some(sc) = &self.slice3d_cache {
            (sc.lo_2d, sc.hi_2d, sc.plane_val, sc.u_axis, sc.v_axis, (sc.axis_hi - sc.axis_lo).max(1e-6))
        } else {
            ([-0.05, -0.05], [0.05, 0.05], 0.0, 0, 2, 0.1)
        };

        // Interactive 3D cut line endpoint dragging + cursor feedback before panning camera
        let mut dragged_cut = false;
        if self.cut_on && self.fitted_3d {
            let to_scr = |w: [f32; 2]| -> Pos2 {
                Pos2::new(
                    rect.left() + self.pan_3d.x + w[0] * self.zoom_3d,
                    rect.top() + self.pan_3d.y - w[1] * self.zoom_3d,
                )
            };
            let to_wld = |s: Pos2| -> [f32; 2] {
                [(s.x - rect.left() - self.pan_3d.x) / self.zoom_3d, -(s.y - rect.top() - self.pan_3d.y) / self.zoom_3d]
            };
            let (ca, cb) = self.active_3d_cut_endpoints(wlo, whi);
            let sa = to_scr(ca);
            let sb = to_scr(cb);
            if let Some(hp) = resp.hover_pos()
                && (hp.distance(sa) < 14.0 || hp.distance(sb) < 14.0)
            {
                ui.ctx().set_cursor_icon(if self.cut3d_dragging.is_some() {
                    egui::CursorIcon::Grabbing
                } else {
                    egui::CursorIcon::Grab
                });
            }
            if resp.drag_started()
                && let Some(p) = resp.interact_pointer_pos()
            {
                if p.distance(sa) < 14.0 {
                    self.cut3d_start = ca;
                    self.cut3d_end = cb;
                    self.cut3d_custom = true;
                    self.cut3d_dragging = Some(0);
                } else if p.distance(sb) < 14.0 {
                    self.cut3d_start = ca;
                    self.cut3d_end = cb;
                    self.cut3d_custom = true;
                    self.cut3d_dragging = Some(1);
                }
            }
            if let Some(which) = self.cut3d_dragging {
                if resp.dragged()
                    && let Some(p) = resp.interact_pointer_pos()
                {
                    let wp = to_wld(p);
                    if which == 0 {
                        self.cut3d_start = wp;
                    } else {
                        self.cut3d_end = wp;
                    }
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                    dragged_cut = true;
                } else if !resp.dragged() {
                    self.cut3d_dragging = None;
                }
            }
        } else {
            self.cut3d_dragging = None;
        }

        if !dragged_cut {
            Self::handle_world_cam(
                &mut self.pan_3d,
                &mut self.zoom_3d,
                &mut self.fitted_3d,
                ui,
                &resp,
                wlo,
                whi,
                128.0,
            );
        }
        let to_screen = |w: [f32; 2]| -> Pos2 {
            Pos2::new(
                rect.left() + self.pan_3d.x + w[0] * self.zoom_3d,
                rect.top() + self.pan_3d.y - w[1] * self.zoom_3d,
            )
        };
        let to_world = |s: Pos2| -> [f32; 2] {
            [(s.x - rect.left() - self.pan_3d.x) / self.zoom_3d, -(s.y - rect.top() - self.pan_3d.y) / self.zoom_3d]
        };

        if let Some(sc) = &self.slice3d_cache {
            // 1. Exact tet-plane intersection triangles
            let mut mesh = Mesh::default();
            for st in &sc.tris {
                let base = mesh.vertices.len() as u32;
                if let Some(vv) = st.v_vals {
                    for i in 0..3 {
                        mesh.colored_vertex(to_screen(st.pts[i]), cm(vv[i]));
                    }
                } else {
                    let col = cm(st.val);
                    for i in 0..3 {
                        mesh.colored_vertex(to_screen(st.pts[i]), col);
                    }
                }
                mesh.add_triangle(base, base + 1, base + 2);
            }
            painter.add(Shape::mesh(mesh));

            // 2. In-plane B or H vector arrows
            if self.slice_vectors && !sc.tris.is_empty() {
                let nx = self.slice_vector_density.max(6);
                let span_u = (whi[0] - wlo[0]).max(1e-6);
                let span_v = (whi[1] - wlo[1]).max(1e-6);
                let cell = (span_u / nx as f32).max(span_v / nx as f32);
                let mut occ: BTreeSet<(i32, i32)> = BTreeSet::new();
                let mut vmax = 1e-12f32;
                for st in &sc.tris {
                    let vec3 = if self.slice_vector_h { st.h3 } else { st.b3 };
                    vmax = vmax.max(vec3[ua].hypot(vec3[va]));
                }
                let arrow_len_px = (rect.width().min(rect.height()) / nx as f32 * 0.72).clamp(8.0, 26.0);
                let acol = if self.slice_vector_h {
                    app_theme::info(dark)
                } else if dark {
                    Color32::from_rgb(255, 245, 200)
                } else {
                    Color32::from_rgb(20, 20, 30)
                };
                for st in &sc.tris {
                    let cu = (st.pts[0][0] + st.pts[1][0] + st.pts[2][0]) / 3.0;
                    let cv = (st.pts[0][1] + st.pts[1][1] + st.pts[2][1]) / 3.0;
                    let gx = ((cu - wlo[0]) / cell).floor() as i32;
                    let gy = ((cv - wlo[1]) / cell).floor() as i32;
                    if !occ.insert((gx, gy)) {
                        continue;
                    }
                    let vec3 = if self.slice_vector_h { st.h3 } else { st.b3 };
                    let (fu, fv) = (vec3[ua], vec3[va]);
                    let fm = fu.hypot(fv);
                    if fm < 1e-4 * vmax {
                        continue;
                    }
                    let dir = Vec2::new(fu / fm, -fv / fm);
                    let len = (0.35 + 0.65 * (fm / vmax).sqrt()) * arrow_len_px;
                    let p0 = to_screen([cu, cv]);
                    viewkit::arrow(&painter, p0, p0 + dir * len, acol.gamma_multiply(0.9), 1.2, 4.5);
                }
            }

            let mut placed_labels: Vec<Rect> = Vec::new();

            // 3. Projected 3D coils onto the cut plane
            if self.slice_coils {
                for coil in &dom.coils {
                    paint_projected_coil3d(
                        &painter,
                        rect,
                        coil,
                        self.slice_axis,
                        ua,
                        va,
                        plane_val,
                        axis_span,
                        self.zoom_3d,
                        &to_screen,
                        dark,
                        pill_bg,
                        tc,
                        &mut placed_labels,
                    );
                }
            }

            // 4. Projected 3D probes onto the cut plane (de-overlapped)
            if self.slice_probes {
                let p_dot = app_theme::iface_active(dark);
                let p_ink = app_theme::contrast_ink(p_dot);
                for pr in &dom.probes {
                    let dist = (pr.pos[self.slice_axis] as f32 - plane_val).abs();
                    let near = dist <= 0.14 * axis_span;
                    let sp = to_screen([pr.pos[ua] as f32, pr.pos[va] as f32]);
                    let col = if near { p_dot } else { p_dot.gamma_multiply(0.45) };
                    painter.circle_stroke(
                        sp,
                        5.5,
                        Stroke::new(if near { 1.5 } else { 1.0 }, p_ink.gamma_multiply(if near { 0.9 } else { 0.45 })),
                    );
                    if near {
                        painter.circle_filled(sp, 3.0, col);
                    }
                    let lbl = if near {
                        pr.name.clone()
                    } else {
                        format!("{} (Δ{}={})", pr.name, axis_name(self.slice_axis), viewkit::fmt_length(dist as f64))
                    };
                    let lcol = tc.gamma_multiply(if near { 1.0 } else { 0.72 });
                    let g = painter.layout_no_wrap(lbl, FontId::proportional(app_theme::FONT_MIN), lcol);
                    let desired = Rect::from_min_size(Pos2::new(sp.x + 7.0, sp.y - 7.0 - g.size().y), g.size());
                    let pr_rect = place_label_rect(desired, rect, &mut placed_labels);
                    painter.rect_filled(
                        pr_rect.expand2(Vec2::new(3.0, 1.5)),
                        CornerRadius::same(app_theme::R_SM),
                        pill_bg,
                    );
                    painter.galley(pr_rect.min, g, lcol);
                }
            }

            // 5. Cut line overlay for 3D line profile (draggable A/B handles)
            if self.cut_on {
                let (ca, cb) = self.active_3d_cut_endpoints(wlo, whi);
                let sa = to_screen(ca);
                let sb = to_screen(cb);
                let cut_col = app_theme::iface_active(dark);
                let cut_ink = app_theme::contrast_ink(cut_col);
                dashed_segment(&painter, sa, sb, Stroke::new(2.0, cut_col), 8.0, 5.0);
                for (pt, lbl) in [(sa, "A"), (sb, "B")] {
                    painter.circle_filled(pt, 5.0, cut_col);
                    painter.circle_stroke(pt, 5.5, Stroke::new(1.2, cut_ink));
                    let g = painter.layout_no_wrap(lbl.to_string(), FontId::proportional(app_theme::FONT_MIN), cut_col);
                    let lr = Rect::from_min_size(pt + Vec2::new(7.0, -7.0 - g.size().y), g.size());
                    painter.rect_filled(lr.expand2(Vec2::new(3.0, 1.0)), CornerRadius::same(app_theme::R_SM), pill_bg);
                    painter.galley(lr.min, g, cut_col);
                }
            }

            // 6. Hover readout (UnitSel-aware)
            if let Some(pos) = resp.hover_pos()
                && rect.contains(pos)
            {
                let wp = to_world(pos);
                if let Some((st, _)) = sample_slice3d(sc, wp) {
                    let u_m = UnitSel::get(&ctx, "m");
                    let u_b = UnitSel::get(&ctx, "T");
                    let u_h = UnitSel::get(&ctx, "A/m");
                    let u_j = UnitSel::get(&ctx, "A/m²");
                    let u_l = UnitSel::get(&ctx, "W/m³");
                    let u_e = UnitSel::get(&ctx, "J/m³");
                    let mut p3 = [0.0f32; 3];
                    p3[self.slice_axis] = plane_val;
                    p3[ua] = wp[0];
                    p3[va] = wp[1];
                    let reg = dom.region_names.get(st.rid as usize).map(|s| s.as_str()).unwrap_or("region");
                    let mut txt = format!(
                        "{reg}\n(x, y, z) = ({}, {}, {}) {}\n|B| = {}  (Bx={}, By={}, Bz={})",
                        fmt2(u_m.v(p3[0] as f64)),
                        fmt2(u_m.v(p3[1] as f64)),
                        fmt2(u_m.v(p3[2] as f64)),
                        u_m.shown,
                        viewkit::fmt_unit(u_b.v(st.b_mag as f64), &u_b.shown),
                        fmt2(u_b.v(st.b3[0] as f64)),
                        fmt2(u_b.v(st.b3[1] as f64)),
                        fmt2(u_b.v(st.b3[2] as f64)),
                    );
                    if st.h_mag > 0.0 {
                        txt.push_str(&format!("\n|H| = {}", viewkit::fmt_unit(u_h.v(st.h_mag as f64), &u_h.shown)));
                    }
                    if st.j_mag > 0.0 {
                        txt.push_str(&format!("  |J| = {}", viewkit::fmt_unit(u_j.v(st.j_mag as f64), &u_j.shown)));
                    }
                    if st.energy > 0.0 {
                        txt.push_str(&format!("\nw_m = {}", viewkit::fmt_unit(u_e.v(st.energy as f64), &u_e.shown)));
                    }
                    if st.loss > 0.0 {
                        txt.push_str(&format!("  loss = {}", viewkit::fmt_unit(u_l.v(st.loss as f64), &u_l.shown)));
                    }
                    tip(&painter, rect, pos, &txt, dark);
                }
            }
        }

        // Axis indicator in bottom-left
        let ax_o = Pos2::new(rect.left() + 22.0, rect.bottom() - 22.0);
        let ax_col = tc.gamma_multiply(0.75);
        viewkit::arrow(&painter, ax_o, ax_o + Vec2::new(26.0, 0.0), ax_col, 1.3, 5.0);
        viewkit::arrow(&painter, ax_o, ax_o + Vec2::new(0.0, -26.0), ax_col, 1.3, 5.0);
        painter.text(
            ax_o + Vec2::new(30.0, 0.0),
            Align2::LEFT_CENTER,
            axis_name(ua),
            FontId::proportional(app_theme::FONT_MIN),
            ax_col,
        );
        painter.text(
            ax_o + Vec2::new(0.0, -30.0),
            Align2::CENTER_BOTTOM,
            axis_name(va),
            FontId::proportional(app_theme::FONT_MIN),
            ax_col,
        );

        let lbl = if log_on {
            format!("{} [{}] (log)", self.slice_field.name(), u_field.shown)
        } else {
            format!("{} [{}]", self.slice_field.name(), u_field.shown)
        };
        let lo_disp = u_field.v(lo_v as f64) as f32;
        let hi_disp = u_field.v(hi_v as f64) as f32;
        let s_scale = u_field.v(1.0);
        let inv_scale = if s_scale.is_finite() && s_scale.abs() > 1e-30 { 1.0 / s_scale } else { 1.0 };
        let cm_disp = |disp_val: f32| cm((disp_val as f64 * inv_scale) as f32);
        if legend_interactive(
            ui,
            &painter,
            rect,
            ui.scope_id().with("mag_legend_3d"),
            &lbl,
            lo_disp,
            hi_disp,
            &mut self.scale_3d,
            &cm_disp,
        ) {
            self.slice_fixed_range = self.scale_3d.global_range;
            self.slice_log_scale = self.scale_3d.log_scale;
            self.cmap = if self.scale_3d.auto_cmap { None } else { Some(self.scale_3d.cmap) };
            self.range3d_cache = None;
        }

        let title = format!(
            "{} · {} · {} = {} · {}",
            r.case_name,
            dom.comp,
            axis_name(self.slice_axis),
            viewkit::fmt_length(plane_val as f64),
            stamp
        );
        let tg = painter.layout_no_wrap(title, FontId::proportional(13.0), tc);
        let trect = Rect::from_min_size(rect.left_top() + Vec2::new(10.0, 8.0), tg.size());
        painter.rect_filled(trect.expand2(Vec2::new(6.0, 3.0)), CornerRadius::same(app_theme::R_SM), pill_bg);
        painter.galley(trect.min, tg, tc);
    }

    // =============================================================================================
    // Canvas 2C: 0D Reluctance Network Interactive Schematic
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
            self.scale_0d.cmap = c;
        } else {
            self.scale_0d.auto_cmap = true;
        }
        let cmap = if self.scale_0d.auto_cmap { Colormap::Turbo } else { self.scale_0d.cmap };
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
                    let dot_col = if dark { Color32::WHITE } else { Color32::from_gray(20) };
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
            self.cmap = if self.scale_0d.auto_cmap { None } else { Some(self.scale_0d.cmap) };
        }

        let title = format!("{} · 0D Reluctance Network · {stamp}", r.case_name);
        let tg = painter.layout_no_wrap(title, FontId::proportional(13.0), tc);
        let trect = Rect::from_min_size(rect.left_top() + Vec2::new(10.0, 8.0), tg.size());
        painter.rect_filled(trect.expand2(Vec2::new(6.0, 3.0)), CornerRadius::same(app_theme::R_SM), pill_bg);
        painter.galley(trect.min, tg, tc);
    }

    pub(super) fn show_islands_table(&self, ui: &mut egui::Ui, mag: &MagViz, k: usize, h: f32) {
        egui::ScrollArea::both().id_salt("mag_islands_fallback").max_height(h).show(ui, |ui| {
            for (ii, isl) in mag.islands.iter().enumerate() {
                let Some(fr) = isl.frames.get(k).or_else(|| isl.frames.last()) else { continue };
                ui.group(|ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new(&isl.name).strong());
                        ui.label(format!("W_m = {}", viewkit::fmt_unit(fr.stored_energy_j, "J")));
                        ui.label(format!("B_peak = {}", viewkit::fmt_unit(fr.peak_b_t, "T")));
                    });
                    if !fr.branches.is_empty() {
                        egui::Grid::new(("mag_isl_fb_tbl", ii)).striped(true).num_columns(7).show(ui, |ui| {
                            for hdr in ["Branch", "Kind", "Flux Φ", "|B| [T]", "|H| [A/m]", "Force [N]", "Energy [J]"]
                            {
                                ui.label(RichText::new(hdr).strong());
                            }
                            ui.end_row();
                            for br in &fr.branches {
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
                        });
                    }
                });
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
                ui.label(RichText::new("Magnetic Devices Summary").strong());
                ui.add_space(4.0);
                egui::ScrollArea::both()
                    .id_salt("mag_dev_summary_scroll")
                    .max_height((canvas_h - 26.0).max(100.0))
                    .show(ui, |ui| {
                        egui::Grid::new("mag_dev_summary_grid").striped(true).spacing([8.0, 3.0]).show(ui, |ui| {
                            for hdr in ["Device", "Kind", "I [A]", "ψ [Wb]", "|B| [T]", "L [H]", "F / T", "W_m [J]"] {
                                ui.label(RichText::new(hdr).strong().small());
                            }
                            ui.end_row();
                            let mut picked = None;
                            for (di, d) in mag.devices.iter().enumerate() {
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
                            if let Some(di) = picked {
                                self.device_idx = di;
                                self.selected_comp = Some(mag.devices[di].comp.clone());
                            }
                        });
                    });
            });
        });
    }

    pub(super) fn handle_world_cam(
        pan: &mut Vec2,
        zoom: &mut f32,
        fitted: &mut bool,
        ui: &egui::Ui,
        resp: &egui::Response,
        lo: [f32; 2],
        hi: [f32; 2],
        margin_r: f32,
    ) {
        let rect = resp.rect;
        if !*fitted {
            let sx = (hi[0] - lo[0]).max(1e-4);
            let sy = (hi[1] - lo[1]).max(1e-4);
            let free_w = (rect.width() - margin_r - 24.0).max(80.0);
            let free_h = (rect.height() - 36.0).max(80.0);
            *zoom = (free_w / sx).min(free_h / sy).clamp(1.0, 1e6) * 0.92;
            let cx = 0.5 * (lo[0] + hi[0]);
            let cy = 0.5 * (lo[1] + hi[1]);
            *pan = Vec2::new(free_w * 0.5 + 12.0 - cx * *zoom, rect.height() * 0.5 + cy * *zoom);
            *fitted = true;
        }
        if resp.dragged() {
            *pan += resp.drag_delta();
        }
        if resp.hovered() {
            let (scroll, zd) = ui.input(|i| (i.smooth_scroll_delta, i.zoom_delta()));
            let z = if zd != 1.0 { zd } else { (scroll.y * 0.003).exp() };
            if z != 1.0
                && let Some(p) = resp.hover_pos()
            {
                let wx = (p.x - rect.left() - pan.x) / *zoom;
                let wy = -(p.y - rect.top() - pan.y) / *zoom;
                *zoom = (*zoom * z).clamp(0.5, 5e6);
                *pan = Vec2::new(p.x - rect.left() - wx * *zoom, p.y - rect.top() + wy * *zoom);
            }
        }
        if resp.double_clicked() {
            *fitted = false;
        }
    }
}

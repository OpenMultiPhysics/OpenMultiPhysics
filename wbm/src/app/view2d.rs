//! 2D field view: colour map of the pressure field with pan/zoom, geometry overlay,
//! probes, sources and boundary-error markers.

use super::WbmApp;
use super::jobs::FieldData;
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, Vec2};
use wbm::geom::V3;
use wbm::model::Bc;
use wbm::render::{self, Quantity};

pub(crate) fn bc_color(bc: &Bc) -> Option<(Color32, f32)> {
    match bc {
        Bc::Interface => None,
        Bc::Rigid => Some((Color32::from_gray(20), 2.0)),
        Bc::Velocity { .. } => Some((Color32::from_rgb(255, 150, 30), 3.5)),
        Bc::Impedance { .. } | Bc::Absorbing => Some((Color32::from_rgb(60, 200, 90), 3.5)),
        Bc::Pressure { .. } => Some((Color32::from_rgb(200, 80, 220), 3.0)),
    }
}

impl WbmApp {
    pub(crate) fn field_tab_2d(&mut self, ui: &mut egui::Ui) {
        self.display_options(ui);
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.show_partition, "subdomains");
            ui.checkbox(&mut self.show_probes, "probes & sources");
            ui.checkbox(&mut self.show_intensity, "intensity arrows");
            if ui.checkbox(&mut self.show_errors, "boundary error").changed() && self.show_errors {
                self.bres = self.sol.as_ref().map(|s| s.boundary_errors(30));
            }
            let old = self.res2d;
            ui.add(egui::Slider::new(&mut self.res2d, 100..=900).text("resolution"));
            if old != self.res2d {
                self.request_field();
            }
            if ui.button("Reset view").clicked() {
                self.view2d = None;
                self.request_field();
            }
            if self.field_busy {
                ui.spinner();
            }
        });

        let avail = ui.available_size();
        let (resp, painter) = ui.allocate_painter(avail, Sense::click_and_drag());
        let rect = resp.rect;
        painter.rect_filled(rect, 0.0, if self.dark { Color32::from_gray(28) } else { Color32::from_gray(235) });

        // view rectangle adapted to the canvas aspect ratio
        let base = self.view2d.unwrap_or_else(|| self.default_view2d());
        let (cx, cy) = (0.5 * (base[0] + base[2]), 0.5 * (base[1] + base[3]));
        let (mut hw, mut hh) = (0.5 * (base[2] - base[0]), 0.5 * (base[3] - base[1]));
        let aspect = (rect.width() / rect.height().max(1.0)) as f64;
        if hw / hh > aspect {
            hh = hw / aspect;
        } else {
            hw = hh * aspect;
        }
        let view = [cx - hw, cy - hh, cx + hw, cy + hh];
        let to_screen = |p: V3| -> Pos2 {
            Pos2::new(
                rect.left() + ((p.x - view[0]) / (view[2] - view[0])) as f32 * rect.width(),
                rect.bottom() - ((p.y - view[1]) / (view[3] - view[1])) as f32 * rect.height(),
            )
        };
        let to_world = |p: Pos2| -> V3 {
            V3::xy(
                view[0] + ((p.x - rect.left()) / rect.width()) as f64 * (view[2] - view[0]),
                view[1] + ((rect.bottom() - p.y) / rect.height()) as f64 * (view[3] - view[1]),
            )
        };

        // interaction: pan & zoom
        let mut view_changed = false;
        if resp.dragged_by(egui::PointerButton::Primary) || resp.dragged_by(egui::PointerButton::Middle) {
            let d = resp.drag_delta();
            let dx = -(d.x as f64) / rect.width() as f64 * (view[2] - view[0]);
            let dy = (d.y as f64) / rect.height() as f64 * (view[3] - view[1]);
            self.view2d = Some([view[0] + dx, view[1] + dy, view[2] + dx, view[3] + dy]);
        }
        if resp.drag_stopped() {
            view_changed = true;
        }
        if resp.hovered() {
            let scroll = ui.ctx().input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.0 {
                let f = (-(scroll as f64) * 0.002).exp();
                let anchor = resp.hover_pos().map(to_world).unwrap_or(V3::xy(cx, cy));
                self.view2d = Some([
                    anchor.x + (view[0] - anchor.x) * f,
                    anchor.y + (view[1] - anchor.y) * f,
                    anchor.x + (view[2] - anchor.x) * f,
                    anchor.y + (view[3] - anchor.y) * f,
                ]);
                view_changed = true;
            }
        }
        if resp.double_clicked() {
            self.view2d = None;
            view_changed = true;
        }
        if view_changed {
            self.request_field();
        }
        // make sure the computed field covers the (aspect corrected) visible window
        if !resp.dragged() && !self.field_busy && !self.solving && self.sol.is_some() {
            let covers = self.field_view.is_some_and(|f| {
                let tol = 1e-6 * (view[2] - view[0]);
                f[0] <= view[0] + tol && f[1] <= view[1] + tol && f[2] >= view[2] - tol && f[3] >= view[3] - tol
            });
            if !covers {
                self.view2d = Some(view);
                self.request_field();
            }
        }

        // field texture
        let mut range_used = None;
        if let (Some(FieldData::D2 { view: fv, grid }), Some(sol)) = (&self.field, &self.sol) {
            let vals = grid.scalars(self.component, self.quantity, self.phase, sol.rho, sol.omega);
            let range = if self.auto_range {
                let r = if self.quantity == Quantity::Real && self.animate {
                    let m = grid
                        .values
                        .iter()
                        .flatten()
                        .map(|f| render::component(f, self.component).0.norm())
                        .fold(0.0, f64::max)
                        .max(1e-30);
                    (-m, m)
                } else {
                    render::auto_range(&vals, self.quantity)
                };
                self.range = r;
                r
            } else {
                self.range
            };
            range_used = Some(range);
            let key = (
                self.field_version,
                self.quantity,
                self.component,
                self.cmap,
                (range.0 * 1e9) as i64,
                (range.1 * 1e9) as i64,
                (self.phase * 1e6) as i64,
            );
            if self.tex_key != Some(key) || self.texture.is_none() {
                let rgba = render::colorize(&vals, grid.nx, grid.ny, range, self.cmap, [0, 0, 0, 0]);
                let img = egui::ColorImage::from_rgba_unmultiplied([grid.nx, grid.ny], &rgba);
                match &mut self.texture {
                    Some(t) => t.set(img, egui::TextureOptions::LINEAR),
                    None => self.texture = Some(ui.ctx().load_texture("field2d", img, egui::TextureOptions::LINEAR)),
                }
                self.tex_key = Some(key);
            }
            if let Some(tex) = &self.texture {
                let r = Rect::from_min_max(to_screen(V3::xy(fv[0], fv[3])), to_screen(V3::xy(fv[2], fv[1])));
                let p = painter.with_clip_rect(rect);
                p.image(tex.id(), r, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
            }
        }
        let painter = painter.with_clip_rect(rect);

        // geometry overlay
        if let Some(prep) = &self.prep {
            let m = &prep.model;
            let draw_face = |geom: &wbm::geom::FaceGeom, bc: &Bc| {
                for strip in geom.outline() {
                    let pts: Vec<Pos2> = strip.iter().map(|p| to_screen(*p)).collect();
                    match bc_color(bc) {
                        Some((c, w)) => {
                            painter.add(egui::Shape::line(pts, Stroke::new(w, c)));
                        }
                        None => {
                            if self.show_partition {
                                painter.add(egui::Shape::line(pts, Stroke::new(1.0, Color32::from_white_alpha(90))));
                            }
                        }
                    }
                }
            };
            for sd in &m.subdomains {
                for f in &sd.faces {
                    draw_face(&f.geom, &f.bc);
                }
            }
            for ext in m.all_exteriors() {
                for f in &ext.faces {
                    draw_face(&f.geom, &f.bc);
                }
            }
            if let Some(b) = &m.baffle {
                // rigid baffle: thick line with hatching on the solid side(s)
                let y = b.offset;
                let x0 = view[0] - 1.0;
                let x1 = view[2] + 1.0;
                let pa = to_screen(V3::xy(x0, y));
                let pb = to_screen(V3::xy(x1, y));
                // gaps where bounded subdomains or exteriors cross the plane (apertures)
                let mut open: Vec<(f64, f64)> = Vec::new();
                let two_sided = m.all_exteriors().iter().any(|e| e.half == Some(-1.0));
                if two_sided {
                    for sd in &m.subdomains {
                        let mut lo = f64::MAX;
                        let mut hi = f64::MIN;
                        let mut below = false;
                        let mut above = false;
                        for f in &sd.faces {
                            for p in f.geom.sample_points(16) {
                                lo = lo.min(p.x);
                                hi = hi.max(p.x);
                                below |= p.y < y - 1e-9;
                                above |= p.y > y + 1e-9;
                            }
                        }
                        if below && above {
                            open.push((lo, hi));
                        }
                    }
                }
                let mut segs = vec![(x0, x1)];
                for (lo, hi) in open {
                    segs = segs
                        .into_iter()
                        .flat_map(|(a, b)| {
                            let mut v = Vec::new();
                            if lo > a {
                                v.push((a, lo.min(b)));
                            }
                            if hi < b {
                                v.push((hi.max(a), b));
                            }
                            v
                        })
                        .collect();
                }
                for (a, b) in segs {
                    painter.line_segment(
                        [to_screen(V3::xy(a, y)), to_screen(V3::xy(b, y))],
                        Stroke::new(3.0, Color32::from_gray(15)),
                    );
                    if !two_sided {
                        let mut x = a;
                        let step = (view[2] - view[0]) / 60.0;
                        while x < b {
                            let s = to_screen(V3::xy(x, y));
                            painter
                                .line_segment([s, s + Vec2::new(-6.0, 8.0)], Stroke::new(1.0, Color32::from_gray(140)));
                            x += step;
                        }
                    }
                }
                let _ = (pa, pb);
            }
            if self.show_partition
                && let Some(sol) = &self.sol
            {
                // subdomain indices
                for (i, sub) in prep.subs.iter().enumerate() {
                    if i >= m.subdomains.len() {
                        continue;
                    }
                    let pos = to_screen(sub.interior);
                    if rect.contains(pos) {
                        painter.text(
                            pos,
                            Align2::CENTER_CENTER,
                            format!("{i}·{}", sol.sets.get(i).map(|s| s.len()).unwrap_or(0)),
                            FontId::proportional(10.0),
                            Color32::from_white_alpha(140),
                        );
                    }
                }
            }
            if self.show_probes {
                for (i, p) in m.probes.iter().enumerate() {
                    let s = to_screen(V3::from_arr(*p));
                    painter.circle_stroke(s, 5.0, Stroke::new(2.0, Color32::WHITE));
                    painter.circle_stroke(s, 6.5, Stroke::new(1.0, Color32::BLACK));
                    painter.text(
                        s + Vec2::new(8.0, -8.0),
                        Align2::LEFT_BOTTOM,
                        format!("P{i}"),
                        FontId::proportional(12.0),
                        Color32::WHITE,
                    );
                }
                for src in &m.sources {
                    let s = to_screen(V3::from_arr(src.pos));
                    painter.circle_filled(s, 5.0, Color32::from_rgb(255, 220, 40));
                    painter.circle_stroke(s, 5.0, Stroke::new(1.0, Color32::BLACK));
                }
                if let Some(pw) = &m.incident {
                    let d = V3::from_arr(pw.dir).normalized();
                    let o = rect.left_top() + Vec2::new(50.0, 50.0);
                    let v = Vec2::new(d.x as f32, -d.y as f32) * 34.0;
                    painter.circle_filled(o, 30.0, Color32::from_black_alpha(120));
                    painter.arrow(o - v * 0.5, v, Stroke::new(3.0, Color32::from_rgb(255, 220, 40)));
                    painter.text(
                        o + Vec2::new(0.0, 36.0),
                        Align2::CENTER_TOP,
                        "incident",
                        FontId::proportional(11.0),
                        Color32::WHITE,
                    );
                }
            }
            if self.show_errors
                && let Some(be) = &self.bres
            {
                let maxe = be.iter().map(|x| x.2).fold(1e-30, f64::max);
                for (_, p, e) in be {
                    let t = (e / maxe).sqrt();
                    let c = render::Colormap::Turbo.eval(t);
                    painter.circle_filled(to_screen(*p), 2.5 + 3.0 * t as f32, Color32::from_rgb(c[0], c[1], c[2]));
                }
                painter.text(
                    rect.left_bottom() + Vec2::new(8.0, -8.0),
                    Align2::LEFT_BOTTOM,
                    format!("max normalised boundary residual {:.2e}", maxe),
                    FontId::proportional(12.0),
                    Color32::WHITE,
                );
            }
        }

        // intensity arrows
        if self.show_intensity
            && let (Some(FieldData::D2 { grid, .. }), Some(sol)) = (&self.field, &self.sol)
        {
            let step = (grid.nx / 28).max(1);
            let mut arrows = Vec::new();
            let mut imax: f64 = 1e-300;
            for j in (step / 2..grid.ny).step_by(step) {
                for i in (step / 2..grid.nx).step_by(step) {
                    if let Some(fp) = &grid.values[j * grid.nx + i] {
                        let (p, g) = render::component(fp, self.component);
                        let fp2 = wbm::solver::FieldPoint { p, grad: g, ..*fp };
                        let iv = fp2.intensity(sol.rho, sol.omega);
                        imax = imax.max(iv.norm());
                        arrows.push((grid.point(i, j), iv));
                    }
                }
            }
            let len = rect.width() / 28.0;
            for (p, iv) in arrows {
                let s = (iv.norm() / imax).sqrt() as f32;
                let dir = iv.normalized();
                let v = Vec2::new(dir.x as f32, -dir.y as f32) * len * s;
                if s > 0.05 {
                    painter.arrow(to_screen(p) - v * 0.5, v, Stroke::new(1.2, Color32::from_white_alpha(200)));
                }
            }
        }

        // colour bar
        if let Some(range) = range_used {
            draw_colorbar(&painter, rect, range, self.cmap, self.quantity.name());
        }

        // hover readout
        if let (Some(pos), Some(sol)) = (resp.hover_pos(), &self.sol) {
            let w = to_world(pos);
            let txt = match sol.eval(w) {
                Some(fp) => {
                    let (p, _) = render::component(&fp, self.component);
                    format!(
                        "x = {:.3}, y = {:.3} m · subdomain {}\np = {:.3e} {:+.3e}j Pa · |p| = {:.3e} Pa · {:.1} dB",
                        w.x,
                        w.y,
                        fp.sub,
                        p.re,
                        p.im,
                        p.norm(),
                        wbm::solver::spl(p)
                    )
                }
                None => format!("x = {:.3}, y = {:.3} m · (solid)", w.x, w.y),
            };
            painter.text(
                rect.right_bottom() + Vec2::new(-8.0, -8.0),
                Align2::RIGHT_BOTTOM,
                txt,
                FontId::monospace(12.0),
                Color32::WHITE,
            );
        }

        // context menu: add probe
        let click_world = resp.interact_pointer_pos().map(to_world);
        resp.context_menu(|ui| {
            if let Some(w) = click_world
                && ui.button("Add probe here").clicked()
            {
                self.model.probes.push([w.x, w.y, 0.0]);
                self.rebuild_prep();
                ui.close();
            }
            if ui.button("Clear probes").clicked() {
                self.model.probes.clear();
                self.rebuild_prep();
                ui.close();
            }
        });

        if self.sol.is_none() && !self.solving {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                "no solution yet",
                FontId::proportional(18.0),
                Color32::GRAY,
            );
        }
    }
}

pub(crate) fn draw_colorbar(
    painter: &egui::Painter,
    rect: Rect,
    range: (f64, f64),
    cmap: render::Colormap,
    label: &str,
) {
    let h = (rect.height() * 0.45).min(260.0);
    let bar = Rect::from_min_size(rect.right_top() + Vec2::new(-70.0, 30.0), Vec2::new(16.0, h));
    painter.rect_filled(
        bar.expand2(Vec2::new(52.0, 22.0)).translate(Vec2::new(-20.0, 0.0)),
        6.0,
        Color32::from_black_alpha(130),
    );
    let n = 64;
    for i in 0..n {
        let t0 = i as f32 / n as f32;
        let c = cmap.eval(1.0 - (i as f64 + 0.5) / n as f64);
        let r = Rect::from_min_max(
            Pos2::new(bar.left(), bar.top() + t0 * bar.height()),
            Pos2::new(bar.right(), bar.top() + (t0 + 1.0 / n as f32) * bar.height() + 0.5),
        );
        painter.rect_filled(r, 0.0, Color32::from_rgb(c[0], c[1], c[2]));
    }
    let fmt = |v: f64| {
        if v.abs() >= 1e4 || (v.abs() < 1e-2 && v != 0.0) { format!("{v:.2e}") } else { format!("{v:.3}") }
    };
    for (t, v) in [(0.0, range.1), (0.5, 0.5 * (range.0 + range.1)), (1.0, range.0)] {
        let y = bar.top() + t * bar.height();
        painter.text(
            Pos2::new(bar.left() - 4.0, y),
            Align2::RIGHT_CENTER,
            fmt(v),
            FontId::proportional(11.0),
            Color32::WHITE,
        );
    }
    painter.text(
        bar.center_top() + Vec2::new(-20.0, -6.0),
        Align2::CENTER_BOTTOM,
        label,
        FontId::proportional(11.0),
        Color32::WHITE,
    );
}

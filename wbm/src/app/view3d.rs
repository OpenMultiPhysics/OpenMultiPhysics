//! 3D field view: orthographic, software-rendered scene with three orthogonal field
//! slices, coloured boundary surfaces and the subdomain wireframe.

use super::WbmApp;
use super::jobs::FieldData;
use super::view2d::draw_colorbar;
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Sense, Stroke, Vec2};
use wbm::geom::V3;
use wbm::model::Bc;
use wbm::render::{self, Quantity};

struct Proj {
    c: V3,
    scale: f64,
    origin: Pos2,
    yaw: f64,
    pitch: f64,
}

impl Proj {
    /// Screen position and depth (larger = farther).
    fn p(&self, p: V3) -> (Pos2, f64) {
        let d = p - self.c;
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let x1 = d.x * cy - d.y * sy;
        let y1 = d.x * sy + d.y * cy;
        let z1 = d.z;
        let xs = x1;
        let ys = z1 * cp + y1 * sp;
        let depth = y1 * cp - z1 * sp;
        (Pos2::new(self.origin.x + (xs * self.scale) as f32, self.origin.y - (ys * self.scale) as f32), depth)
    }
}

impl WbmApp {
    pub(crate) fn field_tab_3d(&mut self, ui: &mut egui::Ui) {
        self.display_options(ui);
        let mut refresh = false;
        ui.horizontal_wrapped(|ui| {
            let names = ["x", "y", "z"];
            let b = self.bounds3d;
            for a in 0..3 {
                refresh |= ui.checkbox(&mut self.slice_on[a], format!("{}-slice", names[a])).changed();
                let (lo, hi) = (b.min.get(a), b.max.get(a));
                let r = ui.add_enabled(
                    self.slice_on[a],
                    egui::Slider::new(&mut self.slice_pos[a], lo..=hi).fixed_decimals(2),
                );
                if r.drag_stopped() || (r.changed() && !r.dragged()) {
                    refresh = true;
                }
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.show_surfaces, "boundary surfaces");
            if self.show_surfaces {
                ui.checkbox(&mut self.surface_bc, "colour by boundary condition");
            }
            ui.checkbox(&mut self.show_wire, "subdomain wireframe");
            ui.checkbox(&mut self.show_probes, "probes & sources");
            let old = self.res3d;
            ui.add(egui::Slider::new(&mut self.res3d, 30..=200).text("slice resolution"));
            if old != self.res3d {
                refresh = true;
            }
            if ui.button("Reset camera").clicked() {
                self.cam.yaw = -0.6;
                self.cam.pitch = 0.45;
                self.cam.zoom = 1.0;
            }
            if self.field_busy {
                ui.spinner();
            }
        });
        if refresh {
            self.request_field();
        }

        let avail = ui.available_size();
        let (resp, painter) = ui.allocate_painter(avail, Sense::click_and_drag());
        let rect = resp.rect;
        painter.rect_filled(rect, 0.0, if self.dark { Color32::from_gray(28) } else { Color32::from_gray(235) });
        if resp.dragged() {
            let d = resp.drag_delta();
            self.cam.yaw -= d.x as f64 * 0.01;
            self.cam.pitch = (self.cam.pitch + d.y as f64 * 0.01).clamp(-1.55, 1.55);
        }
        if resp.hovered() {
            let s = ui.ctx().input(|i| i.smooth_scroll_delta.y);
            if s.abs() > 0.0 {
                self.cam.zoom = (self.cam.zoom * (s as f64 * 0.002).exp()).clamp(0.2, 20.0);
            }
        }
        if resp.double_clicked() {
            self.cam.zoom = 1.0;
        }
        let bb = self.bounds3d;
        let diag = bb.size().norm().max(1e-9);
        let proj = Proj {
            c: bb.center(),
            scale: (rect.width().min(rect.height()) as f64) / diag * 0.95 * self.cam.zoom,
            origin: rect.center(),
            yaw: self.cam.yaw,
            pitch: self.cam.pitch,
        };
        let painter = painter.with_clip_rect(rect);

        // bounding box
        let corners: Vec<V3> = (0..8)
            .map(|i| {
                V3::new(
                    if i & 1 == 0 { bb.min.x } else { bb.max.x },
                    if i & 2 == 0 { bb.min.y } else { bb.max.y },
                    if i & 4 == 0 { bb.min.z } else { bb.max.z },
                )
            })
            .collect();
        for (a, b) in [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)] {
            painter
                .line_segment([proj.p(corners[a]).0, proj.p(corners[b]).0], Stroke::new(1.0, Color32::from_gray(90)));
        }

        // collect coloured polygons
        let mut range_used = None;
        if let (Some(FieldData::D3 { slices, surface }), Some(sol)) = (&self.field, &self.sol) {
            let mut all_vals: Vec<f64> = Vec::new();
            let mut slice_vals: Vec<Vec<f64>> = Vec::new();
            for (_, _, g) in slices {
                let v = g.scalars(self.component, self.quantity, self.phase, sol.rho, sol.omega);
                all_vals.extend(v.iter().copied());
                slice_vals.push(v);
            }
            let surf_vals: Vec<f64> = if self.show_surfaces {
                surface
                    .iter()
                    .map(|t| {
                        t.fp.as_ref()
                            .map(|f| render::scalar(f, self.component, self.quantity, self.phase, sol.rho, sol.omega))
                            .unwrap_or(f64::NAN)
                    })
                    .collect()
            } else {
                vec![]
            };
            all_vals.extend(surf_vals.iter().copied());
            let range = if self.auto_range {
                let r = if self.quantity == Quantity::Real && self.animate {
                    let mut m: f64 = 1e-30;
                    for (_, _, g) in slices {
                        for f in g.values.iter().flatten() {
                            m = m.max(render::component(f, self.component).0.norm());
                        }
                    }
                    (-m, m)
                } else {
                    render::auto_range(&all_vals, self.quantity)
                };
                self.range = r;
                r
            } else {
                self.range
            };
            range_used = Some(range);
            let color = |v: f64| -> Color32 {
                let c = self.cmap.eval((v - range.0) / (range.1 - range.0).max(1e-300));
                Color32::from_rgb(c[0], c[1], c[2])
            };
            // (depth, polygon screen points, colour)
            let mut polys: Vec<(f64, Vec<Pos2>, Color32)> = Vec::new();
            for ((_, _, g), vals) in slices.iter().zip(&slice_vals) {
                for j in 0..g.ny {
                    for i in 0..g.nx {
                        let v = vals[j * g.nx + i];
                        if !v.is_finite() {
                            continue;
                        }
                        let p0 = g.origin + g.u * (i as f64 / g.nx as f64) + g.v * (j as f64 / g.ny as f64);
                        let du = g.u / g.nx as f64;
                        let dv = g.v / g.ny as f64;
                        let pts = [p0, p0 + du, p0 + du + dv, p0 + dv];
                        let pr: Vec<(Pos2, f64)> = pts.iter().map(|p| proj.p(*p)).collect();
                        let depth = pr.iter().map(|x| x.1).sum::<f64>() / 4.0;
                        polys.push((depth, pr.iter().map(|x| x.0).collect(), color(v)));
                    }
                }
            }
            if self.show_surfaces {
                for (t, v) in surface.iter().zip(&surf_vals) {
                    let pr: Vec<(Pos2, f64)> = t.p.iter().map(|p| proj.p(*p)).collect();
                    // headlight shading from the facet orientation on screen
                    let (a, b, c) = (pr[0].0, pr[1].0, pr[2].0);
                    let area = ((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)).abs() as f64;
                    let n3 = (t.p[1] - t.p[0]).cross(t.p[2] - t.p[0]).norm().max(1e-300) * proj.scale * proj.scale;
                    let shade = (0.55 + 0.45 * (area / n3).clamp(0.0, 1.0)) as f32;
                    let depth = pr.iter().map(|x| x.1).sum::<f64>() / 3.0;
                    let c = if self.surface_bc {
                        match crate::app::view2d::bc_color(&t.bc) {
                            Some((c, _)) if t.bc != wbm::model::Bc::Rigid => c,
                            _ => Color32::from_gray(150),
                        }
                    } else if v.is_finite() {
                        color(*v)
                    } else {
                        Color32::GRAY
                    };
                    let c = Color32::from_rgb(
                        (c.r() as f32 * shade) as u8,
                        (c.g() as f32 * shade) as u8,
                        (c.b() as f32 * shade) as u8,
                    );
                    polys.push((depth, pr.iter().map(|x| x.0).collect(), c));
                }
            }
            polys.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            let mut mesh = egui::Mesh::default();
            for (_, pts, c) in &polys {
                let base = mesh.vertices.len() as u32;
                for p in pts {
                    mesh.colored_vertex(*p, *c);
                }
                for k in 1..pts.len() as u32 - 1 {
                    mesh.add_triangle(base, base + k, base + k + 1);
                }
            }
            painter.add(egui::Shape::mesh(mesh));
        }

        // wireframe of subdomain faces / boundaries
        if let Some(prep) = &self.prep {
            let m = &prep.model;
            for sd in &m.subdomains {
                for f in &sd.faces {
                    let (col, w) = match crate::app::view2d::bc_color(&f.bc) {
                        Some((c, _)) if f.bc != Bc::Rigid => (c, 2.0),
                        _ if f.bc == Bc::Interface => {
                            if !self.show_wire {
                                continue;
                            }
                            (Color32::from_white_alpha(50), 1.0)
                        }
                        _ => (Color32::from_white_alpha(150), 1.2),
                    };
                    for strip in f.geom.outline() {
                        let pts: Vec<Pos2> = strip.iter().map(|p| proj.p(*p).0).collect();
                        painter.add(egui::Shape::line(pts, Stroke::new(w, col)));
                    }
                }
            }
            for ext in m.all_exteriors() {
                if self.show_wire {
                    let c = V3::from_arr(ext.center);
                    for k in 0..3 {
                        let pts: Vec<Pos2> = (0..=72)
                            .map(|i| {
                                let t = 2.0 * std::f64::consts::PI * i as f64 / 72.0;
                                let (a, b) = (t.cos() * ext.radius, t.sin() * ext.radius);
                                proj.p(c + match k {
                                    0 => V3::new(a, b, 0.0),
                                    1 => V3::new(a, 0.0, b),
                                    _ => V3::new(0.0, a, b),
                                })
                                .0
                            })
                            .collect();
                        painter.add(egui::Shape::line(pts, Stroke::new(1.0, Color32::from_white_alpha(60))));
                    }
                }
            }
            if self.show_probes {
                for (i, p) in m.probes.iter().enumerate() {
                    let s = proj.p(V3::from_arr(*p)).0;
                    painter.circle_stroke(s, 5.0, Stroke::new(2.0, Color32::WHITE));
                    painter.text(
                        s + Vec2::new(7.0, -7.0),
                        Align2::LEFT_BOTTOM,
                        format!("P{i}"),
                        FontId::proportional(12.0),
                        Color32::WHITE,
                    );
                }
                for src in &m.sources {
                    let s = proj.p(V3::from_arr(src.pos)).0;
                    painter.circle_filled(s, 5.0, Color32::from_rgb(255, 220, 40));
                    painter.circle_stroke(s, 5.0, Stroke::new(1.0, Color32::BLACK));
                }
                if let Some(pw) = &m.incident {
                    let d = V3::from_arr(pw.dir).normalized();
                    let start = bb.center() - d * (0.6 * diag);
                    let (a, _) = proj.p(start);
                    let (b, _) = proj.p(start + d * (0.2 * diag));
                    painter.arrow(a, b - a, Stroke::new(3.0, Color32::from_rgb(255, 220, 40)));
                }
            }
        }

        // axes triad
        let o = rect.left_bottom() + Vec2::new(45.0, -45.0);
        let tri = Proj { c: V3::ZERO, scale: 30.0, origin: o, yaw: self.cam.yaw, pitch: self.cam.pitch };
        for (v, name, col) in [
            (V3::new(1.0, 0.0, 0.0), "x", Color32::from_rgb(230, 80, 80)),
            (V3::new(0.0, 1.0, 0.0), "y", Color32::from_rgb(80, 200, 80)),
            (V3::new(0.0, 0.0, 1.0), "z", Color32::from_rgb(90, 140, 255)),
        ] {
            let e = tri.p(v).0;
            painter.line_segment([o, e], Stroke::new(2.0, col));
            painter.text(e, Align2::CENTER_CENTER, name, FontId::proportional(12.0), col);
        }
        if let Some(r) = range_used {
            draw_colorbar(&painter, rect, r, self.cmap, self.quantity.name());
        }
        painter.text(
            rect.right_bottom() + Vec2::new(-8.0, -8.0),
            Align2::RIGHT_BOTTOM,
            "drag: rotate · scroll: zoom · double-click: reset zoom",
            FontId::proportional(11.0),
            Color32::from_white_alpha(140),
        );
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

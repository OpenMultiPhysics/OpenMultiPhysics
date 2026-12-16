//! Results plots: time/sweep traces, FFT, cursors, 2D contour maps, and frequency spectra.

use super::state::*;
use crate::app::icons::views;
use crate::app::viewkit::{self, Hover, Orders, UnitSel};
use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Stroke, StrokeKind, Vec2};
use egui_plot::LineStyle;
use omp::model::{CaseParam, StudyKind};
use omp::run::CaseResult;

impl ResultsView {
    pub(super) fn plots(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let dark = ui.visuals().dark_mode;
        let Some(r0) = results
            .iter()
            .enumerate()
            .filter(|(ci, _)| self.case_on[*ci])
            .map(|(_, r)| r)
            .find(|r| !r.channels.is_empty())
            .or_else(|| results.iter().enumerate().find(|(ci, _)| self.case_on[*ci]).map(|(_, r)| r))
        else {
            viewkit::empty_state(
                ui,
                views::PLOT,
                "No case enabled",
                "Enable at least one case in the Cases list on the left.",
            );
            return;
        };
        crate::app::robotics_viz::plot_preset_bar(ui, r0, &mut self.selected);
        if self.selected.is_empty() {
            viewkit::empty_state(
                ui,
                views::PLOT,
                "No quantities selected",
                "Tick a quantity type (position, velocity, force, …) or individual channels in the tree on the left.",
            );
            return;
        }
        let static_x = r0.kind == StudyKind::Static;
        let allow_xy = !self.fft && !static_x;
        if !allow_xy {
            self.xy_mode = false;
        }
        let ctx = ui.ctx().clone();

        // Collect all channels available for X-vs-Y selector
        let mut all_x_ch: Vec<(String, String, String)> = vec![];
        for (ci, r) in results.iter().enumerate() {
            if !self.case_on[ci] {
                continue;
            }
            for ch in &r.channels {
                if !all_x_ch.iter().any(|x| x.0 == ch.comp && x.1 == ch.name) {
                    all_x_ch.push((ch.comp.clone(), ch.name.clone(), ch.unit.clone()));
                }
            }
        }
        all_x_ch.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        if self.xy_mode {
            let valid = self.xy_x_chan.as_ref().is_some_and(|(c, n)| all_x_ch.iter().any(|x| &x.0 == c && &x.1 == n));
            if !valid {
                self.xy_x_chan =
                    self.selected.first().cloned().or_else(|| all_x_ch.first().map(|x| (x.0.clone(), x.1.clone())));
            }
        }

        // Compact plot controls bar: X-vs-Y, Split Subplots, Log Y, Dual A/B Cursors
        ui.horizontal_wrapped(|ui| {
            if allow_xy {
                ui.selectable_value(&mut self.xy_mode, false, "Y vs Time");
                ui.selectable_value(&mut self.xy_mode, true, "X vs Y")
                    .on_hover_text("Plot selected channels against another channel instead of time (phase portraits, hysteresis, torque-speed)");
                if self.xy_mode {
                    let cur_lbl = self
                        .xy_x_chan
                        .as_ref()
                        .map(|(c, n)| format!("{c}: {n}"))
                        .unwrap_or_else(|| "Select X channel".into());
                    egui::ComboBox::from_id_salt("plot_xy_xchan")
                        .selected_text(cur_lbl)
                        .width(170.0)
                        .show_ui(ui, |ui| {
                            for (c, n, u) in &all_x_ch {
                                let sel = self.xy_x_chan.as_ref().is_some_and(|(sc, sn)| sc == c && sn == n);
                                let lbl = if u.is_empty() { format!("{c}: {n}") } else { format!("{c}: {n} [{u}]") };
                                if ui.selectable_label(sel, lbl).clicked() {
                                    self.xy_x_chan = Some((c.clone(), n.clone()));
                                }
                            }
                        });
                }
                ui.separator();
            }
            ui.checkbox(&mut self.split_subplots, "Split Subplots")
                .on_hover_text("Draw each selected channel in its own subplot instead of grouping by unit");
            ui.checkbox(&mut self.log_y, "Log Y")
                .on_hover_text("Logarithmic vertical axis (plots positive values on a base-10 log scale)");
            if !self.xy_mode {
                ui.checkbox(&mut self.cursors_on, "Cursors A/B")
                    .on_hover_text("Interactive dual vertical cursors (drag A/B lines on the plot to measure Δx and Δy)");
                if self.cursors_on && ui.small_button("Reset A/B").clicked() {
                    self.cursor_a = None;
                    self.cursor_b = None;
                }
            }
            if static_x && arc_load_factor(r0).is_some() {
                ui.separator();
                ui.checkbox(&mut self.arc_lambda_x, "X Axis: Load Factor λ")
                    .on_hover_text("Arc-length (Riks) study: plot against load factor λ or path point");
            }
        });

        // Build subplot groups: either by unique unit, or one subplot per selected channel
        enum PlotGroup {
            ByUnit(String),
            SingleChannel(String, String, String),
        }
        let mut groups: Vec<PlotGroup> = vec![];
        if self.split_subplots {
            for (c, n) in &self.selected {
                let unit = results.iter().enumerate().filter(|(ci, _)| self.case_on[*ci]).find_map(|(_, r)| {
                    r.channels.iter().find(|ch| &ch.comp == c && &ch.name == n).map(|ch| ch.unit.clone())
                });
                if let Some(u) = unit {
                    groups.push(PlotGroup::SingleChannel(c.clone(), n.clone(), u));
                }
            }
        } else {
            let mut units: Vec<String> = vec![];
            for (c, n) in &self.selected {
                for (ci, r) in results.iter().enumerate() {
                    if !self.case_on[ci] {
                        continue;
                    }
                    if let Some(ch) = r.channels.iter().find(|ch| &ch.comp == c && &ch.name == n)
                        && !units.contains(&ch.unit)
                    {
                        units.push(ch.unit.clone());
                    }
                }
            }
            for u in units {
                groups.push(PlotGroup::ByUnit(u));
            }
        }
        if groups.is_empty() {
            return;
        }

        let h = ((ui.available_height() - 10.0 * groups.len() as f32) / groups.len().max(1) as f32).clamp(150.0, 520.0);
        let reset = std::mem::take(&mut self.reset_plots);
        let ncases = results.iter().enumerate().filter(|(i, _)| self.case_on[*i]).count();
        let cursor = self.cursor_time(results);
        let arc_x = static_x && self.arc_lambda_x && arc_load_factor(r0).is_some();

        let (xn, xnative, xname): (String, String, String) = if self.xy_mode {
            if let Some((xc, xn_ch)) = &self.xy_x_chan {
                let xu = all_x_ch.iter().find(|x| &x.0 == xc && &x.1 == xn_ch).map(|x| x.2.clone()).unwrap_or_default();
                (xn_ch.clone(), xu, format!("{xc}: {xn_ch}"))
            } else {
                ("x".into(), String::new(), "x".into())
            }
        } else if arc_x {
            ("λ".into(), String::new(), "load factor λ".into())
        } else if static_x && arc_load_factor(r0).is_some() {
            ("point".into(), String::new(), "path point (converged point of the arc-length path)".into())
        } else if static_x {
            ("step".into(), String::new(), "load step (0 = initial, 1 = equilibrium)".into())
        } else if self.fft {
            ("f".into(), "Hz".into(), "frequency".into())
        } else {
            ("t".into(), "s".into(), "time".into())
        };
        let xs = if xnative.is_empty() { UnitSel::none("") } else { UnitSel::get(&ctx, &xnative) };
        let ord = if self.fft && !static_x && !self.xy_mode { Orders::get(&ctx) } else { Orders::default() };
        let xs = ord.x_sel(&xs);
        let (xname_eff, xnative_eff) = if ord.on_axis() { ("order", "") } else { (xname.as_str(), xnative.as_str()) };

        let selected_list: Vec<(String, String)> = self.selected.iter().cloned().collect();
        let log_y = self.log_y;
        let xy_mode = self.xy_mode;
        let xy_x_chan = self.xy_x_chan.clone();
        let cursors_on = self.cursors_on && !xy_mode;

        let mut cursor_traces: Vec<(String, Color32, String, Vec<[f64; 2]>)> = vec![];
        let mut x_bounds_all: Option<(f64, f64)> = None;

        egui::ScrollArea::vertical().id_salt("plots_main_scroll").show(ui, |ui| {
            for (gi, grp) in groups.iter().enumerate() {
                let (unit, title_opt): (&str, Option<String>) = match grp {
                    PlotGroup::ByUnit(u) => (u.as_str(), None),
                    PlotGroup::SingleChannel(c, n, u) => (u.as_str(), Some(format!("{c}: {n}"))),
                };
                if let Some(t) = &title_opt {
                    ui.label(RichText::new(t).strong());
                }
                let ys = UnitSel::get(&ctx, unit);
                let mut plot = viewkit::plot((
                    "plot",
                    gi,
                    unit,
                    self.fft,
                    xy_mode,
                    log_y,
                    self.split_subplots,
                    &xs.shown,
                    &ys.shown,
                    if ord.on_axis() { ord.f0.to_bits() } else { 0 },
                ))
                .height(h);
                if !xy_mode {
                    plot = plot.link_axis(egui::Id::unique(("time", self.fft, &xs.shown)), [true, false]);
                }
                if log_y {
                    plot = plot.y_axis_formatter(|m, _| {
                        let v = 10f64.powf(m.value);
                        if v.is_finite() { viewkit::fmt2(v) } else { String::new() }
                    });
                }
                if reset {
                    plot = plot.reset();
                }

                // Precompute traces outside plot closure so cached_fft can borrow &mut self cleanly
                let mut prepared: Vec<(String, Color32, LineStyle, Vec<[f64; 2]>)> = vec![];
                let mut si = 0usize;
                for (c, n) in &selected_list {
                    if let PlotGroup::SingleChannel(sc, sn, _) = grp
                        && (sc != c || sn != n)
                    {
                        continue;
                    }
                    let mut any = false;
                    for (ci, r) in results.iter().enumerate() {
                        if !self.case_on[ci] {
                            continue;
                        }
                        let Some(k) = r.channels.iter().position(|ch| &ch.comp == c && &ch.name == n) else { continue };
                        if r.channels[k].unit != unit {
                            continue;
                        }
                        any = true;
                        let raw_pts: Vec<[f64; 2]> = if xy_mode {
                            if let Some((xc, xn_ch)) = &xy_x_chan
                                && let Some(xk) = r.channels.iter().position(|ch| &ch.comp == xc && &ch.name == xn_ch)
                            {
                                let xvals = r.channel_cow(xk);
                                let yvals = r.channel_cow(k);
                                ys.xy(
                                    &xs,
                                    xvals
                                        .iter()
                                        .zip(yvals.iter())
                                        .filter(|(x, y)| x.is_finite() && y.is_finite())
                                        .map(|(x, y)| (*x, *y)),
                                )
                            } else {
                                vec![]
                            }
                        } else if let Some(l) = if arc_x { arc_load_factor(r) } else { None } {
                            let yvals = r.channel_cow(k);
                            ys.xy(
                                &xs,
                                l.iter()
                                    .zip(yvals.iter())
                                    .filter(|(x, y)| x.is_finite() && y.is_finite())
                                    .map(|(x, y)| (*x, *y)),
                            )
                        } else if self.fft {
                            let t = r.time_cow();
                            let y = r.channel_cow(k);
                            let spec = self.cached_fft(ci, k, r.store_key(), &t, &y);
                            ys.xy(&xs, spec.into_iter().map(|p| (p[0], p[1])))
                        } else {
                            let t = r.time_cow();
                            let y = r.channel_cow(k);
                            ys.xy(&xs, t.iter().zip(y.iter()).filter(|(_, y)| y.is_finite()).map(|(t, y)| (*t, *y)))
                        };
                        for p in &raw_pts {
                            if p[0].is_finite() {
                                x_bounds_all = Some(match x_bounds_all {
                                    Some((lo, hi)) => (lo.min(p[0]), hi.max(p[0])),
                                    None => (p[0], p[0]),
                                });
                            }
                        }
                        let plot_pts: Vec<[f64; 2]> = if log_y {
                            raw_pts
                                .iter()
                                .filter(|p| p[0].is_finite() && p[1].is_finite() && p[1] > 0.0)
                                .map(|p| [p[0], p[1].log10()])
                                .collect()
                        } else {
                            raw_pts.clone()
                        };
                        let label =
                            if ncases > 1 { format!("{c}: {n} — {}", r.case_name) } else { format!("{c}: {n}") };
                        let (col, style) = if ncases > 1 {
                            (
                                viewkit::pal_for(ci, dark),
                                match si % 3 {
                                    0 => LineStyle::Solid,
                                    1 => LineStyle::dashed_dense(),
                                    _ => LineStyle::dotted_dense(),
                                },
                            )
                        } else {
                            (viewkit::pal_for(si, dark), LineStyle::Solid)
                        };
                        if cursors_on {
                            cursor_traces.push((label.clone(), col, ys.shown.clone(), raw_pts));
                        }
                        prepared.push((label, col, style, plot_pts));
                    }
                    if any {
                        si += 1;
                    }
                }

                let resp = viewkit::with_legend(ui, plot).show(ui, |pu| {
                    let group_id = (!xy_mode).then(|| egui::Id::unique(("time_cursor", self.fft, &xs.shown)));
                    let mut hv = Hover::begin(pu, group_id);
                    for (label, col, style, pts) in prepared {
                        hv.line(pu, label, col, 2.0, style, &ys.shown, pts);
                    }
                    hv
                });

                if let Some(t) = cursor
                    && self.tab == RTab::Plots
                    && self.frame > 0
                    && !self.fft
                    && !static_x
                    && !xy_mode
                {
                    viewkit::now_line_themed(ui, &resp.transform, xs.v(t));
                }
                viewkit::order_lines(ui, &resp.transform, &ord, &xs);

                // Dual A/B cursor interaction & painting
                if cursors_on {
                    if let Some((xlo, xhi)) = x_bounds_all
                        && xhi > xlo
                    {
                        if self.cursor_a.is_none() {
                            self.cursor_a = Some(xlo + 0.25 * (xhi - xlo));
                        }
                        if self.cursor_b.is_none() {
                            self.cursor_b = Some(xlo + 0.75 * (xhi - xlo));
                        }
                    }
                    let frame = *resp.transform.frame();
                    let ptr_pos = ui.input(|i| i.pointer.interact_pos());
                    let ptr_down = ui.input(|i| i.pointer.primary_down());
                    let ptr_pressed = ui.input(|i| i.pointer.primary_pressed());
                    if !ptr_down {
                        self.cursor_drag = None;
                    }
                    if let Some(pos) = ptr_pos
                        && frame.contains(pos)
                    {
                        let xa_px = self.cursor_a.map(|x| resp.transform.position_from_point_x(x));
                        let xb_px = self.cursor_b.map(|x| resp.transform.position_from_point_x(x));
                        if ptr_pressed {
                            let da = xa_px.map(|px| (pos.x - px).abs()).unwrap_or(f32::INFINITY);
                            let db = xb_px.map(|px| (pos.x - px).abs()).unwrap_or(f32::INFINITY);
                            if da <= 10.0 && da <= db {
                                self.cursor_drag = Some(0);
                            } else if db <= 10.0 {
                                self.cursor_drag = Some(1);
                            }
                        }
                        if let Some(which) = self.cursor_drag {
                            let x_val = resp.transform.value_from_position(pos).x;
                            if x_val.is_finite() {
                                if which == 0 {
                                    self.cursor_a = Some(x_val);
                                } else {
                                    self.cursor_b = Some(x_val);
                                }
                            }
                        }
                    }
                    let painter = ui.painter_at(frame);
                    for (tag, x_opt, col) in [
                        ("A", self.cursor_a, crate::app::theme::accent(dark)),
                        ("B", self.cursor_b, crate::app::theme::warn(dark)),
                    ] {
                        if let Some(x) = x_opt {
                            let px = resp.transform.position_from_point_x(x);
                            if px.is_finite() && px >= frame.left() && px <= frame.right() {
                                painter.line_segment(
                                    [Pos2::new(px, frame.top()), Pos2::new(px, frame.bottom())],
                                    Stroke::new(1.5, col),
                                );
                                let badge = Rect::from_min_size(
                                    Pos2::new(
                                        (px - 8.0).clamp(frame.left() + 2.0, frame.right() - 18.0),
                                        frame.top() + 3.0,
                                    ),
                                    Vec2::new(16.0, 15.0),
                                );
                                painter.rect_filled(badge, CornerRadius::same(3), col);
                                painter.text(
                                    badge.center(),
                                    Align2::CENTER_CENTER,
                                    tag,
                                    FontId::proportional(crate::app::theme::FONT_MIN),
                                    crate::app::theme::on_solid(col),
                                );
                            }
                        }
                    }
                }

                let x_lbl = if ord.on_axis() { "order" } else { xn.as_str() };
                let x_u_lbl = if ord.on_axis() { "" } else { xs.shown.as_str() };
                if log_y {
                    resp.inner.paint_with(ui, &resp.transform, x_lbl, x_u_lbl, &|x| x, &|y| 10f64.powf(y));
                } else {
                    resp.inner.paint(ui, &resp.transform, x_lbl, x_u_lbl);
                }
                let y_chip_lbl = if log_y { "log₁₀" } else { "" };
                viewkit::axis_chips(
                    ui,
                    &resp.response,
                    &resp.transform,
                    Some((xname_eff, xnative_eff)),
                    Some((y_chip_lbl, unit)),
                );
                ui.add_space(8.0);
            }

            // Dual A/B cursor readout table
            if cursors_on && let (Some(xa), Some(xb)) = (self.cursor_a, self.cursor_b) {
                let dx = xb - xa;
                let x_unit_str = if ord.on_axis() { "" } else { xs.shown.as_str() };
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Cursors A/B").strong());
                    let mut a_val = xa;
                    if crate::app::numfield::bounded_drag(ui, &mut a_val, f64::NEG_INFINITY, f64::INFINITY, |dv| {
                        dv.speed((dx.abs() * 0.005).max(1e-6)).prefix("A = ").custom_formatter(|v, _| viewkit::fmt2(v))
                    })
                    .changed()
                    {
                        self.cursor_a = Some(a_val);
                    }
                    let mut b_val = xb;
                    if crate::app::numfield::bounded_drag(ui, &mut b_val, f64::NEG_INFINITY, f64::INFINITY, |dv| {
                        dv.speed((dx.abs() * 0.005).max(1e-6)).prefix("B = ").custom_formatter(|v, _| viewkit::fmt2(v))
                    })
                    .changed()
                    {
                        self.cursor_b = Some(b_val);
                    }
                    ui.label(RichText::new(format!("Δx = {}", viewkit::fmt_unit(dx, x_unit_str))).strong());
                    if dx.abs() > 1e-15 && x_unit_str == "s" {
                        ui.label(RichText::new(format!("1/|Δx| = {} Hz", viewkit::fmt2(1.0 / dx.abs()))).weak());
                    }
                });
                let interp = |pts: &[[f64; 2]], x: f64| -> Option<f64> {
                    if pts.is_empty() {
                        return None;
                    }
                    let idx = pts.partition_point(|p| p[0] < x);
                    if idx == 0 {
                        Some(pts[0][1])
                    } else if idx >= pts.len() {
                        Some(pts[pts.len() - 1][1])
                    } else {
                        let p0 = pts[idx - 1];
                        let p1 = pts[idx];
                        let span = p1[0] - p0[0];
                        let t = if span.abs() > 1e-30 { ((x - p0[0]) / span).clamp(0.0, 1.0) } else { 0.0 };
                        Some(p0[1] + t * (p1[1] - p0[1]))
                    }
                };
                egui::Grid::new("plots_ab_cursors").striped(true).spacing([12.0, 3.0]).show(ui, |ui| {
                    ui.label(RichText::new("Trace").strong());
                    ui.label(RichText::new("y(A)").strong());
                    ui.label(RichText::new("y(B)").strong());
                    ui.label(RichText::new("Δy = y(B) − y(A)").strong());
                    ui.end_row();
                    for (lbl, col, u, pts) in &cursor_traces {
                        let ya = interp(pts, xa);
                        let yb = interp(pts, xb);
                        ui.label(RichText::new(lbl).color(crate::app::theme::adapt_text_for_theme(*col, dark)));
                        ui.label(ya.map(|v| viewkit::fmt_unit(v, u)).unwrap_or_else(|| "–".into()));
                        ui.label(yb.map(|v| viewkit::fmt_unit(v, u)).unwrap_or_else(|| "–".into()));
                        ui.label(match (ya, yb) {
                            (Some(a), Some(b)) => viewkit::fmt_unit(b - a, u),
                            _ => "–".into(),
                        });
                        ui.end_row();
                    }
                });
                ui.add_space(8.0);
            }

            if self.ee_on && !static_x && !self.fft {
                let mut rows = vec![];
                for (n, (c, name)) in selected_list.iter().enumerate() {
                    for (ci, r) in results.iter().enumerate().filter(|(ci, _)| self.case_on[*ci]) {
                        let Some(k) = r.channels.iter().position(|ch| &ch.comp == c && &ch.name == name) else {
                            continue;
                        };
                        let sk = r.store_key();
                        let st = self.ee.get(
                            &format!("{ci}:{k}:{}:{}:{}", sk.store_id(), sk.generation(), r.sample_count()),
                            || {
                                let t = r.time_cow();
                                let y = r.channel_cow(k);
                                viewkit::ee_stats(&t, &y, None)
                            },
                        );
                        let label = if ncases > 1 {
                            format!("{c}: {name} — {}", r.case_name)
                        } else {
                            format!("{c}: {name}")
                        };
                        rows.push(viewkit::EeRow {
                            label,
                            unit: r.channels[k].unit.clone(),
                            color: viewkit::pal_for(n, dark),
                            st,
                        });
                    }
                }
                ui.label(RichText::new("Read-outs of the selected channels").strong());
                viewkit::ee_table(ui, "plots_ee", &rows, 300.0);
            }
        });
    }

    /// DOE grids, marching-squares iso-contours with inline labels, case markers, axis ticks,
    /// vertical colorbar legend, and interactive hover readout.
    pub(super) fn contour_plot(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        if self.case_params.len() < 2 || results.len() < 2 {
            ui.label(
                RichText::new("2D Contour Map requires at least 2 simulated cases and 2 numeric case parameters.")
                    .weak(),
            );
            return;
        }
        let n_params = self.case_params.len();
        self.contour.x_param = self.contour.x_param.min(n_params - 1);
        self.contour.y_param = self.contour.y_param.min(n_params - 1);
        if self.contour.x_param == self.contour.y_param {
            self.contour.y_param = (self.contour.x_param + 1) % n_params;
        }

        let z_opts = self.contour_z_options(results);
        self.ensure_contour_z(&z_opts);

        let param_label = |p: &CaseParam| -> String {
            if p.unit.trim().is_empty() || p.unit.trim() == "-" {
                p.name.clone()
            } else {
                format!("{} [{}]", p.name, p.unit)
            }
        };

        // Controls toolbar for X, Y, Z, Stat, Colormap, Contour levels, and overlays
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("X:").strong());
            let x_lbl = param_label(&self.case_params[self.contour.x_param]);
            let mut new_x = self.contour.x_param;
            egui::ComboBox::from_id_salt("contour_x_param").selected_text(x_lbl).width(126.0).show_ui(ui, |ui| {
                for (i, p) in self.case_params.iter().enumerate() {
                    ui.selectable_value(&mut new_x, i, param_label(p));
                }
            });
            if new_x != self.contour.x_param {
                if new_x == self.contour.y_param {
                    self.contour.y_param = self.contour.x_param;
                }
                self.contour.x_param = new_x;
            }

            ui.label(RichText::new("Y:").strong());
            let y_lbl = param_label(&self.case_params[self.contour.y_param]);
            let mut new_y = self.contour.y_param;
            egui::ComboBox::from_id_salt("contour_y_param").selected_text(y_lbl).width(126.0).show_ui(ui, |ui| {
                for (i, p) in self.case_params.iter().enumerate() {
                    ui.selectable_value(&mut new_y, i, param_label(p));
                }
            });
            if new_y != self.contour.y_param {
                if new_y == self.contour.x_param {
                    self.contour.x_param = self.contour.y_param;
                }
                self.contour.y_param = new_y;
            }

            ui.label(RichText::new("Z:").strong());
            let cur_z_lbl = self
                .contour
                .z_sel
                .as_ref()
                .and_then(|cur| z_opts.iter().find(|(z, _, _)| z == cur).map(|(z, u, _)| z.label(u)))
                .unwrap_or_else(|| "Select quantity".into());
            egui::ComboBox::from_id_salt("contour_z_sel").selected_text(cur_z_lbl).width(190.0).show_ui(ui, |ui| {
                viewkit::search_box(
                    ui,
                    ui.make_persistent_id("contour_z_combo_search"),
                    &mut self.contour.z_search,
                    "Filter…",
                    None,
                );
                let fq = self.contour.z_search.clone();
                for (z, u, _) in &z_opts {
                    if !fq.trim().is_empty() && !matches_filter(&fq, &[z.comp(), z.name(), u]) {
                        continue;
                    }
                    let sel = self.contour.z_sel.as_ref() == Some(z);
                    if ui.selectable_label(sel, z.label(u)).clicked() {
                        self.contour.z_sel = Some(z.clone());
                    }
                }
            });

            let is_metric = self.contour.z_sel.as_ref().is_some_and(ContourZ::is_metric);
            if is_metric {
                ui.label(RichText::new("Scalar metric").small().weak());
            } else {
                egui::ComboBox::from_id_salt("contour_stat")
                    .selected_text(self.contour.stat.name())
                    .width(68.0)
                    .show_ui(ui, |ui| {
                        for st in ContourStat::ALL {
                            ui.selectable_value(&mut self.contour.stat, st, st.name());
                        }
                    });
            }

            egui::ComboBox::from_id_salt("contour_cmap").selected_text(self.contour.cmap.name()).width(88.0).show_ui(
                ui,
                |ui| {
                    for c in wbm::render::Colormap::ALL {
                        ui.selectable_value(&mut self.contour.cmap, c, c.name());
                    }
                },
            );

            crate::app::numfield::bounded_drag(ui, &mut self.contour.n_levels, 3.0, 12.0, |dv| {
                dv.speed(0.1).prefix("levels ")
            })
            .on_hover_text("Number of evenly spaced iso-contour levels");
            ui.checkbox(&mut self.contour.show_markers, "Cases")
                .on_hover_text("Show simulated operating-point markers (click a marker to select that case)");
            ui.checkbox(&mut self.contour.show_labels, "Labels").on_hover_text("Show inline iso-contour level values");
            if (self.contour.zoom - 1.0).abs() > 1e-3
                || self.contour.pan[0].abs() > 1e-4
                || self.contour.pan[1].abs() > 1e-4
            {
                if ui.small_button("Fit").on_hover_text("Reset pan and zoom (or double-click map)").clicked() {
                    self.contour.pan = [0.0, 0.0];
                    self.contour.zoom = 1.0;
                }
            }
        });
        ui.separator();

        let Some(z_sel) = self.contour.z_sel.clone() else {
            ui.label(RichText::new("No finite channel or metric is available for the enabled cases.").weak());
            return;
        };
        let z_native_unit = z_opts.iter().find(|(z, _, _)| z == &z_sel).map(|(_, u, _)| u.as_str()).unwrap_or("");
        let z_usel = UnitSel::get(ui.ctx(), z_native_unit);

        let xp = &self.case_params[self.contour.x_param];
        let yp = &self.case_params[self.contour.y_param];

        // Compute cache key for the interpolated field, texture, and marching-squares contours
        let cache_key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            results.len().hash(&mut h);
            self.case_on.hash(&mut h);
            self.contour.x_param.hash(&mut h);
            self.contour.y_param.hash(&mut h);
            z_sel.hash(&mut h);
            self.contour.stat.hash(&mut h);
            self.contour.cmap.name().hash(&mut h);
            self.contour.n_levels.hash(&mut h);
            z_usel.shown.hash(&mut h);
            xp.name.hash(&mut h);
            yp.name.hash(&mut h);
            for &v in &xp.values {
                v.to_bits().hash(&mut h);
            }
            for &v in &yp.values {
                v.to_bits().hash(&mut h);
            }
            for (ci, r) in results.iter().enumerate() {
                if self.case_on.get(ci).copied().unwrap_or(true) {
                    (r.case, r.store_key(), r.sample_count(), r.channels.len(), r.metrics.len()).hash(&mut h);
                }
            }
            h.finish()
        };

        if self.contour.cache.as_ref().is_none_or(|c| c.key != cache_key) {
            // Extract (x, y, z) samples across enabled cases
            let mut samples: Vec<ContourSample> = Vec::new();
            for (ci, r) in results.iter().enumerate() {
                if !self.case_on.get(ci).copied().unwrap_or(true) {
                    continue;
                }
                let pidx = if r.case < xp.values.len() && r.case < yp.values.len() {
                    Some(r.case)
                } else {
                    self.case_names
                        .iter()
                        .position(|n| n == &r.case_name)
                        .filter(|&i| i < xp.values.len() && i < yp.values.len())
                };
                let Some(pi) = pidx else { continue };
                let (x, y) = (xp.values[pi], yp.values[pi]);
                if !x.is_finite() || !y.is_finite() {
                    continue;
                }
                let z_raw = match &z_sel {
                    ContourZ::Channel(comp, name) => r
                        .channels
                        .iter()
                        .position(|ch| &ch.comp == comp && &ch.name == name)
                        .and_then(|k| r.channel_summary(k))
                        .and_then(|cs| {
                            (cs.finite_count > 0).then(|| match self.contour.stat {
                                ContourStat::Final => cs.final_val,
                                ContourStat::Max => cs.max,
                                ContourStat::Min => cs.min,
                                ContourStat::Mean => cs.mean().unwrap_or(f64::NAN),
                                ContourStat::Rms => cs.rms().unwrap_or(f64::NAN),
                            })
                        }),
                    ContourZ::Metric(comp, name) => {
                        r.metrics.iter().find(|(c, n, _, _)| c == comp && n == name).map(|(_, _, v, _)| *v)
                    }
                };
                let Some(zv) = z_raw.map(|v| z_usel.v(v)).filter(|v| v.is_finite()) else {
                    continue;
                };
                samples.push(ContourSample { x, y, z: zv, case_idx: ci, case_name: r.case_name.clone() });
            }

            if samples.len() < 2 {
                self.contour.cache = None;
                ui.label(
                    RichText::new(
                        "Need at least 2 enabled cases with finite X, Y, and Z values to render a 2D contour map.",
                    )
                    .weak(),
                );
                return;
            }
            let x_lo = samples.iter().map(|s| s.x).fold(f64::INFINITY, f64::min);
            let x_hi = samples.iter().map(|s| s.x).fold(f64::NEG_INFINITY, f64::max);
            let y_lo = samples.iter().map(|s| s.y).fold(f64::INFINITY, f64::min);
            let y_hi = samples.iter().map(|s| s.y).fold(f64::NEG_INFINITY, f64::max);
            let x_span = x_hi - x_lo;
            let y_span = y_hi - y_lo;
            if x_span <= 1e-12 * x_hi.abs().max(x_lo.abs()).max(1.0) {
                self.contour.cache = None;
                ui.label(
                    RichText::new(format!(
                        "Parameter '{}' is constant ({}) across enabled cases — choose two varying parameters for X and Y.",
                        xp.name,
                        viewkit::fmt_unit(x_lo, &xp.unit)
                    ))
                    .weak(),
                );
                return;
            }
            if y_span <= 1e-12 * y_hi.abs().max(y_lo.abs()).max(1.0) {
                self.contour.cache = None;
                ui.label(
                    RichText::new(format!(
                        "Parameter '{}' is constant ({}) across enabled cases — choose two varying parameters for X and Y.",
                        yp.name,
                        viewkit::fmt_unit(y_lo, &yp.unit)
                    ))
                    .weak(),
                );
                return;
            }

            const GX: usize = 81;
            const GY: usize = 61;
            let (grid, is_tensor_grid) = eval_contour_grid(&samples, (x_lo, x_hi), (y_lo, y_hi), GX, GY);
            let mut z_lo = f64::INFINITY;
            let mut z_hi = f64::NEG_INFINITY;
            for &v in &grid {
                if v.is_finite() {
                    z_lo = z_lo.min(v);
                    z_hi = z_hi.max(v);
                }
            }
            for s in &samples {
                z_lo = z_lo.min(s.z);
                z_hi = z_hi.max(s.z);
            }
            if !z_lo.is_finite() || !z_hi.is_finite() {
                self.contour.cache = None;
                ui.label(RichText::new("No finite Z values found.").weak());
                return;
            }

            // Build RGBA heatmap texture (row 0 = y_max, row GY - 1 = y_min)
            let z_span = z_hi - z_lo;
            let mut rgba = vec![0u8; GX * GY * 4];
            for row in 0..GY {
                let iy = (GY - 1) - row;
                for ix in 0..GX {
                    let v = grid[iy * GX + ix];
                    let t = if z_span > 1e-15 { ((v - z_lo) / z_span).clamp(0.0, 1.0) } else { 0.5 };
                    let rgb = self.contour.cmap.eval(t);
                    let off = (row * GX + ix) * 4;
                    rgba[off] = rgb[0];
                    rgba[off + 1] = rgb[1];
                    rgba[off + 2] = rgb[2];
                    rgba[off + 3] = 255;
                }
            }
            let ci = egui::ColorImage::from_rgba_unmultiplied([GX, GY], &rgba);
            let tex = ui.ctx().load_texture("omp_contour_2d", ci, egui::TextureOptions::LINEAR);
            let levels = build_marching_squares(&grid, GX, GY, (z_lo, z_hi), self.contour.n_levels);

            self.contour.cache = Some(ContourCache {
                key: cache_key,
                tex,
                gx: GX,
                gy: GY,
                grid,
                samples,
                x_range: (x_lo, x_hi),
                y_range: (y_lo, y_hi),
                z_range: (z_lo, z_hi),
                z_unit: z_usel.shown.clone(),
                is_tensor_grid,
                levels,
            });
        }

        let Some(cache) = &self.contour.cache else { return };
        let dark = ui.visuals().dark_mode;
        let (bg, tc, wall) = viewkit::theme(dark);
        let weak_tc = ui.visuals().weak_text_color();

        let avail = ui.available_size().max(Vec2::new(300.0, 240.0));
        let (outer, resp) = ui.allocate_exact_size(avail, egui::Sense::click_and_drag());
        let painter = ui.painter_at(outer);
        painter.rect_filled(outer, CornerRadius::same(4), bg);

        let tick_font = FontId::proportional(crate::app::theme::FONT_MIN);
        let (zlo, zhi) = cache.z_range;
        let z_hdr = if cache.z_unit.trim().is_empty() || cache.z_unit.trim() == "-" {
            if z_sel.is_metric() {
                z_sel.name().to_string()
            } else {
                format!("{} ({})", z_sel.name(), self.contour.stat.name())
            }
        } else if z_sel.is_metric() {
            format!("[{}]", cache.z_unit)
        } else {
            format!("{} [{}]", self.contour.stat.name(), cache.z_unit)
        };

        // Compute dynamic visible domain from pan/zoom
        let zoom = self.contour.zoom.clamp(0.5, 16.0);
        let half = 0.5 / zoom;
        let u_vis_lo = (0.5 - half + self.contour.pan[0]).clamp(-0.5, 1.5);
        let _u_vis_hi = u_vis_lo + 2.0 * half;
        let v_vis_lo = (0.5 - half + self.contour.pan[1]).clamp(-0.5, 1.5);
        let v_vis_hi = v_vis_lo + 2.0 * half;
        let y_vis_lo = cache.y_range.0 + v_vis_lo * (cache.y_range.1 - cache.y_range.0);
        let y_vis_hi = cache.y_range.0 + v_vis_hi * (cache.y_range.1 - cache.y_range.0);

        // Dynamic margins from measured Y-tick and colorbar label widths
        let (y_ticks, y_step) = contour_nice_ticks(y_vis_lo, y_vis_hi, ((outer.height() / 46.0) as usize).clamp(3, 8));
        let max_y_w = y_ticks
            .iter()
            .map(|&yv| painter.layout_no_wrap(viewkit::fmt_tick(yv, y_step), tick_font.clone(), tc).size().x)
            .fold(38.0_f32, f32::max);
        let max_cb_w = [viewkit::fmt2(zhi), viewkit::fmt2(0.5 * (zlo + zhi)), viewkit::fmt2(zlo), z_hdr.clone()]
            .iter()
            .map(|s| painter.layout_no_wrap(s.clone(), tick_font.clone(), tc).size().x)
            .fold(44.0_f32, f32::max);

        let left_m = (max_y_w + 20.0).clamp(54.0, 128.0);
        let right_m = (max_cb_w + 56.0).clamp(96.0, 180.0);
        let top_m = 28.0_f32;
        let bot_m = 50.0_f32;
        let plot_rect = Rect::from_min_max(
            Pos2::new(outer.left() + left_m, outer.top() + top_m),
            Pos2::new(outer.right() - right_m, outer.bottom() - bot_m),
        );
        if plot_rect.width() < 40.0 || plot_rect.height() < 40.0 {
            return;
        }

        // Interactive pan & zoom on the 2D contour canvas
        if resp.double_clicked() {
            self.contour.pan = [0.0, 0.0];
            self.contour.zoom = 1.0;
        }
        if resp.dragged() {
            let d = resp.drag_delta();
            self.contour.pan[0] =
                (self.contour.pan[0] - (d.x as f64 / plot_rect.width() as f64) / zoom).clamp(-0.6, 0.6);
            self.contour.pan[1] =
                (self.contour.pan[1] + (d.y as f64 / plot_rect.height() as f64) / zoom).clamp(-0.6, 0.6);
        }
        if resp.hovered() {
            let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll_y.abs() > 0.1 {
                let factor = (1.0 + scroll_y as f64 * 0.0025).clamp(0.75, 1.35);
                self.contour.zoom = (self.contour.zoom * factor).clamp(0.5, 16.0);
            }
        }

        let zoom = self.contour.zoom.clamp(0.5, 16.0);
        let half = 0.5 / zoom;
        let u_vis_lo = 0.5 - half + self.contour.pan[0];
        let u_vis_hi = 0.5 + half + self.contour.pan[0];
        let v_vis_lo = 0.5 - half + self.contour.pan[1];
        let v_vis_hi = 0.5 + half + self.contour.pan[1];
        let x_vis_lo = cache.x_range.0 + u_vis_lo * (cache.x_range.1 - cache.x_range.0);
        let x_vis_hi = cache.x_range.0 + u_vis_hi * (cache.x_range.1 - cache.x_range.0);
        let y_vis_lo = cache.y_range.0 + v_vis_lo * (cache.y_range.1 - cache.y_range.0);
        let y_vis_hi = cache.y_range.0 + v_vis_hi * (cache.y_range.1 - cache.y_range.0);

        let uv_to_screen = |u: f32, v: f32| -> Pos2 {
            let su = ((u as f64 - u_vis_lo) / (u_vis_hi - u_vis_lo)) as f32;
            let sv = ((v as f64 - v_vis_lo) / (v_vis_hi - v_vis_lo)) as f32;
            Pos2::new(plot_rect.left() + su * plot_rect.width(), plot_rect.bottom() - sv * plot_rect.height())
        };
        let xy_to_screen = |x: f64, y: f64| -> Pos2 {
            let u = ((x - cache.x_range.0) / (cache.x_range.1 - cache.x_range.0)) as f32;
            let v = ((y - cache.y_range.0) / (cache.y_range.1 - cache.y_range.0)) as f32;
            uv_to_screen(u, v)
        };

        // 1. Color-filled interpolated heatmap clipped strictly to plot_rect
        let plot_painter = ui.painter_at(plot_rect);
        let img_rect = Rect::from_min_max(uv_to_screen(0.0, 1.0), uv_to_screen(1.0, 0.0));
        plot_painter.image(
            cache.tex.id(),
            img_rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );

        // 2. Crisp marching-squares iso-contour lines & inline value labels
        let mut placed_labels: Vec<Pos2> = Vec::new();
        for lv in &cache.levels {
            let rgb = self.contour.cmap.eval(lv.t as f64);
            let lum = 0.299 * rgb[0] as f32 + 0.587 * rgb[1] as f32 + 0.114 * rgb[2] as f32;
            let (line_col, lbl_bg, lbl_fg) = if lum > 135.0 {
                (
                    Color32::from_rgba_unmultiplied(18, 22, 30, 195),
                    Color32::from_rgba_unmultiplied(248, 250, 252, 210),
                    Color32::from_rgb(18, 22, 30),
                )
            } else {
                (
                    Color32::from_rgba_unmultiplied(255, 255, 255, 210),
                    Color32::from_rgba_unmultiplied(18, 22, 30, 210),
                    Color32::WHITE,
                )
            };
            let stroke = Stroke::new(1.25, line_col);
            for &(a, b) in &lv.segs {
                plot_painter.line_segment([uv_to_screen(a[0], a[1]), uv_to_screen(b[0], b[1])], stroke);
            }
            if self.contour.show_labels
                && let Some(lp) = lv.label_pos
            {
                let sp = uv_to_screen(lp[0], lp[1]);
                let far_enough = placed_labels.iter().all(|p| p.distance(sp) >= 38.0);
                if far_enough && plot_rect.shrink(18.0).contains(sp) {
                    let txt = viewkit::fmt2(lv.value);
                    let g = plot_painter.layout_no_wrap(txt, FontId::proportional(crate::app::theme::FONT_MIN), lbl_fg);
                    let pad = Vec2::new(4.0, 1.5);
                    let r = Rect::from_center_size(sp, g.size() + pad * 2.0);
                    plot_painter.rect_filled(r, CornerRadius::same(3), lbl_bg);
                    plot_painter.galley(r.min + pad, g, lbl_fg);
                    placed_labels.push(sp);
                }
            }
        }

        // Determine hovered point, nearest simulated case, and click-to-select case marker
        let hover_pt = resp.hover_pos().filter(|p| plot_rect.contains(*p));
        let nearest_idx = hover_pt.and_then(|hp| {
            cache
                .samples
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    let da = (xy_to_screen(a.x, a.y) - hp).length_sq();
                    let db = (xy_to_screen(b.x, b.y) - hp).length_sq();
                    da.total_cmp(&db)
                })
                .map(|(i, _)| i)
        });
        let mut clicked_case: Option<Option<usize>> = None;
        if resp.clicked()
            && let Some(cp) = resp.interact_pointer_pos().filter(|p| plot_rect.contains(*p))
        {
            let hit = cache
                .samples
                .iter()
                .min_by(|a, b| {
                    let da = (xy_to_screen(a.x, a.y) - cp).length_sq();
                    let db = (xy_to_screen(b.x, b.y) - cp).length_sq();
                    da.total_cmp(&db)
                })
                .filter(|s| (xy_to_screen(s.x, s.y) - cp).length() <= 14.0)
                .map(|s| s.case_idx);
            clicked_case = Some(hit);
        }

        // 3. Simulated case markers
        let sel_col = crate::app::theme::vp_select(dark);
        let accent_col = crate::app::theme::accent(dark);
        if self.contour.show_markers {
            let dot_fill = if dark { Color32::WHITE } else { Color32::from_rgb(20, 24, 32) };
            let dot_ring = if dark { Color32::from_gray(21) } else { Color32::WHITE };
            for (i, s) in cache.samples.iter().enumerate() {
                let sp = xy_to_screen(s.x, s.y);
                let is_near = nearest_idx == Some(i);
                let is_sel = self.contour.selected_case == Some(s.case_idx);
                if is_sel {
                    plot_painter.circle_stroke(sp, 9.0, Stroke::new(2.5, accent_col));
                }
                if is_near {
                    plot_painter.circle_stroke(sp, 7.0, Stroke::new(2.0, sel_col));
                }
                plot_painter.circle_filled(
                    sp,
                    if is_sel { 4.8 } else { 3.8 },
                    if is_sel { accent_col } else { dot_fill },
                );
                plot_painter.circle_stroke(sp, if is_sel { 4.8 } else { 3.8 }, Stroke::new(1.3, dot_ring));
            }
        }

        // 4. Plot frame, X/Y ticks, and parameter unit labels
        painter.rect_stroke(plot_rect, 0.0, Stroke::new(1.0, wall), StrokeKind::Outside);
        let tick_stroke = Stroke::new(1.0, wall);

        let (x_ticks, x_step) =
            contour_nice_ticks(x_vis_lo, x_vis_hi, ((plot_rect.width() / 78.0) as usize).clamp(3, 9));
        for xv in x_ticks {
            let su = ((xv - x_vis_lo) / (x_vis_hi - x_vis_lo)) as f32;
            if !(-0.001..=1.001).contains(&su) {
                continue;
            }
            let sx = plot_rect.left() + su * plot_rect.width();
            painter.line_segment(
                [Pos2::new(sx, plot_rect.bottom()), Pos2::new(sx, plot_rect.bottom() + 4.5)],
                tick_stroke,
            );
            painter.text(
                Pos2::new(sx, plot_rect.bottom() + 7.0),
                Align2::CENTER_TOP,
                viewkit::fmt_tick(xv, x_step),
                tick_font.clone(),
                tc,
            );
        }

        let (y_ticks, y_step) =
            contour_nice_ticks(y_vis_lo, y_vis_hi, ((plot_rect.height() / 46.0) as usize).clamp(3, 8));
        for yv in y_ticks {
            let sv = ((yv - y_vis_lo) / (y_vis_hi - y_vis_lo)) as f32;
            if !(-0.001..=1.001).contains(&sv) {
                continue;
            }
            let sy = plot_rect.bottom() - sv * plot_rect.height();
            painter.line_segment([Pos2::new(plot_rect.left() - 4.5, sy), Pos2::new(plot_rect.left(), sy)], tick_stroke);
            painter.text(
                Pos2::new(plot_rect.left() - 7.0, sy),
                Align2::RIGHT_CENTER,
                viewkit::fmt_tick(yv, y_step),
                tick_font.clone(),
                tc,
            );
        }

        let x_title = param_label(xp);
        let y_title = param_label(yp);
        painter.text(
            Pos2::new(plot_rect.center().x, outer.bottom() - 8.0),
            Align2::CENTER_BOTTOM,
            x_title,
            FontId::proportional(12.0),
            tc,
        );
        painter.text(
            Pos2::new(plot_rect.left(), plot_rect.top() - 7.0),
            Align2::LEFT_BOTTOM,
            y_title,
            FontId::proportional(12.0),
            tc,
        );
        let sel_tag = self
            .contour
            .selected_case
            .and_then(|ci| cache.samples.iter().find(|s| s.case_idx == ci))
            .map(|s| format!(" · selected: {}", s.case_name))
            .unwrap_or_default();
        let method_tag = if cache.is_tensor_grid {
            format!("{} cases · bilinear grid{sel_tag}", cache.samples.len())
        } else {
            format!("{} cases · scattered IDW{sel_tag}", cache.samples.len())
        };
        painter.text(
            Pos2::new(plot_rect.right(), plot_rect.top() - 7.0),
            Align2::RIGHT_BOTTOM,
            method_tag,
            FontId::proportional(crate::app::theme::FONT_MIN),
            weak_tc,
        );

        // 5. Vertical colorbar legend on the right: tight backdrop box around the gradient bar,
        // separate compact pills for the title and min/mid/max tick labels.
        let bar_h = plot_rect.height().min(300.0).max(60.0);
        let bar_top = plot_rect.center().y - bar_h * 0.5;
        let bar_pad = 3.0_f32;
        let bar = Rect::from_min_size(Pos2::new(plot_rect.right() + 18.0, bar_top), Vec2::new(14.0, bar_h));
        let bar_box = bar.expand(bar_pad);
        viewkit::paint_colorbar_pill(&painter, bar_box, dark);
        let n_seg = 48usize;
        for i in 0..n_seg {
            let t0 = i as f32 / n_seg as f32;
            let t1 = (i + 1) as f32 / n_seg as f32;
            let y1 = bar.bottom() - t0 * bar_h;
            let y0 = bar.bottom() - t1 * bar_h;
            let rgb = self.contour.cmap.eval((0.5 * (t0 + t1)) as f64);
            painter.rect_filled(
                Rect::from_min_max(Pos2::new(bar.left(), y0), Pos2::new(bar.right(), y1)),
                0.0,
                Color32::from_rgb(rgb[0], rgb[1], rgb[2]),
            );
        }
        // Mark iso-contour levels on the colorbar
        for lv in &cache.levels {
            let sy = bar.bottom() - lv.t * bar_h;
            let rgb = self.contour.cmap.eval(lv.t as f64);
            let lum = 0.299 * rgb[0] as f32 + 0.587 * rgb[1] as f32 + 0.114 * rgb[2] as f32;
            let lcol = if lum > 135.0 { Color32::from_black_alpha(170) } else { Color32::from_white_alpha(200) };
            painter.line_segment([Pos2::new(bar.left(), sy), Pos2::new(bar.right(), sy)], Stroke::new(1.0, lcol));
        }
        painter.rect_stroke(bar, 0.0, Stroke::new(1.0, wall), StrokeKind::Outside);

        let title_px = 5.0_f32;
        let title_py = 2.0_f32;
        let g_hdr = painter.layout_no_wrap(z_hdr, FontId::proportional(crate::app::theme::FONT_MIN), tc);
        let hdr_w = (g_hdr.size().x + 2.0 * title_px).min((outer.right() - 4.0 - bar_box.left()).max(32.0));
        let hdr_h = g_hdr.size().y + 2.0 * title_py;
        let hdr_top = (bar_box.top() - 4.0 - hdr_h).max(outer.top() + 2.0);
        let hdr_box = Rect::from_min_size(Pos2::new(bar_box.left(), hdr_top), Vec2::new(hdr_w, hdr_h));
        viewkit::paint_colorbar_pill(&painter, hdr_box, dark);
        let hdr_clip = Rect::from_min_max(
            Pos2::new(hdr_box.left() + title_px, hdr_box.top()),
            Pos2::new((hdr_box.right() - title_px).max(hdr_box.left() + title_px), hdr_box.bottom()),
        );
        painter.with_clip_rect(hdr_clip).galley(
            Pos2::new(hdr_clip.left(), hdr_box.center().y - 0.5 * g_hdr.size().y),
            g_hdr,
            tc,
        );

        let tick_px = 4.0_f32;
        let tick_py = 1.5_f32;
        let tick_left = bar_box.right() + 5.0;
        let g_hi = painter.layout_no_wrap(viewkit::fmt2(zhi), tick_font.clone(), tc);
        let g_mid = painter.layout_no_wrap(viewkit::fmt2(0.5 * (zlo + zhi)), tick_font.clone(), tc);
        let g_lo = painter.layout_no_wrap(viewkit::fmt2(zlo), tick_font, tc);
        let draw_tick = |pill_top: f32, gt: std::sync::Arc<egui::Galley>| {
            let max_w = (outer.right() - 4.0 - tick_left).max(0.0);
            if max_w < 12.0 {
                return;
            }
            let pw = (gt.size().x + 2.0 * tick_px).min(max_w);
            let ph = gt.size().y + 2.0 * tick_py;
            let pill = Rect::from_min_size(Pos2::new(tick_left, pill_top), Vec2::new(pw, ph));
            viewkit::paint_colorbar_pill(&painter, pill, dark);
            let clip = Rect::from_min_max(
                Pos2::new(pill.left() + tick_px, pill.top()),
                Pos2::new((pill.right() - tick_px).max(pill.left() + tick_px), pill.bottom()),
            );
            painter.with_clip_rect(clip).galley(Pos2::new(clip.left(), pill.center().y - 0.5 * gt.size().y), gt, tc);
        };
        let hi_h = g_hi.size().y + 2.0 * tick_py;
        let mid_h = g_mid.size().y + 2.0 * tick_py;
        let lo_h = g_lo.size().y + 2.0 * tick_py;
        draw_tick(bar.top(), g_hi);
        if bar_h >= hi_h + mid_h + lo_h + 6.0 {
            draw_tick(bar.center().y - 0.5 * mid_h, g_mid);
        }
        draw_tick(bar.bottom() - lo_h, g_lo);

        // 6. Interactive crosshair and hover tooltip (X, Y, Z + nearest case)
        if let Some(hp) = hover_pt {
            let cross_col = crate::app::theme::contrast_ink(bg).gamma_multiply(0.65);
            plot_painter.line_segment(
                [Pos2::new(hp.x, plot_rect.top()), Pos2::new(hp.x, plot_rect.bottom())],
                Stroke::new(1.0, cross_col),
            );
            plot_painter.line_segment(
                [Pos2::new(plot_rect.left(), hp.y), Pos2::new(plot_rect.right(), hp.y)],
                Stroke::new(1.0, cross_col),
            );

            let su = ((hp.x - plot_rect.left()) / plot_rect.width()) as f64;
            let sv = ((plot_rect.bottom() - hp.y) / plot_rect.height()) as f64;
            let u = u_vis_lo + su * (u_vis_hi - u_vis_lo);
            let v = v_vis_lo + sv * (v_vis_hi - v_vis_lo);
            let x_cur = cache.x_range.0 + u * (cache.x_range.1 - cache.x_range.0);
            let y_cur = cache.y_range.0 + v * (cache.y_range.1 - cache.y_range.0);
            let z_cur = sample_bilinear_grid(&cache.grid, cache.gx, cache.gy, u, v);

            let stat_tag = if z_sel.is_metric() { String::new() } else { format!(" ({})", self.contour.stat.name()) };
            let mut tip_txt = format!(
                "{}: {}\n{}: {}\n{}{}: {}",
                xp.name,
                viewkit::fmt_unit(x_cur, &xp.unit),
                yp.name,
                viewkit::fmt_unit(y_cur, &yp.unit),
                z_sel.name(),
                stat_tag,
                viewkit::fmt_unit(z_cur, &cache.z_unit),
            );
            if let Some(ni) = nearest_idx
                && let Some(ns) = cache.samples.get(ni)
            {
                tip_txt.push_str(&format!(
                    "\nNearest case: {} ({}) — click to select",
                    ns.case_name,
                    viewkit::fmt_unit(ns.z, &cache.z_unit)
                ));
            }
            viewkit::tip(&painter, outer, hp, &tip_txt, dark);
        }

        // Commit case marker click outside immutable borrow of `self.contour.cache`
        if let Some(hit) = clicked_case {
            self.contour.selected_case = hit;
            if let Some(ci) = hit {
                self.anim_case = ci;
            }
        }
    }

    pub(super) fn spectra(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let dark = ui.visuals().dark_mode;
        let reset = std::mem::take(&mut self.reset_plots);
        let has_pairs = results.iter().any(|r| !freq_groups(r).is_empty());
        if has_pairs {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut self.spec_mode, SpecMode::Amplitude, "Spectra");
                ui.selectable_value(&mut self.spec_mode, SpecMode::Bode, "Bode");
                ui.selectable_value(&mut self.spec_mode, SpecMode::Nyquist, "Nyquist");
                if self.spec_mode != SpecMode::Amplitude {
                    ui.separator();
                    ui.label("Reference");
                    let mut groups: Vec<(String, String)> = vec![];
                    for (ci, r) in results.iter().enumerate() {
                        if !self.case_on[ci] {
                            continue;
                        }
                        for g in freq_groups(r) {
                            let key = (g.comp, g.base);
                            if !groups.contains(&key) {
                                groups.push(key);
                            }
                        }
                    }
                    let cur = self.spec_ref.as_ref().map(|(c, b)| format!("{c}: {b}")).unwrap_or_else(|| "None (absolute)".into());
                    egui::ComboBox::from_id_salt("spec_ref").selected_text(cur).width(220.0).show_ui(ui, |ui| {
                        viewkit::search_box(
                            ui,
                            ui.make_persistent_id("spec_ref_search"),
                            &mut self.spec_ref_search,
                            "Filter reference…",
                            None,
                        );
                        let fq = self.spec_ref_search.clone();
                        if ui.selectable_label(self.spec_ref.is_none(), "None (absolute)").clicked() {
                            self.spec_ref = None;
                        }
                        for g in &groups {
                            if !fq.trim().is_empty() && !matches_filter(&fq, &[&g.0, &g.1]) {
                                continue;
                            }
                            if ui.selectable_label(self.spec_ref.as_ref() == Some(g), format!("{}: {}", g.0, g.1)).clicked() {
                                self.spec_ref = Some(g.clone());
                            }
                        }
                    })
                    .response
                    .on_hover_text("Transfer function: every selected response divided by this one (H = X / ref), amplitude ratio in dB and phase difference");
                }
            });
        } else {
            self.spec_mode = SpecMode::Amplitude;
        }
        if has_pairs && self.spec_mode != SpecMode::Amplitude {
            self.spectra_complex(ui, results, reset);
            return;
        }
        let ncases = results.iter().enumerate().filter(|(ci, _)| self.case_on[*ci]).count();
        if ncases == 0 {
            viewkit::empty_state(
                ui,
                views::SPECTRUM,
                "No case enabled",
                "Enable at least one case in the Cases list on the left.",
            );
            return;
        }
        let on = |s: &omp::wbm_link::Spectrum| self.spec_sel.contains(&(s.comp.clone(), s.name.clone()));
        if !results.iter().enumerate().filter(|(ci, _)| self.case_on[*ci]).flat_map(|(_, r)| r.spectra.iter()).any(on) {
            viewkit::empty_state(ui, views::SPECTRUM, "No spectra selected", "Select spectra in the tree on the left.");
            return;
        }
        let mut units: Vec<String> = vec![];
        for (ci, r) in results.iter().enumerate() {
            if !self.case_on[ci] {
                continue;
            }
            for s in r.spectra.iter().filter(|s| on(s)) {
                if !units.contains(&s.unit) {
                    units.push(s.unit.clone());
                }
            }
        }
        let h = ((ui.available_height() - 8.0 * units.len() as f32) / units.len().max(1) as f32).max(160.0);
        let ctx = ui.ctx().clone();
        let ord = Orders::get(&ctx);
        let xs = ord.x_sel(&UnitSel::get(&ctx, "Hz"));
        egui::ScrollArea::vertical().id_salt("spec_amp_scroll").show(ui, |ui| {
            for unit in &units {
                let ys = UnitSel::get(&ctx, unit);
                let mut plot = viewkit::plot((
                    "spec",
                    unit,
                    &xs.shown,
                    &ys.shown,
                    if ord.on_axis() { ord.f0.to_bits() } else { 0 },
                ))
                .height(h);
                if reset {
                    plot = plot.reset();
                }
                let resp = viewkit::with_legend(ui, plot).show(ui, |pu| {
                    let mut hv = Hover::begin(pu, None);
                    let mut seen: Vec<(String, String)> = vec![];
                    for (ci, r) in results.iter().enumerate() {
                        if !self.case_on[ci] {
                            continue;
                        }
                        for s in r.spectra.iter().filter(|s| &s.unit == unit && on(s)) {
                            let k = (s.comp.clone(), s.name.clone());
                            if !seen.contains(&k) {
                                seen.push(k.clone());
                            }
                            let si = seen.iter().position(|x| *x == k).unwrap_or(0);
                            let pts: Vec<[f64; 2]> = ys.xy(
                                &xs,
                                s.freq.iter().zip(&s.data).filter(|(_, y)| y.is_finite()).map(|(f, y)| (*f, *y)),
                            );
                            let label = if ncases > 1 {
                                format!("{}: {} — {}", s.comp, s.name, r.case_name)
                            } else {
                                format!("{}: {}", s.comp, s.name)
                            };
                            let (col, style) = if ncases > 1 {
                                (
                                    viewkit::pal_for(ci, dark),
                                    match si % 3 {
                                        0 => LineStyle::Solid,
                                        1 => LineStyle::dashed_dense(),
                                        _ => LineStyle::dotted_dense(),
                                    },
                                )
                            } else {
                                (viewkit::pal_for(si, dark), LineStyle::Solid)
                            };
                            hv.line(pu, label, col, 2.0, style, &ys.shown, pts);
                        }
                    }
                    hv
                });
                viewkit::order_lines(ui, &resp.transform, &ord, &xs);
                resp.inner.paint(
                    ui,
                    &resp.transform,
                    if ord.on_axis() { "order" } else { "f" },
                    if ord.on_axis() { "" } else { &xs.shown },
                );
                viewkit::axis_chips(
                    ui,
                    &resp.response,
                    &resp.transform,
                    Some(if ord.on_axis() { ("order", "") } else { ("frequency", "Hz") }),
                    Some(("", unit)),
                );
                ui.add_space(8.0);
            }
        });
    }

    /// Bode / Nyquist plots of the selected spectra that come as amplitude + phase pairs.
    pub(super) fn spectra_complex(&mut self, ui: &mut egui::Ui, results: &[CaseResult], reset: bool) {
        let dark = ui.visuals().dark_mode;
        let mut curves: Vec<viewkit::FreqCurve> = vec![];
        let mut units: Vec<String> = vec![];
        let ncases = results.iter().enumerate().filter(|(ci, _)| self.case_on[*ci]).count();
        for (_, r) in results.iter().enumerate().filter(|(ci, _)| self.case_on[*ci]) {
            let refz = self
                .spec_ref
                .as_ref()
                .and_then(|(c, b)| freq_groups(r).into_iter().find(|g| &g.comp == c && &g.base == b));
            for g in freq_groups(r) {
                let picked = g.members.iter().any(|m| self.spec_sel.contains(&(g.comp.clone(), m.clone())));
                if !picked || refz.as_ref().is_some_and(|z| z.comp == g.comp && z.base == g.base) {
                    continue;
                }
                let mut label = format!("{}: {}", g.comp, g.base);
                if ncases > 1 {
                    label += &format!(" — {}", r.case_name);
                }
                let mut is_ratio = false;
                let z: Vec<[f64; 2]> = match &refz {
                    Some(rz) if rz.f.len() == g.f.len() => {
                        is_ratio = true;
                        label += &format!(" / {}", rz.base);
                        g.z.iter()
                            .zip(&rz.z)
                            .map(|(a, b)| {
                                let d = b[0] * b[0] + b[1] * b[1];
                                if d > 0.0 {
                                    [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d]
                                } else {
                                    [f64::NAN, f64::NAN]
                                }
                            })
                            .collect()
                    }
                    _ => g.z.clone(),
                };
                let (f, z): (Vec<f64>, Vec<[f64; 2]>) =
                    g.f.iter()
                        .zip(&z)
                        .filter(|(_, z)| z[0].is_finite() && z[1].is_finite())
                        .map(|(f, z)| (*f, *z))
                        .unzip();
                units.push(if is_ratio { String::new() } else { g.unit.clone() });
                curves.push(viewkit::FreqCurve { label, f, z, color: viewkit::pal_for(curves.len(), dark) });
            }
        }
        if curves.is_empty() {
            viewkit::empty_state(
                ui,
                views::SPECTRUM,
                "No complex spectra selected",
                "Select spectra with both amplitude and phase pairs in the tree on the left.",
            );
            return;
        }
        let h = (ui.available_height() - 6.0).max(240.0);
        if self.spec_mode == SpecMode::Bode {
            egui::ScrollArea::vertical()
                .id_salt("spec_bode_scroll")
                .show(ui, |ui| viewkit::bode_ex(ui, "spec_bode", &curves, None, h, reset));
        } else {
            let unit = if self.spec_ref.is_none() && units.windows(2).all(|w| w[0] == w[1]) {
                units.first().cloned().unwrap_or_default()
            } else {
                String::new()
            };
            viewkit::nyquist_ex(ui, "spec_nyq", &curves, &unit, None, ui.available_width().min(h * 1.5), h, reset);
        }
    }
}

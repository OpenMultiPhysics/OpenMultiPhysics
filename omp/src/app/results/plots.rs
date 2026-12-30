//! Results plots: time/sweep traces, FFT, cursors, 2D contour maps, and frequency spectra.

use super::state::*;
use crate::app::icons::views;
use crate::app::theme;
use crate::app::viewkit::{self, Hover, Orders, UnitSel};
use crate::app::viewer_layout;
use crate::app::waterfall::{self, WaterfallData, WaterfallStyle};
use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Stroke, StrokeKind, Vec2};
use egui_plot::LineStyle;
use omp::model::{CaseParam, StudyKind};
use omp::run::CaseResult;
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum SpecAmpScale {
    #[default]
    Linear,
    Log,
    Db,
}

/// Compact pill-style segmented control on a `well_fill` track.
fn segmented_toggle<T: Copy + PartialEq>(ui: &mut egui::Ui, value: &mut T, options: &[(T, &str)]) -> bool {
    let dark = ui.visuals().dark_mode;
    let mut changed = false;
    egui::Frame::new()
        .fill(theme::well_fill(dark))
        .stroke(Stroke::new(1.0, theme::border_subtle(dark)))
        .corner_radius(theme::r_sm())
        .inner_margin(egui::Margin::same(2))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                for &(opt, label) in options {
                    let active = *value == opt;
                    let fill = if active { theme::panel_fill(dark) } else { Color32::TRANSPARENT };
                    let stroke = if active {
                        Stroke::new(1.0, theme::border_default(dark))
                    } else {
                        Stroke::NONE
                    };
                    let text = if active {
                        theme::medium(label).size(12.0).color(theme::ink_primary(dark))
                    } else {
                        RichText::new(label).size(12.0).color(theme::ink_secondary(dark))
                    };
                    let btn = egui::Button::new(text)
                        .fill(fill)
                        .stroke(stroke)
                        .corner_radius(theme::r_sm())
                        .min_size(Vec2::new(0.0, (theme::ctl_h() - 4.0).max(18.0)));
                    if ui.add(btn).clicked() && !active {
                        *value = opt;
                        changed = true;
                    }
                }
            });
        });
    changed
}

/// Cached STFT or slice-series waterfall stored in egui temp memory.
#[derive(Clone)]
struct CachedWaterfall {
    key: u64,
    data: Arc<WaterfallData>,
}

/// Finds a rotational speed channel in RPM (preferring the same component as `preferred_comp`).
fn find_rpm_channel(r: &CaseResult, preferred_comp: &str) -> Option<usize> {
    let is_rpm = |ch: &omp::run::ChannelMeta| {
        let u = ch.unit.trim().to_ascii_lowercase();
        let n = ch.name.to_ascii_lowercase();
        u == "rpm" || u == "rev/min" || (n.contains("rpm") && !u.contains("hz"))
    };
    r.channels
        .iter()
        .enumerate()
        .find(|(_, ch)| ch.comp == preferred_comp && is_rpm(ch))
        .or_else(|| r.channels.iter().enumerate().find(|(_, ch)| is_rpm(ch)))
        .map(|(i, _)| i)
}

/// Returns a cached STFT waterfall for channel `ch_idx` of `r`, attaching RPM order rays when a
/// rotational speed channel is present.
fn cached_signal_waterfall(
    ctx: &egui::Context,
    r: &CaseResult,
    cache_slot: &str,
    case_idx: usize,
    ch_idx: usize,
    rpm_idx: Option<usize>,
) -> Option<Arc<WaterfallData>> {
    let ch = r.channels.get(ch_idx)?;
    let n = r.sample_count();
    if n < 64 {
        return None;
    }
    let sk = r.store_key();
    let key = viewkit::hash_with(|h| {
        use std::hash::Hash;
        cache_slot.hash(h);
        case_idx.hash(h);
        sk.store_id().hash(h);
        sk.generation().hash(h);
        ch_idx.hash(h);
        rpm_idx.hash(h);
        n.hash(h);
        ch.comp.hash(h);
        ch.name.hash(h);
        ch.unit.hash(h);
    });
    let id = egui::Id::unique("omp_signal_wf_cache").with(cache_slot);
    if let Some(hit) = ctx.data(|d| d.get_temp::<CachedWaterfall>(id))
        && hit.key == key
    {
        return Some(hit.data);
    }
    let t = r.time_cow();
    let y = r.channel_cow(ch_idx);
    let rpm_cow = rpm_idx.map(|ri| r.channel_cow(ri));
    let rpm_ref = rpm_cow.as_deref();
    let z_label = format!("{} · {}", ch.comp, ch.name);
    let wf = Arc::new(waterfall::from_signal_stft(&t, &y, &z_label, &ch.unit, rpm_ref, None)?);
    ctx.data_mut(|d| d.insert_temp(id, CachedWaterfall { key, data: Arc::clone(&wf) }));
    Some(wf)
}

/// Picks the most informative channel index for a single-case transient STFT waterfall.
fn pick_waterfall_channel(r: &CaseResult, selected: &[(String, String)]) -> Option<usize> {
    for (c, n) in selected {
        if let Some(idx) = r.channels.iter().position(|ch| &ch.comp == c && &ch.name == n)
            && r.channel_len(idx) >= 64
        {
            return Some(idx);
        }
    }
    let mut best_non_zero: Option<usize> = None;
    for (k, ch) in r.channels.iter().enumerate() {
        if is_solver_diagnostic(&ch.comp) || ch.name.starts_with("quaternion") || r.channel_len(k) < 64 {
            continue;
        }
        if let Some(cs) = r.channel_summary(k) {
            if cs.finite_count > 1 && (cs.max - cs.min).abs() > 1e-12 * cs.max.abs().max(cs.min.abs()).max(1.0) {
                return Some(k);
            }
            if cs.finite_count > 0 && !is_near_zero_range(cs.min, cs.max) && best_non_zero.is_none() {
                best_non_zero = Some(k);
            }
        } else if best_non_zero.is_none() {
            best_non_zero = Some(k);
        }
    }
    best_non_zero
}

impl ResultsView {
    pub(super) fn plots(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let dark = ui.visuals().dark_mode;
        egui::Frame::new()
            .fill(theme::page_fill(dark))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                ui.set_min_size(ui.available_size());
                self.plots_inner(ui, results);
            });
    }

    fn plots_inner(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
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
        let before = self.selected.clone();
        crate::app::robotics_viz::plot_preset_bar(ui, r0, &mut self.selected);
        self.record_selection(&before);
        let non_time_redirect = (r0.sample_count() < 2 || (r0.kind == StudyKind::Static && r0.sample_count() <= 2))
            && (!r0.spectra.is_empty() || !r0.curves.is_empty() || crate::app::rf_view::has_data(r0));
        if self.selected.is_empty() && !self.user_cleared_selected && !non_time_redirect {
            self.auto_select_channels(results);
        }
        if self.selected.is_empty() {
            if non_time_redirect {
                let has_rf = crate::app::rf_view::has_data(r0);
                let has_spec = !r0.spectra.is_empty();
                let has_curves = !r0.curves.is_empty();
                ui.centered_and_justified(|ui| {
                    viewkit::viz_card(
                        ui,
                        "No multi-sample time channels selected",
                        Some("This case stores frequency-domain or curve results instead of time waveforms"),
                        |_| {},
                        |ui| {
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new(
                                    "Open one of the dedicated views below, or choose a channel explicitly from the tree on the left.",
                                )
                                .color(theme::ink_secondary(dark)),
                            );
                            ui.add_space(10.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing.x = 8.0;
                                if has_rf && ui.button("Open RF view").clicked() {
                                    self.tab = RTab::Rf;
                                }
                                if has_spec && ui.button("Open Spectra").clicked() {
                                    self.tab = RTab::Spectra;
                                }
                                if has_curves && ui.button("Open Curves").clicked() {
                                    self.tab = RTab::Curves;
                                }
                            });
                        },
                    );
                });
            } else if viewkit::empty_state_cta(
                ui,
                views::PLOT,
                "No quantities selected",
                "Select channels in the tree on the left, or load a default set of primary channels.",
                Some("Select default channels"),
            ) {
                self.user_cleared_selected = false;
                self.auto_select_channels(results);
            }
            return;
        }
        let static_x = r0.kind == StudyKind::Static;
        let has_trans_wf = r0.kind == StudyKind::Transient && r0.sample_count() >= 64;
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

        // Compact bordered dashboard header bar for plot controls
        egui::Frame::new()
            .fill(theme::panel_fill(dark))
            .stroke(Stroke::new(1.0, theme::border_default(dark)))
            .corner_radius(theme::r_md())
            .inner_margin(egui::Margin::symmetric(10, 6))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    if allow_xy {
                        segmented_toggle(ui, &mut self.xy_mode, &[(false, "Y vs time"), (true, "X vs Y")]);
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
                                        let clean_n = crate::app::rf_view::strip_trailing_unit(n, u);
                                        let lbl = if u.is_empty() || u == "-" {
                                            format!("{c}: {clean_n}")
                                        } else {
                                            format!("{c}: {clean_n} [{u}]")
                                        };
                                        if ui.selectable_label(sel, lbl).clicked() {
                                            self.xy_x_chan = Some((c.clone(), n.clone()));
                                        }
                                    }
                                });
                        }
                        ui.separator();
                    }
                    viewkit::toggle_chip(
                        ui,
                        &mut self.split_subplots,
                        "Split subplots",
                        "Draw each selected channel in its own card instead of grouping by unit",
                    );
                    viewkit::log_chip(ui, &mut self.log_y, "Y")
                        .on_hover_text("Logarithmic vertical axis (plots positive values on a base-10 log scale)");
                    if !self.xy_mode {
                        viewkit::toggle_chip(
                            ui,
                            &mut self.cursors_on,
                            "Cursors A/B",
                            "Interactive dual vertical cursors (drag A/B lines on the plot to measure Δx and Δy)",
                        );
                        if self.cursors_on && ui.small_button("Reset A/B").clicked() {
                            self.cursor_a = None;
                            self.cursor_b = None;
                        }
                    }
                    if static_x && arc_load_factor(r0).is_some() {
                        ui.separator();
                        ui.checkbox(&mut self.arc_lambda_x, "X axis: load factor λ")
                            .on_hover_text("Arc-length (Riks) study: plot against load factor λ or path point");
                    }
                    if has_trans_wf {
                        ui.separator();
                        let mut wf_on = viewer_layout::is_visible(&ctx, "plots", "waterfall", false);
                        if viewkit::toggle_chip(
                            ui,
                            &mut wf_on,
                            "Waterfall",
                            "Show an STFT time–frequency (or RPM–order) waterfall for the primary selected channel",
                        )
                        .changed()
                        {
                            viewer_layout::set_visible(&ctx, "plots", "waterfall", wf_on);
                        }
                    }
                });
            });
        ui.add_space(10.0);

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

        let show_charts = viewer_layout::is_visible(&ctx, "plots", "charts", true);
        let show_wf = has_trans_wf && viewer_layout::is_visible(&ctx, "plots", "waterfall", false);
        let show_ee = self.ee_on && !static_x && !self.fft && viewer_layout::is_visible(&ctx, "plots", "ee_table", true);
        let gap = 10.0_f32;
        let avail_w = ui.available_width();
        let cols: usize = viewer_layout::grid_columns(&ctx, "plots", groups.len(), avail_w, 760.0);
        let rows = groups.len().div_ceil(cols);
        let base_h = ((ui.available_height() - 48.0 * rows as f32 - gap * rows.saturating_sub(1) as f32) / rows.max(1) as f32)
            .clamp(190.0, if cols == 2 { 380.0 } else { 480.0 });
        let h = viewer_layout::scaled_height(&ctx, "plots", "charts", base_h, 150.0, 760.0);
        let reset = std::mem::take(&mut self.reset_plots);
        let ncases = results.iter().enumerate().filter(|(i, _)| self.case_on[*i]).count();
        let cursor = self.cursor_time(results);
        let arc_x = static_x && self.arc_lambda_x && arc_load_factor(r0).is_some();

        let static_is_time_series = static_x && {
            let t = r0.time_cow();
            let non_unit_time = t.len() > 2 && {
                let first = t.first().copied().unwrap_or(0.0);
                let last = t.last().copied().unwrap_or(0.0);
                first.is_finite()
                    && last.is_finite()
                    && (last - first) > 1.0
                    && !((first - 0.0).abs() < 1e-9 && (last - 1.0).abs() < 1e-9)
            };
            let has_time_curve = r0.curves.iter().any(|cv| {
                cv.x_unit.trim().eq_ignore_ascii_case("s")
                    || cv.x_name.trim().eq_ignore_ascii_case("time")
            });
            non_unit_time || has_time_curve
        };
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
        } else if static_is_time_series {
            ("t".into(), "s".into(), "time".into())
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

        if reset {
            self.plot_last_view.clear();
        }
        enum CursorSrc {
            Time { ci: usize, ch_idx: usize },
            Fft { ci: usize, ch_idx: usize },
            Pairs(Vec<[f64; 2]>),
        }
        struct CursorTrace {
            label: String,
            col: Color32,
            unit: String,
            ys_a: f64,
            ys_b: f64,
            src: CursorSrc,
        }
        let mut cursor_traces: Vec<CursorTrace> = vec![];
        let mut x_bounds_all: Option<(f64, f64)> = None;

        egui::ScrollArea::vertical().id_salt("plots_main_scroll").auto_shrink([false, false]).show(ui, |ui| {
            let inner_w = ui.available_width();
            let col_w = if cols == 2 { ((inner_w - gap) * 0.5).floor().max(320.0) } else { inner_w };

            let mut draw_card = |ui: &mut egui::Ui, gi: usize, grp: &PlotGroup| {
                let (unit, title_opt): (&str, Option<String>) = match grp {
                    PlotGroup::ByUnit(u) => (u.as_str(), None),
                    PlotGroup::SingleChannel(c, n, u) => (u.as_str(), Some(format!("{c} · {n}"))),
                };
                let ys = UnitSel::get(&ctx, unit);
                let prev_view = (!reset && !xy_mode).then(|| self.plot_last_view.get(&gi).copied()).flatten();
                let view_x_range = prev_view
                    .and_then(|(lo, hi, _)| (lo.is_finite() && hi.is_finite() && hi > lo).then_some((lo, hi)));
                let width_px = prev_view
                    .map(|(_, _, w)| w)
                    .unwrap_or_else(|| (((ui.available_width().max(128.0) / 16.0).ceil() as u32) * 16).clamp(128, 4096));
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

                // Precompute downsampled traces outside plot closure (cached by StoreKey, channel, units, x_range, width_px)
                let mut prepared: Vec<(String, Color32, LineStyle, Vec<[f64; 2]>)> = vec![];
                let mut si = 0usize;
                // (case, channel, label) of the plotted traces, for the card's export menu
                let mut menu_chans: Vec<(usize, usize, String)> = vec![];
                let fft_on = self.fft;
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
                        let (plot_pts, curve_xb, cursor_src) = if xy_mode {
                            let raw_pts = if let Some((xc, xn_ch)) = &xy_x_chan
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
                            };
                            let xb = finite_x_bounds(&raw_pts);
                            let pts = if log_y {
                                raw_pts
                                    .into_iter()
                                    .filter(|p| p[0].is_finite() && p[1].is_finite() && p[1] > 0.0)
                                    .map(|p| [p[0], p[1].log10()])
                                    .collect()
                            } else {
                                raw_pts
                            };
                            (pts, xb, None)
                        } else {
                            let arc_l = if arc_x { arc_load_factor(r) } else { None };
                            let mode: u8 = if arc_l.is_some() {
                                2
                            } else if self.fft {
                                1
                            } else {
                                0
                            };
                            let (x_min_bits, x_max_bits) =
                                view_x_range.map_or((0, 0), |(lo, hi)| (lo.to_bits(), hi.to_bits()));
                            let ckey = PlotCurveKey {
                                store_key: r.store_key(),
                                case_idx: ci,
                                channel_idx: k,
                                mode,
                                log_y,
                                x_a_bits: xs.a.to_bits(),
                                x_b_bits: xs.b.to_bits(),
                                y_a_bits: ys.a.to_bits(),
                                y_b_bits: ys.b.to_bits(),
                                x_min_bits,
                                x_max_bits,
                                width_px,
                            };
                            let cached = if let Some(hit) = self.plot_curve_cache.get_touch(&ckey) {
                                hit.clone()
                            } else {
                                let (pts, xb) = match mode {
                                    2 => {
                                        let l = arc_l.as_ref().unwrap();
                                        let yvals = r.channel_cow(k);
                                        downsample_minmax_series(l, &yvals, &xs, &ys, view_x_range, width_px, log_y)
                                    }
                                    1 => {
                                        let t = r.time_cow();
                                        let y = r.channel_cow(k);
                                        let spec = self.cached_fft(ci, k, r.store_key(), &t, &y);
                                        downsample_minmax_pairs(&spec, &xs, &ys, view_x_range, width_px, log_y)
                                    }
                                    _ => {
                                        let t = r.time_cow();
                                        let y = r.channel_cow(k);
                                        downsample_minmax_series(&t, &y, &xs, &ys, view_x_range, width_px, log_y)
                                    }
                                };
                                let bytes = pts.len() * std::mem::size_of::<[f64; 2]>() + 64;
                                let entry = CachedPlotCurve { pts, x_bounds: xb };
                                self.plot_curve_cache.insert(ckey, entry.clone(), bytes);
                                entry
                            };
                            let csrc = if cursors_on {
                                Some(match mode {
                                    2 => {
                                        let l = arc_l.unwrap_or_default();
                                        let yvals = r.channel_cow(k);
                                        CursorSrc::Pairs(ys.xy(
                                            &xs,
                                            l.iter()
                                                .zip(yvals.iter())
                                                .filter(|(x, y)| x.is_finite() && y.is_finite())
                                                .map(|(x, y)| (*x, *y)),
                                        ))
                                    }
                                    1 => CursorSrc::Fft { ci, ch_idx: k },
                                    _ => CursorSrc::Time { ci, ch_idx: k },
                                })
                            } else {
                                None
                            };
                            (cached.pts, cached.x_bounds, csrc)
                        };
                        if let Some((lo, hi)) = curve_xb {
                            x_bounds_all = Some(match x_bounds_all {
                                Some((a, b)) => (a.min(lo), b.max(hi)),
                                None => (lo, hi),
                            });
                        }
                        let label =
                            if ncases > 1 { format!("{c}: {n} — {}", r.case_name) } else { format!("{c}: {n}") };
                        menu_chans.push((ci, k, label.clone()));
                        let (col, style) = if ncases > 1 {
                            (
                                theme::series_line(ci, dark),
                                match si % 3 {
                                    0 => LineStyle::Solid,
                                    1 => LineStyle::dashed_dense(),
                                    _ => LineStyle::dotted_dense(),
                                },
                            )
                        } else {
                            // the color of the quantity's check mark, here and in the viewers
                            let slot = self.shared.borrow_mut().slot(&(c.clone(), n.clone()));
                            (theme::series_line(slot, dark), LineStyle::Solid)
                        };
                        if let Some(src) = cursor_src {
                            cursor_traces.push(CursorTrace {
                                label: label.clone(),
                                col,
                                unit: ys.shown.clone(),
                                ys_a: ys.a,
                                ys_b: ys.b,
                                src,
                            });
                        }
                        prepared.push((label, col, style, plot_pts));
                    }
                    if any {
                        si += 1;
                    }
                }

                let card_title = match &title_opt {
                    Some(t) => t.clone(),
                    None => {
                        if prepared.len() == 1 {
                            prepared[0].0.clone()
                        } else {
                            let names: Vec<&str> = prepared.iter().take(2).map(|p| p.0.as_str()).collect();
                            if prepared.len() > 2 {
                                format!("{} (+{} more)", names.join(", "), prepared.len() - 2)
                            } else {
                                names.join(", ")
                            }
                        }
                    }
                };
                let unit_badge = (!ys.shown.is_empty()).then_some(ys.shown.as_str());
                let trace_count = prepared.len();
                let mut card_reset = false;
                viewkit::chart_card(
                    ui,
                    &card_title,
                    unit_badge,
                    |ui| {
                        // full-resolution data in the shown units, built only when a menu item is used
                        viewkit::chart_menu(ui, &card_title, (xname_eff, xs.shown.as_str()), || {
                            menu_chans
                                .iter()
                                .map(|(ci, k, label)| {
                                    let r = &results[*ci];
                                    let y = r.channel_cow(*k);
                                    let pairs = |x: &[f64]| {
                                        ys.xy(
                                            &xs,
                                            x.iter()
                                                .zip(y.iter())
                                                .filter(|(x, y)| x.is_finite() && y.is_finite())
                                                .map(|(x, y)| (*x, *y)),
                                        )
                                    };
                                    let pts = if xy_mode {
                                        let xk = xy_x_chan.as_ref().and_then(|(xc, xn)| {
                                            r.channels.iter().position(|ch| &ch.comp == xc && &ch.name == xn)
                                        });
                                        xk.map_or_else(Vec::new, |xk| pairs(&r.channel_cow(xk)))
                                    } else if let Some(load) = if arc_x { arc_load_factor(r) } else { None } {
                                        pairs(&load)
                                    } else if fft_on {
                                        let spec = amplitude_spectrum(&r.time_cow(), &y);
                                        ys.xy(&xs, spec.iter().map(|p| (p[0], p[1])))
                                    } else {
                                        pairs(&r.time_cow())
                                    };
                                    viewkit::ChartSeries {
                                        name: label.clone(),
                                        unit: ys.shown.clone(),
                                        pts: std::sync::Arc::new(pts),
                                    }
                                })
                                .collect()
                        });
                        if ui.small_button("Fit").on_hover_text("Fit plot bounds to data").clicked() {
                            card_reset = true;
                        }
                        if trace_count > 1 {
                            ui.label(
                                RichText::new(format!("{trace_count} traces"))
                                    .size(theme::FONT_MIN)
                                    .color(theme::ink_muted(dark)),
                            );
                        }
                    },
                    |ui| {
                        let resp = viewkit::with_legend(ui, plot).show(ui, |pu| {
                            let group_id = (!xy_mode).then(|| egui::Id::unique(("time_cursor", self.fft, &xs.shown)));
                            let mut hv = Hover::begin(pu, group_id);
                            for (label, col, style, pts) in prepared {
                                hv.line(pu, label, col, 1.8, style, &ys.shown, pts);
                            }
                            hv
                        });
                        if !xy_mode {
                            let b = resp.transform.bounds();
                            let w =
                                (((resp.transform.frame().width().max(128.0) / 16.0).ceil() as u32) * 16).clamp(128, 4096);
                            let (lo, hi) = (b.min()[0], b.max()[0]);
                            if lo.is_finite() && hi.is_finite() && hi > lo {
                                self.plot_last_view.insert(gi, (lo, hi, w));
                            }
                        }

                        let has_multi_time = results
                            .get(self.anim_case.min(results.len().saturating_sub(1)))
                            .is_some_and(|r| r.sample_count() > 1);
                        if has_multi_time
                            && self.tab == RTab::Plots
                            && !self.fft
                            && !static_x
                            && !xy_mode
                        {
                            let t_line = if self.play_time.is_finite() {
                                self.play_time
                            } else {
                                cursor.unwrap_or(0.0)
                            };
                            viewkit::now_line_themed(ui, &resp.transform, xs.v(t_line));
                            // Alt+click on time-domain plots seeks the canonical physical playhead
                            let alt_click = resp.response.clicked()
                                && !resp.response.dragged()
                                && ui.input(|i| i.modifiers.alt);
                            if alt_click
                                && let Some(pos) = resp.response.interact_pointer_pos()
                                && resp.transform.frame().contains(pos)
                                && xs.a.abs() > 1e-30
                            {
                                let x_disp = resp.transform.value_from_position(pos).x;
                                let t_seek = (x_disp - xs.b) / xs.a;
                                if t_seek.is_finite() {
                                    self.play_time = t_seek;
                                    self.play_t = t_seek;
                                    let ci = self.anim_case.min(results.len().saturating_sub(1));
                                    let t_arr = results[ci].time_cow();
                                    self.frame = Self::frame_for_time(&t_arr, t_seek);
                                    self.playing = false;
                                    ui.ctx().request_repaint();
                                }
                            }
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
                                ("A", self.cursor_a, theme::accent(dark)),
                                ("B", self.cursor_b, theme::warn(dark)),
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
                                        painter.rect_filled(badge, CornerRadius::same(theme::r_sm()), col);
                                        painter.text(
                                            badge.center(),
                                            Align2::CENTER_CENTER,
                                            tag,
                                            FontId::proportional(theme::FONT_MIN),
                                            theme::on_solid(col),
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
                    },
                );
                if card_reset {
                    self.reset_plots = true;
                }
            };

            if !show_charts && !show_wf && !show_ee {
                ui.add_space(6.0);
                ui.label(RichText::new("All panels are hidden — use Layout ▾ to restore.").small().weak());
                return;
            }

            if show_charts {
                for row_start in (0..groups.len()).step_by(cols) {
                    if cols == 2 {
                        ui.horizontal_top(|ui| {
                            ui.spacing_mut().item_spacing.x = gap;
                            for col in 0..cols {
                                let gi = row_start + col;
                                if gi >= groups.len() {
                                    break;
                                }
                                ui.allocate_ui_with_layout(
                                    Vec2::new(col_w, 0.0),
                                    egui::Layout::top_down(egui::Align::Min),
                                    |ui| {
                                        ui.set_min_width(col_w);
                                        ui.set_max_width(col_w);
                                        draw_card(ui, gi, &groups[gi]);
                                    },
                                );
                            }
                        });
                    } else {
                        draw_card(ui, row_start, &groups[row_start]);
                    }
                    ui.add_space(gap);
                }
                viewer_layout::resize_height_handle(ui, "plots", "charts", h, base_h, 150.0, 760.0);
                ui.add_space(gap);
            }

            if show_wf {
                let wf_case = results
                    .iter()
                    .enumerate()
                    .filter(|(ci, _)| self.case_on[*ci])
                    .find(|(_, r)| r.kind == StudyKind::Transient && r.sample_count() >= 64);
                if let Some((ci, r_wf)) = wf_case
                    && let Some(ch_idx) = pick_waterfall_channel(r_wf, &selected_list)
                {
                    let ch = &r_wf.channels[ch_idx];
                    let rpm_idx = find_rpm_channel(r_wf, &ch.comp);
                    let wf_h = viewer_layout::scaled_height(&ctx, "plots", "waterfall", 260.0, 160.0, 620.0);
                    let sub = format!("{} · {}{}", ch.comp, ch.name, if rpm_idx.is_some() { " (RPM orders)" } else { "" });
                    viewkit::viz_card(
                        ui,
                        "STFT waterfall",
                        Some(&sub),
                        |ui| {
                            if !ch.unit.is_empty() {
                                ui.label(RichText::new(&ch.unit).monospace().size(11.0).color(theme::ink_muted(dark)));
                            }
                        },
                        |ui| {
                            if let Some(wf_data) = cached_signal_waterfall(&ctx, r_wf, "plots", ci, ch_idx, rpm_idx) {
                                waterfall::show_waterfall(ui, ("plots_wf", ci, ch_idx), &wf_data, wf_h, WaterfallStyle::Ridge3d);
                            } else {
                                ui.label(RichText::new("Not enough uniform samples for STFT waterfall.").small().weak());
                            }
                        },
                    );
                    viewer_layout::resize_height_handle(ui, "plots", "waterfall", wf_h, 260.0, 160.0, 620.0);
                    ui.add_space(gap);
                }
            }

            // Dual A/B cursor readout card
            if show_charts && cursors_on && let (Some(xa), Some(xb)) = (self.cursor_a, self.cursor_b) {
                let dx = xb - xa;
                let x_unit_str = if ord.on_axis() { "" } else { xs.shown.as_str() };
                let delta_sub = if dx.abs() > 1e-15 && x_unit_str == "s" {
                    format!("Δx = {} · 1/|Δx| = {} Hz", viewkit::fmt_unit(dx, x_unit_str), viewkit::fmt2(1.0 / dx.abs()))
                } else {
                    format!("Δx = {}", viewkit::fmt_unit(dx, x_unit_str))
                };
                let mut next_a = xa;
                let mut next_b = xb;
                let mut a_changed = false;
                let mut b_changed = false;
                viewkit::viz_card(
                    ui,
                    "Cursors A/B",
                    Some(&delta_sub),
                    |ui| {
                        if crate::app::numfield::bounded_drag(ui, &mut next_b, f64::NEG_INFINITY, f64::INFINITY, |dv| {
                            dv.speed((dx.abs() * 0.005).max(1e-6)).prefix("B = ").custom_formatter(|v, _| viewkit::fmt2(v))
                        })
                        .changed()
                        {
                            b_changed = true;
                        }
                        if crate::app::numfield::bounded_drag(ui, &mut next_a, f64::NEG_INFINITY, f64::INFINITY, |dv| {
                            dv.speed((dx.abs() * 0.005).max(1e-6)).prefix("A = ").custom_formatter(|v, _| viewkit::fmt2(v))
                        })
                        .changed()
                        {
                            a_changed = true;
                        }
                    },
                    |ui| {
                        let interp_pairs = |pts: &[[f64; 2]], x: f64| -> Option<f64> {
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
                        let interp_series = |t_raw: &[f64], y_raw: &[f64], x_disp: f64, ya_scale: f64, yb_off: f64| -> Option<f64> {
                            let n = t_raw.len().min(y_raw.len());
                            if n == 0 || xs.a.abs() < 1e-30 {
                                return None;
                            }
                            let t_q = (x_disp - xs.b) / xs.a;
                            let idx = t_raw[..n].partition_point(|&t| t < t_q);
                            let yv = if idx == 0 {
                                y_raw[0]
                            } else if idx >= n {
                                y_raw[n - 1]
                            } else {
                                let span = t_raw[idx] - t_raw[idx - 1];
                                let f = if span.abs() > 1e-30 { ((t_q - t_raw[idx - 1]) / span).clamp(0.0, 1.0) } else { 0.0 };
                                y_raw[idx - 1] + f * (y_raw[idx] - y_raw[idx - 1])
                            };
                            yv.is_finite().then(|| ya_scale * yv + yb_off)
                        };
                        egui::Grid::new("plots_ab_cursors").spacing([14.0, 4.0]).show(ui, |ui| {
                            ui.label(theme::medium("Trace").color(theme::ink_secondary(dark)));
                            ui.label(theme::medium("y(A)").color(theme::ink_secondary(dark)));
                            ui.label(theme::medium("y(B)").color(theme::ink_secondary(dark)));
                            ui.label(theme::medium("Δy = y(B) − y(A)").color(theme::ink_secondary(dark)));
                            ui.end_row();
                            for ct in &cursor_traces {
                                let (ya, yb) = match &ct.src {
                                    CursorSrc::Pairs(pts) => (interp_pairs(pts, xa), interp_pairs(pts, xb)),
                                    CursorSrc::Time { ci, ch_idx } => {
                                        let r = &results[*ci];
                                        let t = r.time_cow();
                                        let y = r.channel_cow(*ch_idx);
                                        (
                                            interp_series(&t, &y, xa, ct.ys_a, ct.ys_b),
                                            interp_series(&t, &y, xb, ct.ys_a, ct.ys_b),
                                        )
                                    }
                                    CursorSrc::Fft { ci, ch_idx } => {
                                        let r = &results[*ci];
                                        let t = r.time_cow();
                                        let y = r.channel_cow(*ch_idx);
                                        let spec = self.cached_fft(*ci, *ch_idx, r.store_key(), &t, &y);
                                        let eval = |x_disp: f64| -> Option<f64> {
                                            if spec.is_empty() || xs.a.abs() < 1e-30 {
                                                return None;
                                            }
                                            let f_q = (x_disp - xs.b) / xs.a;
                                            let yv = interp_pairs(&spec, f_q)?;
                                            yv.is_finite().then(|| ct.ys_a * yv + ct.ys_b)
                                        };
                                        (eval(xa), eval(xb))
                                    }
                                };
                                ui.label(RichText::new(&ct.label).color(theme::adapt_text_for_theme(ct.col, dark)));
                                ui.label(RichText::new(ya.map(|v| viewkit::fmt_unit(v, &ct.unit)).unwrap_or_else(|| "–".into())).monospace());
                                ui.label(RichText::new(yb.map(|v| viewkit::fmt_unit(v, &ct.unit)).unwrap_or_else(|| "–".into())).monospace());
                                ui.label(
                                    RichText::new(match (ya, yb) {
                                        (Some(a), Some(b)) => viewkit::fmt_unit(b - a, &ct.unit),
                                        _ => "–".into(),
                                    })
                                    .monospace(),
                                );
                                ui.end_row();
                            }
                        });
                    },
                );
                if a_changed {
                    self.cursor_a = Some(next_a);
                }
                if b_changed {
                    self.cursor_b = Some(next_b);
                }
                ui.add_space(gap);
            }

            if show_ee {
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
                            color: theme::series_line(n, dark),
                            st,
                        });
                    }
                }
                let ee_h = viewer_layout::scaled_height(&ctx, "plots", "ee_table", 300.0, 140.0, 620.0);
                viewkit::viz_card(
                    ui,
                    "Periodic readouts",
                    Some("Mean, RMS, ripple, fundamental, and THD"),
                    |_| {},
                    |ui| {
                        viewkit::ee_table(ui, "plots_ee", &rows, ee_h);
                    },
                );
                viewer_layout::resize_height_handle(ui, "plots", "ee_table", ee_h, 300.0, 140.0, 620.0);
            }
        });
    }

    /// DOE grids, marching-squares iso-contours with inline labels, case markers, axis ticks,
    /// vertical colorbar legend, and interactive hover readout.
    pub(super) fn contour_plot(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let dark = ui.visuals().dark_mode;
        egui::Frame::new()
            .fill(theme::page_fill(dark))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                ui.set_min_size(ui.available_size());
                self.contour_plot_inner(ui, results);
            });
    }

    fn contour_plot_inner(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let dark = ui.visuals().dark_mode;
        if self.case_params.len() < 2 || results.len() < 2 {
            viewkit::empty_state(
                ui,
                views::SURFACE,
                "2D contour map unavailable",
                "Requires at least 2 simulated cases and 2 numeric case parameters.",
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

        // Controls toolbar card for X, Y, Z, Stat, Colormap, Contour levels, and overlays
        egui::Frame::new()
            .fill(theme::panel_fill(dark))
            .stroke(Stroke::new(1.0, theme::border_default(dark)))
            .corner_radius(theme::r_md())
            .inner_margin(egui::Margin::symmetric(10, 6))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    ui.label(theme::medium("X:").color(theme::ink_secondary(dark)));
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

                    ui.label(theme::medium("Y:").color(theme::ink_secondary(dark)));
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

                    ui.label(theme::medium("Z:").color(theme::ink_secondary(dark)));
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

                    egui::ComboBox::from_id_salt("contour_cmap").selected_text(self.contour.cmap.label()).width(98.0).show_ui(
                        ui,
                        |ui| {
                            for c in omp::colormap::Colormap::ALL {
                                ui.selectable_value(&mut self.contour.cmap, c, c.label());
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
                    ui.separator();
                    if ui.small_button("−").on_hover_text("Zoom out").clicked() {
                        self.contour.zoom = (self.contour.zoom / 1.25).clamp(0.5, 16.0);
                    }
                    if ui.small_button("+").on_hover_text(format!("Zoom in (or pinch / {}scroll / right-drag box)", viewkit::cmd_key())).clicked() {
                        self.contour.zoom = (self.contour.zoom * 1.25).clamp(0.5, 16.0);
                    }
                    if ui.small_button("Fit").on_hover_text("Reset pan and zoom (or double-click map)").clicked() {
                        self.contour.pan = [0.0, 0.0];
                        self.contour.zoom = 1.0;
                    }
                });
            });
        ui.add_space(10.0);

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
                    let rgb = omp::colormap::eval_rgb(self.contour.cmap, t);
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

        let card_resp = egui::Frame::new()
            .fill(theme::panel_fill(dark))
            .stroke(Stroke::new(1.0, theme::border_default(dark)))
            .corner_radius(theme::r_md())
            .inner_margin(egui::Margin::same(6))
            .show(ui, |ui| {
                let avail = ui.available_size().max(Vec2::new(300.0, 240.0));
                ui.allocate_exact_size(avail, egui::Sense::click_and_drag())
            });
        let (outer, resp) = card_resp.inner;
        let painter = ui.painter_at(outer);
        painter.rect_filled(outer, CornerRadius::same(theme::r_sm()), bg);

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

        // Interactive zoom (pinch / Ctrl+Cmd+scroll), right-drag box zoom, left-drag pan & double-click reset
        if resp.double_clicked() {
            self.contour.pan = [0.0, 0.0];
            self.contour.zoom = 1.0;
        }
        if resp.hovered() {
            let zd = ui.input(|i| i.zoom_delta());
            if zd.is_finite() && (zd - 1.0).abs() > 1e-3 {
                self.contour.zoom = (self.contour.zoom * zd as f64).clamp(0.5, 16.0);
            }
        }
        let box_id = egui::Id::unique("contour_box_zoom_start");
        if resp.drag_started_by(egui::PointerButton::Secondary)
            && let Some(p) = resp.interact_pointer_pos()
            && plot_rect.contains(p)
        {
            ui.ctx().data_mut(|m| m.insert_temp(box_id, p));
        }
        let box_start = ui.ctx().data(|m| m.get_temp::<Pos2>(box_id));
        if let Some(p0) = box_start {
            if let Some(p1) = ui.input(|i| i.pointer.interact_pos()) {
                let b = Rect::from_two_pos(p0, p1).intersect(plot_rect);
                if resp.drag_stopped_by(egui::PointerButton::Secondary) {
                    ui.ctx().data_mut(|m| m.remove_temp::<Pos2>(box_id));
                    if b.width() > 8.0 && b.height() > 8.0 {
                        let frac_w = (b.width() / plot_rect.width()) as f64;
                        let frac_h = (b.height() / plot_rect.height()) as f64;
                        let cur_span = 1.0 / zoom;
                        let cu = (b.center().x - plot_rect.left()) as f64 / plot_rect.width() as f64;
                        let cv = 1.0 - (b.center().y - plot_rect.top()) as f64 / plot_rect.height() as f64;
                        let u_center = (0.5 - 0.5 * cur_span + self.contour.pan[0]) + cu * cur_span;
                        let v_center = (0.5 - 0.5 * cur_span + self.contour.pan[1]) + cv * cur_span;
                        self.contour.pan[0] = (u_center - 0.5).clamp(-0.6, 0.6);
                        self.contour.pan[1] = (v_center - 0.5).clamp(-0.6, 0.6);
                        let new_zoom = zoom / frac_w.max(frac_h).max(0.05);
                        self.contour.zoom = new_zoom.clamp(0.5, 16.0);
                    }
                } else {
                    painter.rect_stroke(
                        b,
                        CornerRadius::ZERO,
                        Stroke::new(1.5, theme::accent(dark)),
                        StrokeKind::Inside,
                    );
                    painter.rect_filled(b, CornerRadius::ZERO, theme::accent(dark).gamma_multiply(0.12));
                }
            } else {
                ui.ctx().data_mut(|m| m.remove_temp::<Pos2>(box_id));
            }
        } else if resp.dragged_by(egui::PointerButton::Primary) {
            let d = resp.drag_delta();
            self.contour.pan[0] =
                (self.contour.pan[0] - (d.x as f64 / plot_rect.width() as f64) / zoom).clamp(-0.6, 0.6);
            self.contour.pan[1] =
                (self.contour.pan[1] + (d.y as f64 / plot_rect.height() as f64) / zoom).clamp(-0.6, 0.6);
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
            let rgb = omp::colormap::eval_rgb(self.contour.cmap, lv.t as f64);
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
            let rgb = omp::colormap::eval_rgb(self.contour.cmap, (0.5 * (t0 + t1)) as f64);
            painter.rect_filled(
                Rect::from_min_max(Pos2::new(bar.left(), y0), Pos2::new(bar.right(), y1)),
                0.0,
                Color32::from_rgb(rgb[0], rgb[1], rgb[2]),
            );
        }
        // Mark iso-contour levels on the colorbar
        for lv in &cache.levels {
            let sy = bar.bottom() - lv.t * bar_h;
            let rgb = omp::colormap::eval_rgb(self.contour.cmap, lv.t as f64);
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
        egui::Frame::new()
            .fill(theme::page_fill(dark))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                ui.set_min_size(ui.available_size());
                self.spectra_inner(ui, results);
            });
    }

    fn spectra_inner(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let dark = ui.visuals().dark_mode;
        let reset = std::mem::take(&mut self.reset_plots);
        let has_pairs = results.iter().any(|r| !freq_groups(r).is_empty());
        if !has_pairs {
            self.spec_mode = SpecMode::Amplitude;
        }
        let scale_id = egui::Id::unique("res_spec_amp_scale");
        let mut amp_scale = ui.ctx().data_mut(|d| d.get_temp::<SpecAmpScale>(scale_id)).unwrap_or_default();

        // Compact dashboard header bar
        egui::Frame::new()
            .fill(theme::panel_fill(dark))
            .stroke(Stroke::new(1.0, theme::border_default(dark)))
            .corner_radius(theme::r_md())
            .inner_margin(egui::Margin::symmetric(10, 6))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    if has_pairs {
                        segmented_toggle(
                            ui,
                            &mut self.spec_mode,
                            &[(SpecMode::Amplitude, "Spectra"), (SpecMode::Bode, "Bode"), (SpecMode::Nyquist, "Nyquist")],
                        );
                        if self.spec_mode != SpecMode::Amplitude {
                            ui.separator();
                            ui.label(theme::medium("Reference").color(theme::ink_secondary(dark)));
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
                            let cur = self
                                .spec_ref
                                .as_ref()
                                .map(|(c, b)| format!("{c}: {b}"))
                                .unwrap_or_else(|| "None (absolute)".into());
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
                                    if ui
                                        .selectable_label(self.spec_ref.as_ref() == Some(g), format!("{}: {}", g.0, g.1))
                                        .clicked()
                                    {
                                        self.spec_ref = Some(g.clone());
                                    }
                                }
                            })
                            .response
                            .on_hover_text("Transfer function: every selected response divided by this one (H = X / ref), amplitude ratio in dB and phase difference");
                        }
                    } else {
                        ui.label(theme::semibold("Frequency spectra").size(13.0).color(theme::ink_primary(dark)));
                    }
                    if self.spec_mode == SpecMode::Amplitude {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if segmented_toggle(
                                ui,
                                &mut amp_scale,
                                &[(SpecAmpScale::Linear, "Linear"), (SpecAmpScale::Log, "Log"), (SpecAmpScale::Db, "dB")],
                            ) {
                                ui.ctx().data_mut(|d| d.insert_temp(scale_id, amp_scale));
                            }
                            ui.label(RichText::new("Scale").size(11.5).color(theme::ink_muted(dark)));
                        });
                    }
                });
            });
        ui.add_space(10.0);

        let has_harm_3d = results
            .get(self.anim_case.min(results.len().saturating_sub(1)))
            .is_some_and(|r| !r.harmonics.is_empty() && !r.visuals.is_empty());
        if has_harm_3d {
            viewkit::in_3d_row(ui, &[("Harmonic response", "displacement")]);
            ui.add_space(6.0);
        }
        let ctx = ui.ctx().clone();
        let show_campbell = viewer_layout::is_visible(&ctx, "spectra", "campbell", true);
        let show_spectra = viewer_layout::is_visible(&ctx, "spectra", "spectra", true);
        let show_waterfall = viewer_layout::is_visible(&ctx, "spectra", "waterfall", true);
        // Campbell RPM–Order / Gear Whine section when gear_nvh or order curves are present
        let campbell_curves: Vec<(&str, &omp::run::Curve)> = results
            .iter()
            .enumerate()
            .filter(|(ci, _)| self.case_on.get(*ci).copied().unwrap_or(true))
            .flat_map(|(_, r)| r.curves.iter().map(move |c| (r.case_name.as_str(), c)))
            .filter(|(_, c)| {
                let comp = c.comp.to_ascii_lowercase();
                let name = c.name.to_ascii_lowercase();
                let x = c.x_name.to_ascii_lowercase();
                comp.contains("nvh")
                    || comp.contains("campbell")
                    || name.contains("campbell")
                    || name.contains("order")
                    || name.contains("whine")
                    || (x.contains("rpm") && (name.contains("hz") || name.contains("db") || name.contains("gmf")))
            })
            .collect();
        if !campbell_curves.is_empty() && show_campbell {
            let camp_h = viewer_layout::scaled_height(&ctx, "spectra", "campbell", 240.0, 140.0, 560.0);
            viewkit::chart_card(
                ui,
                "Campbell RPM–Order / Gear Whine",
                Some("order & whine response curves"),
                |_| {},
                |ui| {
                    let resp = viewkit::with_legend(ui, viewkit::plot("campbell_rpm_order").height(camp_h)).show(
                        ui,
                        |pu| {
                            let mut hv = Hover::begin(pu, None);
                            for (idx, (cname, c)) in campbell_curves.iter().enumerate() {
                                let pts: Vec<[f64; 2]> = c
                                    .x
                                    .iter()
                                    .zip(&c.y)
                                    .filter(|(x, y)| x.is_finite() && y.is_finite())
                                    .map(|(&x, &y)| [x, y])
                                    .collect();
                                if !pts.is_empty() {
                                    let lbl = format!("{cname} · {}: {}", c.comp, c.name);
                                    hv.line(pu, lbl, theme::series_line(idx, dark), 1.8, LineStyle::Solid, &c.unit, pts);
                                }
                            }
                            hv
                        },
                    );
                    resp.inner.paint(ui, &resp.transform, "RPM", "rpm");
                },
            );
            viewer_layout::resize_height_handle(ui, "spectra", "campbell", camp_h, 240.0, 140.0, 560.0);
            ui.add_space(10.0);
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
        let active_ci = self.anim_case.min(results.len().saturating_sub(1));
        let has_trans_wf = results
            .get(active_ci)
            .is_some_and(|r| r.kind == StudyKind::Transient && r.sample_count() >= 64);
        let on = |s: &omp::wbm_link::Spectrum| self.spec_sel.contains(&(s.comp.clone(), s.name.clone()));
        let any_spec_selected = results
            .iter()
            .enumerate()
            .filter(|(ci, _)| self.case_on[*ci])
            .flat_map(|(_, r)| r.spectra.iter())
            .any(on);
        if !any_spec_selected && !(has_trans_wf && show_waterfall) {
            if !show_spectra && !show_waterfall {
                ui.label(RichText::new("All panels are hidden — use Layout ▾ to restore.").small().weak());
            } else {
                viewkit::empty_state(ui, views::SPECTRUM, "No spectra selected", "Select spectra in the tree on the left.");
            }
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
        let gap = 10.0_f32;
        let has_waterfall = (ncases >= 2 && !units.is_empty()) || has_trans_wf;
        let avail_w = ui.available_width();
        let cols: usize = viewer_layout::grid_columns(&ctx, "spectra", units.len(), avail_w, 760.0);
        let rows = units.len().div_ceil(cols);
        let wf_reserve = if has_waterfall && show_waterfall { 240.0 } else { 0.0 };
        let base_h = ((ui.available_height() - wf_reserve - 48.0 * rows as f32 - gap * rows.saturating_sub(1) as f32)
            / rows.max(1) as f32)
            .clamp(190.0, 380.0);
        let h = viewer_layout::scaled_height(&ctx, "spectra", "spectra", base_h, 150.0, 640.0);
        let ord = Orders::get(&ctx);
        let xs = ord.x_sel(&UnitSel::get(&ctx, "Hz"));

        let mut any_spec_reset = false;
        egui::ScrollArea::vertical().id_salt("spec_amp_scroll").auto_shrink([false, false]).show(ui, |ui| {
            let inner_w = ui.available_width();
            let col_w = if cols == 2 { ((inner_w - gap) * 0.5).floor().max(320.0) } else { inner_w };

            let mut draw_spec_card = |ui: &mut egui::Ui, ui_idx: usize, unit: &str| {
                let ys = UnitSel::get(&ctx, unit);
                let is_already_db = unit.eq_ignore_ascii_case("db") || unit.eq_ignore_ascii_case("dba");
                let eff_scale = if amp_scale == SpecAmpScale::Db && is_already_db {
                    SpecAmpScale::Linear
                } else {
                    amp_scale
                };
                let y_disp_unit = match amp_scale {
                    SpecAmpScale::Db => "dB",
                    _ => ys.shown.as_str(),
                };
                let mut seen: Vec<(String, String)> = vec![];
                let mut traces: Vec<(String, Color32, LineStyle, Vec<[f64; 2]>)> = vec![];
                let mut menu_specs = vec![];
                for (ci, r) in results.iter().enumerate() {
                    if !self.case_on[ci] {
                        continue;
                    }
                    for s in r.spectra.iter().filter(|s| s.unit == unit && on(s)) {
                        let k = (s.comp.clone(), s.name.clone());
                        if !seen.contains(&k) {
                            seen.push(k.clone());
                        }
                        let si = seen.iter().position(|x| *x == k).unwrap_or(0);
                        let raw_pts = ys.xy(
                            &xs,
                            s.freq.iter().zip(&s.data).filter(|(_, y)| y.is_finite()).map(|(f, y)| (*f, *y)),
                        );
                        let pts: Vec<[f64; 2]> = match eff_scale {
                            SpecAmpScale::Linear => raw_pts,
                            SpecAmpScale::Log => raw_pts
                                .into_iter()
                                .filter(|p| p[0].is_finite() && p[1].is_finite() && p[1] > 0.0)
                                .map(|p| [p[0], p[1].log10()])
                                .collect(),
                            SpecAmpScale::Db => raw_pts
                                .into_iter()
                                .filter(|p| p[0].is_finite() && p[1].is_finite())
                                .map(|p| [p[0], 20.0 * p[1].abs().max(1e-20).log10()])
                                .collect(),
                        };
                        let label = if ncases > 1 {
                            format!("{}: {} — {}", s.comp, s.name, r.case_name)
                        } else {
                            format!("{}: {}", s.comp, s.name)
                        };
                        let (col, style) = if ncases > 1 {
                            (
                                theme::series_line(ci, dark),
                                match si % 3 {
                                    0 => LineStyle::Solid,
                                    1 => LineStyle::dashed_dense(),
                                    _ => LineStyle::dotted_dense(),
                                },
                            )
                        } else {
                            (theme::series_line(si, dark), LineStyle::Solid)
                        };
                        menu_specs.push((label.clone(), s));
                        traces.push((label, col, style, pts));
                    }
                }
                let card_title = if seen.len() == 1 {
                    format!("{} · {}", seen[0].0, seen[0].1)
                } else {
                    let names: Vec<String> = seen.iter().take(2).map(|(c, n)| format!("{c} · {n}")).collect();
                    if seen.len() > 2 {
                        format!("{} (+{} more)", names.join(", "), seen.len() - 2)
                    } else if !names.is_empty() {
                        names.join(", ")
                    } else {
                        "Spectrum".to_string()
                    }
                };
                let unit_badge = (!y_disp_unit.is_empty()).then_some(y_disp_unit);
                let trace_count = traces.len();
                let mut card_reset = false;
                let scale_tag = match eff_scale {
                    SpecAmpScale::Linear => 0u8,
                    SpecAmpScale::Log => 1u8,
                    SpecAmpScale::Db => 2u8,
                };
                viewkit::chart_card(
                    ui,
                    &card_title,
                    unit_badge,
                    |ui| {
                        let x = if ord.on_axis() { ("order", "") } else { ("frequency", xs.shown.as_str()) };
                        viewkit::chart_menu(ui, &card_title, x, || {
                            menu_specs
                                .iter()
                                .map(|(label, s)| viewkit::ChartSeries {
                                    name: label.clone(),
                                    unit: ys.shown.clone(),
                                    pts: std::sync::Arc::new(ys.xy(
                                        &xs,
                                        s.freq
                                            .iter()
                                            .zip(&s.data)
                                            .filter(|(_, y)| y.is_finite())
                                            .map(|(f, y)| (*f, *y)),
                                    )),
                                })
                                .collect()
                        });
                        if ui.small_button("Fit").on_hover_text("Fit spectrum plot bounds to data").clicked() {
                            card_reset = true;
                        }
                        if trace_count > 1 {
                            ui.label(
                                RichText::new(format!("{trace_count} traces"))
                                    .size(theme::FONT_MIN)
                                    .color(theme::ink_muted(dark)),
                            );
                        }
                    },
                    |ui| {
                        let mut plot = viewkit::plot((
                            "spec",
                            ui_idx,
                            unit,
                            scale_tag,
                            &xs.shown,
                            &ys.shown,
                            if ord.on_axis() { ord.f0.to_bits() } else { 0 },
                        ))
                        .height(h);
                        if eff_scale == SpecAmpScale::Log {
                            plot = plot.y_axis_formatter(|m, _| {
                                let v = 10f64.powf(m.value);
                                if v.is_finite() { viewkit::fmt2(v) } else { String::new() }
                            });
                        }
                        if reset {
                            plot = plot.reset();
                        }
                        let resp = viewkit::with_legend(ui, plot).show(ui, |pu| {
                            let mut hv = Hover::begin(pu, None);
                            for (label, col, style, pts) in traces {
                                hv.line(pu, label, col, 1.8, style, y_disp_unit, pts);
                            }
                            hv
                        });
                        viewkit::order_lines(ui, &resp.transform, &ord, &xs);
                        let x_lbl = if ord.on_axis() { "order" } else { "f" };
                        let x_u = if ord.on_axis() { "" } else { &xs.shown };
                        if eff_scale == SpecAmpScale::Log {
                            resp.inner.paint_with(ui, &resp.transform, x_lbl, x_u, &|x| x, &|y| 10f64.powf(y));
                        } else {
                            resp.inner.paint(ui, &resp.transform, x_lbl, x_u);
                        }
                        let y_chip_lbl = match eff_scale {
                            SpecAmpScale::Log => "log₁₀",
                            SpecAmpScale::Db => "20 log₁₀",
                            SpecAmpScale::Linear => "",
                        };
                        viewkit::axis_chips(
                            ui,
                            &resp.response,
                            &resp.transform,
                            Some(if ord.on_axis() { ("order", "") } else { ("frequency", "Hz") }),
                            Some((y_chip_lbl, if eff_scale == SpecAmpScale::Db { "" } else { unit })),
                        );
                    },
                );
                if card_reset {
                    any_spec_reset = true;
                }
            };

            if show_spectra && !units.is_empty() {
                for row_start in (0..units.len()).step_by(cols) {
                    if cols == 2 {
                        ui.horizontal_top(|ui| {
                            ui.spacing_mut().item_spacing.x = gap;
                            for col in 0..cols {
                                let idx = row_start + col;
                                if idx >= units.len() {
                                    break;
                                }
                                ui.allocate_ui_with_layout(
                                    Vec2::new(col_w, 0.0),
                                    egui::Layout::top_down(egui::Align::Min),
                                    |ui| {
                                        ui.set_min_width(col_w);
                                        ui.set_max_width(col_w);
                                        draw_spec_card(ui, idx, &units[idx]);
                                    },
                                );
                            }
                        });
                    } else {
                        draw_spec_card(ui, row_start, &units[row_start]);
                    }
                    ui.add_space(gap);
                }
                viewer_layout::resize_height_handle(ui, "spectra", "spectra", h, base_h, 150.0, 640.0);
                ui.add_space(gap);
            }

            // Multi-case spectra waterfall or single-case transient STFT / order waterfall
            if has_waterfall && show_waterfall {
                self.spectra_waterfall_card(ui, results, units.first().map(String::as_str), amp_scale, &xs, &ord);
            } else if !show_spectra && !( !campbell_curves.is_empty() && show_campbell ) {
                ui.add_space(6.0);
                ui.label(RichText::new("All panels are hidden — use Layout ▾ to restore.").small().weak());
            }
        });
        if any_spec_reset {
            self.reset_plots = true;
        }
    }

    /// Multi-case spectra waterfall or single-case transient STFT / order waterfall card.
    fn spectra_waterfall_card(
        &self,
        ui: &mut egui::Ui,
        results: &[CaseResult],
        unit_opt: Option<&str>,
        amp_scale: SpecAmpScale,
        xs: &UnitSel,
        ord: &Orders,
    ) {
        let dark = ui.visuals().dark_mode;
        let ctx = ui.ctx().clone();
        let wf_h = viewer_layout::scaled_height(&ctx, "spectra", "waterfall", 280.0, 160.0, 640.0);

        // Try multi-case spectra waterfall first when a selected spectrum spans >= 2 enabled cases
        if let Some(unit) = unit_opt {
            let ys = UnitSel::get(&ctx, unit);
            let is_already_db = unit.eq_ignore_ascii_case("db") || unit.eq_ignore_ascii_case("dba");
            let use_db = amp_scale == SpecAmpScale::Db && !is_already_db;
            let z_unit = if amp_scale == SpecAmpScale::Db { "dB".to_string() } else { ys.shown.clone() };

            let target_opt = self.spec_sel.iter().find(|(c, n)| {
                results
                    .iter()
                    .enumerate()
                    .filter(|(ci, _)| self.case_on[*ci])
                    .filter(|(_, r)| {
                        r.spectra.iter().any(|s| &s.comp == c && &s.name == n && s.unit == unit && s.freq.len() >= 2)
                    })
                    .count()
                    >= 2
            });

            if let Some(target) = target_opt {
                let mut rows_src: Vec<(&str, &omp::wbm_link::Spectrum)> = vec![];
                for (ci, r) in results.iter().enumerate() {
                    if !self.case_on[ci] {
                        continue;
                    }
                    if let Some(sp) = r
                        .spectra
                        .iter()
                        .find(|s| s.comp == target.0 && s.name == target.1 && s.unit == unit && s.freq.len() >= 2)
                    {
                        rows_src.push((r.case_name.as_str(), sp));
                    }
                }
                if rows_src.len() >= 2 {
                    let cache_key = viewkit::hash_with(|h| {
                        use std::hash::Hash;
                        target.hash(h);
                        unit.hash(h);
                        use_db.hash(h);
                        xs.shown.hash(h);
                        ys.shown.hash(h);
                        ord.on_axis().hash(h);
                        if ord.on_axis() {
                            ord.f0.to_bits().hash(h);
                        }
                        for (cname, sp) in &rows_src {
                            cname.hash(h);
                            sp.freq.len().hash(h);
                            sp.data.len().hash(h);
                            if let Some(&v) = sp.data.first() {
                                v.to_bits().hash(h);
                            }
                            if let Some(&v) = sp.data.last() {
                                v.to_bits().hash(h);
                            }
                        }
                    });
                    let wf_id = egui::Id::unique("res_spec_waterfall_cache_v2");
                    let wf_data = if let Some(hit) =
                        ctx.data(|d| d.get_temp::<CachedWaterfall>(wf_id)).filter(|c| c.key == cache_key)
                    {
                        Some(hit.data)
                    } else {
                        let x_lbl = if ord.on_axis() { "Order" } else { "Frequency" };
                        let x_u = if ord.on_axis() { "" } else { xs.shown.as_str() };
                        let title = format!("{} · {}", target.0, target.1);
                        let slices: Vec<(String, f64, Vec<[f64; 2]>)> = rows_src
                            .iter()
                            .enumerate()
                            .map(|(iy, (cname, sp))| {
                                let pts: Vec<[f64; 2]> = sp
                                    .freq
                                    .iter()
                                    .zip(&sp.data)
                                    .filter_map(|(&f, &y)| {
                                        if !f.is_finite() || !y.is_finite() {
                                            return None;
                                        }
                                        let xv = xs.v(f);
                                        let yv = ys.v(y);
                                        let zv = if use_db { 20.0 * yv.abs().max(1e-20).log10() } else { yv };
                                        (xv.is_finite() && zv.is_finite()).then_some([xv, zv])
                                    })
                                    .collect();
                                ((*cname).to_string(), iy as f64, pts)
                            })
                            .collect();
                        let built = waterfall::from_slice_series(
                            &title,
                            x_lbl,
                            x_u,
                            "Case",
                            "",
                            &target.1,
                            &z_unit,
                            &slices,
                            use_db || is_already_db,
                        )
                        .map(Arc::new);
                        if let Some(ref wf) = built {
                            ctx.data_mut(|d| d.insert_temp(wf_id, CachedWaterfall { key: cache_key, data: Arc::clone(wf) }));
                        }
                        built
                    };
                    if let Some(wf) = wf_data {
                        let sub = format!("{} · {} across {} cases", target.0, target.1, rows_src.len());
                        viewkit::viz_card(
                            ui,
                            "Spectra waterfall",
                            Some(&sub),
                            |ui| {
                                if !z_unit.is_empty() {
                                    ui.label(RichText::new(&z_unit).monospace().size(11.0).color(theme::ink_muted(dark)));
                                }
                            },
                            |ui| {
                                waterfall::show_waterfall(
                                    ui,
                                    ("spec_wf_multi", target.0.as_str(), target.1.as_str()),
                                    &wf,
                                    wf_h,
                                    WaterfallStyle::Ridge3d,
                                );
                            },
                        );
                        viewer_layout::resize_height_handle(ui, "spectra", "waterfall", wf_h, 280.0, 160.0, 640.0);
                        return;
                    }
                }
            }
        }

        // Fallback: single-case transient STFT / RPM-order waterfall
        let active_ci = self.anim_case.min(results.len().saturating_sub(1));
        let Some(r) = results.get(active_ci) else { return };
        if r.kind != StudyKind::Transient || r.sample_count() < 64 {
            return;
        }
        let sel_vec: Vec<(String, String)> = self.selected.iter().cloned().collect();
        let Some(ch_idx) = pick_waterfall_channel(r, &sel_vec) else { return };
        let ch = &r.channels[ch_idx];
        let rpm_idx = find_rpm_channel(r, &ch.comp);
        let sub = format!(
            "{} · {}{}",
            ch.comp,
            ch.name,
            if rpm_idx.is_some() { " (RPM orders)" } else { "" }
        );
        viewkit::viz_card(
            ui,
            "Transient STFT / order waterfall",
            Some(&sub),
            |ui| {
                if !ch.unit.is_empty() {
                    ui.label(RichText::new(&ch.unit).monospace().size(11.0).color(theme::ink_muted(dark)));
                }
            },
            |ui| {
                if let Some(wf) = cached_signal_waterfall(&ctx, r, "spectra", active_ci, ch_idx, rpm_idx) {
                    waterfall::show_waterfall(ui, ("spec_wf_trans", active_ci, ch_idx), &wf, wf_h, WaterfallStyle::Ridge3d);
                } else {
                    ui.label(RichText::new("Not enough uniform samples for STFT waterfall.").small().weak());
                }
            },
        );
        viewer_layout::resize_height_handle(ui, "spectra", "waterfall", wf_h, 280.0, 160.0, 640.0);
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
                curves.push(viewkit::FreqCurve { label, f, z, color: theme::series_line(curves.len(), dark) });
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
        let ref_sub = self.spec_ref.as_ref().map(|(c, b)| format!("ref: {c} · {b}"));
        let h = (ui.available_height() - 56.0).max(260.0);
        let active_ci = self.anim_case.min(results.len().saturating_sub(1));
        let now_f: Option<f64> = self
            .harm
            .as_ref()
            .and_then(|hv| results.get(active_ci)?.harmonics.get(hv.freq).map(|hm| hm.freq));
        let mut card_reset = false;
        let mut clicked_f: Option<f64> = None;
        if self.spec_mode == SpecMode::Bode {
            egui::ScrollArea::vertical().id_salt("spec_bode_scroll").auto_shrink([false, false]).show(ui, |ui| {
                viewkit::chart_card(
                    ui,
                    "Bode response",
                    ref_sub.as_deref(),
                    |ui| {
                        if ui.small_button("Fit").on_hover_text("Fit Bode plot bounds to data").clicked() {
                            card_reset = true;
                        }
                    },
                    |ui| {
                        clicked_f = viewkit::bode_ex_click(ui, "spec_bode", &curves, now_f, h, reset);
                    },
                );
            });
        } else {
            let unit = if self.spec_ref.is_none() && units.windows(2).all(|w| w[0] == w[1]) {
                units.first().cloned().unwrap_or_default()
            } else {
                String::new()
            };
            viewkit::chart_card(
                ui,
                "Nyquist diagram",
                ref_sub.as_deref().or((!unit.is_empty()).then_some(unit.as_str())),
                |ui| {
                    if ui.small_button("Fit").on_hover_text("Fit Nyquist plot bounds to data").clicked() {
                        card_reset = true;
                    }
                },
                |ui| {
                    clicked_f = viewkit::nyquist_ex_click(
                        ui,
                        "spec_nyq",
                        &curves,
                        &unit,
                        now_f,
                        ui.available_width().min(h * 1.5),
                        h,
                        reset,
                    );
                },
            );
        }
        if let Some(f_hz) = clicked_f
            && let Some(r) = results.get(active_ci)
            && !r.harmonics.is_empty()
        {
            let best_i = r
                .harmonics
                .iter()
                .enumerate()
                .min_by(|a, b| (a.1.freq - f_hz).abs().total_cmp(&(b.1.freq - f_hz).abs()))
                .map(|(i, _)| i)
                .unwrap_or(0);
            self.harm.get_or_insert_with(Default::default).freq = best_i;
            ui.ctx().request_repaint();
        }
        if card_reset {
            self.reset_plots = true;
        }
    }
}

fn finite_x_bounds(pts: &[[f64; 2]]) -> Option<(f64, f64)> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for p in pts {
        if p[0].is_finite() {
            lo = lo.min(p[0]);
            hi = hi.max(p[0]);
        }
    }
    (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
}

use crate::app::viewkit::bucket_minmax_emit;

/// Downsamples a 1D `(t, y)` curve into a min/max envelope when it exceeds `2 * width_px`.
///
/// Inside the visible X window `x_range` (if zoomed), allocates `width_px` full-resolution columns
/// (2 points/column ordered in time). Outside the visible window, keeps 64 coarse envelope columns
/// per side so `egui_plot` double-click auto-fit always recovers exact global bounds.
fn downsample_minmax_series(
    t: &[f64],
    y: &[f64],
    xs: &UnitSel,
    ys: &UnitSel,
    x_range: Option<(f64, f64)>,
    width_px: u32,
    log_y: bool,
) -> (Vec<[f64; 2]>, Option<(f64, f64)>) {
    let n = t.len().min(y.len());
    if n == 0 {
        return (Vec::new(), None);
    }
    let eval = |i: usize| -> Option<[f64; 2]> {
        let tx = t[i];
        let yv = y[i];
        if !tx.is_finite() || !yv.is_finite() {
            return None;
        }
        let xd = xs.v(tx);
        let yd = ys.v(yv);
        if !xd.is_finite() || !yd.is_finite() {
            return None;
        }
        if log_y {
            if yd <= 0.0 { None } else { Some([xd, yd.log10()]) }
        } else {
            Some([xd, yd])
        }
    };
    let cols = (width_px as usize).clamp(128, 4096);
    if n <= 2 * cols {
        let mut out = Vec::with_capacity(n);
        let mut xlo = f64::INFINITY;
        let mut xhi = f64::NEG_INFINITY;
        for i in 0..n {
            if let Some(pt) = eval(i) {
                xlo = xlo.min(pt[0]);
                xhi = xhi.max(pt[0]);
                out.push(pt);
            }
        }
        let xb = (xlo.is_finite() && xhi.is_finite()).then_some((xlo, xhi));
        return (out, xb);
    }

    // Check monotonicity on raw `t` (cheap endpoint + sample check) to allow O(log N) zoom slicing.
    let mono_inc = xs.a > 0.0 && t[0] <= t[n - 1] && t[0] <= t[n / 2] && t[n / 2] <= t[n - 1];
    let (xlo_all, xhi_all) = if mono_inc {
        (xs.v(t[0]), xs.v(t[n - 1]))
    } else {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &tx in &t[..n] {
            if tx.is_finite() {
                let xd = xs.v(tx);
                if xd.is_finite() {
                    lo = lo.min(xd);
                    hi = hi.max(xd);
                }
            }
        }
        (lo, hi)
    };
    let xb = (xlo_all.is_finite() && xhi_all.is_finite()).then_some((xlo_all, xhi_all));
    let mut out = Vec::with_capacity(2 * cols + 260);
    if mono_inc
        && let Some((vx0, vx1)) = x_range
        && vx1 > vx0
        && (vx0 > xlo_all || vx1 < xhi_all)
    {
        let t_lo_raw = (vx0 - xs.b) / xs.a;
        let t_hi_raw = (vx1 - xs.b) / xs.a;
        let i0 = t[..n].partition_point(|&tx| tx < t_lo_raw).saturating_sub(1);
        let i1 = (t[..n].partition_point(|&tx| tx <= t_hi_raw) + 1).min(n);
        if i0 > 0 {
            bucket_minmax_emit(0..i0, xlo_all, vx0.max(xlo_all), 64, eval, &mut out);
        }
        bucket_minmax_emit(i0..i1, vx0.max(xlo_all), vx1.min(xhi_all), cols, eval, &mut out);
        if i1 < n {
            bucket_minmax_emit(i1..n, vx1.min(xhi_all), xhi_all, 64, eval, &mut out);
        }
    } else {
        bucket_minmax_emit(0..n, xlo_all, xhi_all, cols, eval, &mut out);
    }
    (out, xb)
}

/// Downsamples a monotonic `[x, y]` slice (e.g. FFT amplitude spectrum) with min/max envelope preservation.
fn downsample_minmax_pairs(
    pairs: &[[f64; 2]],
    xs: &UnitSel,
    ys: &UnitSel,
    x_range: Option<(f64, f64)>,
    width_px: u32,
    log_y: bool,
) -> (Vec<[f64; 2]>, Option<(f64, f64)>) {
    let n = pairs.len();
    if n == 0 {
        return (Vec::new(), None);
    }
    let eval = |i: usize| -> Option<[f64; 2]> {
        let [rx, ry] = pairs[i];
        if !rx.is_finite() || !ry.is_finite() {
            return None;
        }
        let xd = xs.v(rx);
        let yd = ys.v(ry);
        if !xd.is_finite() || !yd.is_finite() {
            return None;
        }
        if log_y {
            if yd <= 0.0 { None } else { Some([xd, yd.log10()]) }
        } else {
            Some([xd, yd])
        }
    };
    let cols = (width_px as usize).clamp(128, 4096);
    if n <= 2 * cols {
        let mut out = Vec::with_capacity(n);
        let mut xlo = f64::INFINITY;
        let mut xhi = f64::NEG_INFINITY;
        for i in 0..n {
            if let Some(pt) = eval(i) {
                xlo = xlo.min(pt[0]);
                xhi = xhi.max(pt[0]);
                out.push(pt);
            }
        }
        let xb = (xlo.is_finite() && xhi.is_finite()).then_some((xlo, xhi));
        return (out, xb);
    }
    let mono_inc = xs.a > 0.0 && pairs[0][0] <= pairs[n - 1][0];
    let (xlo_all, xhi_all) = if mono_inc {
        (xs.v(pairs[0][0]), xs.v(pairs[n - 1][0]))
    } else {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for p in pairs {
            if p[0].is_finite() {
                let xd = xs.v(p[0]);
                if xd.is_finite() {
                    lo = lo.min(xd);
                    hi = hi.max(xd);
                }
            }
        }
        (lo, hi)
    };
    let xb = (xlo_all.is_finite() && xhi_all.is_finite()).then_some((xlo_all, xhi_all));
    let mut out = Vec::with_capacity(2 * cols + 260);
    if mono_inc
        && let Some((vx0, vx1)) = x_range
        && vx1 > vx0
        && (vx0 > xlo_all || vx1 < xhi_all)
    {
        let raw_lo = (vx0 - xs.b) / xs.a;
        let raw_hi = (vx1 - xs.b) / xs.a;
        let i0 = pairs.partition_point(|p| p[0] < raw_lo).saturating_sub(1);
        let i1 = (pairs.partition_point(|p| p[0] <= raw_hi) + 1).min(n);
        if i0 > 0 {
            bucket_minmax_emit(0..i0, xlo_all, vx0.max(xlo_all), 64, eval, &mut out);
        }
        bucket_minmax_emit(i0..i1, vx0.max(xlo_all), vx1.min(xhi_all), cols, eval, &mut out);
        if i1 < n {
            bucket_minmax_emit(i1..n, vx1.min(xhi_all), xhi_all, 64, eval, &mut out);
        }
    } else {
        bucket_minmax_emit(0..n, xlo_all, xhi_all, cols, eval, &mut out);
    }
    (out, xb)
}

#[cfg(test)]
mod plot_downsample_tests {
    use super::*;

    #[test]
    fn minmax_downsampler_preserves_spikes_and_bounds_on_275k_samples() {
        let n = 275_000usize;
        let t: Vec<f64> = (0..n).map(|i| i as f64 * 1e-5).collect();
        let mut y: Vec<f64> = t.iter().map(|&ti| (ti * 200.0).sin()).collect();
        // Inject sharp single-sample positive and negative spikes
        y[77_777] = 42.5;
        y[199_999] = -31.25;
        let xs = UnitSel::none("s");
        let ys = UnitSel::none("N");

        let (pts, xb) = downsample_minmax_series(&t, &y, &xs, &ys, None, 1024, false);
        assert!(pts.len() <= 2 * 1024, "downsampled count {} must stay <= 2*width", pts.len());
        assert!(pts.len() >= 1024);
        assert_eq!(xb, Some((0.0, t[n - 1])));
        let max_y = pts.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
        let min_y = pts.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
        assert!((max_y - 42.5).abs() < 1e-12, "positive spike lost: {max_y}");
        assert!((min_y - (-31.25)).abs() < 1e-12, "negative spike lost: {min_y}");
        // Must remain monotonically non-decreasing in time
        assert!(pts.windows(2).all(|w| w[0][0] <= w[1][0]));

        // Zoomed window retains full global X bounds for double-click auto-fit while staying bounded
        let (zpts, _) = downsample_minmax_series(&t, &y, &xs, &ys, Some((0.7, 0.85)), 1024, false);
        assert!(zpts.len() <= 2 * 1024 + 260);
        assert!(zpts.windows(2).all(|w| w[0][0] <= w[1][0]));
        let zmax_y = zpts.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
        assert!((zmax_y - 42.5).abs() < 1e-12);
    }

    #[test]
    fn byte_lru_cache_evicts_oldest_under_hard_budget() {
        let mut cache: ByteLruCache<u32, Vec<u8>> = ByteLruCache::new(100);
        cache.insert(1, vec![0; 40], 40);
        cache.insert(2, vec![0; 40], 40);
        assert_eq!(cache.used_bytes(), 80);
        // Touch key 1 so key 2 becomes LRU
        assert!(cache.get_touch(&1).is_some());
        cache.insert(3, vec![0; 40], 40);
        assert!(cache.used_bytes() <= 100);
        assert_eq!(cache.len(), 2);
        assert!(cache.get_touch(&1).is_some(), "recently touched key 1 should remain");
        assert!(cache.get_touch(&2).is_none(), "oldest key 2 should be evicted");
        assert!(cache.get_touch(&3).is_some());
    }
}

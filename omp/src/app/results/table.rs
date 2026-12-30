//! Summary table, live view, run log panel, log formatting helpers, and CSV export.

use super::state::*;
use crate::app::icons::{self, ui as ic, views};
use crate::app::theme;
use crate::app::viewkit::{self, UnitSel};
use eframe::egui::{self, Color32, RichText, Stroke, Vec2};
use omp::model::StudyKind;
use omp::run::CaseResult;
use std::collections::BTreeSet;

/// Color of a log line of kind [`log_kind`] (`None`: the default text color); the theme's error,
/// warning and accent colors, a green for finished steps and the weak text color for progress.
pub fn log_color(kind: u8, ui: &egui::Ui) -> Option<Color32> {
    let dark = ui.visuals().dark_mode;
    match kind {
        2 => Some(theme::error(dark)),
        1 => Some(theme::warn(dark)),
        3 => Some(ui.visuals().weak_text_color()),
        4 => Some(theme::accent(dark)),
        5 => Some(theme::success(dark)),
        _ => None,
    }
}

/// One line of a run log, colored by its kind: the time stamp is always dimmed, errors are red,
/// warnings amber, section headers accented (and bold), finished steps green, progress lines weak.
pub fn log_label(ui: &mut egui::Ui, l: &str) {
    use egui::text::{LayoutJob, TextFormat};
    let kind = log_kind(l);
    let font = egui::TextStyle::Monospace.resolve(ui.style());
    let font = egui::FontId::monospace((font.size * 0.9).max(theme::FONT_MIN));
    let weak = ui.visuals().weak_text_color();
    let base = ui.visuals().text_color();
    let (stamp, text) = match l.split_once("] ") {
        Some((a, b)) if a.starts_with('[') => (Some(format!("{a}] ")), b),
        _ => (None, l),
    };
    let mut job = LayoutJob::default();
    if let Some(st) = stamp {
        job.append(&st, 0.0, TextFormat { font_id: font.clone(), color: weak, ..Default::default() });
    }
    let color = log_color(kind, ui).unwrap_or(base);
    job.append(text, 0.0, TextFormat { font_id: font, color, italics: kind == 3, ..Default::default() });
    let resp = ui.label(job);
    if kind == 4 {
        // section headers: a thin accent bar on the left
        let r = resp.rect;
        ui.painter().line_segment(
            [r.left_top() + egui::vec2(-4.0, 1.0), r.left_bottom() + egui::vec2(-4.0, -1.0)],
            egui::Stroke::new(2.0, color),
        );
    }
}

/// Full-width log line with subtle semantic background tint for warnings (`warn_bg`) and errors (`error_bg`).
fn log_row(ui: &mut egui::Ui, l: &str) {
    let dark = ui.visuals().dark_mode;
    let kind = log_kind(l);
    let bg = match kind {
        1 => theme::warn_bg(dark),
        2 => theme::error_bg(dark),
        _ => Color32::TRANSPARENT,
    };
    egui::Frame::new().fill(bg).inner_margin(egui::Margin::symmetric(14, 2)).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        log_label(ui, l);
    });
}

/// Full-width tinted error row for case-level failure messages.
fn log_error_row(ui: &mut egui::Ui, msg: &str) {
    let dark = ui.visuals().dark_mode;
    egui::Frame::new()
        .fill(theme::error_bg(dark))
        .inner_margin(egui::Margin::symmetric(14, 3))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(RichText::new(msg).monospace().size(11.5).color(theme::error(dark)));
        });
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

/// Samples up to 48 evenly spaced points from channel `k` for an inline sparkline without loading full series.
fn sample_sparkline(r: &CaseResult, k: usize, n_ch: usize) -> Vec<f64> {
    if n_ch < 2 {
        return Vec::new();
    }
    const MAX_PTS: usize = 48;
    let count = n_ch.min(MAX_PTS);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let idx = if count == 1 { 0 } else { i * (n_ch - 1) / (count - 1) };
        if let Some(v) = r.channel_at(k, idx)
            && v.is_finite()
        {
            out.push(v);
        }
    }
    out
}

/// Right-aligned tabular monospace numeric table cell.
fn mono_cell(ui: &mut egui::Ui, text: impl Into<String>, color: Option<Color32>) {
    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
        let mut rt = RichText::new(text).monospace().size(12.0);
        if let Some(c) = color {
            rt = rt.color(c);
        }
        ui.label(rt);
    });
}

impl ResultsView {
    pub(super) fn table(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let dark = ui.visuals().dark_mode;
        egui::Frame::new()
            .fill(theme::page_fill(dark))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                ui.set_min_size(ui.available_size());
                self.table_inner(ui, results);
            });
    }

    fn table_inner(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let dark = ui.visuals().dark_mode;
        let enabled_pairs: Vec<(usize, &CaseResult)> =
            results.iter().enumerate().filter(|(ci, _)| self.case_on[*ci]).collect();
        if enabled_pairs.is_empty() {
            viewkit::empty_state(
                ui,
                views::TABLE,
                "No case enabled",
                "Enable at least one case in the Cases list on the left.",
            );
            return;
        }
        let enabled: Vec<&CaseResult> = enabled_pairs.iter().map(|(_, r)| *r).collect();
        let cmp_id = egui::Id::unique("res_summary_compare_all");
        let mut compare_all = if enabled.len() > 1 {
            ui.ctx().data_mut(|d| d.get_temp::<bool>(cmp_id)).unwrap_or(false)
        } else {
            false
        };
        let active_pos = enabled_pairs.iter().position(|(ci, _)| *ci == self.anim_case).unwrap_or(0);
        let active_case = enabled[active_pos];
        let shown_cases: Vec<&CaseResult> = if compare_all { enabled.clone() } else { vec![active_case] };

        let static_mode = shown_cases.iter().any(|r| r.kind == StudyKind::Static);
        let f = self.filter_summary.clone();
        let ctx = ui.ctx().clone();

        let mut unique_metrics: Vec<(&str, &str, &str)> = vec![];
        let mut unique_channels: Vec<(&str, &str, &str)> = vec![];
        let mut unique_curves: Vec<(&str, &str, &str, &str, &str)> = vec![];
        let mut unique_spectra: Vec<(&str, &str, &str)> = vec![];
        let mut n_modes_all = 0usize;
        let mut n_modes_hit = 0usize;
        for r in &shown_cases {
            for (c, n, _, u) in &r.metrics {
                if !unique_metrics.iter().any(|m| m.0 == c && m.1 == n) {
                    unique_metrics.push((c, n, u));
                }
            }
            for ch in &r.channels {
                if !unique_channels.iter().any(|c| c.0 == ch.comp && c.1 == ch.name) {
                    unique_channels.push((&ch.comp, &ch.name, &ch.unit));
                }
            }
            for cv in &r.curves {
                if !unique_curves.iter().any(|c| c.0 == cv.comp && c.1 == cv.name && c.3 == cv.x_unit && c.4 == cv.unit)
                {
                    unique_curves.push((&cv.comp, &cv.name, &cv.x_name, &cv.x_unit, &cv.unit));
                }
            }
            for sp in &r.spectra {
                if !unique_spectra.iter().any(|s| s.0 == sp.comp && s.1 == sp.name) {
                    unique_spectra.push((&sp.comp, &sp.name, &sp.unit));
                }
            }
            for (i, _) in r.modes.iter().enumerate() {
                n_modes_all += 1;
                let mode_lbl = format!("mode {}", i + 1);
                if matches_filter(&f, &[&r.case_name, &mode_lbl, "hz"]) {
                    n_modes_hit += 1;
                }
            }
        }

        let mut metric_hits: Vec<_> =
            unique_metrics.iter().copied().filter(|m| matches_filter(&f, &[m.0, m.1, m.2])).collect();
        let mut channel_hits: Vec<_> =
            unique_channels.iter().copied().filter(|c| matches_filter(&f, &[c.0, c.1, c.2])).collect();
        let curve_hits: Vec<_> =
            unique_curves.iter().copied().filter(|c| matches_filter(&f, &[c.0, c.1, c.2, c.3, c.4])).collect();
        let spec_hits: Vec<_> =
            unique_spectra.iter().copied().filter(|s| matches_filter(&f, &[s.0, s.1, s.2])).collect();

        // Sort metrics & channels by selected column
        let sort_col = self.summary_sort_col;
        let sort_asc = self.summary_sort_asc;
        let r0 = shown_cases[0];
        metric_hits.sort_by(|a, b| {
            let ord = match sort_col {
                1 => a.1.cmp(b.1).then_with(|| a.0.cmp(b.0)),
                2 => a.2.cmp(b.2).then_with(|| a.0.cmp(b.0)),
                3 => {
                    let va = r0.metrics.iter().find(|m| m.0 == a.0 && m.1 == a.1).map(|m| m.2).unwrap_or(f64::NAN);
                    let vb = r0.metrics.iter().find(|m| m.0 == b.0 && m.1 == b.1).map(|m| m.2).unwrap_or(f64::NAN);
                    va.total_cmp(&vb)
                }
                _ => a.0.cmp(b.0).then_with(|| a.1.cmp(b.1)),
            };
            if sort_asc { ord } else { ord.reverse() }
        });
        channel_hits.sort_by(|a, b| {
            let ord = match sort_col {
                1 => a.1.cmp(b.1).then_with(|| a.0.cmp(b.0)),
                2 => a.2.cmp(b.2).then_with(|| a.0.cmp(b.0)),
                3 => {
                    let last_v = |comp: &str, name: &str| -> f64 {
                        r0.channels
                            .iter()
                            .position(|ch| ch.comp == comp && ch.name == name)
                            .and_then(|k| r0.channel_summary(k))
                            .filter(|cs| cs.finite_count > 0)
                            .map(|cs| cs.final_val)
                            .unwrap_or(f64::NAN)
                    };
                    last_v(a.0, a.1).total_cmp(&last_v(b.0, b.1))
                }
                _ => a.0.cmp(b.0).then_with(|| a.1.cmp(b.1)),
            };
            if sort_asc { ord } else { ord.reverse() }
        });

        let n_all =
            unique_metrics.len() + unique_channels.len() + unique_curves.len() + unique_spectra.len() + n_modes_all;
        let n_hit = metric_hits.len() + channel_hits.len() + curve_hits.len() + spec_hits.len() + n_modes_hit;
        let match_lbl =
            if f.trim().is_empty() { format!("{n_all} quantities") } else { format!("{n_hit} of {n_all} quantities") };

        // Top header row: Summary title, search filter, One case | Compare cases toggle, Copy CSV
        let mut copy_csv = false;
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            ui.label(theme::semibold("Summary").size(16.0).color(theme::ink_primary(dark)));
            ui.label(RichText::new(&match_lbl).size(11.5).color(theme::ink_muted(dark)));

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                if ui
                    .add(icons::button(ic::COPY, "Copy CSV"))
                    .on_hover_text("Copy the filtered summary table as CSV to clipboard")
                    .clicked()
                {
                    copy_csv = true;
                }
                if enabled.len() > 1 {
                    if !compare_all {
                        egui::ComboBox::from_id_salt("summary_active_case")
                            .selected_text(&active_case.case_name)
                            .width(120.0)
                            .show_ui(ui, |ui| {
                                for &(ci, cr) in &enabled_pairs {
                                    if ui.selectable_label(self.anim_case == ci, &cr.case_name).clicked() {
                                        self.anim_case = ci;
                                    }
                                }
                            });
                    }
                    if segmented_toggle(ui, &mut compare_all, &[(false, "One case"), (true, "Compare cases")]) {
                        ui.ctx().data_mut(|d| d.insert_temp(cmp_id, compare_all));
                    }
                }
                let search_w = ui.available_width().clamp(140.0, 220.0);
                ui.allocate_ui(Vec2::new(search_w, theme::ctl_h()), |ui| {
                    viewkit::search_box(
                        ui,
                        ui.make_persistent_id("summary_search"),
                        &mut self.filter_summary,
                        "Filter channels…",
                        None,
                    );
                });
            });
        });

        if copy_csv {
            let mut csv = String::from("section,component,name,unit");
            for r in &shown_cases {
                csv.push_str(&format!(",{}", r.case_name.replace(',', ";")));
            }
            csv.push('\n');
            for (c, n, u) in &metric_hits {
                let us = UnitSel::get(&ctx, u);
                csv.push_str(&format!("metric,{c},{n},{}", us.shown));
                for r in &shown_cases {
                    let v = r
                        .metrics
                        .iter()
                        .find(|m| m.0 == *c && m.1 == *n)
                        .map(|m| format!("{}", us.v(m.2)))
                        .unwrap_or_default();
                    csv.push_str(&format!(",{v}"));
                }
                csv.push('\n');
            }
            for (comp, name, unit) in &channel_hits {
                let us = UnitSel::get(&ctx, unit);
                csv.push_str(&format!("channel_final,{comp},{name},{}", us.shown));
                for r in &shown_cases {
                    let v = r
                        .channels
                        .iter()
                        .position(|ch| ch.comp == *comp && ch.name == *name)
                        .and_then(|k| r.channel_summary(k))
                        .filter(|cs| cs.finite_count > 0)
                        .map(|cs| format!("{}", us.v(cs.final_val)))
                        .unwrap_or_default();
                    csv.push_str(&format!(",{v}"));
                }
                csv.push('\n');
            }
            ui.ctx().copy_text(csv);
            self.io_status = Some((true, format!("Copied {n_hit} summary rows to clipboard as CSV.")));
        }

        ui.add_space(10.0);

        // KPI strip: top run metrics or primary channels + study duration / samples / cases
        let compact_kpi_label = |comp: &str, name: &str| -> (String, String) {
            let full = if comp.is_empty() { name.to_string() } else { format!("{comp} · {name}") };
            let trimmed_name = name
                .trim_start_matches("final ")
                .trim_start_matches("Final ")
                .trim();
            let short = if comp.is_empty() {
                trimmed_name.to_string()
            } else if comp.eq_ignore_ascii_case("energy") {
                let n = trimmed_name.trim_start_matches("connector ").trim();
                format!("Energy · {n}")
            } else {
                format!("{comp} · {trimmed_name}")
            };
            (short, full)
        };
        // (short_label, full_label, value, unit, note)
        let mut kpi_storage: Vec<(String, String, String, String, Option<String>)> = Vec::with_capacity(6);
        for (c, n, v, u) in active_case.metrics.iter().filter(|m| m.2.is_finite()).take(3) {
            let us = UnitSel::get(&ctx, u);
            let (lbl, full) = compact_kpi_label(c, n);
            kpi_storage.push((lbl, full, viewkit::fmt2(us.v(*v)), us.shown.clone(), None));
        }
        if kpi_storage.len() < 3 {
            let need = 3 - kpi_storage.len();
            let mut picked_ch = 0usize;
            for (k, ch) in active_case.channels.iter().enumerate() {
                if picked_ch >= need {
                    break;
                }
                let Some(cs) = active_case.channel_summary(k).filter(|cs| cs.finite_count > 0) else {
                    continue;
                };
                if (cs.max - cs.min).abs() <= 1e-12 * cs.max.abs().max(cs.min.abs()).max(1.0)
                    && active_case.channels.len() > need
                {
                    continue;
                }
                let us = UnitSel::get(&ctx, &ch.unit);
                let (lbl, full) = compact_kpi_label(&ch.comp, &ch.name);
                let note = Some(format!("{} .. {}", viewkit::fmt2(us.v(cs.min)), viewkit::fmt2(us.v(cs.max))));
                kpi_storage.push((lbl, full, viewkit::fmt2(us.v(cs.final_val)), us.shown.clone(), note));
                picked_ch += 1;
            }
        }
        let n_samples = active_case.sample_count();
        if active_case.kind == StudyKind::Transient && n_samples > 1 {
            let t_span = active_case
                .store_stats()
                .map(|st| (st.t_max - st.t_min).max(0.0))
                .unwrap_or_else(|| {
                    let t = active_case.time_cow();
                    if t.len() >= 2 { (t[t.len() - 1] - t[0]).max(0.0) } else { 0.0 }
                });
            kpi_storage.push((
                "Simulated span".into(),
                "Simulated span".into(),
                viewkit::fmt_time(t_span),
                String::new(),
                Some(format!("{n_samples} samples")),
            ));
        } else {
            kpi_storage.push((
                "Study".into(),
                "Study".into(),
                study_kind_label(active_case.kind).into(),
                String::new(),
                (n_samples > 0).then(|| format!("{n_samples} samples")),
            ));
        }
        kpi_storage.push((
            if results.len() > 1 { "Cases".into() } else { "Wall time".into() },
            if results.len() > 1 { "Cases".into() } else { "Wall time".into() },
            if results.len() > 1 {
                format!("{} / {}", enabled.len(), results.len())
            } else {
                viewkit::fmt_time(active_case.wall_time)
            },
            String::new(),
            if results.len() > 1 {
                Some(format!("{} wall time", viewkit::fmt_time(active_case.wall_time)))
            } else {
                Some(format!("{} channels", active_case.channels.len()))
            },
        ));
        if active_case.kind != StudyKind::Static
            && let Some(speed) = active_case.realtime_speedup()
        {
            let fmt_spd = omp::run::format_realtime_speed(speed);
            let note = if speed >= 1.0 { "faster than real time" } else { "slower than real time" };
            kpi_storage.push((
                "Real-time speed".into(),
                "Real-time speed".into(),
                fmt_spd,
                String::new(),
                Some(note.into()),
            ));
        }

        // Render KPI cards with 2-line wrapped headers and full-label tooltips (prevents ellipsis truncation).
        {
            let gap = 8.0;
            let avail = ui.available_width().min(ui.clip_rect().right() - ui.cursor().left()).max(0.0);
            let cols = kpi_storage.len().min((((avail + gap) / (150.0 + gap)).floor() as usize).max(1));
            let tile_w = ((avail - gap * (cols.saturating_sub(1) as f32)) / cols as f32 - 2.0).max(116.0);
            for row in kpi_storage.chunks(cols) {
                let any_note = row.iter().any(|it| it.4.is_some());
                let min_inner_h = if any_note { 62.0 } else { 48.0 };
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = gap;
                    for (lbl, full, val, unit, note) in row {
                        egui::Frame::new()
                            .fill(theme::panel_fill(dark))
                            .stroke(Stroke::new(1.0, theme::border_default(dark)))
                            .corner_radius(theme::r_md())
                            .inner_margin(egui::Margin::symmetric(10, 7))
                            .show(ui, |ui| {
                                ui.set_min_width((tile_w - 20.0).max(96.0));
                                ui.set_max_width((tile_w - 20.0).max(96.0));
                                ui.set_min_height(min_inner_h);
                                ui.vertical(|ui| {
                                    ui.spacing_mut().item_spacing.y = 2.0;
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(lbl.as_str()).size(11.0).color(theme::ink_muted(dark)),
                                        )
                                        .wrap(),
                                    )
                                    .on_hover_text(full.as_str());
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 4.0;
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(val.as_str())
                                                    .monospace()
                                                    .strong()
                                                    .size(16.0)
                                                    .color(theme::ink_primary(dark)),
                                            )
                                            .truncate(),
                                        );
                                        if !unit.is_empty() {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(unit.as_str())
                                                        .size(11.5)
                                                        .color(theme::ink_muted(dark)),
                                                )
                                                .truncate(),
                                            );
                                        }
                                    });
                                    if let Some(nt) = note.as_deref() {
                                        let mut rt = RichText::new(nt)
                                            .size(theme::FONT_MIN)
                                            .color(theme::ink_muted(dark));
                                        if nt.bytes().any(|b| b.is_ascii_digit()) {
                                            rt = rt.monospace();
                                        }
                                        ui.add(egui::Label::new(rt).truncate());
                                    }
                                });
                            });
                    }
                });
                ui.add_space(gap);
            }
        }
        ui.add_space(4.0);

        let sort_hdr = |ui: &mut egui::Ui, cur_col: &mut usize, cur_asc: &mut bool, col: usize, title: &str| {
            let arrow = if *cur_col == col { if *cur_asc { " ▲" } else { " ▼" } } else { "" };
            let active = *cur_col == col;
            let txt = theme::medium(format!("{title}{arrow}"))
                .size(11.5)
                .color(if active { theme::accent(dark) } else { theme::ink_secondary(dark) });
            if ui.add(egui::Button::new(txt).frame(false)).on_hover_text("Click to sort by this column").clicked() {
                if *cur_col == col {
                    *cur_asc = !*cur_asc;
                } else {
                    *cur_col = col;
                    *cur_asc = true;
                }
            }
        };

        let gap = 10.0_f32;
        egui::ScrollArea::both().id_salt("summary_table_scroll").auto_shrink([false, false]).show(ui, |ui| {
            if n_hit == 0 && !f.trim().is_empty() {
                viewkit::empty_state(
                    ui,
                    views::TABLE,
                    "No matching quantities",
                    "Clear or broaden the search filter to show channels, metrics, curves, or modes.",
                );
                return;
            }

            // Primary bordered card: Channel summary table (Channel | Unit | Minimum | Maximum | Mean | Final | Trend)
            if !channel_hits.is_empty() {
                let sub = if compare_all {
                    format!("{} channels across {} cases", channel_hits.len(), shown_cases.len())
                } else {
                    format!("{} channels · {}", channel_hits.len(), active_case.case_name)
                };
                let prev_sort = (self.summary_sort_col, self.summary_sort_asc);
                let (mut hdr_sort_col, mut hdr_sort_asc) = prev_sort;
                viewkit::viz_card(
                    ui,
                    "Channels",
                    Some(&sub),
                    |ui| {
                        sort_hdr(ui, &mut hdr_sort_col, &mut hdr_sort_asc, 3, "Value");
                        sort_hdr(ui, &mut hdr_sort_col, &mut hdr_sort_asc, 1, "Name");
                        sort_hdr(ui, &mut hdr_sort_col, &mut hdr_sort_asc, 0, "Component");
                        ui.label(RichText::new("Sort:").size(11.0).color(theme::ink_muted(dark)));
                    },
                    |ui| {
                        egui::Grid::new(("summary_channels", compare_all, static_mode))
                            .spacing([16.0, 6.0])
                            .min_col_width(56.0)
                            .show(ui, |ui| {
                                sort_hdr(ui, &mut self.summary_sort_col, &mut self.summary_sort_asc, 0, "Channel");
                                sort_hdr(ui, &mut self.summary_sort_col, &mut self.summary_sort_asc, 2, "Unit");
                                if !compare_all {
                                    if static_mode {
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            ui.label(theme::medium("Initial").size(11.5).color(theme::ink_secondary(dark)));
                                        });
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            sort_hdr(ui, &mut self.summary_sort_col, &mut self.summary_sort_asc, 3, "Equilibrium");
                                        });
                                    } else {
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            ui.label(theme::medium("Minimum").size(11.5).color(theme::ink_secondary(dark)));
                                        });
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            ui.label(theme::medium("Maximum").size(11.5).color(theme::ink_secondary(dark)));
                                        });
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            ui.label(theme::medium("Mean").size(11.5).color(theme::ink_secondary(dark)));
                                        });
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            sort_hdr(ui, &mut self.summary_sort_col, &mut self.summary_sort_asc, 3, "Final");
                                        });
                                    }
                                    ui.label(theme::medium("Trend").size(11.5).color(theme::ink_secondary(dark)));
                                } else {
                                    for (ri, r) in shown_cases.iter().enumerate() {
                                        if static_mode {
                                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                ui.label(theme::medium(format!("{} init", r.case_name)).size(11.5).color(theme::ink_secondary(dark)));
                                            });
                                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                if ri == 0 {
                                                    sort_hdr(ui, &mut self.summary_sort_col, &mut self.summary_sort_asc, 3, &format!("{} eq.", r.case_name));
                                                } else {
                                                    ui.label(theme::medium(format!("{} eq.", r.case_name)).size(11.5).color(theme::ink_secondary(dark)));
                                                }
                                            });
                                        } else {
                                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                if ri == 0 {
                                                    sort_hdr(ui, &mut self.summary_sort_col, &mut self.summary_sort_asc, 3, &format!("{} final", r.case_name));
                                                } else {
                                                    ui.label(theme::medium(format!("{} final", r.case_name)).size(11.5).color(theme::ink_secondary(dark)));
                                                }
                                            });
                                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                ui.label(theme::medium("Min").size(11.5).color(theme::ink_secondary(dark)));
                                            });
                                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                ui.label(theme::medium("Max").size(11.5).color(theme::ink_secondary(dark)));
                                            });
                                        }
                                    }
                                    ui.label(theme::medium("Trend").size(11.5).color(theme::ink_secondary(dark)));
                                }
                                ui.end_row();

                                for (row_idx, (comp, name, unit)) in channel_hits.iter().enumerate() {
                                    let us = UnitSel::get(&ctx, unit);
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 0.0;
                                        ui.label(RichText::new(format!("{comp} · ")).color(theme::ink_muted(dark)));
                                        ui.label(RichText::new(*name).color(theme::ink_primary(dark)));
                                    });
                                    ui.label(
                                        RichText::new(if us.shown.is_empty() { "–" } else { us.shown.as_str() })
                                            .monospace()
                                            .size(11.5)
                                            .color(theme::ink_muted(dark)),
                                    );
                                    let fm = |v: f64| viewkit::fmt2(us.v(v));
                                    if !compare_all {
                                        let r = shown_cases[0];
                                        let k_opt = r.channels.iter().position(|ch| ch.comp == *comp && ch.name == *name);
                                        let n_ch = k_opt.map_or(0, |k| r.channel_len(k));
                                        if let Some(k) = k_opt.filter(|_| n_ch > 0) {
                                            if static_mode {
                                                mono_cell(ui, fm(r.channel_at(k, 0).unwrap_or(f64::NAN)), None);
                                                mono_cell(ui, fm(r.channel_at(k, n_ch - 1).unwrap_or(f64::NAN)), None);
                                            } else {
                                                let (lo, hi, mean_v, fin_v) = match r.channel_summary(k) {
                                                    Some(cs) if cs.finite_count > 0 => {
                                                        (cs.min, cs.max, cs.mean().unwrap_or(f64::NAN), cs.final_val)
                                                    }
                                                    _ => (
                                                        f64::NAN,
                                                        f64::NAN,
                                                        f64::NAN,
                                                        r.channel_at(k, n_ch - 1).unwrap_or(f64::NAN),
                                                    ),
                                                };
                                                mono_cell(ui, if lo.is_finite() { fm(lo) } else { "–".into() }, None);
                                                mono_cell(ui, if hi.is_finite() { fm(hi) } else { "–".into() }, None);
                                                mono_cell(ui, if mean_v.is_finite() { fm(mean_v) } else { "–".into() }, None);
                                                mono_cell(ui, if fin_v.is_finite() { fm(fin_v) } else { "–".into() }, None);
                                            }
                                            let vals = sample_sparkline(r, k, n_ch);
                                            viewkit::sparkline(ui, &vals, 68.0, 18.0, theme::series_line(row_idx, dark));
                                        } else {
                                            let dashes = if static_mode { 2 } else { 4 };
                                            for _ in 0..dashes {
                                                mono_cell(ui, "–", Some(theme::ink_muted(dark)));
                                            }
                                            ui.label(RichText::new("–").color(theme::ink_muted(dark)));
                                        }
                                    } else {
                                        for r in &shown_cases {
                                            let k_opt = r.channels.iter().position(|ch| ch.comp == *comp && ch.name == *name);
                                            let n_ch = k_opt.map_or(0, |k| r.channel_len(k));
                                            let Some(k) = k_opt.filter(|_| n_ch > 0) else {
                                                let dashes = if static_mode { 2 } else { 3 };
                                                for _ in 0..dashes {
                                                    mono_cell(ui, "–", Some(theme::ink_muted(dark)));
                                                }
                                                continue;
                                            };
                                            if static_mode {
                                                mono_cell(ui, fm(r.channel_at(k, 0).unwrap_or(f64::NAN)), None);
                                                mono_cell(ui, fm(r.channel_at(k, n_ch - 1).unwrap_or(f64::NAN)), None);
                                            } else {
                                                let (fin_v, lo, hi) = match r.channel_summary(k) {
                                                    Some(cs) if cs.finite_count > 0 => (cs.final_val, cs.min, cs.max),
                                                    _ => (
                                                        r.channel_at(k, n_ch - 1).unwrap_or(f64::NAN),
                                                        f64::INFINITY,
                                                        f64::NEG_INFINITY,
                                                    ),
                                                };
                                                mono_cell(ui, fm(fin_v), None);
                                                mono_cell(ui, if lo.is_finite() { fm(lo) } else { "–".into() }, None);
                                                mono_cell(ui, if hi.is_finite() { fm(hi) } else { "–".into() }, None);
                                            }
                                        }
                                        // Sparkline from primary shown case
                                        let r_sp = shown_cases[0];
                                        if let Some(k) = r_sp.channels.iter().position(|ch| ch.comp == *comp && ch.name == *name) {
                                            let vals = sample_sparkline(r_sp, k, r_sp.channel_len(k));
                                            viewkit::sparkline(ui, &vals, 68.0, 18.0, theme::series_line(row_idx, dark));
                                        } else {
                                            ui.label(RichText::new("–").color(theme::ink_muted(dark)));
                                        }
                                    }
                                    ui.end_row();
                                }
                            });
                    },
                );
                if (hdr_sort_col, hdr_sort_asc) != prev_sort {
                    self.summary_sort_col = hdr_sort_col;
                    self.summary_sort_asc = hdr_sort_asc;
                }
                ui.add_space(gap);
            }

            if !metric_hits.is_empty() {
                let sub = format!("{} metrics", metric_hits.len());
                viewkit::viz_card(
                    ui,
                    "Metrics",
                    Some(&sub),
                    |_| {},
                    |ui| {
                        egui::Grid::new("metrics").spacing([16.0, 6.0]).show(ui, |ui| {
                            sort_hdr(ui, &mut self.summary_sort_col, &mut self.summary_sort_asc, 0, "Component");
                            sort_hdr(ui, &mut self.summary_sort_col, &mut self.summary_sort_asc, 1, "Metric");
                            sort_hdr(ui, &mut self.summary_sort_col, &mut self.summary_sort_asc, 2, "Unit");
                            for (ri, r) in shown_cases.iter().enumerate() {
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ri == 0 {
                                        sort_hdr(ui, &mut self.summary_sort_col, &mut self.summary_sort_asc, 3, &r.case_name);
                                    } else {
                                        ui.label(theme::medium(&r.case_name).size(11.5).color(theme::ink_secondary(dark)));
                                    }
                                });
                            }
                            ui.end_row();
                            for (c, n, u) in &metric_hits {
                                let us = UnitSel::get(&ctx, u);
                                ui.label(RichText::new(*c).color(theme::ink_muted(dark)));
                                ui.label(*n);
                                ui.label(RichText::new(&us.shown).monospace().size(11.5).color(theme::ink_muted(dark)));
                                for r in &shown_cases {
                                    let v = r
                                        .metrics
                                        .iter()
                                        .find(|m| m.0 == *c && m.1 == *n)
                                        .map(|m| viewkit::fmt2(us.v(m.2)))
                                        .unwrap_or_else(|| "–".into());
                                    mono_cell(ui, v, None);
                                }
                                ui.end_row();
                            }
                        });
                    },
                );
                ui.add_space(gap);
            }

            if !curve_hits.is_empty() {
                let sub = format!("{} curves", curve_hits.len());
                viewkit::viz_card(
                    ui,
                    "Curves",
                    Some(&sub),
                    |_| {},
                    |ui| {
                        egui::Grid::new("summary_curves").spacing([16.0, 6.0]).show(ui, |ui| {
                            ui.label(theme::medium("Component").size(11.5).color(theme::ink_secondary(dark)));
                            ui.label(theme::medium("Curve").size(11.5).color(theme::ink_secondary(dark)));
                            ui.label(theme::medium("X axis").size(11.5).color(theme::ink_secondary(dark)));
                            ui.label(theme::medium("Y unit").size(11.5).color(theme::ink_secondary(dark)));
                            for r in &shown_cases {
                                ui.label(theme::medium(format!("{} X range", r.case_name)).size(11.5).color(theme::ink_secondary(dark)));
                                ui.label(theme::medium("Start").size(11.5).color(theme::ink_secondary(dark)));
                                ui.label(theme::medium("End").size(11.5).color(theme::ink_secondary(dark)));
                                ui.label(theme::medium("Min").size(11.5).color(theme::ink_secondary(dark)));
                                ui.label(theme::medium("Max").size(11.5).color(theme::ink_secondary(dark)));
                            }
                            ui.end_row();
                            for (comp, name, x_name, x_unit, unit) in &curve_hits {
                                let xnat = if *x_unit == "-" { "" } else { *x_unit };
                                let ynat = if *unit == "-" { "" } else { *unit };
                                let xs = UnitSel::get(&ctx, xnat);
                                let ys = UnitSel::get(&ctx, ynat);
                                ui.label(RichText::new(*comp).color(theme::ink_muted(dark)));
                                ui.label(*name);
                                ui.label(if xs.shown.is_empty() {
                                    (*x_name).to_string()
                                } else {
                                    format!("{x_name} [{}]", xs.shown)
                                });
                                ui.label(
                                    RichText::new(if ys.shown.is_empty() { "–" } else { &ys.shown })
                                        .monospace()
                                        .size(11.5)
                                        .color(theme::ink_muted(dark)),
                                );
                                for r in &shown_cases {
                                    let cv = r.curves.iter().find(|cv| {
                                        cv.comp == *comp && cv.name == *name && cv.x_unit == *x_unit && cv.unit == *unit
                                    });
                                    let pts: Vec<(f64, f64)> = cv
                                        .map(|cv| {
                                            cv.x.iter()
                                                .zip(&cv.y)
                                                .filter_map(|(x, y)| {
                                                    let (xv, yv) = (xs.v(*x), ys.v(*y));
                                                    (xv.is_finite() && yv.is_finite()).then_some((xv, yv))
                                                })
                                                .collect()
                                        })
                                        .unwrap_or_default();
                                    if pts.is_empty() {
                                        for _ in 0..5 {
                                            mono_cell(ui, "–", Some(theme::ink_muted(dark)));
                                        }
                                    } else {
                                        let x_lo = pts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
                                        let x_hi = pts.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
                                        let y_lo = pts.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
                                        let y_hi = pts.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
                                        mono_cell(ui, format!("{} .. {}", viewkit::fmt2(x_lo), viewkit::fmt2(x_hi)), None);
                                        mono_cell(ui, viewkit::fmt2(pts.first().unwrap().1), None);
                                        mono_cell(ui, viewkit::fmt2(pts.last().unwrap().1), None);
                                        mono_cell(ui, viewkit::fmt2(y_lo), None);
                                        mono_cell(ui, viewkit::fmt2(y_hi), None);
                                    }
                                }
                                ui.end_row();
                            }
                        });
                    },
                );
                ui.add_space(gap);
            }

            if !spec_hits.is_empty() {
                let fs = UnitSel::get(&ctx, "Hz");
                let sub = format!("{} spectra", spec_hits.len());
                viewkit::viz_card(
                    ui,
                    "Spectra",
                    Some(&sub),
                    |_| {},
                    |ui| {
                        egui::Grid::new("summary_spectra").spacing([16.0, 6.0]).show(ui, |ui| {
                            ui.label(theme::medium("Component").size(11.5).color(theme::ink_secondary(dark)));
                            ui.label(theme::medium("Spectrum").size(11.5).color(theme::ink_secondary(dark)));
                            ui.label(theme::medium("Unit").size(11.5).color(theme::ink_secondary(dark)));
                            for r in &shown_cases {
                                ui.label(theme::medium(format!("{} freq range", r.case_name)).size(11.5).color(theme::ink_secondary(dark)));
                                ui.label(theme::medium("Peak").size(11.5).color(theme::ink_secondary(dark)));
                                ui.label(theme::medium("Peak freq").size(11.5).color(theme::ink_secondary(dark)));
                            }
                            ui.end_row();
                            for (comp, name, unit) in &spec_hits {
                                let ys = UnitSel::get(&ctx, unit);
                                ui.label(RichText::new(*comp).color(theme::ink_muted(dark)));
                                ui.label(*name);
                                ui.label(RichText::new(&ys.shown).monospace().size(11.5).color(theme::ink_muted(dark)));
                                for r in &shown_cases {
                                    let sp = r.spectra.iter().find(|sp| sp.comp == *comp && sp.name == *name);
                                    let pts: Vec<(f64, f64)> = sp
                                        .map(|sp| {
                                            sp.freq
                                                .iter()
                                                .zip(&sp.data)
                                                .filter_map(|(fr, val)| {
                                                    let (fv, yv) = (fs.v(*fr), ys.v(*val));
                                                    (fv.is_finite() && yv.is_finite()).then_some((fv, yv))
                                                })
                                                .collect()
                                        })
                                        .unwrap_or_default();
                                    if pts.is_empty() {
                                        for _ in 0..3 {
                                            mono_cell(ui, "–", Some(theme::ink_muted(dark)));
                                        }
                                    } else {
                                        let f_lo = pts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
                                        let f_hi = pts.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
                                        let peak = pts.iter().copied().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).unwrap();
                                        mono_cell(ui, format!("{} .. {} {}", viewkit::fmt2(f_lo), viewkit::fmt2(f_hi), fs.shown), None);
                                        mono_cell(ui, viewkit::fmt2(peak.1), None);
                                        mono_cell(ui, viewkit::fmt_unit(peak.0, &fs.shown), None);
                                    }
                                }
                                ui.end_row();
                            }
                        });
                    },
                );
                ui.add_space(gap);
            }

            if n_modes_hit > 0 {
                let fs = UnitSel::get(&ctx, "Hz");
                let has_eff = shown_cases.iter().any(|r| {
                    r.kind != StudyKind::Buckling && r.modes.iter().any(|m| m.eff_mass.iter().any(|&v| v.abs() > 0.0))
                });
                let with_modes: Vec<&&CaseResult> = shown_cases.iter().filter(|r| !r.modes.is_empty()).collect();
                let all_buck = !with_modes.is_empty() && with_modes.iter().all(|r| r.kind == StudyKind::Buckling);
                let any_buck = with_modes.iter().any(|r| r.kind == StudyKind::Buckling);
                let sub = format!("{n_modes_hit} modes");
                viewkit::viz_card(
                    ui,
                    "Modes",
                    Some(&sub),
                    |_| {},
                    |ui| {
                        egui::Grid::new("summary_modes").spacing([16.0, 6.0]).show(ui, |ui| {
                            ui.label(theme::medium("Case").size(11.5).color(theme::ink_secondary(dark)));
                            ui.label(theme::medium("Mode").size(11.5).color(theme::ink_secondary(dark)));
                            ui.label(
                                theme::medium(if all_buck {
                                    "Load factor λ".to_string()
                                } else if any_buck {
                                    format!("Frequency [{}] / load factor λ", fs.shown)
                                } else {
                                    format!("Frequency [{}]", fs.shown)
                                })
                                .size(11.5)
                                .color(theme::ink_secondary(dark)),
                            );
                            if !all_buck {
                                ui.label(theme::medium("Damping ζ").size(11.5).color(theme::ink_secondary(dark)));
                            }
                            if has_eff {
                                ui.label(theme::medium("Eff. mass x/y/z [kg]").size(11.5).color(theme::ink_secondary(dark)));
                            }
                            ui.end_row();
                            for r in &shown_cases {
                                for (i, m) in r.modes.iter().enumerate() {
                                    let mode_lbl = format!("mode {}", i + 1);
                                    if !matches_filter(&f, &[&r.case_name, &mode_lbl, "hz"]) {
                                        continue;
                                    }
                                    ui.label(&r.case_name);
                                    mono_cell(ui, format!("{}", i + 1), None);
                                    let buck = r.kind == StudyKind::Buckling;
                                    mono_cell(ui, viewkit::fmt2(if buck { m.freq } else { fs.v(m.freq) }), None);
                                    if !all_buck {
                                        mono_cell(ui, if buck { "–".to_string() } else { viewkit::fmt2(m.damping) }, None);
                                    }
                                    if has_eff {
                                        if m.eff_mass.iter().any(|&v| v.abs() > 0.0) {
                                            mono_cell(
                                                ui,
                                                format!(
                                                    "{} / {} / {}",
                                                    viewkit::fmt2(m.eff_mass[0]),
                                                    viewkit::fmt2(m.eff_mass[1]),
                                                    viewkit::fmt2(m.eff_mass[2])
                                                ),
                                                None,
                                            );
                                        } else {
                                            mono_cell(ui, "–", Some(theme::ink_muted(dark)));
                                        }
                                    }
                                    ui.end_row();
                                }
                            }
                        });
                    },
                );
            }
        });
    }

    /// Progress and log of the run in progress (shown until the results are available).
    pub(super) fn live_view(&mut self, ui: &mut egui::Ui) {
        let dark = ui.visuals().dark_mode;
        egui::Frame::new()
            .fill(theme::page_fill(dark))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                ui.set_min_size(ui.available_size());
                egui::Frame::new()
                    .fill(theme::panel_fill(dark))
                    .stroke(Stroke::new(1.0, theme::border_default(dark)))
                    .corner_radius(theme::r_md())
                    .inner_margin(egui::Margin::symmetric(12, 10))
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label(
                                theme::semibold("Simulation running — results appear here when it finishes")
                                    .color(theme::ink_primary(dark)),
                            );
                        });
                        if !self.live_progress.is_empty() {
                            ui.add_space(6.0);
                            for (name, f) in &self.live_progress {
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new(name).color(theme::ink_secondary(dark)));
                                    ui.add(egui::ProgressBar::new(*f).desired_width(240.0).show_percentage());
                                });
                            }
                        }
                    });
                ui.add_space(10.0);
                self.log_panel_body(ui, &[]);
            });
    }

    pub(super) fn log(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.log_panel(ui, results);
    }

    /// The run log: plain with one case, else tabs "All" and one per case, each with its warning / error
    /// counts. A running study shows the streamed lines (`live`), a finished one the logs of `results`.
    pub(super) fn log_panel(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let dark = ui.visuals().dark_mode;
        egui::Frame::new()
            .fill(theme::page_fill(dark))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                ui.set_min_size(ui.available_size());
                self.log_panel_body(ui, results);
            });
    }

    fn log_panel_body(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let running = self.running;
        // (case name, its lines, error of the case)
        let groups: Vec<(&str, Vec<&str>, Option<&str>)> = if running {
            self.live_progress
                .iter()
                .map(|(n, _)| {
                    (n.as_str(), self.live.iter().filter(|(c, _)| c == n).map(|(_, l)| l.as_str()).collect(), None)
                })
                .collect()
        } else {
            results
                .iter()
                .map(|r| (r.case_name.as_str(), r.log.iter().map(|l| l.as_str()).collect(), r.error.as_deref()))
                .collect()
        };
        let dark = ui.visuals().dark_mode;

        // Warning / error counts across all groups, recounted only when total line count changes
        let total: usize = groups.iter().map(|g| g.1.len()).sum::<usize>() + groups.len() + if running { self.live.len() } else { 0 };
        if self.log_counts.0 != total || self.log_counts.1.len() != groups.len() {
            let per: Vec<(u32, u32)> = groups
                .iter()
                .map(|(_, ls, err)| {
                    let (mut w, mut e) = (0, u32::from(err.is_some()));
                    for l in ls {
                        match log_kind(l) {
                            1 => w += 1,
                            2 => e += 1,
                            _ => {}
                        }
                    }
                    (w, e)
                })
                .collect();
            self.log_counts = (total, per);
        }
        let counts = self.log_counts.1.clone();
        let (aw, ae) = if running && groups.is_empty() {
            self.live.iter().fold((0u32, 0u32), |(w, e), (_, l)| match log_kind(l) {
                1 => (w + 1, e),
                2 => (w, e + 1),
                _ => (w, e),
            })
        } else {
            counts.iter().fold((0u32, 0u32), |a, c| (a.0 + c.0, a.1 + c.1))
        };

        // Top header row: Run log title, semantic status pill, search, All | Warnings | Errors toggle, Copy
        let mut copy_log = false;
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            ui.label(theme::semibold("Run log").size(16.0).color(theme::ink_primary(dark)));

            let (pill_bg, pill_fg, pill_icon, pill_txt) = if running {
                (theme::info_bg(dark), theme::accent(dark), None, "Running".to_string())
            } else if ae > 0 {
                (
                    theme::error_bg(dark),
                    theme::error(dark),
                    Some(ic::ERROR),
                    format!("{ae} error{}", if ae == 1 { "" } else { "s" }),
                )
            } else if aw > 0 {
                (
                    theme::warn_bg(dark),
                    theme::warn(dark),
                    Some(ic::WARNING),
                    format!("{aw} warning{}", if aw == 1 { "" } else { "s" }),
                )
            } else {
                (theme::success_bg(dark), theme::success(dark), Some(ic::CHECK), "Finished".to_string())
            };
            egui::Frame::new()
                .fill(pill_bg)
                .stroke(Stroke::new(1.0, pill_fg.gamma_multiply(0.35)))
                .corner_radius(theme::r_sm())
                .inner_margin(egui::Margin::symmetric(8, 3))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        if let Some(icon) = pill_icon {
                            icons::show(ui, icon, 12.0, pill_fg);
                        } else {
                            ui.spinner();
                        }
                        ui.label(theme::medium(pill_txt).size(11.5).color(pill_fg));
                    });
                });

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                if ui
                    .add(icons::button(ic::COPY, "Copy"))
                    .on_hover_text("Copy visible filtered log lines to clipboard")
                    .clicked()
                {
                    copy_log = true;
                }
                segmented_toggle(
                    ui,
                    &mut self.log_sev_filter,
                    &[(0u8, "All"), (1u8, "Warnings"), (2u8, "Errors")],
                );
                let search_w = ui.available_width().clamp(130.0, 210.0);
                ui.allocate_ui(Vec2::new(search_w, theme::ctl_h()), |ui| {
                    viewkit::search_box(
                        ui,
                        ui.make_persistent_id("log_search"),
                        &mut self.filter_log,
                        "Filter log lines…",
                        None,
                    );
                });
            });
        });

        let lf = self.filter_log.clone();
        let sev = self.log_sev_filter;
        let line_ok = |l: &str| -> bool {
            let k = log_kind(l);
            let sev_ok = match sev {
                1 => k == 1 || k == 2,
                2 => k == 2,
                _ => true,
            };
            sev_ok && (lf.trim().is_empty() || matches_filter(&lf, &[l]))
        };

        let mut pick = self.log_tab.clone();
        if groups.len() > 1 {
            if let Some(sel) = &pick
                && !groups.iter().any(|g| g.0 == sel.as_str())
            {
                pick = None;
            }
            ui.add_space(6.0);
            let case_tab = |ui: &mut egui::Ui, pick: &mut Option<String>, name: Option<&str>, w: u32, e: u32| {
                let active = pick.as_deref() == name;
                let lbl = name.unwrap_or("All cases");
                let fill = if active { theme::panel_fill(dark) } else { Color32::TRANSPARENT };
                let stroke = if active {
                    Stroke::new(1.0, theme::border_default(dark))
                } else {
                    Stroke::NONE
                };
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(lbl)
                                .size(12.0)
                                .color(if active { theme::ink_primary(dark) } else { theme::ink_secondary(dark) }),
                        )
                        .fill(fill)
                        .stroke(stroke)
                        .corner_radius(theme::r_sm()),
                    )
                    .clicked()
                {
                    *pick = name.map(str::to_string);
                }
                if e > 0 {
                    ui.label(RichText::new(format!("{e} err")).size(theme::FONT_MIN).color(theme::error(dark)));
                }
                if w > 0 {
                    ui.label(RichText::new(format!("{w} warn")).size(theme::FONT_MIN).color(theme::warn(dark)));
                }
                ui.add_space(4.0);
            };
            ui.horizontal_wrapped(|ui| {
                case_tab(ui, &mut pick, None, aw, ae);
                for (g, c) in groups.iter().zip(&counts) {
                    case_tab(ui, &mut pick, Some(g.0), c.0, c.1);
                }
            });
        }

        ui.add_space(10.0);

        // Monospace bordered log card
        let mut copied: Vec<String> = vec![];
        egui::Frame::new()
            .fill(theme::panel_fill(dark))
            .stroke(Stroke::new(1.0, theme::border_default(dark)))
            .corner_radius(theme::r_md())
            .inner_margin(egui::Margin::symmetric(0, 6))
            .show(ui, |ui| {
                ui.set_min_size(ui.available_size());
                egui::ScrollArea::vertical()
                    .id_salt(("log_card_scroll", running, groups.len() > 1))
                    .auto_shrink([false, false])
                    .stick_to_bottom(running)
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 0.0;
                        if groups.len() <= 1 {
                            if running {
                                for (_, l) in &self.live {
                                    if line_ok(l) {
                                        if copy_log {
                                            copied.push(l.clone());
                                        }
                                        log_row(ui, l);
                                    }
                                }
                            }
                            for (name, lines, err) in &groups {
                                if !running
                                    && let Some(r) = results.first()
                                {
                                    let hdr = format!(
                                        "{name} — {}, {} wall time",
                                        study_kind_label(r.kind),
                                        viewkit::fmt_time(r.wall_time)
                                    );
                                    egui::Frame::new().inner_margin(egui::Margin::symmetric(14, 4)).show(ui, |ui| {
                                        ui.label(theme::semibold(&hdr).size(12.0).color(theme::ink_primary(dark)));
                                    });
                                    if copy_log {
                                        copied.push(hdr);
                                    }
                                    for l in lines {
                                        if line_ok(l) {
                                            if copy_log {
                                                copied.push((*l).to_string());
                                            }
                                            log_row(ui, l);
                                        }
                                    }
                                }
                                if let Some(e) = err {
                                    let em = format!("error: {e}");
                                    if lf.trim().is_empty() || matches_filter(&lf, &[&em]) {
                                        if copy_log {
                                            copied.push(em.clone());
                                        }
                                        log_error_row(ui, &em);
                                    }
                                }
                            }
                        } else {
                            match &pick {
                                Some(name) => {
                                    if let Some((_, lines, err)) = groups.iter().find(|g| g.0 == name.as_str()) {
                                        for l in lines {
                                            if line_ok(l) {
                                                if copy_log {
                                                    copied.push((*l).to_string());
                                                }
                                                log_row(ui, l);
                                            }
                                        }
                                        if let Some(e) = err {
                                            let em = format!("error: {e}");
                                            if lf.trim().is_empty() || matches_filter(&lf, &[&em]) {
                                                if copy_log {
                                                    copied.push(em.clone());
                                                }
                                                log_error_row(ui, &em);
                                            }
                                        }
                                    }
                                }
                                None => {
                                    let mut all: Vec<(&str, &str)> =
                                        groups.iter().flat_map(|g| g.1.iter().map(move |l| (g.0, *l))).collect();
                                    all.sort_by(|a, b| wall_stamp(a.1).cmp(wall_stamp(b.1)));
                                    for (name, l) in all {
                                        let tagged = tag_case(l, name);
                                        if line_ok(&tagged) {
                                            if copy_log {
                                                copied.push(tagged.clone());
                                            }
                                            log_row(ui, &tagged);
                                        }
                                    }
                                    for (name, _, err) in &groups {
                                        if let Some(e) = err {
                                            let em = format!("{name}: error: {e}");
                                            if lf.trim().is_empty() || matches_filter(&lf, &[&em]) {
                                                if copy_log {
                                                    copied.push(em.clone());
                                                }
                                                log_error_row(ui, &em);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    });
            });

        if copy_log {
            ui.ctx().copy_text(copied.join("\n"));
            self.io_status = Some((true, format!("Copied {} log lines to clipboard.", copied.len())));
        }
        self.log_tab = pick;
    }

    /// Builds a clean single-table CSV (no `#` section headers) of the selected channels across enabled cases.
    pub(super) fn build_single_table_csv(&self, ctx: &egui::Context, results: &[CaseResult]) -> Result<String, String> {
        if self.selected.is_empty() {
            return Err("No channels selected — select quantities in the channel tree first, or choose Full Multi-Section Export.".into());
        }
        let enabled: Vec<&CaseResult> =
            results.iter().enumerate().filter(|(ci, _)| self.case_on[*ci]).map(|(_, r)| r).collect();
        if enabled.is_empty() {
            return Err("No cases are enabled for export.".into());
        }
        let csv_cell = |s: &str| -> String {
            if s.contains([',', '"', '\n', '\r']) { format!("\"{}\"", s.replace('"', "\"\"")) } else { s.to_string() }
        };
        let sel: Vec<(String, String)> = self.selected.iter().cloned().collect();
        let ts = UnitSel::get(ctx, "s");
        let multi = enabled.len() > 1;
        let is_static = enabled[0].kind == StudyKind::Static;
        let mut s = String::new();
        if multi {
            s.push_str("case,");
        }
        let x_hdr = if is_static { "step".to_string() } else { format!("time [{}]", ts.shown) };
        s.push_str(&csv_cell(&x_hdr));
        // Resolve displayed units from the first enabled case that has each channel
        let units: Vec<UnitSel> = sel
            .iter()
            .map(|(c, n)| {
                let u = enabled
                    .iter()
                    .find_map(|r| {
                        r.channels.iter().find(|ch| &ch.comp == c && &ch.name == n).map(|ch| ch.unit.as_str())
                    })
                    .unwrap_or("");
                UnitSel::get(ctx, u)
            })
            .collect();
        for ((c, n), u) in sel.iter().zip(&units) {
            let hdr = if u.shown.is_empty() { format!("{c}: {n}") } else { format!("{c}: {n} [{}]", u.shown) };
            s.push_str(&format!(",{}", csv_cell(&hdr)));
        }
        s.push('\n');
        for r in &enabled {
            let idx: Vec<Option<usize>> =
                sel.iter().map(|(c, n)| r.channels.iter().position(|ch| &ch.comp == c && &ch.name == n)).collect();
            let n_samples = r.sample_count();
            const CHUNK: usize = 4096;
            for start in (0..n_samples).step_by(CHUNK) {
                let end = (start + CHUNK).min(n_samples);
                let ts_chunk = r.time_slice(start..end);
                let cols: Vec<Option<Vec<f64>>> =
                    idx.iter().map(|k_opt| k_opt.map(|k| r.channel_slice(k, start..end))).collect();
                for (i, t) in ts_chunk.iter().enumerate() {
                    if multi {
                        s.push_str(&format!("{},", csv_cell(&r.case_name)));
                    }
                    let xv = if is_static { *t } else { ts.v(*t) };
                    s.push_str(&format!("{xv}"));
                    for (col_opt, u) in cols.iter().zip(&units) {
                        let v = col_opt.as_ref().and_then(|d| d.get(i)).copied().unwrap_or(f64::NAN);
                        s.push_str(&format!(",{}", u.v(v)));
                    }
                    s.push('\n');
                }
            }
        }
        Ok(s)
    }

    /// Writes the selected channels, curves and spectra of the shown cases; values are in the units
    /// currently displayed in the plots (the header of every column states the unit).
    pub(super) fn export_csv(&mut self, ctx: &egui::Context, results: &[CaseResult]) {
        if self.csv_single_table {
            let csv = match self.build_single_table_csv(ctx, results) {
                Ok(s) => s,
                Err(msg) => {
                    self.io_status = Some((false, msg));
                    return;
                }
            };
            let Some(path) =
                viewkit::save_dialog("CSV", &["csv"], "plot_results.csv")
            else {
                return;
            };
            match std::fs::write(&path, csv) {
                Ok(()) => self.io_status = Some((true, format!("Saved CSV to {}", path.display()))),
                Err(e) => self.io_status = Some((false, format!("Failed to write CSV: {e}"))),
            }
            return;
        }
        let Some(path) = viewkit::save_dialog("CSV", &["csv"], "results.csv")
        else {
            return;
        };
        let csv_cell = |s: &str| -> String {
            if s.contains([',', '"', '\n', '\r']) { format!("\"{}\"", s.replace('"', "\"\"")) } else { s.to_string() }
        };
        let mut s = String::from("# values in the units shown in the plots (unit of every column in its header)\n");
        let ts = UnitSel::get(ctx, "s");
        let fs = UnitSel::get(ctx, "Hz");
        let sel: Vec<(String, String)> = if self.selected.is_empty() {
            let mut v = vec![];
            let mut seen = BTreeSet::new();
            for (ci, r) in results.iter().enumerate() {
                if !self.case_on[ci] {
                    continue;
                }
                for c in &r.channels {
                    let k = (c.comp.clone(), c.name.clone());
                    if seen.insert(k.clone()) {
                        v.push(k);
                    }
                }
            }
            v
        } else {
            self.selected.iter().cloned().collect()
        };
        for (ci, r) in results.iter().enumerate() {
            if !self.case_on[ci] {
                continue;
            }
            s.push_str(&format!("# case: {}\n", r.case_name));
            let idx: Vec<usize> = sel
                .iter()
                .filter_map(|(c, n)| r.channels.iter().position(|ch| &ch.comp == c && &ch.name == n))
                .collect();
            let n_samples = r.sample_count();
            if n_samples > 0 && !idx.is_empty() {
                let is_static = r.kind == StudyKind::Static;
                let x_hdr = if is_static { "step".to_string() } else { format!("time [{}]", ts.shown) };
                s.push_str(&csv_cell(&x_hdr));
                let us: Vec<UnitSel> = idx.iter().map(|k| UnitSel::get(ctx, &r.channels[*k].unit)).collect();
                for (k, u) in idx.iter().zip(&us) {
                    let hdr = format!("{}: {} [{}]", r.channels[*k].comp, r.channels[*k].name, u.shown);
                    s.push_str(&format!(",{}", csv_cell(&hdr)));
                }
                s.push('\n');
                const CHUNK: usize = 4096;
                for start in (0..n_samples).step_by(CHUNK) {
                    let end = (start + CHUNK).min(n_samples);
                    let ts_chunk = r.time_slice(start..end);
                    let cols: Vec<Vec<f64>> = idx.iter().map(|&k| r.channel_slice(k, start..end)).collect();
                    for (i, t) in ts_chunk.iter().enumerate() {
                        let xv = if is_static { *t } else { ts.v(*t) };
                        s.push_str(&format!("{xv}"));
                        for (col, u) in cols.iter().zip(&us) {
                            s.push_str(&format!(",{}", u.v(col.get(i).copied().unwrap_or(f64::NAN))));
                        }
                        s.push('\n');
                    }
                }
                s.push('\n');
            }
            if !r.metrics.is_empty() {
                s.push_str("# metrics\ncomponent,metric,value,unit\n");
                for (comp, name, val, unit) in &r.metrics {
                    let u = UnitSel::get(ctx, unit);
                    s.push_str(&format!(
                        "{},{},{},{}\n",
                        csv_cell(comp),
                        csv_cell(name),
                        u.v(*val),
                        csv_cell(&u.shown)
                    ));
                }
                s.push('\n');
            }
            if !r.modes.is_empty() && r.kind == StudyKind::Buckling {
                // buckling: the load factor λ (dimensionless) of each mode
                s.push_str("# buckling modes\nmode,load factor λ\n");
                for (mi, m) in r.modes.iter().enumerate() {
                    s.push_str(&format!("{},{}\n", mi + 1, m.freq));
                }
                s.push('\n');
            } else if !r.modes.is_empty() {
                s.push_str(&format!(
                    "# modes\nmode,{},damping,eff_mass_x [kg],eff_mass_y [kg],eff_mass_z [kg]\n",
                    csv_cell(&format!("frequency [{}]", fs.shown))
                ));
                for (mi, m) in r.modes.iter().enumerate() {
                    s.push_str(&format!(
                        "{},{},{},{},{},{}\n",
                        mi + 1,
                        fs.v(m.freq),
                        m.damping,
                        m.eff_mass[0],
                        m.eff_mass[1],
                        m.eff_mass[2]
                    ));
                }
                s.push('\n');
            }
            for cv in r.curves.iter().filter(|cv| {
                self.curves
                    .as_ref()
                    .is_none_or(|c| c.sel.is_empty() || c.sel.contains(&(cv.comp.clone(), cv.name.clone())))
            }) {
                let (xu, yu) = (UnitSel::get(ctx, &cv.x_unit), UnitSel::get(ctx, &cv.unit));
                s.push_str(&format!(
                    "# curve: {}: {} [{}] over {} [{}]\n{},{}\n",
                    cv.comp,
                    cv.name,
                    yu.shown,
                    cv.x_name,
                    xu.shown,
                    csv_cell(&format!("{} [{}]", cv.x_name, xu.shown)),
                    csv_cell(&format!("{} [{}]", cv.name, yu.shown)),
                ));
                for (x, v) in cv.x.iter().zip(&cv.y) {
                    s.push_str(&format!("{},{}\n", xu.v(*x), yu.v(*v)));
                }
                s.push('\n');
            }
            for sp in r
                .spectra
                .iter()
                .filter(|sp| self.spec_sel.is_empty() || self.spec_sel.contains(&(sp.comp.clone(), sp.name.clone())))
            {
                let yu = UnitSel::get(ctx, &sp.unit);
                s.push_str(&format!(
                    "# spectrum: {}: {} [{}]\n{},{}\n",
                    sp.comp,
                    sp.name,
                    yu.shown,
                    csv_cell(&format!("frequency [{}]", fs.shown)),
                    csv_cell(&format!("{} [{}]", sp.name, yu.shown)),
                ));
                for (f, v) in sp.freq.iter().zip(&sp.data) {
                    s.push_str(&format!("{},{}\n", fs.v(*f), yu.v(*v)));
                }
                s.push('\n');
            }
        }
        match std::fs::write(&path, s) {
            Ok(()) => self.io_status = Some((true, format!("Saved CSV to {}", path.display()))),
            Err(e) => self.io_status = Some((false, format!("Failed to write CSV: {e}"))),
        }
    }
}

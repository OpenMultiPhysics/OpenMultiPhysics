//! Summary table, live view, run log panel, log formatting helpers, and CSV export.

use super::state::*;
use crate::app::icons::views;
use crate::app::viewkit::{self, UnitSel};
use eframe::egui::{self, Color32, RichText};
use omp::model::StudyKind;
use omp::run::CaseResult;
use std::collections::BTreeSet;

/// Color of a log line of kind [`log_kind`] (`None`: the default text color); the theme's error,
/// warning and accent colors, a green for finished steps and the weak text color for progress.
pub fn log_color(kind: u8, ui: &egui::Ui) -> Option<Color32> {
    let dark = ui.visuals().dark_mode;
    match kind {
        2 => Some(crate::app::theme::error(dark)),
        1 => Some(crate::app::theme::warn(dark)),
        3 => Some(ui.visuals().weak_text_color()),
        4 => Some(crate::app::theme::accent(dark)),
        5 => Some(crate::app::theme::success(dark)),
        _ => None,
    }
}

/// One line of a run log, colored by its kind: the time stamp is always dimmed, errors are red,
/// warnings amber, section headers accented (and bold), finished steps green, progress lines weak.
pub fn log_label(ui: &mut egui::Ui, l: &str) {
    use egui::text::{LayoutJob, TextFormat};
    let kind = log_kind(l);
    let font = egui::TextStyle::Monospace.resolve(ui.style());
    let font = egui::FontId::monospace((font.size * 0.9).max(crate::app::theme::FONT_MIN));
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

impl ResultsView {
    pub(super) fn table(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let enabled: Vec<&CaseResult> =
            results.iter().enumerate().filter(|(ci, _)| self.case_on[*ci]).map(|(_, r)| r).collect();
        if enabled.is_empty() {
            viewkit::empty_state(
                ui,
                views::TABLE,
                "No case enabled",
                "Enable at least one case in the Cases list on the left.",
            );
            return;
        }
        let static_mode = enabled.iter().any(|r| r.kind == StudyKind::Static);
        let f = self.filter_summary.clone();
        let ctx = ui.ctx().clone();

        let mut unique_metrics: Vec<(&str, &str, &str)> = vec![];
        let mut unique_channels: Vec<(&str, &str, &str)> = vec![];
        let mut unique_curves: Vec<(&str, &str, &str, &str, &str)> = vec![];
        let mut unique_spectra: Vec<(&str, &str, &str)> = vec![];
        let mut n_modes_all = 0usize;
        let mut n_modes_hit = 0usize;
        for r in &enabled {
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
        let r0 = enabled[0];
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

        let mut copy_csv = false;
        ui.horizontal_wrapped(|ui| {
            viewkit::search_box(
                ui,
                ui.make_persistent_id("summary_search"),
                &mut self.filter_summary,
                "Quantity, component or unit…",
                Some(&match_lbl),
            );
            if ui
                .small_button("Copy CSV")
                .on_hover_text("Copy the filtered summary table as CSV to clipboard")
                .clicked()
            {
                copy_csv = true;
            }
        });
        if copy_csv {
            let mut csv = String::from("section,component,name,unit");
            for r in &enabled {
                csv.push_str(&format!(",{}", r.case_name.replace(',', ";")));
            }
            csv.push('\n');
            for (c, n, u) in &metric_hits {
                let us = UnitSel::get(&ctx, u);
                csv.push_str(&format!("metric,{c},{n},{}", us.shown));
                for r in &enabled {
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
                for r in &enabled {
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

        let sort_hdr = |ui: &mut egui::Ui, cur_col: &mut usize, cur_asc: &mut bool, col: usize, title: &str| {
            let arrow = if *cur_col == col { if *cur_asc { " ▲" } else { " ▼" } } else { "" };
            if ui
                .selectable_label(*cur_col == col, RichText::new(format!("{title}{arrow}")).strong())
                .on_hover_text("Click to sort by this column")
                .clicked()
            {
                if *cur_col == col {
                    *cur_asc = !*cur_asc;
                } else {
                    *cur_col = col;
                    *cur_asc = true;
                }
            }
        };

        ui.separator();
        egui::ScrollArea::both().id_salt("summary_table_scroll").show(ui, |ui| {
            if n_hit == 0 && !f.trim().is_empty() {
                ui.label(RichText::new("Nothing matches the search.").weak());
            }
            if !metric_hits.is_empty() {
                ui.label(RichText::new("Metrics").strong());
                egui::Grid::new("metrics").striped(true).spacing([14.0, 4.0]).show(ui, |ui| {
                    sort_hdr(ui, &mut self.summary_sort_col, &mut self.summary_sort_asc, 0, "Component");
                    sort_hdr(ui, &mut self.summary_sort_col, &mut self.summary_sort_asc, 1, "Metric");
                    sort_hdr(ui, &mut self.summary_sort_col, &mut self.summary_sort_asc, 2, "Unit");
                    for (ri, r) in enabled.iter().enumerate() {
                        if ri == 0 {
                            sort_hdr(ui, &mut self.summary_sort_col, &mut self.summary_sort_asc, 3, &r.case_name);
                        } else {
                            ui.label(RichText::new(&r.case_name).strong());
                        }
                    }
                    ui.end_row();
                    for (c, n, u) in &metric_hits {
                        let us = UnitSel::get(&ctx, u);
                        ui.label(*c);
                        ui.label(*n);
                        ui.label(RichText::new(&us.shown).weak());
                        for r in &enabled {
                            let v = r
                                .metrics
                                .iter()
                                .find(|m| m.0 == *c && m.1 == *n)
                                .map(|m| viewkit::fmt2(us.v(m.2)))
                                .unwrap_or("–".into());
                            ui.label(v);
                        }
                        ui.end_row();
                    }
                });
                ui.add_space(10.0);
            }
            if !channel_hits.is_empty() {
                ui.label(RichText::new("Channels").strong());
                egui::Grid::new("summary").striped(true).spacing([14.0, 4.0]).show(ui, |ui| {
                    sort_hdr(ui, &mut self.summary_sort_col, &mut self.summary_sort_asc, 0, "Component");
                    sort_hdr(ui, &mut self.summary_sort_col, &mut self.summary_sort_asc, 1, "Channel");
                    sort_hdr(ui, &mut self.summary_sort_col, &mut self.summary_sort_asc, 2, "Unit");
                    for (ri, r) in enabled.iter().enumerate() {
                        if static_mode {
                            ui.label(RichText::new(format!("{} initial", r.case_name)).strong());
                            if ri == 0 {
                                sort_hdr(
                                    ui,
                                    &mut self.summary_sort_col,
                                    &mut self.summary_sort_asc,
                                    3,
                                    &format!("{} equilibrium", r.case_name),
                                );
                            } else {
                                ui.label(RichText::new(format!("{} equilibrium", r.case_name)).strong());
                            }
                        } else {
                            if ri == 0 {
                                sort_hdr(
                                    ui,
                                    &mut self.summary_sort_col,
                                    &mut self.summary_sort_asc,
                                    3,
                                    &format!("{} final", r.case_name),
                                );
                            } else {
                                ui.label(RichText::new(format!("{} final", r.case_name)).strong());
                            }
                            ui.label(RichText::new("min").strong());
                            ui.label(RichText::new("max").strong());
                        }
                    }
                    ui.end_row();
                    for (comp, name, unit) in &channel_hits {
                        let us = UnitSel::get(&ctx, unit);
                        ui.label(*comp);
                        ui.label(*name);
                        ui.label(RichText::new(&us.shown).weak());
                        for r in &enabled {
                            let k_opt = r.channels.iter().position(|ch| ch.comp == *comp && ch.name == *name);
                            let n_ch = k_opt.map_or(0, |k| r.channel_len(k));
                            let Some(k) = k_opt.filter(|_| n_ch > 0) else {
                                ui.label("–");
                                ui.label("–");
                                if !static_mode {
                                    ui.label("–");
                                }
                                continue;
                            };
                            let fm = |v: f64| viewkit::fmt2(us.v(v));
                            if static_mode {
                                ui.label(fm(r.channel_at(k, 0).unwrap_or(f64::NAN)));
                                ui.label(fm(r.channel_at(k, n_ch - 1).unwrap_or(f64::NAN)));
                            } else {
                                let (fin_v, lo, hi) = match r.channel_summary(k) {
                                    Some(cs) if cs.finite_count > 0 => (cs.final_val, cs.min, cs.max),
                                    _ => (
                                        r.channel_at(k, n_ch - 1).unwrap_or(f64::NAN),
                                        f64::INFINITY,
                                        f64::NEG_INFINITY,
                                    ),
                                };
                                ui.label(fm(fin_v));
                                ui.label(if lo.is_finite() { fm(lo) } else { "–".into() });
                                ui.label(if hi.is_finite() { fm(hi) } else { "–".into() });
                            }
                        }
                        ui.end_row();
                    }
                });
                ui.add_space(10.0);
            }
            if !curve_hits.is_empty() {
                ui.label(RichText::new("Curves").strong());
                egui::Grid::new("summary_curves").striped(true).spacing([14.0, 4.0]).show(ui, |ui| {
                    ui.label(RichText::new("Component").strong());
                    ui.label(RichText::new("Curve").strong());
                    ui.label(RichText::new("X axis").strong());
                    ui.label(RichText::new("Y unit").strong());
                    for r in &enabled {
                        ui.label(RichText::new(format!("{} X range", r.case_name)).strong());
                        ui.label(RichText::new("start").strong());
                        ui.label(RichText::new("end").strong());
                        ui.label(RichText::new("min").strong());
                        ui.label(RichText::new("max").strong());
                    }
                    ui.end_row();
                    for (comp, name, x_name, x_unit, unit) in &curve_hits {
                        let xnat = if *x_unit == "-" { "" } else { *x_unit };
                        let ynat = if *unit == "-" { "" } else { *unit };
                        let xs = UnitSel::get(&ctx, xnat);
                        let ys = UnitSel::get(&ctx, ynat);
                        ui.label(*comp);
                        ui.label(*name);
                        ui.label(if xs.shown.is_empty() {
                            (*x_name).to_string()
                        } else {
                            format!("{x_name} [{}]", xs.shown)
                        });
                        ui.label(RichText::new(if ys.shown.is_empty() { "–" } else { &ys.shown }).weak());
                        for r in &enabled {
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
                                    ui.label("–");
                                }
                            } else {
                                let x_lo = pts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
                                let x_hi = pts.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
                                let y_lo = pts.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
                                let y_hi = pts.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
                                ui.label(format!("{} .. {}", viewkit::fmt2(x_lo), viewkit::fmt2(x_hi)));
                                ui.label(viewkit::fmt2(pts.first().unwrap().1));
                                ui.label(viewkit::fmt2(pts.last().unwrap().1));
                                ui.label(viewkit::fmt2(y_lo));
                                ui.label(viewkit::fmt2(y_hi));
                            }
                        }
                        ui.end_row();
                    }
                });
                ui.add_space(10.0);
            }
            if !spec_hits.is_empty() {
                ui.label(RichText::new("Spectra").strong());
                let fs = UnitSel::get(&ctx, "Hz");
                egui::Grid::new("summary_spectra").striped(true).spacing([14.0, 4.0]).show(ui, |ui| {
                    ui.label(RichText::new("Component").strong());
                    ui.label(RichText::new("Spectrum").strong());
                    ui.label(RichText::new("Unit").strong());
                    for r in &enabled {
                        ui.label(RichText::new(format!("{} freq range", r.case_name)).strong());
                        ui.label(RichText::new("peak").strong());
                        ui.label(RichText::new("peak freq").strong());
                    }
                    ui.end_row();
                    for (comp, name, unit) in &spec_hits {
                        let ys = UnitSel::get(&ctx, unit);
                        ui.label(*comp);
                        ui.label(*name);
                        ui.label(RichText::new(&ys.shown).weak());
                        for r in &enabled {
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
                                ui.label("–");
                                ui.label("–");
                                ui.label("–");
                            } else {
                                let f_lo = pts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
                                let f_hi = pts.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
                                let peak = pts.iter().copied().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).unwrap();
                                ui.label(format!("{} .. {} {}", viewkit::fmt2(f_lo), viewkit::fmt2(f_hi), fs.shown));
                                ui.label(viewkit::fmt2(peak.1));
                                ui.label(viewkit::fmt_unit(peak.0, &fs.shown));
                            }
                        }
                        ui.end_row();
                    }
                });
                ui.add_space(10.0);
            }
            if n_modes_hit > 0 {
                ui.label(RichText::new("Modes").strong());
                let fs = UnitSel::get(&ctx, "Hz");
                let has_eff = enabled.iter().any(|r| {
                    r.kind != StudyKind::Buckling && r.modes.iter().any(|m| m.eff_mass.iter().any(|&v| v.abs() > 0.0))
                });
                // buckling modes hold the load factor λ (dimensionless) instead of a frequency
                let with_modes: Vec<&&CaseResult> = enabled.iter().filter(|r| !r.modes.is_empty()).collect();
                let all_buck = !with_modes.is_empty() && with_modes.iter().all(|r| r.kind == StudyKind::Buckling);
                let any_buck = with_modes.iter().any(|r| r.kind == StudyKind::Buckling);
                egui::Grid::new("summary_modes").striped(true).spacing([14.0, 4.0]).show(ui, |ui| {
                    ui.label(RichText::new("Case").strong());
                    ui.label(RichText::new("Mode").strong());
                    ui.label(
                        RichText::new(if all_buck {
                            "Load factor λ".to_string()
                        } else if any_buck {
                            format!("Frequency [{}] / load factor λ", fs.shown)
                        } else {
                            format!("Frequency [{}]", fs.shown)
                        })
                        .strong(),
                    );
                    if !all_buck {
                        ui.label(RichText::new("Damping ζ").strong());
                    }
                    if has_eff {
                        ui.label(RichText::new("Eff. mass x/y/z [kg]").strong());
                    }
                    ui.end_row();
                    for r in &enabled {
                        for (i, m) in r.modes.iter().enumerate() {
                            let mode_lbl = format!("mode {}", i + 1);
                            if !matches_filter(&f, &[&r.case_name, &mode_lbl, "hz"]) {
                                continue;
                            }
                            ui.label(&r.case_name);
                            ui.label(format!("{}", i + 1));
                            let buck = r.kind == StudyKind::Buckling;
                            ui.label(viewkit::fmt2(if buck { m.freq } else { fs.v(m.freq) }));
                            if !all_buck {
                                ui.label(if buck { "–".to_string() } else { viewkit::fmt2(m.damping) });
                            }
                            if has_eff {
                                if m.eff_mass.iter().any(|&v| v.abs() > 0.0) {
                                    ui.label(format!(
                                        "{} / {} / {}",
                                        viewkit::fmt2(m.eff_mass[0]),
                                        viewkit::fmt2(m.eff_mass[1]),
                                        viewkit::fmt2(m.eff_mass[2])
                                    ));
                                } else {
                                    ui.label("–");
                                }
                            }
                            ui.end_row();
                        }
                    }
                });
            }
        });
    }

    /// Progress and log of the run in progress (shown until the results are available).
    pub(super) fn live_view(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.spinner();
            ui.label(RichText::new("Simulation running — results appear here when it finishes").strong());
        });
        for (name, f) in &self.live_progress {
            ui.horizontal(|ui| {
                ui.label(name);
                ui.add(egui::ProgressBar::new(*f).desired_width(240.0).show_percentage());
            });
        }
        ui.separator();
        self.log_panel(ui, &[]);
    }

    pub(super) fn log(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.log_panel(ui, results);
    }

    /// The run log: plain with one case, else tabs "All" and one per case, each with its warning / error
    /// counts. A running study shows the streamed lines (`live`), a finished one the logs of `results`.
    pub(super) fn log_panel(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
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

        // Log search, severity filter & Copy Log toolbar
        let mut copy_log = false;
        ui.horizontal_wrapped(|ui| {
            viewkit::search_box(
                ui,
                ui.make_persistent_id("log_search"),
                &mut self.filter_log,
                "Search log lines…",
                None,
            );
            ui.selectable_value(&mut self.log_sev_filter, 0, "All");
            ui.selectable_value(&mut self.log_sev_filter, 1, "Warnings & Errors");
            ui.selectable_value(&mut self.log_sev_filter, 2, "Errors Only");
            if ui.small_button("Copy Log").on_hover_text("Copy visible filtered log lines to clipboard").clicked() {
                copy_log = true;
            }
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

        if groups.len() <= 1 {
            ui.separator();
            let mut copied: Vec<String> = vec![];
            egui::ScrollArea::vertical()
                .id_salt("log_plain")
                .auto_shrink([false, false])
                .stick_to_bottom(running)
                .show(ui, |ui| {
                    if running {
                        for (_, l) in &self.live {
                            if line_ok(l) {
                                if copy_log {
                                    copied.push(l.clone());
                                }
                                log_label(ui, l);
                            }
                        }
                    }
                    for (name, lines, err) in &groups {
                        if !running && let Some(r) = results.first() {
                            let hdr = format!(
                                "{name} — {}, {} wall time",
                                study_kind_label(r.kind),
                                viewkit::fmt_time(r.wall_time)
                            );
                            ui.label(RichText::new(&hdr).strong());
                            if copy_log {
                                copied.push(hdr);
                            }
                            for l in lines {
                                if line_ok(l) {
                                    if copy_log {
                                        copied.push((*l).to_string());
                                    }
                                    log_label(ui, l);
                                }
                            }
                        }
                        if let Some(e) = err {
                            let em = format!("error: {e}");
                            if lf.trim().is_empty() || matches_filter(&lf, &[&em]) {
                                if copy_log {
                                    copied.push(em.clone());
                                }
                                ui.colored_label(crate::app::theme::error(dark), em);
                            }
                        }
                    }
                });
            if copy_log {
                ui.ctx().copy_text(copied.join("\n"));
                self.io_status = Some((true, format!("Copied {} log lines to clipboard.", copied.len())));
            }
            return;
        }
        // warning / error counts, recounted only when the number of lines changes
        let total: usize = groups.iter().map(|g| g.1.len()).sum::<usize>() + groups.len();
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
        if let Some(sel) = &self.log_tab
            && !groups.iter().any(|g| g.0 == sel.as_str())
        {
            self.log_tab = None;
        }
        let counts = self.log_counts.1.clone();
        let (aw, ae) = counts.iter().fold((0, 0), |a, c| (a.0 + c.0, a.1 + c.1));
        let mut pick = self.log_tab.clone();
        let tab = |ui: &mut egui::Ui, pick: &mut Option<String>, name: Option<&str>, w: u32, e: u32| {
            if ui.selectable_label(pick.as_deref() == name, name.unwrap_or("All")).clicked() {
                *pick = name.map(str::to_string);
            }
            if e > 0 {
                ui.label(RichText::new(format!("{e} err")).small().color(crate::app::theme::error(dark)));
            }
            if w > 0 {
                ui.label(RichText::new(format!("{w} warn")).small().color(crate::app::theme::warn(dark)));
            }
            ui.add_space(6.0);
        };
        ui.horizontal_wrapped(|ui| {
            tab(ui, &mut pick, None, aw, ae);
            for (g, c) in groups.iter().zip(&counts) {
                tab(ui, &mut pick, Some(g.0), c.0, c.1);
            }
        });
        ui.separator();
        let mut copied: Vec<String> = vec![];
        egui::ScrollArea::vertical()
            .id_salt(("log_tabs", running))
            .auto_shrink([false, false])
            .stick_to_bottom(running)
            .show(ui, |ui| match &pick {
                Some(name) => {
                    if let Some((_, lines, err)) = groups.iter().find(|g| g.0 == name.as_str()) {
                        for l in lines {
                            if line_ok(l) {
                                if copy_log {
                                    copied.push((*l).to_string());
                                }
                                log_label(ui, l);
                            }
                        }
                        if let Some(e) = err {
                            let em = format!("error: {e}");
                            if lf.trim().is_empty() || matches_filter(&lf, &[&em]) {
                                if copy_log {
                                    copied.push(em.clone());
                                }
                                ui.colored_label(crate::app::theme::error(dark), em);
                            }
                        }
                    }
                }
                None => {
                    // every case's lines in the order they happened (the wall-clock stamps), tagged with the case
                    let mut all: Vec<(&str, &str)> =
                        groups.iter().flat_map(|g| g.1.iter().map(move |l| (g.0, *l))).collect();
                    all.sort_by(|a, b| wall_stamp(a.1).cmp(wall_stamp(b.1)));
                    for (name, l) in all {
                        let tagged = tag_case(l, name);
                        if line_ok(&tagged) {
                            if copy_log {
                                copied.push(tagged.clone());
                            }
                            log_label(ui, &tagged);
                        }
                    }
                    for (name, _, err) in &groups {
                        if let Some(e) = err {
                            let em = format!("{name}: error: {e}");
                            if lf.trim().is_empty() || matches_filter(&lf, &[&em]) {
                                if copy_log {
                                    copied.push(em.clone());
                                }
                                ui.colored_label(crate::app::theme::error(dark), em);
                            }
                        }
                    }
                }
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
                rfd::FileDialog::new().add_filter("CSV", &["csv"]).set_file_name("plot_results.csv").save_file()
            else {
                return;
            };
            match std::fs::write(&path, csv) {
                Ok(()) => self.io_status = Some((true, format!("Saved CSV to {}", path.display()))),
                Err(e) => self.io_status = Some((false, format!("Failed to write CSV: {e}"))),
            }
            return;
        }
        let Some(path) = rfd::FileDialog::new().add_filter("CSV", &["csv"]).set_file_name("results.csv").save_file()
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

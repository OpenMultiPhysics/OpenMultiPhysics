//! Live IEC 61131-3 PLC Ladder / SFC / I/O Monitor viewer (`RTab::Plc`).
//!
//! Displays real-time (cursor-synchronized) PLC diagnostics read directly from [`CaseResult`]
//! channels emitted by `ctl_plc` components:
//! - **Status banner**: Safety OK / Interlock Trip badge, active SFC step badge, scan count,
//!   watchdog overrun counter, and scan execution time `[ms]`.
//! - **Ladder Logic Monitor**: Left/right power rails (`L1`/`L2`) with per-rung energization
//!   highlighting decoded from `rung_mask` at the active time cursor `k`, contact states colored
//!   by live `io:*` channels, inline timer/counter readouts, and right-rail coils.
//! - **SFC State-Transition Monitor**: Step nodes (double-bordered initial step, highlighted active
//!   step matching `active_sfc_step` at cursor `k`), guarded transition arrows, and action qualifiers.
//! - **Timer & Counter Strip**: Live progress bars for `tmr:*.ET` (`s`) and numeric readouts for
//!   `cnt:*.CV`.
//! - **Filterable DI/DO/AI/AO I/O Table**: Direction badge, live LED / engineering value at cursor
//!   `k`, run min/max, unit, and bound plant component/channel.

#![cfg(feature = "gui")]

use super::theme as app_theme;
use super::viewkit::{fmt2, fmt_time, theme};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind,
    Vec2,
};
use omp::model::{Component, Project, Value};
use omp::plc::{
    IoBinding, IoDir, LadderCoil, LadderElement, LadderProgram, SfcProgram, parse_io_map_param,
    parse_ladder, parse_sfc,
};
use omp::run::CaseResult;
use std::collections::{BTreeMap, BTreeSet};

/// Returns `true` when `r` contains standard `ctl_plc` result channels.
pub fn has_data(r: &CaseResult) -> bool {
    if r.time.is_empty() {
        return false;
    }
    let mut comps_with_safety: BTreeSet<&str> = BTreeSet::new();
    let mut comps_with_plc_diag: BTreeSet<&str> = BTreeSet::new();
    for ch in &r.channels {
        if ch.name == "safety_ok" {
            comps_with_safety.insert(ch.comp.as_str());
        } else if matches!(
            ch.name.as_str(),
            "rung_mask" | "active_sfc_step" | "scan_overruns" | "scan_count"
        ) || ch.name.starts_with("io:")
        {
            comps_with_plc_diag.insert(ch.comp.as_str());
        }
    }
    comps_with_safety.iter().any(|c| comps_with_plc_diag.contains(c))
}

/// Active sub-view inside the PLC Monitor tab.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PlcSubTab {
    #[default]
    Overview,
    Ladder,
    Sfc,
    IoTable,
}

impl PlcSubTab {
    pub const ALL: [PlcSubTab; 4] = [
        PlcSubTab::Overview,
        PlcSubTab::Ladder,
        PlcSubTab::Sfc,
        PlcSubTab::IoTable,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Overview => "Overview",
            Self::Ladder => "Ladder",
            Self::Sfc => "SFC",
            Self::IoTable => "I/O & Timers",
        }
    }
}

/// Extracted channel indices for one `ctl_plc` component inside a [`CaseResult`].
#[derive(Clone, Debug, Default)]
struct PlcChannelGroup {
    comp: String,
    ch_safety_ok: Option<usize>,
    ch_sfc_step: Option<usize>,
    ch_rung_mask: Option<usize>,
    ch_scan_count: Option<usize>,
    ch_scan_overruns: Option<usize>,
    ch_scan_time_ms: Option<usize>,
    /// `(tag, channel_idx, unit)`
    io_channels: Vec<(String, usize, String)>,
    /// `(timer_instance, channel_idx)`
    timer_channels: Vec<(String, usize)>,
    /// `(counter_instance, channel_idx)`
    counter_channels: Vec<(String, usize)>,
}

fn collect_plc_groups(r: &CaseResult) -> Vec<PlcChannelGroup> {
    let mut map: BTreeMap<String, PlcChannelGroup> = BTreeMap::new();
    for (idx, ch) in r.channels.iter().enumerate() {
        let is_plc_ch = matches!(
            ch.name.as_str(),
            "safety_ok"
                | "active_sfc_step"
                | "rung_mask"
                | "scan_count"
                | "scan_overruns"
                | "scan_time_ms"
        ) || ch.name.starts_with("io:")
            || ch.name.starts_with("tmr:")
            || ch.name.starts_with("cnt:");
        if !is_plc_ch {
            continue;
        }
        let g = map.entry(ch.comp.clone()).or_insert_with(|| PlcChannelGroup {
            comp: ch.comp.clone(),
            ..PlcChannelGroup::default()
        });
        match ch.name.as_str() {
            "safety_ok" => g.ch_safety_ok = Some(idx),
            "active_sfc_step" => g.ch_sfc_step = Some(idx),
            "rung_mask" => g.ch_rung_mask = Some(idx),
            "scan_count" => g.ch_scan_count = Some(idx),
            "scan_overruns" => g.ch_scan_overruns = Some(idx),
            "scan_time_ms" => g.ch_scan_time_ms = Some(idx),
            n if n.starts_with("io:") => {
                let tag = n.trim_start_matches("io:").to_string();
                g.io_channels.push((tag, idx, ch.unit.clone()));
            }
            n if n.starts_with("tmr:") => {
                let inst = n.trim_start_matches("tmr:").trim_end_matches(".ET").to_string();
                g.timer_channels.push((inst, idx));
            }
            n if n.starts_with("cnt:") => {
                let inst = n.trim_start_matches("cnt:").trim_end_matches(".CV").to_string();
                g.counter_channels.push((inst, idx));
            }
            _ => {}
        }
    }
    map.into_values()
        .filter(|g| {
            g.ch_safety_ok.is_some()
                && (g.ch_rung_mask.is_some()
                    || g.ch_sfc_step.is_some()
                    || g.ch_scan_overruns.is_some()
                    || !g.io_channels.is_empty())
        })
        .collect()
}

fn sample_at(r: &CaseResult, ch_idx: Option<usize>, k: usize) -> Option<f64> {
    let i = ch_idx?;
    let series = r.data.get(i)?;
    if series.is_empty() {
        return None;
    }
    Some(series[k.min(series.len() - 1)])
}

fn channel_min_max(r: &CaseResult, ch_idx: usize) -> (f64, f64) {
    let Some(s) = r.data.get(ch_idx) else {
        return (0.0, 0.0);
    };
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in s {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if lo.is_finite() && hi.is_finite() {
        (lo, hi)
    } else {
        (0.0, 0.0)
    }
}

fn nearest_sample_index(times: &[f64], t_target: f64) -> usize {
    if times.is_empty() {
        return 0;
    }
    match times.binary_search_by(|v| v.partial_cmp(&t_target).unwrap_or(std::cmp::Ordering::Equal)) {
        Ok(i) => i,
        Err(0) => 0,
        Err(i) if i >= times.len() => times.len() - 1,
        Err(i) => {
            if (times[i] - t_target).abs() < (t_target - times[i - 1]).abs() {
                i
            } else {
                i - 1
            }
        }
    }
}

/// Persistent GUI state for the live PLC Ladder / SFC / I/O Monitor results tab.
pub struct PlcView {
    pub selected_plc: usize,
    pub sub_tab: PlcSubTab,
    /// Active sample index into `CaseResult::time`.
    pub cursor_idx: usize,
    /// Optional external cursor timestamp synced from Plots / Animation tabs.
    synced_time: Option<f64>,
    /// Case-insensitive filter for the DI/DO/AI/AO table.
    pub io_filter: String,
    /// Direction filter (`None` = all, `Some(dir)` = filter to one direction).
    pub dir_filter: Option<IoDir>,
}

impl Default for PlcView {
    fn default() -> Self {
        Self {
            selected_plc: 0,
            sub_tab: PlcSubTab::Overview,
            cursor_idx: 0,
            synced_time: None,
            io_filter: String::new(),
            dir_filter: None,
        }
    }
}

impl PlcView {
    /// Synchronize the monitor's time cursor to an external result timestamp `t` [s].
    pub fn sync_time(&mut self, t: f64) {
        if t.is_finite() {
            self.synced_time = Some(t);
        }
    }

    /// Left sidebar tree showing PLC instances, live safety status, and quick filters.
    pub fn tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        let groups = collect_plc_groups(r);
        if groups.is_empty() {
            ui.label(RichText::new("No PLC channels found.").weak());
            return;
        }
        self.selected_plc = self.selected_plc.min(groups.len() - 1);
        let k = self.resolve_cursor(r);

        ui.label(RichText::new("PLC Controllers").strong());
        ui.add_space(4.0);
        for (i, g) in groups.iter().enumerate() {
            let safe_ok = sample_at(r, g.ch_safety_ok, k).unwrap_or(1.0) >= 0.5;
            let overruns = sample_at(r, g.ch_scan_overruns, k).unwrap_or(0.0).round() as u64;
            let selected = i == self.selected_plc;
            ui.horizontal(|ui| {
                let dot_col = if safe_ok {
                    Color32::from_rgb(38, 178, 92)
                } else {
                    Color32::from_rgb(220, 62, 62)
                };
                let (rect, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                ui.painter().circle_filled(rect.center(), 4.5, dot_col);
                if ui.selectable_label(selected, &g.comp).clicked() {
                    self.selected_plc = i;
                }
                if overruns > 0 {
                    ui.label(
                        RichText::new(format!("OVR:{overruns}"))
                            .small()
                            .color(Color32::from_rgb(230, 150, 30)),
                    );
                }
            });
        }

        ui.separator();
        ui.label(RichText::new("I/O Filter").strong());
        ui.text_edit_singleline(&mut self.io_filter);
        ui.horizontal_wrapped(|ui| {
            if ui.selectable_label(self.dir_filter.is_none(), "All").clicked() {
                self.dir_filter = None;
            }
            for d in [IoDir::Di, IoDir::Do, IoDir::Ai, IoDir::Ao] {
                if ui.selectable_label(self.dir_filter == Some(d), d.as_str()).clicked() {
                    self.dir_filter = Some(d);
                }
            }
        });
    }

    fn resolve_cursor(&mut self, r: &CaseResult) -> usize {
        if r.time.is_empty() {
            return 0;
        }
        if let Some(t) = self.synced_time.take() {
            self.cursor_idx = nearest_sample_index(&r.time, t);
        }
        self.cursor_idx = self.cursor_idx.min(r.time.len() - 1);
        self.cursor_idx
    }

    /// Render the main live Ladder / SFC / I/O Monitor panel.
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        _case: usize,
        r: &CaseResult,
        project: Option<&Project>,
    ) {
        let groups = collect_plc_groups(r);
        if groups.is_empty() {
            ui.label(RichText::new("This case has no PLC (ctl_plc) result channels.").weak());
            return;
        }
        self.selected_plc = self.selected_plc.min(groups.len() - 1);
        let k = self.resolve_cursor(r);
        let g = &groups[self.selected_plc];
        let t_now = r.time.get(k).copied().unwrap_or(0.0);

        // Locate matching ctl_plc component in project (if provided) for Ladder/SFC diagrams & io_map metadata
        let comp_opt: Option<&Component> = project.and_then(|p| {
            p.components
                .iter()
                .find(|c| c.kind == "ctl_plc" && c.name == g.comp)
        });
        let io_bindings: BTreeMap<String, IoBinding> = comp_opt
            .and_then(|c| parse_io_map_param(c).ok())
            .unwrap_or_default()
            .into_iter()
            .map(|b| (b.tag.clone(), b))
            .collect();

        // Top toolbar: time cursor slider + sub-tabs + status pills
        let safe_ok = sample_at(r, g.ch_safety_ok, k).unwrap_or(1.0) >= 0.5;
        let sfc_step = sample_at(r, g.ch_sfc_step, k).unwrap_or(-1.0).round() as i64;
        let rung_mask = sample_at(r, g.ch_rung_mask, k).unwrap_or(0.0).max(0.0).round() as u64;
        let scan_count = sample_at(r, g.ch_scan_count, k).unwrap_or(0.0).round() as u64;
        let overruns = sample_at(r, g.ch_scan_overruns, k).unwrap_or(0.0).round() as u64;
        let scan_ms = sample_at(r, g.ch_scan_time_ms, k).unwrap_or(0.0);

        ui.horizontal_wrapped(|ui| {
            for tab in PlcSubTab::ALL {
                if ui.selectable_label(self.sub_tab == tab, tab.label()).clicked() {
                    self.sub_tab = tab;
                }
            }
            ui.separator();
            // Safety OK / Trip pill
            let (s_txt, s_bg) = if safe_ok {
                ("SAFE OK", Color32::from_rgb(32, 148, 78))
            } else {
                ("SAFETY TRIP", Color32::from_rgb(200, 44, 44))
            };
            status_pill(ui, s_txt, s_bg);
            if sfc_step >= 0 {
                status_pill(
                    ui,
                    &format!("SFC Step {sfc_step}"),
                    Color32::from_rgb(38, 122, 198),
                );
            }
            status_pill(
                ui,
                &format!("Scans: {scan_count}"),
                Color32::from_gray(72),
            );
            let ovr_bg = if overruns == 0 {
                Color32::from_gray(72)
            } else {
                Color32::from_rgb(205, 118, 22)
            };
            status_pill(ui, &format!("Overruns: {overruns}"), ovr_bg);
            ui.label(RichText::new(format!("Exec: {:.3} ms", scan_ms)).small().weak());
        });

        // Synchronized time cursor scrubber
        if r.time.len() > 1 {
            ui.horizontal(|ui| {
                ui.label(RichText::new(format!("t = {}", fmt_time(t_now))).monospace());
                let max_k = r.time.len() - 1;
                ui.add(
                    egui::Slider::new(&mut self.cursor_idx, 0..=max_k)
                        .show_value(false)
                        .clamping(egui::SliderClamping::Always),
                );
                ui.label(
                    RichText::new(format!("sample {}/{}", self.cursor_idx + 1, r.time.len()))
                        .small()
                        .weak(),
                );
            });
        }
        ui.separator();

        // Snapshot live tag values at cursor k for contact/coil highlighting
        let mut live_tags: BTreeMap<String, f64> = BTreeMap::new();
        for (tag, ch_idx, _) in &g.io_channels {
            if let Some(v) = sample_at(r, Some(*ch_idx), k) {
                live_tags.insert(tag.clone(), v);
            }
        }
        live_tags.insert("safety_ok".into(), if safe_ok { 1.0 } else { 0.0 });

        let mut live_timers: BTreeMap<String, f64> = BTreeMap::new();
        for (tn, ch_idx) in &g.timer_channels {
            if let Some(v) = sample_at(r, Some(*ch_idx), k) {
                live_timers.insert(tn.clone(), v);
            }
        }
        let mut live_counters: BTreeMap<String, i64> = BTreeMap::new();
        for (cn, ch_idx) in &g.counter_channels {
            if let Some(v) = sample_at(r, Some(*ch_idx), k) {
                live_counters.insert(cn.clone(), v.round() as i64);
            }
        }

        let ladder_prog = comp_opt.and_then(try_parse_comp_ladder);
        let sfc_prog = comp_opt.and_then(try_parse_comp_sfc);

        egui::ScrollArea::vertical().id_salt("plc_view_body").show(ui, |ui| {
            match self.sub_tab {
                PlcSubTab::Overview => {
                    if let Some(ref lp) = ladder_prog {
                        ui.label(RichText::new("Ladder Logic (Live Power Flow)").strong());
                        draw_ladder_canvas(
                            ui,
                            lp,
                            rung_mask,
                            &live_tags,
                            &live_timers,
                            &live_counters,
                        );
                        ui.add_space(8.0);
                    } else if rung_mask != 0 {
                        draw_rung_mask_strip(ui, rung_mask);
                        ui.add_space(8.0);
                    }
                    if let Some(ref sp) = sfc_prog {
                        ui.label(RichText::new("Sequential Function Chart (Live Active Step)").strong());
                        draw_sfc_canvas(ui, sp, sfc_step);
                        ui.add_space(8.0);
                    }
                    if !g.timer_channels.is_empty() || !g.counter_channels.is_empty() {
                        draw_timers_and_counters(ui, r, g, k);
                        ui.add_space(8.0);
                    }
                    draw_io_table(ui, r, g, k, &io_bindings, &self.io_filter, self.dir_filter);
                }
                PlcSubTab::Ladder => {
                    if let Some(ref lp) = ladder_prog {
                        draw_ladder_canvas(
                            ui,
                            lp,
                            rung_mask,
                            &live_tags,
                            &live_timers,
                            &live_counters,
                        );
                    } else {
                        draw_rung_mask_strip(ui, rung_mask);
                        ui.label(
                            RichText::new(
                                "Open a Ladder Logic (LD) ctl_plc program to render full rung contacts & coils.",
                            )
                            .weak(),
                        );
                    }
                }
                PlcSubTab::Sfc => {
                    if let Some(ref sp) = sfc_prog {
                        draw_sfc_canvas(ui, sp, sfc_step);
                    } else if sfc_step >= 0 {
                        ui.label(
                            RichText::new(format!("Active SFC Step ID: {sfc_step}"))
                                .strong()
                                .size(16.0),
                        );
                    } else {
                        ui.label(
                            RichText::new("No Sequential Function Chart active on this PLC.")
                                .weak(),
                        );
                    }
                }
                PlcSubTab::IoTable => {
                    if !g.timer_channels.is_empty() || !g.counter_channels.is_empty() {
                        draw_timers_and_counters(ui, r, g, k);
                        ui.add_space(8.0);
                    }
                    draw_io_table(ui, r, g, k, &io_bindings, &self.io_filter, self.dir_filter);
                }
            }
        });
    }
}

fn try_parse_comp_ladder(c: &Component) -> Option<LadderProgram> {
    let lang = match c.params.get("lang") {
        Some(Value::Choice(s)) => s.to_ascii_lowercase(),
        _ => return None,
    };
    if !lang.contains("ladder") && lang != "ld" {
        return None;
    }
    let src = match c.params.get("program") {
        Some(Value::Text(s)) => s.as_str(),
        _ => return None,
    };
    parse_ladder(src).ok().filter(|p| !p.rungs.is_empty())
}

fn try_parse_comp_sfc(c: &Component) -> Option<SfcProgram> {
    let lang = match c.params.get("lang") {
        Some(Value::Choice(s)) => s.to_ascii_lowercase(),
        _ => return None,
    };
    if !lang.contains("sfc") && !lang.contains("sequential") {
        return None;
    }
    let src = match c.params.get("program") {
        Some(Value::Text(s)) => s.as_str(),
        _ => return None,
    };
    parse_sfc(src).ok().filter(|p| !p.steps.is_empty())
}

fn status_pill(ui: &mut egui::Ui, label: &str, bg: Color32) {
    let ink = app_theme::on_solid(bg);
    egui::Frame::new()
        .fill(bg)
        .corner_radius(CornerRadius::same(app_theme::R_SM))
        .inner_margin(egui::Margin::symmetric(8, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(label).small().strong().color(ink));
        });
}

fn draw_rung_mask_strip(ui: &mut egui::Ui, rung_mask: u64) {
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Energized Rungs:").strong());
        let top_bit = (64 - rung_mask.leading_zeros()).max(8).min(32) as usize;
        for i in 0..top_bit {
            let on = (rung_mask & (1u64 << i)) != 0;
            let bg = if on {
                Color32::from_rgb(38, 178, 92)
            } else {
                Color32::from_gray(64)
            };
            status_pill(ui, &format!("R{i}"), bg);
        }
    });
}

/// Draw full Ladder Logic rungs between left (`L1`) and right (`L2`) power rails with live
/// energization highlighting.
fn draw_ladder_canvas(
    ui: &mut egui::Ui,
    prog: &LadderProgram,
    rung_mask: u64,
    live_tags: &BTreeMap<String, f64>,
    live_timers: &BTreeMap<String, f64>,
    live_counters: &BTreeMap<String, i64>,
) {
    let dark = ui.visuals().dark_mode;
    let (bg, txt_col, outline) = theme(dark);
    let energized_col = Color32::from_rgb(40, 195, 96);
    let dead_col = if dark { Color32::from_gray(110) } else { Color32::from_gray(145) };

    let rung_h = 68.0f32;
    let total_h = (prog.rungs.len() as f32 * rung_h + 24.0).max(96.0);
    let avail_w = ui.available_width().max(520.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, total_h), Sense::hover());
    let p = ui.painter().with_clip_rect(rect);

    p.rect_filled(rect, CornerRadius::same(app_theme::R_MD), bg);
    p.rect_stroke(
        rect,
        CornerRadius::same(app_theme::R_MD),
        Stroke::new(1.0, outline),
        StrokeKind::Inside,
    );

    let x_l1 = rect.left() + 24.0;
    let x_l2 = rect.right() - 24.0;
    // Power rails L1 (always energized) and L2 (return rail)
    p.line_segment(
        [Pos2::new(x_l1, rect.top() + 10.0), Pos2::new(x_l1, rect.bottom() - 10.0)],
        Stroke::new(3.0, energized_col),
    );
    p.line_segment(
        [Pos2::new(x_l2, rect.top() + 10.0), Pos2::new(x_l2, rect.bottom() - 10.0)],
        Stroke::new(2.5, dead_col),
    );

    let font_lbl = FontId::proportional(11.0);
    let font_sym = FontId::monospace(11.5);

    for (idx, rung) in prog.rungs.iter().enumerate() {
        let y_mid = rect.top() + 14.0 + idx as f32 * rung_h + rung_h * 0.5;
        let rung_on = idx < 52 && ((rung_mask & (1u64 << idx)) != 0);
        let wire_col = if rung_on { energized_col } else { dead_col };
        let wire_w = if rung_on { 2.6 } else { 1.5 };

        // Rung label
        let lbl = if rung.label.is_empty() {
            format!("Rung {idx}")
        } else {
            format!("R{idx}: {}", rung.label)
        };
        p.text(
            Pos2::new(x_l1 + 8.0, y_mid - 24.0),
            Align2::LEFT_CENTER,
            lbl,
            font_lbl.clone(),
            if rung_on { energized_col } else { txt_col },
        );

        // Baseline wire across the rung
        p.line_segment([Pos2::new(x_l1, y_mid), Pos2::new(x_l2, y_mid)], Stroke::new(wire_w, wire_col));

        // Layout elements evenly from left to coil zone
        let coil_zone_w = (rung.coils.len().max(1) as f32 * 104.0).min(240.0);
        let elem_zone_w = (x_l2 - x_l1 - coil_zone_w - 28.0).max(120.0);
        let n_elems = rung.elements.len().max(1);
        let step_x = elem_zone_w / n_elems as f32;

        for (e_i, elem) in rung.elements.iter().enumerate() {
            let cx = x_l1 + 16.0 + step_x * (e_i as f32 + 0.5);
            let box_w = (step_x * 0.84).clamp(64.0, 128.0);
            let box_rect = Rect::from_center_size(Pos2::new(cx, y_mid), Vec2::new(box_w, 30.0));

            let (sym_text, is_true) = match elem {
                LadderElement::NoContact { tag } => {
                    let v = live_tags.get(tag).copied().unwrap_or(0.0) >= 0.5;
                    (format!("[ {tag} ]"), v)
                }
                LadderElement::NcContact { tag } => {
                    let v = live_tags.get(tag).copied().unwrap_or(0.0) < 0.5;
                    (format!("[/{tag}]"), v)
                }
                LadderElement::PosEdgeContact { tag } => {
                    let v = live_tags.get(tag).copied().unwrap_or(0.0) >= 0.5;
                    (format!("[P {tag}]"), v)
                }
                LadderElement::NegEdgeContact { tag } => {
                    let v = live_tags.get(tag).copied().unwrap_or(0.0) < 0.5;
                    (format!("[N {tag}]"), v)
                }
                LadderElement::Compare { lhs, op, rhs } => {
                    (format!("{lhs} {} {}", op.symbol(), fmt2(*rhs)), rung_on)
                }
                LadderElement::Branch { paths } => {
                    let names: Vec<String> = paths
                        .iter()
                        .map(|path| {
                            path.first()
                                .map(short_elem_label)
                                .unwrap_or_else(|| "branch".into())
                        })
                        .collect();
                    (format!("({})", names.join(" | ")), rung_on)
                }
                LadderElement::FbBox { instance, fb_kind, .. } => {
                    let extra = if let Some(&et) = live_timers.get(instance) {
                        format!(" ET={:.2}s", et)
                    } else if let Some(&cv) = live_counters.get(instance) {
                        format!(" CV={cv}")
                    } else {
                        String::new()
                    };
                    (format!("{fb_kind} {instance}{extra}"), rung_on)
                }
            };

            let fill = if is_true {
                Color32::from_rgba_unmultiplied(36, 178, 92, if dark { 75 } else { 45 })
            } else {
                app_theme::card_fill(dark, false)
            };
            let stroke_col = if is_true { energized_col } else { outline };
            p.rect_filled(box_rect, CornerRadius::same(4), fill);
            p.rect_stroke(
                box_rect,
                CornerRadius::same(4),
                Stroke::new(if is_true { 1.8 } else { 1.0 }, stroke_col),
                StrokeKind::Inside,
            );
            p.text(
                box_rect.center(),
                Align2::CENTER_CENTER,
                sym_text,
                font_sym.clone(),
                txt_col,
            );
        }

        // Right-rail coils
        for (c_i, coil) in rung.coils.iter().enumerate() {
            let cx = x_l2 - 58.0 - c_i as f32 * 98.0;
            let c_rect = Rect::from_center_size(Pos2::new(cx, y_mid), Vec2::new(92.0, 28.0));
            let (lbl_c, tag_name) = match coil {
                LadderCoil::Normal { tag } => (format!("( {tag} )"), tag.as_str()),
                LadderCoil::Negated { tag } => (format!("(/{tag})"), tag.as_str()),
                LadderCoil::Set { tag } => (format!("(S {tag})"), tag.as_str()),
                LadderCoil::Reset { tag } => (format!("(R {tag})"), tag.as_str()),
                LadderCoil::Move { tag, .. } => (format!("MOV->{tag}"), tag.as_str()),
            };
            let out_on = live_tags.get(tag_name).copied().map_or(rung_on, |v| v >= 0.5);
            let fill = if out_on {
                Color32::from_rgb(34, 160, 86)
            } else {
                app_theme::card_fill(dark, false)
            };
            let ink = if out_on { app_theme::on_solid(fill) } else { txt_col };
            p.rect_filled(c_rect, CornerRadius::same(12), fill);
            p.rect_stroke(
                c_rect,
                CornerRadius::same(12),
                Stroke::new(if out_on { 2.0 } else { 1.0 }, if out_on { energized_col } else { outline }),
                StrokeKind::Inside,
            );
            p.text(c_rect.center(), Align2::CENTER_CENTER, lbl_c, font_sym.clone(), ink);
        }
    }
}

fn short_elem_label(e: &LadderElement) -> String {
    match e {
        LadderElement::NoContact { tag } => tag.clone(),
        LadderElement::NcContact { tag } => format!("/{tag}"),
        LadderElement::PosEdgeContact { tag } => format!("P:{tag}"),
        LadderElement::NegEdgeContact { tag } => format!("N:{tag}"),
        LadderElement::Compare { lhs, op, rhs } => format!("{lhs}{}{}", op.symbol(), fmt2(*rhs)),
        LadderElement::Branch { .. } => "OR".into(),
        LadderElement::FbBox { instance, .. } => instance.clone(),
    }
}

/// Draw Sequential Function Chart steps, active step highlight, transitions, and action blocks.
fn draw_sfc_canvas(ui: &mut egui::Ui, prog: &SfcProgram, active_step_id: i64) {
    let dark = ui.visuals().dark_mode;
    let (bg, txt_col, outline) = theme(dark);
    let active_col = Color32::from_rgb(38, 186, 102);

    let step_h = 74.0f32;
    let total_h = (prog.steps.len() as f32 * step_h + 24.0).max(110.0);
    let avail_w = ui.available_width().max(480.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, total_h), Sense::hover());
    let p = ui.painter().with_clip_rect(rect);

    p.rect_filled(rect, CornerRadius::same(app_theme::R_MD), bg);
    p.rect_stroke(
        rect,
        CornerRadius::same(app_theme::R_MD),
        Stroke::new(1.0, outline),
        StrokeKind::Inside,
    );

    let mut step_centers: BTreeMap<i64, Pos2> = BTreeMap::new();
    let step_x = rect.left() + 110.0;

    for (idx, step) in prog.steps.iter().enumerate() {
        let cy = rect.top() + 16.0 + idx as f32 * step_h + 24.0;
        let center = Pos2::new(step_x, cy);
        step_centers.insert(step.id, center);

        let is_active = step.id == active_step_id;
        let box_rect = Rect::from_center_size(center, Vec2::new(148.0, 36.0));
        let fill = if is_active {
            active_col
        } else {
            app_theme::card_fill(dark, false)
        };
        let ink = if is_active { app_theme::on_solid(fill) } else { txt_col };
        p.rect_filled(box_rect, CornerRadius::same(4), fill);
        p.rect_stroke(
            box_rect,
            CornerRadius::same(4),
            Stroke::new(if is_active { 2.2 } else { 1.2 }, if is_active { active_col } else { outline }),
            StrokeKind::Inside,
        );
        // IEC 61131-3 double-border convention for initial step
        if step.initial {
            p.rect_stroke(
                box_rect.shrink(3.5),
                CornerRadius::same(2),
                Stroke::new(1.0, ink),
                StrokeKind::Inside,
            );
        }
        p.text(
            box_rect.center(),
            Align2::CENTER_CENTER,
            format!("S{}: {}", step.id, step.name),
            FontId::proportional(12.0),
            ink,
        );

        // Action qualifier block to the right of the step
        if !step.actions.is_empty() {
            let act_x0 = box_rect.right() + 18.0;
            p.line_segment(
                [Pos2::new(box_rect.right(), cy), Pos2::new(act_x0, cy)],
                Stroke::new(1.2, outline),
            );
            let act_summary: Vec<String> = step
                .actions
                .iter()
                .map(|a| {
                    let q = match &a.qualifier {
                        omp::plc::SfcActionQualifier::N => "N".into(),
                        omp::plc::SfcActionQualifier::S => "S".into(),
                        omp::plc::SfcActionQualifier::R => "R".into(),
                        omp::plc::SfcActionQualifier::P1 => "P1".into(),
                        omp::plc::SfcActionQualifier::P0 => "P0".into(),
                        omp::plc::SfcActionQualifier::D { delay_s } => format!("D({delay_s:.2}s)"),
                        omp::plc::SfcActionQualifier::L { limit_s } => format!("L({limit_s:.2}s)"),
                        omp::plc::SfcActionQualifier::St { .. } => "ST".into(),
                    };
                    if let Some(v) = a.value {
                        format!("[{q}] {}={}", a.tag, fmt2(v))
                    } else if !a.tag.is_empty() {
                        format!("[{q}] {}", a.tag)
                    } else {
                        format!("[{q}]")
                    }
                })
                .collect();
            let act_rect = Rect::from_min_size(
                Pos2::new(act_x0, cy - 15.0),
                Vec2::new((rect.right() - act_x0 - 16.0).max(120.0), 30.0),
            );
            p.rect_filled(act_rect, CornerRadius::same(3), app_theme::card_fill(dark, false));
            p.rect_stroke(act_rect, CornerRadius::same(3), Stroke::new(1.0, outline), StrokeKind::Inside);
            p.text(
                Pos2::new(act_rect.left() + 8.0, act_rect.center().y),
                Align2::LEFT_CENTER,
                act_summary.join("   "),
                FontId::monospace(11.0),
                txt_col,
            );
        }
    }

    // Draw vertical transitions between adjacent/non-adjacent steps with guard cross-bars
    for tr in &prog.transitions {
        if let (Some(&a), Some(&b)) = (step_centers.get(&tr.from_step), step_centers.get(&tr.to_step))
        {
            let col = if tr.from_step == active_step_id { active_col } else { outline };
            let y1 = a.y + 18.0;
            let y2 = b.y - 18.0;
            if y2 > y1 {
                let ym = 0.5 * (y1 + y2);
                p.line_segment([Pos2::new(a.x, y1), Pos2::new(b.x, y2)], Stroke::new(1.5, col));
                // IEC 61131-3 horizontal transition bar
                p.line_segment(
                    [Pos2::new(a.x - 10.0, ym), Pos2::new(a.x + 10.0, ym)],
                    Stroke::new(2.5, col),
                );
                p.text(
                    Pos2::new(a.x + 14.0, ym),
                    Align2::LEFT_CENTER,
                    &tr.guard_st,
                    FontId::monospace(10.5),
                    txt_col,
                );
            } else {
                // Loopback transition drawn along the left margin
                let x_loop = rect.left() + 18.0;
                p.line_segment([Pos2::new(a.x - 74.0, a.y), Pos2::new(x_loop, a.y)], Stroke::new(1.2, col));
                p.line_segment([Pos2::new(x_loop, a.y), Pos2::new(x_loop, b.y)], Stroke::new(1.2, col));
                p.line_segment([Pos2::new(x_loop, b.y), Pos2::new(b.x - 74.0, b.y)], Stroke::new(1.2, col));
            }
        }
    }
}

fn draw_timers_and_counters(
    ui: &mut egui::Ui,
    r: &CaseResult,
    g: &PlcChannelGroup,
    k: usize,
) {
    ui.label(RichText::new("Timers & Counters").strong());
    ui.horizontal_wrapped(|ui| {
        for (tn, ch_idx) in &g.timer_channels {
            let et = sample_at(r, Some(*ch_idx), k).unwrap_or(0.0);
            let (_, max_et) = channel_min_max(r, *ch_idx);
            let frac = if max_et > 1e-9 { (et / max_et).clamp(0.0, 1.0) as f32 } else { 0.0 };
            ui.group(|ui| {
                ui.vertical(|ui| {
                    ui.label(RichText::new(format!("TMR {tn}")).small().strong());
                    ui.add(
                        egui::ProgressBar::new(frac)
                            .desired_width(140.0)
                            .text(format!("ET = {:.3} s", et)),
                    );
                });
            });
        }
        for (cn, ch_idx) in &g.counter_channels {
            let cv = sample_at(r, Some(*ch_idx), k).unwrap_or(0.0).round() as i64;
            ui.group(|ui| {
                ui.vertical(|ui| {
                    ui.label(RichText::new(format!("CNT {cn}")).small().strong());
                    ui.label(RichText::new(format!("CV = {cv}")).monospace().strong());
                });
            });
        }
    });
}

fn draw_io_table(
    ui: &mut egui::Ui,
    r: &CaseResult,
    g: &PlcChannelGroup,
    k: usize,
    bindings: &BTreeMap<String, IoBinding>,
    filter: &str,
    dir_filter: Option<IoDir>,
) {
    ui.label(RichText::new("Live I/O Image Table (DI / DO / AI / AO)").strong());
    let filt = filter.trim().to_ascii_lowercase();

    egui::Grid::new("plc_io_table")
        .striped(true)
        .min_col_width(60.0)
        .show(ui, |ui| {
            ui.label(RichText::new("Dir").strong());
            ui.label(RichText::new("Tag").strong());
            ui.label(RichText::new("Value").strong());
            ui.label(RichText::new("Unit").strong());
            ui.label(RichText::new("Min .. Max").strong());
            ui.label(RichText::new("Plant Binding").strong());
            ui.end_row();

            for (tag, ch_idx, unit) in &g.io_channels {
                let b_opt = bindings.get(tag);
                let dir = b_opt.map(|b| b.dir);
                if let Some(df) = dir_filter {
                    if dir != Some(df) {
                        continue;
                    }
                }
                if !filt.is_empty() && !tag.to_ascii_lowercase().contains(&filt) {
                    continue;
                }
                let val = sample_at(r, Some(*ch_idx), k).unwrap_or(0.0);
                let (lo, hi) = channel_min_max(r, *ch_idx);

                let (dir_lbl, dir_col) = match dir {
                    Some(IoDir::Di) => ("DI", Color32::from_rgb(45, 130, 210)),
                    Some(IoDir::Do) => ("DO", Color32::from_rgb(38, 165, 92)),
                    Some(IoDir::Ai) => ("AI", Color32::from_rgb(138, 92, 206)),
                    Some(IoDir::Ao) => ("AO", Color32::from_rgb(212, 128, 36)),
                    None => ("IO", Color32::from_gray(90)),
                };
                status_pill(ui, dir_lbl, dir_col);
                ui.label(RichText::new(tag).monospace());

                let is_bool = b_opt.is_some_and(|b| b.dir.is_digital());
                if is_bool {
                    let on = val >= 0.5;
                    let col = if on {
                        Color32::from_rgb(38, 186, 98)
                    } else {
                        Color32::from_gray(115)
                    };
                    ui.horizontal(|ui| {
                        let (r_led, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                        ui.painter().circle_filled(r_led.center(), 4.5, col);
                        ui.label(RichText::new(if on { "TRUE" } else { "FALSE" }).monospace());
                    });
                } else {
                    ui.label(RichText::new(fmt2(val)).monospace());
                }

                ui.label(unit);
                ui.label(RichText::new(format!("{} .. {}", fmt2(lo), fmt2(hi))).small().weak());

                let plant_spec = b_opt
                    .and_then(|b| b.omp_spec())
                    .unwrap_or_else(|| "(standalone)".into());
                ui.label(RichText::new(plant_spec).small().weak());
                ui.end_row();
            }
        });
}

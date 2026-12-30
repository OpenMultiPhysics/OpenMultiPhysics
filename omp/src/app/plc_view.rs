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

use super::viewer_layout;
use super::theme as app_theme;
use super::viewkit::{self, fmt2, theme};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2,
};
use omp::model::{Component, Project, Value};
use omp::plc::{
    IoBinding, IoDir, LadderCoil, LadderElement, LadderProgram, SfcProgram, parse_io_map_param, parse_ladder, parse_sfc,
};
use omp::run::CaseResult;
use std::collections::{BTreeMap, BTreeSet};

/// Returns `true` when `r` contains standard `ctl_plc` result channels.
pub fn has_data(r: &CaseResult) -> bool {
    if r.sample_count() == 0 {
        return false;
    }
    let mut comps_with_safety: BTreeSet<&str> = BTreeSet::new();
    let mut comps_with_plc_diag: BTreeSet<&str> = BTreeSet::new();
    for ch in &r.channels {
        if ch.name == "safety_ok" {
            comps_with_safety.insert(ch.comp.as_str());
        } else if matches!(ch.name.as_str(), "rung_mask" | "active_sfc_step" | "scan_overruns" | "scan_count")
            || ch.name.starts_with("io:")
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
    pub const ALL: [PlcSubTab; 4] = [PlcSubTab::Overview, PlcSubTab::Ladder, PlcSubTab::Sfc, PlcSubTab::IoTable];

    pub fn label(self) -> &'static str {
        match self {
            Self::Overview => "Overview",
            Self::Ladder => "Ladder",
            Self::Sfc => "SFC",
            Self::IoTable => "I/O & timers",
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
            "safety_ok" | "active_sfc_step" | "rung_mask" | "scan_count" | "scan_overruns" | "scan_time_ms"
        ) || ch.name.starts_with("io:")
            || ch.name.starts_with("tmr:")
            || ch.name.starts_with("cnt:");
        if !is_plc_ch {
            continue;
        }
        let g = map
            .entry(ch.comp.clone())
            .or_insert_with(|| PlcChannelGroup { comp: ch.comp.clone(), ..PlcChannelGroup::default() });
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
    let len = r.channel_len(i);
    if len == 0 {
        return None;
    }
    r.channel_at(i, k.min(len - 1))
}

fn channel_min_max(r: &CaseResult, ch_idx: usize) -> (f64, f64) {
    if let Some(cs) = r.channel_summary(ch_idx)
        && cs.finite_count > 0
    {
        return (cs.min, cs.max);
    }
    let s = r.channel_cow(ch_idx);
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in s.iter() {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if lo.is_finite() && hi.is_finite() { (lo, hi) } else { (0.0, 0.0) }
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
    /// Playback state for the pinned bottom transport bar.
    playing: bool,
    looping: bool,
    play_speed: f32,
    play_accum: f32,
    /// Optional external cursor timestamp synced from Plots / Animation tabs.
    synced_time: Option<f64>,
    /// Last timestamp emitted back to `ResultsView::play_time` after user scrub or local playback.
    dirty_time: Option<f64>,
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
            playing: false,
            looping: true,
            play_speed: 1.0,
            play_accum: 0.0,
            synced_time: None,
            dirty_time: None,
            io_filter: String::new(),
            dir_filter: None,
        }
    }
}

impl PlcView {
    /// Synchronize the monitor's time cursor to an external result timestamp `t` [s].
    /// Call only when the canonical playhead changed externally so local scrubbing isn't overwritten.
    pub fn sync_time(&mut self, t: f64) {
        if t.is_finite() {
            self.synced_time = Some(t);
        }
    }

    /// Returns the new physical timestamp [s] if the user scrubbed or played inside `PlcView`.
    pub fn take_time_update(&mut self) -> Option<f64> {
        self.dirty_time.take()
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

        let dark = ui.visuals().dark_mode;
        viewkit::section_header(ui, "PLC controllers", None);
        for (i, g) in groups.iter().enumerate() {
            let safe_ok = sample_at(r, g.ch_safety_ok, k).unwrap_or(1.0) >= 0.5;
            let overruns = sample_at(r, g.ch_scan_overruns, k).unwrap_or(0.0).round() as u64;
            let selected = i == self.selected_plc;
            ui.horizontal(|ui| {
                let dot_col = if safe_ok { app_theme::success(dark) } else { app_theme::error(dark) };
                let (rect, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                ui.painter().circle_filled(rect.center(), 4.5, dot_col);
                if ui.selectable_label(selected, &g.comp).clicked() {
                    self.selected_plc = i;
                }
                if overruns > 0 {
                    ui.label(RichText::new(format!("OVR:{overruns}")).small().color(app_theme::warn(dark)));
                }
            });
        }

        ui.add_space(4.0);
        viewkit::section_header(ui, "I/O filter", None);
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
        let n = r.sample_count();
        if n == 0 {
            return 0;
        }
        if let Some(t) = self.synced_time.take() {
            let time = r.time_cow();
            self.cursor_idx = nearest_sample_index(&time, t);
        }
        self.cursor_idx = self.cursor_idx.min(n - 1);
        self.cursor_idx
    }

    /// Render the main live Ladder / SFC / I/O Monitor dashboard.
    pub fn show(&mut self, ui: &mut egui::Ui, _case: usize, r: &CaseResult, project: Option<&Project>) {
        let groups = collect_plc_groups(r);
        if groups.is_empty() {
            ui.label(RichText::new("This case has no PLC (ctl_plc) result channels.").weak());
            return;
        }
        self.selected_plc = self.selected_plc.min(groups.len() - 1);
        let _ = self.resolve_cursor(r);
        let n_samples = r.sample_count();

        // Pinned 42 px bottom transport bar (MUST be called BEFORE the central scrollable body)
        if n_samples > 1 {
            if self.playing {
                let dt = ui.input(|i| i.stable_dt).min(0.1);
                let rate = ((n_samples as f32) / 6.0).clamp(4.0, 60.0);
                self.play_accum += dt * rate * self.play_speed.max(0.05);
                let steps = self.play_accum.floor() as usize;
                if steps > 0 {
                    self.play_accum -= steps as f32;
                    let last = n_samples - 1;
                    if self.cursor_idx + steps <= last {
                        self.cursor_idx += steps;
                    } else if self.looping {
                        self.cursor_idx = (self.cursor_idx + steps) % n_samples;
                    } else {
                        self.cursor_idx = last;
                        self.playing = false;
                    }
                    if let Some(t) = r.time_at(self.cursor_idx.min(last)) {
                        self.dirty_time = Some(t);
                    }
                }
                ui.ctx().request_repaint();
            }
            let t_cur = r.time_at(self.cursor_idx.min(n_samples - 1));
            let t_end = r.time_at(n_samples - 1);
            let mut pb = viewkit::PlaybackState {
                playing: &mut self.playing,
                looping: &mut self.looping,
                frame: &mut self.cursor_idx,
                n_frames: n_samples,
                speed: &mut self.play_speed,
                time_s: t_cur,
                total_s: t_end,
            };
            if viewkit::bottom_transport_bar(ui, "plc_transport", &mut pb)
                && let Some(t) = r.time_at(self.cursor_idx.min(n_samples - 1))
            {
                self.dirty_time = Some(t);
            }
        }

        let k = self.cursor_idx.min(n_samples.saturating_sub(1));
        let g = &groups[self.selected_plc];
        let t_now = r.time_at(k).unwrap_or(0.0);

        // Locate matching ctl_plc component in project (if provided) for Ladder/SFC diagrams & io_map metadata
        let comp_opt: Option<&Component> =
            project.and_then(|p| p.components.iter().find(|c| c.kind == "ctl_plc" && c.name == g.comp));
        let io_bindings: BTreeMap<String, IoBinding> = comp_opt
            .and_then(|c| parse_io_map_param(c).ok())
            .unwrap_or_default()
            .into_iter()
            .map(|b| (b.tag.clone(), b))
            .collect();

        let safe_ok = sample_at(r, g.ch_safety_ok, k).unwrap_or(1.0) >= 0.5;
        let sfc_step = sample_at(r, g.ch_sfc_step, k).unwrap_or(-1.0).round() as i64;
        let rung_mask = sample_at(r, g.ch_rung_mask, k).unwrap_or(0.0).max(0.0).round() as u64;
        let scan_count = sample_at(r, g.ch_scan_count, k).unwrap_or(0.0).round() as u64;
        let overruns = sample_at(r, g.ch_scan_overruns, k).unwrap_or(0.0).round() as u64;
        let scan_ms = sample_at(r, g.ch_scan_time_ms, k).unwrap_or(0.0);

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
        let dark = ui.visuals().dark_mode;
        let ctx = ui.ctx().clone();
        let vis_diagram = viewer_layout::is_visible(&ctx, "plc", "diagram", true);
        let vis_tags = viewer_layout::is_visible(&ctx, "plc", "tags", true);
        let page_h = ui.available_height();

        egui::Frame::new()
            .fill(app_theme::page_fill(dark))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                egui::ScrollArea::vertical().id_salt("plc_view_body").show(ui, |ui| {
                    let avail_w = ui.available_width().max(260.0);

                    // 1. Top KPI strip
                    let (safe_val, safe_note, safe_col) = if safe_ok {
                        ("Safe OK", "Meets criterion", Some(app_theme::success(dark)))
                    } else {
                        ("Trip", "Interlock tripped", Some(app_theme::error(dark)))
                    };
                    let t_fmt = viewkit::TimeFormat::for_span(
                        r.time_at(0).unwrap_or(0.0),
                        r.time_at(n_samples.saturating_sub(1)).unwrap_or(t_now),
                        n_samples,
                    );
                    let (prog_lbl, prog_val, prog_note) = if sfc_step >= 0 {
                        ("Active SFC step", format!("S{sfc_step}"), format!("{} energized rungs", rung_mask.count_ones()))
                    } else {
                        ("Energized rungs", format!("{}", rung_mask.count_ones()), format!("t = {}", t_fmt.fmt_with_unit(t_now)))
                    };
                    let exec_note = format!("exec {:.3} ms", scan_ms);
                    let (ovr_note, ovr_col) = if overruns == 0 {
                        ("Meets criterion", Some(app_theme::success(dark)))
                    } else {
                        ("Watchdog overrun", Some(app_theme::warn(dark)))
                    };
                    let kpis = [
                        viewkit::KpiItem::new("Safety", safe_val, "").with_note(safe_note, safe_col),
                        viewkit::KpiItem::new(prog_lbl, prog_val, "").with_note(&prog_note, None),
                        viewkit::KpiItem::new("Scans", format!("{scan_count}"), "").with_note(&exec_note, None),
                        viewkit::KpiItem::new("Overruns", format!("{overruns}"), "").with_note(ovr_note, ovr_col),
                    ];
                    viewkit::kpi_strip(ui, &kpis);
                    ui.add_space(4.0);

                    // 2. 2-column split dashboard: Left Ladder & SFC power flow, Right Tags
                    let base_card_h = (page_h - 140.0).clamp(280.0, 560.0);
                    let card_min_h = viewer_layout::scaled_height(&ctx, "plc", "main", base_card_h, 180.0, 960.0);

                    let mut next_tab = self.sub_tab;
                    let cur_tab = self.sub_tab;
                    let mut next_dir = self.dir_filter;
                    let cur_dir = self.dir_filter;
                    let io_filter_snap = self.io_filter.clone();

                    let left_sub = format!("{} · power flow at {}", g.comp, t_fmt.fmt_with_unit(t_now));
                    let paint_left = |ui: &mut egui::Ui, w: f32, next_tab: &mut PlcSubTab| {
                        ui.allocate_ui(Vec2::new(w, 0.0), |ui| {
                            viewkit::viz_card(
                                ui,
                                "Ladder & SFC power flow",
                                Some(&left_sub),
                                |ui| {
                                    ui.spacing_mut().item_spacing.x = 4.0;
                                    for tab in PlcSubTab::ALL.iter().rev() {
                                        ui.selectable_value(next_tab, *tab, tab.label());
                                    }
                                },
                                |ui| {
                                    ui.set_min_height(card_min_h);
                                    match cur_tab {
                                        PlcSubTab::Overview => {
                                            let mut showed_diagram = false;
                                            if let Some(ref lp) = ladder_prog {
                                                draw_ladder_canvas(
                                                    ui,
                                                    lp,
                                                    rung_mask,
                                                    &live_tags,
                                                    &live_timers,
                                                    &live_counters,
                                                );
                                                showed_diagram = true;
                                                ui.add_space(8.0);
                                            } else if rung_mask != 0 {
                                                ui.label(
                                                    app_theme::semibold("Energized rungs")
                                                        .size(11.5)
                                                        .color(app_theme::ink_secondary(dark)),
                                                );
                                                ui.add_space(4.0);
                                                draw_rung_mask_strip(ui, rung_mask);
                                                showed_diagram = true;
                                                ui.add_space(8.0);
                                            }
                                            if let Some(ref sp) = sfc_prog {
                                                ui.label(
                                                    app_theme::semibold("Sequential function chart")
                                                        .size(11.5)
                                                        .color(app_theme::ink_secondary(dark)),
                                                );
                                                ui.add_space(4.0);
                                                draw_sfc_canvas(ui, sp, sfc_step);
                                                showed_diagram = true;
                                                ui.add_space(8.0);
                                            }
                                            if !g.timer_channels.is_empty() || !g.counter_channels.is_empty() {
                                                draw_timers_and_counters(ui, r, g, k);
                                                showed_diagram = true;
                                                ui.add_space(8.0);
                                            }
                                            if !showed_diagram {
                                                draw_io_table(ui, r, g, k, &io_bindings, &io_filter_snap, cur_dir);
                                            }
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
                                                ui.add_space(6.0);
                                                ui.label(
                                                    RichText::new("Open a Ladder logic (LD) ctl_plc program to render full rung contacts & coils.")
                                                        .color(app_theme::ink_muted(dark)),
                                                );
                                            }
                                        }
                                        PlcSubTab::Sfc => {
                                            if let Some(ref sp) = sfc_prog {
                                                draw_sfc_canvas(ui, sp, sfc_step);
                                            } else if sfc_step >= 0 {
                                                ui.label(
                                                    app_theme::semibold(format!("Active SFC step ID: {sfc_step}"))
                                                        .size(15.0),
                                                );
                                            } else {
                                                ui.label(
                                                    RichText::new("No Sequential function chart active on this PLC.")
                                                        .color(app_theme::ink_muted(dark)),
                                                );
                                            }
                                        }
                                        PlcSubTab::IoTable => {
                                            if !g.timer_channels.is_empty() || !g.counter_channels.is_empty() {
                                                draw_timers_and_counters(ui, r, g, k);
                                                ui.add_space(8.0);
                                            }
                                            draw_io_table(ui, r, g, k, &io_bindings, &io_filter_snap, cur_dir);
                                        }
                                    }
                                },
                            );
                        });
                    };

                    let paint_tags = |ui: &mut egui::Ui, w: f32, next_dir: &mut Option<IoDir>| {
                        let tags_sub = format!("{} I/O", g.io_channels.len());
                        ui.allocate_ui(Vec2::new(w, 0.0), |ui| {
                            viewkit::viz_card(
                                ui,
                                "Tags",
                                Some(&tags_sub),
                                |ui| {
                                    ui.spacing_mut().item_spacing.x = 3.0;
                                    for d in [IoDir::Ao, IoDir::Ai, IoDir::Do, IoDir::Di] {
                                        if ui.selectable_label(*next_dir == Some(d), d.as_str()).clicked() {
                                            *next_dir = if *next_dir == Some(d) { None } else { Some(d) };
                                        }
                                    }
                                    if ui.selectable_label(next_dir.is_none(), "All").clicked() {
                                        *next_dir = None;
                                    }
                                },
                                |ui| {
                                    draw_live_tags_panel(
                                        ui,
                                        r,
                                        g,
                                        k,
                                        safe_ok,
                                        &io_bindings,
                                        &io_filter_snap,
                                        cur_dir,
                                        card_min_h,
                                    );
                                },
                            );
                        });
                    };

                    viewer_layout::split_horizontal(
                        ui,
                        "plc",
                        "main",
                        avail_w,
                        720.0,
                        0.72,
                        320.0,
                        220.0,
                        vis_diagram,
                        vis_tags,
                        |ui, w| {
                            paint_left(ui, w, &mut next_tab);
                        },
                        |ui, w| {
                            paint_tags(ui, w, &mut next_dir);
                        },
                    );
                    if vis_diagram || vis_tags {
                        viewer_layout::resize_height_handle(ui, "plc", "main", card_min_h, base_card_h, 180.0, 960.0);
                    }

                    self.sub_tab = next_tab;
                    self.dir_filter = next_dir;
                });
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
    let dark = ui.visuals().dark_mode;
    let ink = app_theme::on_solid(bg);
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, app_theme::border_subtle(dark)))
        .corner_radius(CornerRadius::same(app_theme::r_sm()))
        .inner_margin(egui::Margin::symmetric(8, 2))
        .show(ui, |ui| {
            ui.label(app_theme::semibold(label).size(11.0).color(ink));
        });
}

fn draw_rung_mask_strip(ui: &mut egui::Ui, rung_mask: u64) {
    let dark = ui.visuals().dark_mode;
    ui.horizontal_wrapped(|ui| {
        let top_bit = (64 - rung_mask.leading_zeros()).max(8).min(32) as usize;
        for i in 0..top_bit {
            let on = (rung_mask & (1u64 << i)) != 0;
            let bg = if on { app_theme::solid_success_bg(dark) } else { app_theme::panel_alt_fill(dark) };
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
    let energized_col = app_theme::success(dark);
    let dead_col = app_theme::ink_muted(dark);

    let rung_h = 68.0f32;
    let total_h = (prog.rungs.len() as f32 * rung_h + 24.0).max(96.0);
    let avail_w = ui.available_width().max(260.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, total_h), Sense::hover());
    let p = ui.painter().with_clip_rect(rect);

    p.rect_filled(rect, CornerRadius::same(app_theme::R_MD), bg);
    p.rect_stroke(rect, CornerRadius::same(app_theme::R_MD), Stroke::new(1.0, outline), StrokeKind::Inside);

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
        let lbl = if rung.label.is_empty() { format!("Rung {idx}") } else { format!("R{idx}: {}", rung.label) };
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
                LadderElement::Compare { lhs, op, rhs } => (format!("{lhs} {} {}", op.symbol(), fmt2(*rhs)), rung_on),
                LadderElement::Branch { paths } => {
                    let names: Vec<String> = paths
                        .iter()
                        .map(|path| path.first().map(short_elem_label).unwrap_or_else(|| "branch".into()))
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
                app_theme::success_bg(dark)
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
            p.text(box_rect.center(), Align2::CENTER_CENTER, sym_text, font_sym.clone(), txt_col);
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
            let fill = if out_on { app_theme::solid_success_bg(dark) } else { app_theme::card_fill(dark, false) };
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
    let active_col = app_theme::solid_success_bg(dark);

    let box_w = 152.0_f32;
    let box_h = 36.0_f32;
    let step_gap = 64.0_f32;
    let step_h = box_h + step_gap;
    let total_h = (prog.steps.len() as f32 * step_h + 24.0).max(120.0);
    let avail_w = ui.available_width().max(280.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, total_h), Sense::hover());
    let p = ui.painter().with_clip_rect(rect);

    p.rect_filled(rect, CornerRadius::same(app_theme::R_MD), bg);
    p.rect_stroke(rect, CornerRadius::same(app_theme::R_MD), Stroke::new(1.0, outline), StrokeKind::Inside);

    // Precompute step positions and index order so connectors draw BEHIND step boxes.
    let mut step_centers: BTreeMap<i64, Pos2> = BTreeMap::new();
    let mut step_order: BTreeMap<i64, usize> = BTreeMap::new();
    let step_x = rect.left() + 112.0;
    for (idx, step) in prog.steps.iter().enumerate() {
        let cy = rect.top() + 20.0 + idx as f32 * step_h + box_h * 0.5;
        step_centers.insert(step.id, Pos2::new(step_x, cy));
        step_order.insert(step.id, idx);
    }

    // 1. Draw transition connector lines & loopbacks FIRST (behind step boxes).
    let mut guard_labels: Vec<(Pos2, String, Color32)> = Vec::new();
    let mut loopback_lane = 0usize;
    for tr in &prog.transitions {
        if let (Some(&a), Some(&b)) = (step_centers.get(&tr.from_step), step_centers.get(&tr.to_step)) {
            let col = if tr.from_step == active_step_id { active_col } else { outline };
            let ord_a = step_order.get(&tr.from_step).copied().unwrap_or(0);
            let ord_b = step_order.get(&tr.to_step).copied().unwrap_or(0);
            if ord_b == ord_a + 1 {
                // Adjacent downward transition along the main vertical spine.
                let y1 = a.y + box_h * 0.5;
                let y2 = b.y - box_h * 0.5;
                let ym = 0.5 * (y1 + y2);
                p.line_segment([Pos2::new(a.x, y1), Pos2::new(b.x, y2)], Stroke::new(1.5, col));
                p.line_segment([Pos2::new(a.x - 10.0, ym), Pos2::new(a.x + 10.0, ym)], Stroke::new(2.5, col));
                if !tr.guard_st.trim().is_empty() {
                    guard_labels.push((Pos2::new(a.x + 16.0, ym), tr.guard_st.clone(), col));
                }
            } else if ord_b > ord_a + 1 {
                // Non-adjacent jump drawn along a right-hand bypass lane (never cutting through intermediate boxes).
                let x_jump = step_x + box_w * 0.5 + 14.0 + (loopback_lane as f32) * 10.0;
                loopback_lane += 1;
                let y1 = a.y + box_h * 0.5;
                let y2 = b.y - box_h * 0.5;
                let y_exit = y1 + 10.0;
                let y_enter = y2 - 10.0;
                p.line_segment([Pos2::new(a.x, y1), Pos2::new(a.x, y_exit)], Stroke::new(1.3, col));
                p.line_segment([Pos2::new(a.x, y_exit), Pos2::new(x_jump, y_exit)], Stroke::new(1.3, col));
                p.line_segment([Pos2::new(x_jump, y_exit), Pos2::new(x_jump, y_enter)], Stroke::new(1.3, col));
                p.line_segment([Pos2::new(x_jump, y_enter), Pos2::new(b.x, y_enter)], Stroke::new(1.3, col));
                p.line_segment([Pos2::new(b.x, y_enter), Pos2::new(b.x, y2)], Stroke::new(1.3, col));
                let ym = 0.5 * (y_exit + y_enter);
                p.line_segment([Pos2::new(x_jump - 7.0, ym), Pos2::new(x_jump + 7.0, ym)], Stroke::new(2.2, col));
                if !tr.guard_st.trim().is_empty() {
                    guard_labels.push((Pos2::new(x_jump + 12.0, ym), tr.guard_st.clone(), col));
                }
            } else {
                // Loopback transition drawn along the left margin outside step boxes.
                let x_loop = rect.left() + 14.0 + (loopback_lane as f32 % 3.0) * 6.0;
                loopback_lane += 1;
                p.line_segment([Pos2::new(a.x - box_w * 0.5, a.y), Pos2::new(x_loop, a.y)], Stroke::new(1.2, col));
                p.line_segment([Pos2::new(x_loop, a.y), Pos2::new(x_loop, b.y)], Stroke::new(1.2, col));
                p.line_segment([Pos2::new(x_loop, b.y), Pos2::new(b.x - box_w * 0.5, b.y)], Stroke::new(1.2, col));
            }
        }
    }

    // 2. Draw step boxes and action blocks ON TOP of connectors.
    for step in &prog.steps {
        let Some(&center) = step_centers.get(&step.id) else { continue };
        let cy = center.y;
        let is_active = step.id == active_step_id;
        let box_rect = Rect::from_center_size(center, Vec2::new(box_w, box_h));
        let fill = if is_active { active_col } else { app_theme::card_fill(dark, false) };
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
            p.rect_stroke(box_rect.shrink(3.5), CornerRadius::same(2), Stroke::new(1.0, ink), StrokeKind::Inside);
        }
        let step_clip = p.with_clip_rect(box_rect.shrink(6.0));
        step_clip.text(
            box_rect.center(),
            Align2::CENTER_CENTER,
            format!("S{}: {}", step.id, step.name),
            FontId::proportional(12.0),
            ink,
        );

        // Action qualifier block to the right of the step
        if !step.actions.is_empty() {
            let act_x0 = box_rect.right() + 28.0;
            p.line_segment([Pos2::new(box_rect.right(), cy), Pos2::new(act_x0, cy)], Stroke::new(1.2, outline));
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
            let act_w = (rect.right() - act_x0 - 16.0).max(110.0);
            let act_rect = Rect::from_min_size(Pos2::new(act_x0, cy - 15.0), Vec2::new(act_w, 30.0));
            p.rect_filled(act_rect, CornerRadius::same(3), app_theme::card_fill(dark, false));
            p.rect_stroke(act_rect, CornerRadius::same(3), Stroke::new(1.0, outline), StrokeKind::Inside);
            let act_clip = p.with_clip_rect(act_rect.shrink(6.0));
            act_clip.text(
                Pos2::new(act_rect.left() + 8.0, act_rect.center().y),
                Align2::LEFT_CENTER,
                act_summary.join("   "),
                FontId::monospace(11.0),
                txt_col,
            );
        }
    }

    // 3. Draw transition guard expressions cleanly offset to the right of the vertical spine with scrim backing.
    for (anchor, text, _col) in guard_labels {
        let max_w = (rect.right() - anchor.x - 14.0).max(60.0);
        let mut job = egui::text::LayoutJob::single_section(
            text,
            egui::TextFormat {
                font_id: FontId::monospace(super::theme::FONT_MIN),
                color: txt_col,
                ..Default::default()
            },
        );
        job.wrap = egui::text::TextWrapping::truncate_at_width(max_w);
        let gl = p.layout_job(job);
        let gr = Align2::LEFT_CENTER.anchor_size(anchor, gl.size()).expand2(Vec2::new(4.0, 2.0));
        p.rect_filled(gr, CornerRadius::same(3), bg);
        p.galley(Pos2::new(anchor.x, anchor.y - gl.size().y * 0.5), gl, txt_col);
    }
}

fn draw_timers_and_counters(ui: &mut egui::Ui, r: &CaseResult, g: &PlcChannelGroup, k: usize) {
    let dark = ui.visuals().dark_mode;
    viewkit::card(ui, "Timers & counters", None, |ui| {
        ui.horizontal_wrapped(|ui| {
            for (tn, ch_idx) in &g.timer_channels {
                let et = sample_at(r, Some(*ch_idx), k).unwrap_or(0.0);
                let (_, max_et) = channel_min_max(r, *ch_idx);
                let frac = if max_et > 1e-9 { (et / max_et).clamp(0.0, 1.0) as f32 } else { 0.0 };
                egui::Frame::new()
                    .fill(app_theme::panel_alt_fill(dark))
                    .stroke(Stroke::new(1.0, app_theme::border_subtle(dark)))
                    .corner_radius(CornerRadius::same(app_theme::r_sm()))
                    .inner_margin(egui::Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        ui.vertical(|ui| {
                            ui.label(app_theme::semibold(format!("TMR {tn}")).size(11.5));
                            ui.add(egui::ProgressBar::new(frac).desired_width(140.0).text(format!("ET = {:.3} s", et)));
                        });
                    });
            }
            for (cn, ch_idx) in &g.counter_channels {
                let cv = sample_at(r, Some(*ch_idx), k).unwrap_or(0.0).round() as i64;
                egui::Frame::new()
                    .fill(app_theme::panel_alt_fill(dark))
                    .stroke(Stroke::new(1.0, app_theme::border_subtle(dark)))
                    .corner_radius(CornerRadius::same(app_theme::r_sm()))
                    .inner_margin(egui::Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        ui.vertical(|ui| {
                            ui.label(app_theme::semibold(format!("CNT {cn}")).size(11.5));
                            ui.label(RichText::new(format!("CV = {cv}")).monospace().strong());
                        });
                    });
            }
        });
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
    let dark = ui.visuals().dark_mode;
    let filt = filter.trim().to_ascii_lowercase();

    viewkit::card(ui, "Live I/O image table", Some("DI / DO / AI / AO"), |ui| {
        egui::Grid::new("plc_io_table").min_col_width(60.0).spacing([12.0, 5.0]).show(ui, |ui| {
            ui.label(app_theme::semibold("Dir").size(11.5).color(app_theme::ink_secondary(dark)));
            ui.label(app_theme::semibold("Tag").size(11.5).color(app_theme::ink_secondary(dark)));
            ui.label(app_theme::semibold("Value").size(11.5).color(app_theme::ink_secondary(dark)));
            ui.label(app_theme::semibold("Unit").size(11.5).color(app_theme::ink_secondary(dark)));
            ui.label(app_theme::semibold("Min .. max").size(11.5).color(app_theme::ink_secondary(dark)));
            ui.label(app_theme::semibold("Plant binding").size(11.5).color(app_theme::ink_secondary(dark)));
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
                    Some(IoDir::Di) => ("DI", app_theme::series_line(0, dark)),
                    Some(IoDir::Do) => ("DO", app_theme::solid_success_bg(dark)),
                    Some(IoDir::Ai) => ("AI", app_theme::subassembly(dark)),
                    Some(IoDir::Ao) => ("AO", app_theme::series_line(1, dark)),
                    None => ("IO", app_theme::panel_alt_fill(dark)),
                };
                status_pill(ui, dir_lbl, dir_col);
                ui.label(RichText::new(tag).monospace());

                let is_bool = b_opt.is_some_and(|b| b.dir.is_digital());
                if is_bool {
                    let on = val >= 0.5;
                    let col = if on { app_theme::success(dark) } else { app_theme::ink_muted(dark) };
                    ui.horizontal(|ui| {
                        let (r_led, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                        ui.painter().circle_filled(r_led.center(), 4.5, col);
                        ui.label(RichText::new(if on { "TRUE" } else { "FALSE" }).monospace());
                    });
                } else {
                    ui.label(RichText::new(fmt2(val)).monospace());
                }

                ui.label(unit);
                ui.label(
                    RichText::new(format!("{} .. {}", fmt2(lo), fmt2(hi)))
                        .small()
                        .color(app_theme::ink_muted(dark)),
                );

                let plant_spec = b_opt.and_then(|b| b.omp_spec()).unwrap_or_else(|| "(standalone)".into());
                ui.label(RichText::new(plant_spec).small().color(app_theme::ink_muted(dark)));
                ui.end_row();
            }
        });
    });
}

/// Compact live PLC tag table rendered in the fixed right column (`Tags` card):
/// monospace tag name on the left, colored status dot (`theme::success` for `TRUE` /
/// `theme::ink_muted` for `FALSE`) and right-aligned monospace value on the right.
#[allow(clippy::too_many_arguments)]
fn draw_live_tags_panel(
    ui: &mut egui::Ui,
    r: &CaseResult,
    g: &PlcChannelGroup,
    k: usize,
    safe_ok: bool,
    bindings: &BTreeMap<String, IoBinding>,
    filter: &str,
    dir_filter: Option<IoDir>,
    min_h: f32,
) {
    let dark = ui.visuals().dark_mode;
    let filt = filter.trim().to_ascii_lowercase();

    egui::ScrollArea::vertical().id_salt("plc_live_tags_scroll").show(ui, |ui| {
        ui.set_min_height(min_h);
        let row_w = ui.available_width().max(180.0);
        let mut shown = 0usize;

        let paint_bool_row = |ui: &mut egui::Ui, tag: &str, dir_opt: Option<&str>, on: bool, tip: Option<&str>| {
            let (rect, resp) = ui.allocate_exact_size(Vec2::new(row_w, 24.0), Sense::hover());
            let p = ui.painter();
            if resp.hovered() {
                p.rect_filled(rect, CornerRadius::same(app_theme::r_sm()), app_theme::hover_fill(dark));
            }
            p.hline(
                rect.x_range(),
                rect.bottom() - 0.5,
                Stroke::new(1.0, app_theme::border_subtle(dark)),
            );
            let mut x_left = rect.left() + 2.0;
            if let Some(dl) = dir_opt {
                p.text(
                    Pos2::new(x_left, rect.center().y),
                    Align2::LEFT_CENTER,
                    dl,
                    FontId::monospace(super::theme::FONT_MIN),
                    app_theme::ink_muted(dark),
                );
                x_left += 22.0;
            }
            let val_zone = 62.0;
            let name_clip = p.with_clip_rect(Rect::from_min_max(
                Pos2::new(x_left, rect.top()),
                Pos2::new((rect.right() - val_zone - 6.0).max(x_left + 16.0), rect.bottom()),
            ));
            name_clip.text(
                Pos2::new(x_left, rect.center().y),
                Align2::LEFT_CENTER,
                tag,
                FontId::monospace(11.5),
                app_theme::ink_primary(dark),
            );

            let dot_col = if on { app_theme::success(dark) } else { app_theme::ink_muted(dark) };
            let txt_col = if on { app_theme::ink_primary(dark) } else { app_theme::ink_muted(dark) };
            let val_txt = if on { "TRUE" } else { "FALSE" };
            let g_val = p.layout_no_wrap(val_txt.to_string(), FontId::monospace(11.0), txt_col);
            let val_x = rect.right() - g_val.size().x - 4.0;
            p.circle_filled(Pos2::new(val_x - 8.0, rect.center().y), 3.8, dot_col);
            p.galley(Pos2::new(val_x, rect.center().y - g_val.size().y * 0.5), g_val, txt_col);
            if let Some(t) = tip {
                resp.on_hover_text(t);
            }
        };

        // Always show safety interlock tag at top when unfiltered
        if dir_filter.is_none() && (filt.is_empty() || "safety_ok".contains(&filt)) {
            paint_bool_row(
                ui,
                "safety_ok",
                Some("SY"),
                safe_ok,
                Some("PLC safety interlock status at the active playhead"),
            );
            shown += 1;
        }

        for (tag, ch_idx, unit) in &g.io_channels {
            let b_opt = bindings.get(tag);
            let dir = b_opt.map(|b| b.dir);
            if let Some(df) = dir_filter
                && dir != Some(df)
            {
                continue;
            }
            if !filt.is_empty() && !tag.to_ascii_lowercase().contains(&filt) {
                continue;
            }
            let val = sample_at(r, Some(*ch_idx), k).unwrap_or(0.0);
            let (lo, hi) = channel_min_max(r, *ch_idx);
            let plant_spec = b_opt.and_then(|b| b.omp_spec()).unwrap_or_else(|| "standalone".into());
            let tip = format!("{tag}\nRange: {} .. {} {unit}\nBinding: {plant_spec}", fmt2(lo), fmt2(hi));
            let dir_lbl = dir.map(|d| d.as_str());
            let is_bool = b_opt.is_some_and(|b| b.dir.is_digital())
                || (unit.is_empty() && lo >= -1e-6 && hi <= 1.0 + 1e-6 && ((val - 0.0).abs() < 1e-3 || (val - 1.0).abs() < 1e-3));

            if is_bool {
                paint_bool_row(ui, tag, dir_lbl, val >= 0.5, Some(&tip));
            } else {
                let (rect, resp) = ui.allocate_exact_size(Vec2::new(row_w, 24.0), Sense::hover());
                let p = ui.painter();
                if resp.hovered() {
                    p.rect_filled(rect, CornerRadius::same(app_theme::r_sm()), app_theme::hover_fill(dark));
                }
                p.hline(
                    rect.x_range(),
                    rect.bottom() - 0.5,
                    Stroke::new(1.0, app_theme::border_subtle(dark)),
                );
                let mut x_left = rect.left() + 2.0;
                if let Some(dl) = dir_lbl {
                    p.text(
                        Pos2::new(x_left, rect.center().y),
                        Align2::LEFT_CENTER,
                        dl,
                        FontId::monospace(super::theme::FONT_MIN),
                        app_theme::ink_muted(dark),
                    );
                    x_left += 22.0;
                }
                let val_txt = if unit.is_empty() { fmt2(val) } else { format!("{} {unit}", fmt2(val)) };
                let g_val = p.layout_no_wrap(val_txt, FontId::monospace(11.0), app_theme::ink_primary(dark));
                let val_x = rect.right() - g_val.size().x - 4.0;
                let name_clip = p.with_clip_rect(Rect::from_min_max(
                    Pos2::new(x_left, rect.top()),
                    Pos2::new((val_x - 6.0).max(x_left + 16.0), rect.bottom()),
                ));
                name_clip.text(
                    Pos2::new(x_left, rect.center().y),
                    Align2::LEFT_CENTER,
                    tag,
                    FontId::monospace(11.5),
                    app_theme::ink_primary(dark),
                );
                p.galley(Pos2::new(val_x, rect.center().y - g_val.size().y * 0.5), g_val, app_theme::ink_primary(dark));
                resp.on_hover_text(tip);
            }
            shown += 1;
        }

        // Compact timer & counter readouts inside Tags card when present
        if dir_filter.is_none() && (!g.timer_channels.is_empty() || !g.counter_channels.is_empty()) {
            ui.add_space(6.0);
            ui.label(app_theme::semibold("Timers & counters").size(11.0).color(app_theme::ink_muted(dark)));
            for (tn, ch_idx) in &g.timer_channels {
                if !filt.is_empty() && !tn.to_ascii_lowercase().contains(&filt) {
                    continue;
                }
                let et = sample_at(r, Some(*ch_idx), k).unwrap_or(0.0);
                let (rect, _) = ui.allocate_exact_size(Vec2::new(row_w, 22.0), Sense::hover());
                let p = ui.painter();
                p.hline(rect.x_range(), rect.bottom() - 0.5, Stroke::new(1.0, app_theme::border_subtle(dark)));
                p.text(
                    Pos2::new(rect.left() + 2.0, rect.center().y),
                    Align2::LEFT_CENTER,
                    format!("TMR {tn}"),
                    FontId::monospace(11.0),
                    app_theme::ink_secondary(dark),
                );
                p.text(
                    Pos2::new(rect.right() - 4.0, rect.center().y),
                    Align2::RIGHT_CENTER,
                    format!("{:.3} s", et),
                    FontId::monospace(11.0),
                    app_theme::ink_primary(dark),
                );
                shown += 1;
            }
            for (cn, ch_idx) in &g.counter_channels {
                if !filt.is_empty() && !cn.to_ascii_lowercase().contains(&filt) {
                    continue;
                }
                let cv = sample_at(r, Some(*ch_idx), k).unwrap_or(0.0).round() as i64;
                let (rect, _) = ui.allocate_exact_size(Vec2::new(row_w, 22.0), Sense::hover());
                let p = ui.painter();
                p.hline(rect.x_range(), rect.bottom() - 0.5, Stroke::new(1.0, app_theme::border_subtle(dark)));
                p.text(
                    Pos2::new(rect.left() + 2.0, rect.center().y),
                    Align2::LEFT_CENTER,
                    format!("CNT {cn}"),
                    FontId::monospace(11.0),
                    app_theme::ink_secondary(dark),
                );
                p.text(
                    Pos2::new(rect.right() - 4.0, rect.center().y),
                    Align2::RIGHT_CENTER,
                    format!("{cv}"),
                    FontId::monospace(11.0),
                    app_theme::ink_primary(dark),
                );
                shown += 1;
            }
        }

        if shown == 0 {
            ui.label(RichText::new("No matching tags.").small().color(app_theme::ink_muted(dark)));
        }
    });
}

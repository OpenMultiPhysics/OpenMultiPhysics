//! Domain-specific result tab wrappers (flow, engine, CFD, nozzle, PDE, magnetics, timing, schematics, vehicle).

use super::state::*;
use crate::app::icons::views;
use crate::app::theme;
use crate::app::viewkit;
use eframe::egui::{self, RichText, Stroke};
use omp::model::StudyKind;
use omp::run::CaseResult;

/// Subtle compact top action bar for viewer-level quick actions (e.g. Fit, static state toggle, notes).
fn tab_action_strip(ui: &mut egui::Ui, add_contents: impl FnOnce(&mut egui::Ui)) {
    let dark = ui.visuals().dark_mode;
    egui::Frame::new()
        .fill(theme::panel_fill(dark))
        .inner_margin(egui::Margin::symmetric(10, 5))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(add_contents);
        });
    let r = ui.available_rect_before_wrap();
    ui.painter().hline(r.x_range(), r.top(), Stroke::new(1.0, theme::border_subtle(dark)));
}

impl ResultsView {
    /// What a viewer shows when the shown case has nothing to draw: the solver error of a failed case,
    /// else `title` and `hint`. The case selector stays reachable, since no transport bar is drawn.
    pub(super) fn no_viewer_data(
        &mut self,
        ui: &mut egui::Ui,
        results: &[CaseResult],
        icon: crate::app::icons::Icon,
        title: &str,
        hint: &str,
    ) {
        let case = self.anim_case.min(results.len() - 1);
        if results.len() > 1 {
            let mut picked = None;
            tab_action_strip(ui, |ui| {
                ui.label("Case");
                picked = super::anim::case_combo(ui, "viewer_empty_case", results, case);
            });
            if let Some(i) = picked {
                self.select_anim_case(i, results);
                ui.ctx().request_repaint();
                return;
            }
        }
        match &results[case].error {
            Some(e) => {
                if viewkit::error_state(ui, "This case failed", e) {
                    viewkit::request_show_log(ui.ctx());
                }
            }
            None => viewkit::empty_state(ui, icon, title, hint),
        }
    }

    /// Gas network or hydraulic (`hyd_*`) flow view with pinned bottom transport bar.
    pub(super) fn flow_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if !crate::app::flow::has_data(r) {
            self.no_viewer_data(
                ui,
                results,
                views::FLOW,
                "No flow network in this case",
                "Add gas network (tubes, vessels, cylinders) or hydraulic (hyd_*) components and run a study to inspect flow results.",
            );
            return;
        }
        let is_gas = r.flow.is_some() && !r.flow_frames.is_empty();
        let times = crate::app::flow::times(r);
        let kind = r.kind;
        let is_static_pair = is_gas && kind == StudyKind::Static && times.len() == 2;
        if !is_static_pair && times.len() > 1 {
            self.sync_frame_from_play_time(&times);
            if let Some(new_case) = self.bottom_transport_bar(ui, &times, true, results) {
                self.select_anim_case(new_case, results);
                ui.ctx().request_repaint();
                return;
            }
        }
        // Fit lives in the viewer's card header; the strip only carries the state toggle or note
        if is_gas && (is_static_pair || kind == StudyKind::Frequency) {
            tab_action_strip(ui, |ui| {
                if is_static_pair {
                    self.state_toggle_inline(ui);
                }
                if kind == StudyKind::Frequency {
                    if is_static_pair {
                        ui.separator();
                    }
                    ui.label(RichText::new("State the acoustic network is linearized about").small().weak());
                }
            });
        }
        self.export.set_area(ui);
        let case = self.anim_case.min(results.len() - 1);
        let r = &results[case];
        let max_len = if is_gas { r.flow_frames.len() } else { r.sample_count() };
        let k = self.frame.min(max_len.saturating_sub(1));
        let seek_t = {
            let fv = self.flow_for_mut(r);
            fv.show(ui, case, r, k);
            if is_gas {
                fv.take_seek().and_then(|fi| r.flow_frames.get(fi).map(|fr| (fi, fr.t)))
            } else {
                None
            }
        };
        if let Some((fi, t)) = seek_t {
            self.frame = fi;
            self.play_time = t;
            self.play_t = t;
            self.playing = false;
            ui.ctx().request_repaint();
        }
    }

    /// Engine view (cylinder indicators of the gas network) with pinned bottom transport bar.
    pub(super) fn engine_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if !crate::app::engine_view::has_data(r) {
            self.no_viewer_data(
                ui,
                results,
                views::ENGINE,
                "No engine cylinder results",
                "Run a transient study with Engine Cylinder or Rotary Engine Rotor components to inspect p–V diagrams and crank- or shaft-angle traces.",
            );
            return;
        }
        let times = crate::app::engine_view::times(r);
        if times.len() > 1 {
            self.sync_frame_from_play_time(&times);
            if let Some(new_case) = self.bottom_transport_bar(ui, &times, true, results) {
                self.select_anim_case(new_case, results);
                ui.ctx().request_repaint();
                return;
            }
        }
        self.export.set_area(ui);
        let case = self.anim_case.min(results.len() - 1);
        let r = &results[case];
        let k = self.frame.min(crate::app::engine_view::times(r).len().saturating_sub(1));
        self.engine_for_mut(r).show(ui, case, r, k);
    }

    /// CFD view (flow field of a CFD domain) with pinned bottom transport bar.
    pub(super) fn cfd_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if !crate::app::cfd_view::has_data(r) {
            self.no_viewer_data(
                ui,
                results,
                views::FLOW,
                "No CFD flow-field frames",
                "This case has no stored CFD domain frames to inspect.",
            );
            return;
        }
        let times = crate::app::cfd_view::times(r);
        if times.len() > 1 {
            self.sync_frame_from_play_time(&times);
            if let Some(new_case) = self.bottom_transport_bar(ui, &times, true, results) {
                self.select_anim_case(new_case, results);
                ui.ctx().request_repaint();
                return;
            }
        }
        self.export.set_area(ui);
        let case = self.anim_case.min(results.len() - 1);
        let r = &results[case];
        let k = self.frame.min(crate::app::cfd_view::times(r).len().saturating_sub(1));
        self.cfd_mut().show(ui, case, r, k);
    }

    pub(super) fn nozzle_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if !crate::app::nozzle_view::has_data(r) {
            self.no_viewer_data(
                ui,
                results,
                views::NOZZLE,
                "No nozzle field frames",
                "This case has no rocket nozzle field frames to inspect.",
            );
            return;
        }
        let times = crate::app::nozzle_view::times(r);
        if times.len() > 1 {
            self.sync_frame_from_play_time(&times);
            if let Some(new_case) = self.bottom_transport_bar(ui, &times, true, results) {
                self.select_anim_case(new_case, results);
                ui.ctx().request_repaint();
                return;
            }
        }
        self.export.set_area(ui);
        let case = self.anim_case.min(results.len() - 1);
        let r = &results[case];
        let cur_times = crate::app::nozzle_view::times(r);
        let k = self.frame.min(cur_times.len().saturating_sub(1));
        let t = cur_times.get(k).copied().unwrap_or(0.0);
        self.nozzle_mut().show(ui, case, r, t);
    }

    pub(super) fn pde_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if !crate::app::pde_view::has_data(r) {
            self.no_viewer_data(
                ui,
                results,
                views::FIELD,
                "No PDE field frames",
                "This case has no 2D finite-element PDE field frames to inspect.",
            );
            return;
        }
        let axis = self.pde_mut().frame_axis(r);
        let kind = self.pde_mut().dom(r).map(|f| f.axis.clone()).unwrap_or_default();
        if axis.len() > 1 {
            if kind == "t" {
                self.sync_frame_from_play_time(&axis);
                if let Some(new_case) = self.bottom_transport_bar(ui, &axis, true, results) {
                    self.select_anim_case(new_case, results);
                    ui.ctx().request_repaint();
                    return;
                }
            } else {
                // Modes and frequencies are not a time line: compact top selector strip
                self.frame = self.frame.min(axis.len() - 1);
                tab_action_strip(ui, |ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    ui.label(if kind == "mode" { "Mode" } else { "Frequency" });
                    let n = axis.len();
                    let prev = crate::app::icons::ui::CHEVRON_LEFT;
                    if viewkit::transport_button(ui, self.frame > 0, prev, "Previous (Left)").clicked() {
                        self.frame -= 1;
                    }
                    viewkit::scrubber(ui, &mut self.frame, n - 1);
                    let next = crate::app::icons::ui::CHEVRON_RIGHT;
                    if viewkit::transport_button(ui, self.frame + 1 < n, next, "Next (Right)").clicked() {
                        self.frame += 1;
                    }
                    viewkit::transport_keys(ui, &mut self.frame, n);
                    let dark = ui.visuals().dark_mode;
                    let (lbl, sample) = if kind == "mode" {
                        (
                            viewkit::fmt_frame_progress(self.frame, axis.len()),
                            viewkit::fmt_frame_progress(axis.len().saturating_sub(1), axis.len()),
                        )
                    } else {
                        let max_f = axis.iter().copied().filter(|x| x.is_finite()).fold(0.0_f64, |a, b| a.max(b.abs()));
                        (
                            format!("{} Hz", viewkit::fmt_live(axis[self.frame], max_f)),
                            format!("{} Hz", viewkit::fmt_live(max_f, max_f)),
                        )
                    };
                    viewkit::fixed_mono_label(ui, &lbl, &sample, theme::FONT_MIN, theme::ink_primary(dark));
                });
            }
        }
        self.export.set_area(ui);
        let case = self.anim_case.min(results.len() - 1);
        let r = &results[case];
        let cur_axis = self.pde_mut().frame_axis(r);
        let k = self.frame.min(cur_axis.len().saturating_sub(1));
        self.pde_mut().show(ui, case, r, k);
    }

    pub(super) fn rf_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if !crate::app::rf_view::has_data(r) {
            self.no_viewer_data(
                ui,
                results,
                views::SPECTRUM,
                "No RF data in this case",
                "Run an RF / microwave / antenna study with S-parameters, polar radiation/RCS curves, or RF metrics to inspect it here.",
            );
            return;
        }
        let case = self.anim_case;
        let case_on = self.case_on.clone();
        let nav = {
            let rv = self.rf_mut();
            rv.show(ui, case, results, &case_on);
            rv.take_nav()
        };
        if let Some(action) = nav {
            match action {
                crate::app::rf_view::RfNav::Curves => self.tab = RTab::Curves,
                crate::app::rf_view::RfNav::PdeField => self.tab = RTab::PdeField,
                crate::app::rf_view::RfNav::ExportTouchstone => {
                    crate::app::export_menu::open(ui.ctx(), crate::app::export_menu::ExportKind::Touchstone);
                }
            }
            ui.ctx().request_repaint();
        }
    }

    pub(super) fn mag_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if !crate::app::mag_view::has_data(r) {
            self.no_viewer_data(
                ui,
                results,
                views::MAGNET,
                "No magnetics field data",
                "This case has no magnetics field or B–H trajectory data to inspect.",
            );
            return;
        }
        let times = crate::app::mag_view::times(r);
        if r.kind == StudyKind::Static && times.len() == 2 {
            tab_action_strip(ui, |ui| self.state_toggle_inline(ui));
        } else if times.len() > 1 {
            self.sync_frame_from_play_time(&times);
            if let Some(new_case) = self.bottom_transport_bar(ui, &times, true, results) {
                self.select_anim_case(new_case, results);
                ui.ctx().request_repaint();
                return;
            }
        }
        self.export.set_area(ui);
        let case = self.anim_case.min(results.len() - 1);
        let r = &results[case];
        let k = self.frame.min(crate::app::mag_view::times(r).len().saturating_sub(1));
        self.mag_mut().show(ui, case, r, k);
    }

    pub(super) fn timing_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if !crate::app::timing_view::has_data(r) {
            self.no_viewer_data(
                ui,
                results,
                views::TIMING,
                "No digital timing signals",
                "This case has no digital timing or logic signals to inspect.",
            );
            return;
        }
        let case = self.anim_case;
        let r = &results[case];
        let ext_t = self.cursor_time(results);
        let pushed = ext_t.is_some_and(|t| {
            self.last_pushed_timing.is_none_or(|(pc, prev)| pc != case || (prev - t).abs() > 1e-12)
        });
        let prev_cursor = if let Some(t) = ext_t
            && pushed
        {
            let tv = self.timing_for_mut(results);
            tv.cursor_a = t;
            self.last_pushed_timing = Some((case, t));
            t
        } else {
            self.timing_for_mut(results).cursor_a
        };
        let after_cursor = {
            let tv = self.timing_for_mut(results);
            tv.show(ui, case, r);
            tv.cursor_a
        };
        if (after_cursor - prev_cursor).abs() > 1e-12 && after_cursor.is_finite() {
            self.play_time = after_cursor;
            self.play_t = after_cursor;
            self.last_pushed_timing = Some((case, after_cursor));
            let t_arr = r.time_cow();
            self.frame = Self::frame_for_time(&t_arr, after_cursor);
        }
    }

    /// Circuit, Motor, Mechanics and Thermal views (schematics on the model-map layout) with bottom transport bar.
    pub(super) fn schematic_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        let (ok, times, icon, what) = match self.tab {
            RTab::Circuit => (
                crate::app::circuit_view::has_data(r),
                crate::app::circuit_view::times(r),
                views::BOLT,
                "an electrical circuit",
            ),
            RTab::Motor => (
                crate::app::motor_view::has_data(r),
                crate::app::motor_view::times(r),
                views::MOTOR,
                "an electric machine",
            ),
            RTab::Thermal => (
                crate::app::thermal_view::has_data(r),
                crate::app::thermal_view::times(r),
                views::THERMOMETER,
                "a heat transfer network",
            ),
            _ => (
                crate::app::mech_view::has_data(r),
                crate::app::mech_view::times(r),
                views::MECHANICS,
                "a mechanical system",
            ),
        };
        if !ok {
            self.no_viewer_data(
                ui,
                results,
                icon,
                "No viewer data for this case",
                &format!("This case has no {what} with results to show."),
            );
            return;
        }
        let kind = r.kind;
        let is_static_pair = kind == StudyKind::Static && times.len() == 2;
        if !is_static_pair && times.len() > 1 {
            self.sync_frame_from_play_time(&times);
            if let Some(new_case) = self.bottom_transport_bar(ui, &times, true, results) {
                self.select_anim_case(new_case, results);
                ui.ctx().request_repaint();
                return;
            }
        }
        let freq_note = if self.tab == RTab::Circuit && kind == StudyKind::Frequency {
            Some("AC steady state: the frame slider sweeps the frequency; amplitudes oscillate at a slow animation rate")
        } else if self.tab == RTab::Mechanics && kind == StudyKind::Frequency && times.len() > 1 {
            Some("Frequency response: the frame slider sweeps the frequency (rings show response amplitude of checked quantities)")
        } else {
            None
        };
        // Fit / reset live in each viewer's card header; the strip only carries the state toggle or note
        if is_static_pair || freq_note.is_some() {
            tab_action_strip(ui, |ui| {
                if is_static_pair {
                    self.state_toggle_inline(ui);
                }
                if let Some(note) = freq_note {
                    if is_static_pair {
                        ui.separator();
                    }
                    ui.label(RichText::new(note).small().weak());
                }
            });
        }
        self.export.set_area(ui);
        let case = self.anim_case.min(results.len() - 1);
        let r = &results[case];
        let cur_n = match self.tab {
            RTab::Circuit => crate::app::circuit_view::times(r).len(),
            RTab::Motor => crate::app::motor_view::times(r).len(),
            RTab::Thermal => crate::app::thermal_view::times(r).len(),
            _ => crate::app::mech_view::times(r).len(),
        };
        let k = self.frame.min(cur_n.saturating_sub(1));
        match self.tab {
            RTab::Circuit => self.circuit_mut().show(ui, case, r, k),
            RTab::Motor => self.motor_mut().show(ui, case, r, k),
            RTab::Thermal => self.thermal_mut().show(ui, case, r, k),
            _ => self.mechanics_mut().show(ui, case, r, k),
        }
    }

    /// Vehicle view (plan view of a vehicle by subsystem) with pinned bottom transport bar.
    pub(super) fn vehicle_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if !crate::app::vehicle_view::has_data(r) {
            self.no_viewer_data(
                ui,
                results,
                views::VEHICLE,
                "No vehicle results",
                "This case has no vehicle subsystem data to inspect.",
            );
            return;
        }
        let times = crate::app::vehicle_view::times(r);
        if r.kind == StudyKind::Static && times.len() == 2 {
            tab_action_strip(ui, |ui| self.state_toggle_inline(ui));
        } else if times.len() > 1 {
            self.sync_frame_from_play_time(&times);
            if let Some(new_case) = self.bottom_transport_bar(ui, &times, false, results) {
                self.select_anim_case(new_case, results);
                ui.ctx().request_repaint();
                return;
            }
        }
        self.export.set_area(ui);
        let case = self.anim_case.min(results.len() - 1);
        let r = &results[case];
        let k = self.frame.min(crate::app::vehicle_view::times(r).len().saturating_sub(1));
        self.vehicle_mut().show(ui, case, r, k);
    }
}

//! Domain-specific result tab wrappers (flow, engine, CFD, nozzle, PDE, magnetics, timing, schematics, vehicle).

use super::state::*;
use crate::app::viewkit;
use eframe::egui::{self, RichText};
use omp::model::StudyKind;
use omp::run::CaseResult;

impl ResultsView {
    /// Gas network flow view with playback.
    pub(super) fn flow_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if r.flow.is_none() || r.flow_frames.is_empty() {
            ui.label(RichText::new("This case has no gas network.").weak());
            return;
        }
        let times: Vec<f64> = r.flow_frames.iter().map(|f| f.t).collect();
        if r.kind == StudyKind::Static && times.len() == 2 {
            ui.horizontal(|ui| {
                if ui.button("Fit").on_hover_text("Fit the view to the network (or double-click it)").clicked()
                    && let Some(v) = &mut self.flow
                {
                    v.fitted = false;
                }
                ui.separator();
                self.state_toggle_inline(ui);
            });
        } else if times.len() > 1 {
            self.playback_with(ui, &times, true, |this, ui| {
                if ui.button("Fit").on_hover_text("Fit the view to the network (or double-click it)").clicked()
                    && let Some(v) = &mut this.flow
                {
                    v.fitted = false;
                }
                ui.separator();
            });
            if r.kind == StudyKind::Frequency {
                ui.label(RichText::new("state the acoustic network is linearized about").weak());
            }
        } else {
            ui.horizontal(|ui| {
                if ui.button("Fit").on_hover_text("Fit the view to the network (or double-click it)").clicked()
                    && let Some(v) = &mut self.flow
                {
                    v.fitted = false;
                }
                if r.kind == StudyKind::Frequency {
                    ui.label(RichText::new("state the acoustic network is linearized about").weak());
                }
            });
        }
        let k = self.frame.min(times.len() - 1);
        let case = self.anim_case;
        self.flow_for_mut(r).show(ui, case, r, k);
    }

    /// Engine view (cylinder indicators of the gas network) with playback.
    pub(super) fn engine_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if !crate::app::engine_view::has_data(r) {
            ui.label(RichText::new("This case has no engine cylinders with stored states (a transient run with Engine Cylinder components).").weak());
            return;
        }
        let times = crate::app::engine_view::times(r);
        self.playback(ui, &times, true);
        let k = self.frame.min(times.len() - 1);
        let case = self.anim_case;
        self.engine_for_mut(r).show(ui, case, r, k);
    }

    /// CFD view (flow field of a CFD domain) with playback.
    pub(super) fn cfd_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if !crate::app::cfd_view::has_data(r) {
            ui.label(RichText::new("This case has no CFD flow-field frames to show.").weak());
            return;
        }
        let times = crate::app::cfd_view::times(r);
        if times.len() > 1 {
            self.playback(ui, &times, true);
        }
        let k = self.frame.min(times.len().saturating_sub(1));
        let case = self.anim_case;
        self.cfd_mut().show(ui, case, r, k);
    }

    pub(super) fn nozzle_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if !crate::app::nozzle_view::has_data(r) {
            ui.label(RichText::new("This case has no nozzle field frames to show.").weak());
            return;
        }
        let times = crate::app::nozzle_view::times(r);
        if times.len() > 1 {
            self.playback(ui, &times, true);
        }
        let k = self.frame.min(times.len().saturating_sub(1));
        let case = self.anim_case;
        self.nozzle_mut().show(ui, case, r, times[k]);
    }

    pub(super) fn pde_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if !crate::app::pde_view::has_data(r) {
            ui.label(RichText::new("This case has no PDE field frames to show.").weak());
            return;
        }
        let axis = self.pde_mut().frame_axis(r);
        let kind = self.pde_mut().dom(r).map(|f| f.axis.clone()).unwrap_or_default();
        if axis.len() > 1 {
            if kind == "t" {
                self.playback(ui, &axis, true);
            } else {
                // modes and frequencies are not a time line: a plain frame slider
                self.frame = self.frame.min(axis.len() - 1);
                ui.horizontal(|ui| {
                    ui.label(if kind == "mode" { "Mode" } else { "Frequency" });
                    ui.add(egui::Slider::new(&mut self.frame, 0..=axis.len() - 1).show_value(false));
                    ui.label(if kind == "mode" {
                        format!("{} of {}", self.frame + 1, axis.len())
                    } else {
                        format!("{} Hz", viewkit::fmt2(axis[self.frame]))
                    });
                });
            }
        }
        let k = self.frame.min(axis.len().saturating_sub(1));
        let case = self.anim_case;
        self.pde_mut().show(ui, case, r, k);
    }

    pub(super) fn mag_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if !crate::app::mag_view::has_data(r) {
            ui.label(RichText::new("This case has no magnetics field or B-H trajectory data to show.").weak());
            return;
        }
        let times = crate::app::mag_view::times(r);
        if r.kind == StudyKind::Static && times.len() == 2 {
            self.state_toggle(ui);
        } else if times.len() > 1 {
            self.playback(ui, &times, true);
        }
        let k = self.frame.min(times.len().saturating_sub(1));
        let case = self.anim_case;
        self.mag_mut().show(ui, case, r, k);
    }

    pub(super) fn timing_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if !crate::app::timing_view::has_data(r) {
            ui.label(RichText::new("This case has no digital timing or logic signals to show.").weak());
            return;
        }
        let case = self.anim_case;
        self.timing_for_mut(results).show(ui, case, r);
    }

    /// Circuit, Motor, Mechanics and Thermal views (schematics on the model-map layout) with playback.
    pub(super) fn schematic_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        let (ok, times, what) = match self.tab {
            RTab::Circuit => {
                (crate::app::circuit_view::has_data(r), crate::app::circuit_view::times(r), "an electrical circuit")
            }
            RTab::Motor => {
                (crate::app::motor_view::has_data(r), crate::app::motor_view::times(r), "an electric machine")
            }
            RTab::Thermal => {
                (crate::app::thermal_view::has_data(r), crate::app::thermal_view::times(r), "a heat transfer network")
            }
            _ => (crate::app::mech_view::has_data(r), crate::app::mech_view::times(r), "a mechanical system"),
        };
        if !ok {
            ui.label(RichText::new(format!("This case has no {what} with results to show.")).weak());
            return;
        }
        let fit_label = if self.tab == RTab::Motor { "Reset Plot" } else { "Fit" };
        let fit_tip = if self.tab == RTab::Motor {
            "Reset the torque-speed plot bounds"
        } else {
            "Fit the view (or double-click it)"
        };
        let freq_note = if self.tab == RTab::Circuit && r.kind == StudyKind::Frequency {
            Some(
                "AC steady state: the frame slider sweeps the frequency; amplitudes oscillate at a slow animation rate",
            )
        } else if self.tab == RTab::Mechanics && r.kind == StudyKind::Frequency && times.len() > 1 {
            Some(
                "frequency response: the frame slider sweeps the frequency (rings: response amplitude of the checked quantities)",
            )
        } else {
            None
        };
        if r.kind == StudyKind::Static && times.len() == 2 {
            ui.horizontal(|ui| {
                if ui.button(fit_label).on_hover_text(fit_tip).clicked() {
                    if let Some(v) = &mut self.circuit {
                        v.refit_view();
                    }
                    if let Some(v) = &mut self.motor {
                        v.refit_view();
                    }
                    if let Some(v) = &mut self.mechanics {
                        v.refit_view();
                    }
                    if let Some(v) = &mut self.thermal {
                        v.refit_view();
                    }
                }
                ui.separator();
                self.state_toggle_inline(ui);
            });
        } else if times.len() > 1 {
            self.playback_with(ui, &times, true, |this, ui| {
                if ui.button(fit_label).on_hover_text(fit_tip).clicked() {
                    if let Some(v) = &mut this.circuit {
                        v.refit_view();
                    }
                    if let Some(v) = &mut this.motor {
                        v.refit_view();
                    }
                    if let Some(v) = &mut this.mechanics {
                        v.refit_view();
                    }
                    if let Some(v) = &mut this.thermal {
                        v.refit_view();
                    }
                }
                ui.separator();
            });
            if let Some(note) = freq_note {
                ui.label(RichText::new(note).small().weak());
            }
        } else {
            ui.horizontal_wrapped(|ui| {
                if ui.button(fit_label).on_hover_text(fit_tip).clicked() {
                    if let Some(v) = &mut self.circuit {
                        v.refit_view();
                    }
                    if let Some(v) = &mut self.motor {
                        v.refit_view();
                    }
                    if let Some(v) = &mut self.mechanics {
                        v.refit_view();
                    }
                    if let Some(v) = &mut self.thermal {
                        v.refit_view();
                    }
                }
                if let Some(note) = freq_note {
                    ui.label(RichText::new(note).weak());
                }
            });
        }
        let k = self.frame.min(times.len() - 1);
        let case = self.anim_case;
        match self.tab {
            RTab::Circuit => self.circuit_mut().show(ui, case, r, k),
            RTab::Motor => self.motor_mut().show(ui, case, r, k),
            RTab::Thermal => self.thermal_mut().show(ui, case, r, k),
            _ => self.mechanics_mut().show(ui, case, r, k),
        }
    }

    /// Vehicle view (plan view of a vehicle by subsystem) with playback.
    pub(super) fn vehicle_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if !crate::app::vehicle_view::has_data(r) {
            ui.label(RichText::new("This case has no vehicle with results to show.").weak());
            return;
        }
        let times = crate::app::vehicle_view::times(r);
        if r.kind == StudyKind::Static && times.len() == 2 {
            self.state_toggle(ui);
        } else if times.len() > 1 {
            self.playback(ui, &times, false);
        }
        let k = self.frame.min(times.len() - 1);
        let case = self.anim_case;
        self.vehicle_mut().show(ui, case, r, k);
    }
}

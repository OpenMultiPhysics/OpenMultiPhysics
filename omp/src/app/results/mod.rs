//! Results view (post-processing): channel tree, overlaid plots per unit (time domain or
//! FFT), 3D animation colored by displacement / stress / temperature / scalar field, mode
//! table with mode-shape animation, frequency spectra of additional analyses (WBM), flow view
//! of gas networks (tubes, vessels, cylinders on the model-map layout), engine view of the cylinders
//! (p–V diagram, indicators over the crank angle, table), audio clips of acoustic
//! results, schematic views of circuits, machines, mechanics and heat networks with coolant
//! loops, summary table and run log.
//!
//! The Plots tab selects quantities in a tree grouped by type (position, velocity, force, voltage,
//! temperature, ...): a group's check box shows or hides all of it, its arrow lists single quantities;
//! nothing is plotted until chosen. Every view with a playback bar can export its animation (PNG frames,
//! GIF, MP4 through ffmpeg) from the bar's "Export…" menu. The log colors errors, warnings, progress and
//! section lines.
//!
//! The schematic views (Circuit, Motor, Mechanics, Thermal) and the Flow view exist for every study kind
//! with data: transient (animation + traces), static (initial / equilibrium state, value table and bars),
//! modal (base state of mechanics and heat network) and frequency-domain (AC circuits and mechanics:
//! frequency slider, Bode / Nyquist plots). Their trees nest the selectable quantities under each component.
//! The Spectra tab plots amplitude spectra or, for pairs of amplitude and phase spectra (AC sweep,
//! frequency study channels), Bode plots (dB / degrees over a log frequency axis) and Nyquist plots, with an
//! optional reference spectrum to form transfer functions. The FFT of the Plots tab, the Spectra tab and the Audio
//! spectrum share one "orders" setting (a fundamental frequency or rpm): lines at its orders (every n-th, a chosen
//! number) mark the frequency axis, which can also be shown in orders. The Plots tab can list RMS / mean / ripple / THD
//! read-outs of the selected channels.
//!
//! Plot interactions (all plots, see `viewkit::plot`): left-drag pans, right-drag zooms to a box,
//! dragging along an axis scales it (keeping zero in view), and double click resets; mouse wheel and
//! trackpad scroll never pan or zoom a plot so page scrolling stays smooth. The axis label of
//! every plot is a chip showing the displayed unit: click it to pick another unit of the family (data,
//! hover read-out and the Plots-tab CSV follow; the choice is kept per unit for the session). The
//! right-click menu of a plot offers "Show legend" and "X unit" / "Y unit" as well; the toolbars of
//! the Plots, Spectra and Curves tabs have a "legend" check box. The Animation tab only exists for
//! results with 3D geometry and frames to play.

mod anim;
pub(super) mod anim_export;
mod plots;
mod state;
mod table;
mod tabs;
mod tree;

pub use state::{PlotMode, RTab, ResultsView, SpecMode, log_kind, static_caption, tab_available_full};

use crate::app::icons::{self, ui, views};
use crate::app::viewkit;
use eframe::egui::{self, RichText};
use omp::model::StudyKind;
use omp::opt::schema::{MonteCarloResult, OptimizationResult};
use omp::run::CaseResult;
use state::*;
use std::sync::Arc;

impl ResultsView {
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        results_arc: &Arc<Vec<CaseResult>>,
        running: bool,
        opt_results: &[Arc<OptimizationResult>],
        mc_results: &[Arc<MonteCarloResult>],
        topopt_result: Option<&omp::topopt::TopOptStudyResult>,
    ) -> Option<crate::app::opt_view::DesignSpaceAction> {
        let results: &[CaseResult] = results_arc;
        self.running = running;
        self.export.render_ok = false;
        self.export.view_3d = false;
        // Consume ribbon-dispatched 3D filter focus and render export requests
        if let Some(focus) = ui.ctx().data_mut(|m| m.remove_temp::<String>(egui::Id::unique("omp_result_filter_focus"))) {
            self.pending_filter_focus = Some(focus);
        }
        if ui.ctx().data_mut(|m| m.remove_temp::<bool>(egui::Id::unique("omp_open_render_export"))).unwrap_or(false) {
            self.render_export.open();
        }
        // a frame export follows its playback bar: when another tab (without one) opens, it stops
        if self.export.active() && !std::mem::take(&mut self.export.touched) {
            self.export.cancel();
        }
        let has_opt_mc = !opt_results.is_empty() || !mc_results.is_empty() || topopt_result.is_some();
        if running && results.is_empty() && !has_opt_mc {
            self.live_view(ui);
            return None;
        }
        if results.is_empty() && !has_opt_mc {
            ui.centered_and_justified(|ui| {
                viewkit::empty_state_cta(
                    ui,
                    views::PLOT,
                    "No results yet",
                    "Run the active study from the ribbon to inspect plots, 3D views, and tables.",
                    None,
                );
            });
            return None;
        }
        if self.case_on.len() != results.len() {
            self.case_on = vec![true; results.len()];
        }
        let kind = results.first().map(|r| r.kind).unwrap_or(StudyKind::Transient);
        if !tab_available_full(self.tab, results, has_opt_mc) {
            self.tab = fallback_tab_full(results, has_opt_mc);
        }
        // a viewer's "in the 3D scene" chip: open the 3D scene colored by that field
        if let Some(key) = viewkit::take_scene3d_request(ui.ctx()) {
            self.open_scene3d(&key, results, has_opt_mc);
        }
        let can_contour = results.len() >= 2 && self.case_params.len() >= 2;
        if !can_contour && self.plot_mode == PlotMode::Contour2d {
            self.plot_mode = PlotMode::TimeSweep;
        }
        // Keyboard tab cycling: Alt+[ / Alt+]
        let (cycle_prev, cycle_next) = ui.input(|i| {
            let alt = i.modifiers.alt;
            (alt && i.key_pressed(egui::Key::OpenBracket), alt && i.key_pressed(egui::Key::CloseBracket))
        });
        if cycle_prev || cycle_next {
            let mut avail: Vec<RTab> =
                ResultsView::ALL_TABS.iter().copied().filter(|&t| tab_available_full(t, results, has_opt_mc)).collect();
            if tab_available_full(RTab::Log, results, has_opt_mc) {
                avail.push(RTab::Log);
            }
            if avail.len() > 1 {
                let pos = avail.iter().position(|&t| t == self.tab).unwrap_or(0);
                let next_pos = if cycle_next { (pos + 1) % avail.len() } else { (pos + avail.len() - 1) % avail.len() };
                self.tab = avail[next_pos];
            }
        }
        // Compact wrapping viewer pill strip when host shows only the Results ribbon tab header
        if self.ribbon_tabs_only {
            let mut avail: Vec<RTab> =
                ResultsView::ALL_TABS.iter().copied().filter(|&t| tab_available_full(t, results, has_opt_mc)).collect();
            if tab_available_full(RTab::Log, results, has_opt_mc) {
                avail.push(RTab::Log);
            }
            if avail.len() > 1 {
                let dark_strip = ui.visuals().dark_mode;
                egui::Frame::new()
                    .fill(crate::app::theme::panel_fill(dark_strip))
                    .inner_margin(egui::Margin::symmetric(8, 4))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(4.0, 3.0);
                            for t in avail {
                                let sel = self.tab == t;
                                if ui.selectable_label(sel, ResultsView::tab_label(t)).clicked() && !sel {
                                    self.tab = t;
                                }
                            }
                        });
                    });
                ui.separator();
            }
        }
        if running && !results.is_empty() {
            egui::Panel::top("res_live").show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spinner();
                    ui.label(RichText::new("Simulation running — showing the results computed so far").strong());
                    for (name, f) in &self.live_progress {
                        ui.label(RichText::new(name).weak());
                        ui.add(egui::ProgressBar::new(*f).desired_width(140.0).show_percentage());
                    }
                });
            });
        }
        let dark = ui.visuals().dark_mode;
        let is_3d_studio = matches!(self.tab, RTab::Animation | RTab::Modes);
        if is_3d_studio {
            egui::Panel::left("res_3d_inspector")
                .default_size(crate::app::theme::W_INSPECTOR)
                .min_size(260.0)
                .resizable(true)
                .frame(
                    egui::Frame::new()
                        .fill(crate::app::theme::panel_alt_fill(dark))
                        .inner_margin(egui::Margin::symmetric(8, 8)),
                )
                .show(ui, |ui| {
                    egui::ScrollArea::vertical().id_salt("res_3d_insp_scroll").show(ui, |ui| {
                        self.anim_inspector(ui, results);
                    });
                });
        } else if self.tab != RTab::DesignSpace || self.ds_tree {
            egui::Panel::left("res_tree")
                .default_size(crate::app::theme::W_TREE)
                .min_size(210.0)
                .resizable(true)
                .frame(
                    egui::Frame::new()
                        .fill(crate::app::theme::panel_fill(dark))
                        .inner_margin(egui::Margin::symmetric(8, 8)),
                )
                .show(ui, |ui| self.tree(ui, results, opt_results, mc_results, topopt_result));
        }

        // Contextual per-viewer toolbar (viewer switching now lives in the Results ribbon)
        if !is_3d_studio {
            let show_toolbar = matches!(
                self.tab,
                RTab::Plots
                    | RTab::Spectra
                    | RTab::Curves
                    | RTab::Chemistry
                    | RTab::DesignSpace
                    | RTab::Audio
                    | RTab::PdeField
                    | RTab::Flow
                    | RTab::Engine
                    | RTab::Cfd
                    | RTab::Magnetics
                    | RTab::Circuit
                    | RTab::Motor
                    | RTab::Mechanics
                    | RTab::Thermal
                    | RTab::Vehicle
                    | RTab::Table
                    | RTab::Log
            );
            if show_toolbar {
                ui.scope(|ui| {
                    let sp = ui.spacing_mut();
                    sp.item_spacing = egui::vec2(5.0, 3.0);
                    sp.button_padding = egui::vec2(6.0, 3.0);
                    ui.horizontal_wrapped(|ui| {
                        if self.tab == RTab::DesignSpace {
                            if ui
                                .add(icons::selectable(self.ds_tree, ui::SLIDERS, "Sidebar"))
                                .on_hover_text(if self.ds_tree {
                                    "Hide the Design Space summary sidebar"
                                } else {
                                    "Show the Design Space summary sidebar"
                                })
                                .clicked()
                            {
                                self.ds_tree = !self.ds_tree;
                            }
                            ui.separator();
                        }
                        if self.tab == RTab::Plots {
                            ui.selectable_value(&mut self.plot_mode, PlotMode::TimeSweep, "Time / sweep");
                            let c_resp = ui
                                .add_enabled(
                                    can_contour,
                                    egui::Button::selectable(self.plot_mode == PlotMode::Contour2d, "2D contour map"),
                                )
                                .on_hover_text("2D operating-point contour / carpet map across any two numeric case parameters")
                                .on_disabled_hover_text("Requires at least 2 simulated cases and 2 numeric case parameters");
                            if c_resp.clicked() && can_contour {
                                self.plot_mode = PlotMode::Contour2d;
                            }
                            ui.separator();
                        }
                        if matches!(
                            self.tab,
                            RTab::Plots
                                | RTab::Spectra
                                | RTab::Curves
                                | RTab::Chemistry
                                | RTab::DesignSpace
                                | RTab::Audio
                                | RTab::PdeField
                                | RTab::Fields
                                | RTab::Flow
                                | RTab::Engine
                                | RTab::Vehicle
                                | RTab::Cfd
                                | RTab::Magnetics
                                | RTab::Circuit
                                | RTab::Motor
                                | RTab::Mechanics
                                | RTab::Thermal
                        ) && ui
                            .button("Reset views")
                            .on_hover_text("Fit every plot / viewport back to its data (undo panning and zooming)")
                            .clicked()
                        {
                            viewkit::request_reset_views(ui.ctx());
                            match self.tab {
                                RTab::Plots if self.plot_mode == PlotMode::Contour2d => {
                                    self.contour.pan = [0.0, 0.0];
                                    self.contour.zoom = 1.0;
                                }
                                RTab::Plots | RTab::Spectra => self.reset_plots = true,
                                RTab::Curves => {
                                    if let Some(v) = &mut self.curves {
                                        v.reset_views();
                                    }
                                }
                                RTab::Chemistry => {
                                    if let Some(v) = &mut self.chem {
                                        v.reset_views();
                                    }
                                }
                                RTab::DesignSpace => self.opt_view.reset_views(),
                                RTab::Audio => self.audio.reset_plots = true,
                                RTab::PdeField => {
                                    if let Some(v) = &mut self.pde {
                                        v.reset_views();
                                    }
                                }
                                RTab::Fields => {
                                    if let Some(v) = &mut self.fields {
                                        v.reset_views();
                                    }
                                }
                                RTab::Flow => {
                                    if let Some(v) = &mut self.flow {
                                        v.reset_views();
                                    }
                                }
                                RTab::Engine => {
                                    if let Some(v) = &mut self.engine {
                                        v.reset_views();
                                    }
                                }
                                RTab::Vehicle => {
                                    if let Some(v) = &mut self.vehicle {
                                        v.refit_view();
                                    }
                                }
                                RTab::Magnetics => {
                                    if let Some(v) = &mut self.mag {
                                        v.refit();
                                    }
                                }
                                RTab::Circuit => {
                                    if let Some(v) = &mut self.circuit {
                                        v.refit();
                                    }
                                }
                                RTab::Motor => {
                                    if let Some(v) = &mut self.motor {
                                        v.refit();
                                    }
                                }
                                RTab::Mechanics => {
                                    if let Some(v) = &mut self.mechanics {
                                        v.refit();
                                    }
                                }
                                RTab::Thermal => {
                                    if let Some(v) = &mut self.thermal {
                                        v.refit();
                                    }
                                }
                                RTab::Cfd => {
                                    if let Some(v) = &mut self.cfd {
                                        v.reset();
                                    }
                                }
                                _ => {}
                            }
                        }
                        if self.tab == RTab::Plots && self.plot_mode == PlotMode::TimeSweep && kind == StudyKind::Transient {
                            ui.checkbox(&mut self.fft, "FFT")
                                .on_hover_text("Single-sided amplitude spectrum of the selected channels");
                            let ee_tip = if self.fft {
                                "Time-domain RMS / THD read-outs are unavailable while FFT is enabled"
                            } else {
                                "Mean, RMS, peak-to-peak, ripple, fundamental frequency and THD of the selected channels over the last full periods of their dominant frequency"
                            };
                            ui.add_enabled(!self.fft, egui::Checkbox::new(&mut self.ee_on, "RMS / THD"))
                                .on_disabled_hover_text(ee_tip)
                                .on_hover_text(ee_tip);
                        }
                        if (self.tab == RTab::Plots && self.plot_mode == PlotMode::TimeSweep)
                            || matches!(
                                self.tab,
                                RTab::Spectra
                                    | RTab::Curves
                                    | RTab::Chemistry
                                    | RTab::Flow
                                    | RTab::Engine
                                    | RTab::Cfd
                                    | RTab::Magnetics
                                    | RTab::Circuit
                                    | RTab::Motor
                                    | RTab::Mechanics
                                    | RTab::Thermal
                                    | RTab::Vehicle
                                    | RTab::Audio
                                    | RTab::PdeField
                                    | RTab::DesignSpace
                            )
                        {
                            viewkit::legend_checkbox(ui);
                        }
                        if !results.is_empty() && has_structural_post(results) {
                            if ui
                                .add(icons::selectable(self.struct_post.open, ui::SLIDERS, "Structural post"))
                                .on_hover_text("Open detachable structural post-processing window (ASME Sec. VIII linearization, load combinations, MAC matrix)")
                                .clicked()
                            {
                                self.struct_post.open = !self.struct_post.open;
                            }
                        }
                        if !results.is_empty() && self.tab != RTab::DesignSpace {
                            let menu = egui::containers::menu::MenuButton::new("Export CSV…").config(
                                egui::containers::menu::MenuConfig::new()
                                    .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside),
                            );
                            menu.ui(ui, |ui| {
                                ui.label(RichText::new("CSV export format").strong());
                                ui.radio_value(&mut self.csv_single_table, true, "Clean single table (selected channels)")
                                    .on_hover_text("One rectangular table with header row and numeric columns (no # section comments) for spreadsheets / pandas");
                                ui.radio_value(&mut self.csv_single_table, false, "Full multi-section export")
                                    .on_hover_text("Includes channels, metrics, modes, curves and spectra separated by # section comments");
                                ui.separator();
                                if ui.button("Save CSV…").clicked() {
                                    ui.close();
                                    self.export_csv(ui.ctx(), results);
                                }
                                if ui
                                    .button("Copy plot CSV")
                                    .on_hover_text("Copy selected channels as a clean single-table CSV to clipboard")
                                    .clicked()
                                {
                                    ui.close();
                                    match self.build_single_table_csv(ui.ctx(), results) {
                                        Ok(csv) => {
                                            ui.ctx().copy_text(csv);
                                            self.io_status =
                                                Some((true, "Copied selected plot channels as CSV to clipboard.".into()));
                                        }
                                        Err(msg) => {
                                            self.io_status = Some((false, msg));
                                        }
                                    }
                                }
                            });
                        }
                    });
                });
                ui.separator();
            }
        }
        if let Some((ok, msg)) = self.io_status.clone() {
            ui.horizontal(|ui| {
                let sev = if ok { viewkit::Severity::Success } else { viewkit::Severity::Warn };
                viewkit::status_banner(ui, sev, &msg);
                if ui.small_button("×").on_hover_text("Dismiss").clicked() {
                    self.io_status = None;
                }
            });
        }
        let fft_view = (self.tab == RTab::Plots
            && self.plot_mode == PlotMode::TimeSweep
            && self.fft
            && kind == StudyKind::Transient)
            || (self.tab == RTab::Spectra && self.spec_mode == SpecMode::Amplitude)
            || self.tab == RTab::Audio;
        if fft_view {
            let detected = if self.tab == RTab::Plots { self.cached_fundamental(results) } else { None };
            ui.horizontal_wrapped(|ui| {
                viewkit::orders_controls(ui, detected);
            });
            ui.separator();
        }
        let mut ds_action = None;
        match self.tab {
            RTab::Plots => {
                if self.plot_mode == PlotMode::Contour2d {
                    self.contour_plot(ui, results);
                } else {
                    self.plots(ui, results);
                }
            }
            RTab::Animation => self.animation(ui, results),
            RTab::Modes => self.modes(ui, results),
            RTab::Spectra => self.spectra(ui, results),
            RTab::Curves => Self::ensure_curves(&mut self.curves, results).show(ui, results, &self.case_on),
            RTab::Chemistry => Self::ensure_chem(&mut self.chem, results).show(ui, results, &self.case_on),
            RTab::Fields => {
                let c = self.anim_case.min(results.len() - 1);
                self.fields.get_or_insert_with(Default::default).show(ui, results, c, &mut self.export);
            }
            RTab::Flow => self.flow_tab(ui, results),
            RTab::Engine => self.engine_tab(ui, results),
            RTab::Cfd => self.cfd_tab(ui, results),
            RTab::Nozzle => self.nozzle_tab(ui, results),
            RTab::PdeField => self.pde_tab(ui, results),
            RTab::Magnetics => self.mag_tab(ui, results),
            RTab::Timing => self.timing_tab(ui, results),
            RTab::Plc => {
                let c = self.anim_case.min(results.len() - 1);
                let ext_t = self.cursor_time(results);
                let pushed = ext_t.is_some_and(|t| {
                    self.last_pushed_plc.is_none_or(|(pc, prev)| pc != c || (prev - t).abs() > 1e-12)
                });
                let plc_proj = self.plc_project.clone();
                if let Some(t) = ext_t
                    && pushed
                {
                    self.plc_mut().sync_time(t);
                    self.last_pushed_plc = Some((c, t));
                }
                let updated = {
                    let plc = self.plc_mut();
                    plc.show(ui, c, &results[c], plc_proj.as_ref());
                    plc.take_time_update()
                };
                if let Some(t) = updated {
                    self.play_time = t;
                    self.play_t = t;
                    self.last_pushed_plc = Some((c, t));
                    let times = results[c].time_cow();
                    self.frame = Self::frame_for_time(&times, t);
                }
            }
            RTab::Circuit | RTab::Motor | RTab::Mechanics | RTab::Thermal => self.schematic_tab(ui, results),
            RTab::Vehicle => self.vehicle_tab(ui, results),
            RTab::Sensors => {
                let c = self.anim_case.min(results.len() - 1);
                let ext_t = self.cursor_time(results);
                let pushed = ext_t.is_some_and(|t| {
                    self.last_pushed_sensor.is_none_or(|(pc, prev)| pc != c || (prev - t).abs() > 1e-12)
                });
                if let Some(t) = ext_t
                    && pushed
                {
                    self.sensor_mut().sync_anim_time(t);
                    self.last_pushed_sensor = Some((c, t));
                }
                let updated = {
                    let sv = self.sensor_mut();
                    sv.show(ui, results, c);
                    sv.take_time_update()
                };
                if let Some(t) = updated {
                    self.play_time = t;
                    self.play_t = t;
                    self.last_pushed_sensor = Some((c, t));
                    let times = results[c].time_cow();
                    self.frame = Self::frame_for_time(&times, t);
                }
            }
            RTab::Audio => {
                let c = self.anim_case.min(results.len() - 1);
                self.audio.show(ui, results, c);
            }
            RTab::Table => self.table(ui, results),
            RTab::Log => self.log(ui, results),
            RTab::DesignSpace => {
                let topopt_cases: Vec<(usize, String)> = results
                    .iter()
                    .enumerate()
                    .filter_map(|(i, r)| {
                        r.topopt.as_ref().map(|t| {
                            let label = if !r.case_name.trim().is_empty() {
                                r.case_name.clone()
                            } else if !t.problem_name.trim().is_empty() {
                                t.problem_name.clone()
                            } else {
                                format!("Case {}", i + 1)
                            };
                            (i, label)
                        })
                    })
                    .collect();
                let mut active_topopt = topopt_result;
                if topopt_cases.len() > 1 {
                    let eff_case = if results.get(self.anim_case).is_some_and(|r| r.topopt.is_some()) {
                        self.anim_case
                    } else {
                        topopt_cases[0].0
                    };
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Case:").small().strong().weak());
                        for (ci, label) in &topopt_cases {
                            let selected = eff_case == *ci;
                            if ui.selectable_label(selected, label).clicked() && !selected {
                                self.anim_case = *ci;
                                let study = results[*ci].topopt.as_ref();
                                self.opt_view.sync_topopt(study);
                                active_topopt = study;
                            }
                        }
                    });
                    ui.separator();
                }
                ds_action = self.opt_view.show(ui, opt_results, mc_results, active_topopt);
            }
        }
        // the render export dialog stays on screen (and its job is followed) whichever tab is open
        if std::mem::take(&mut self.export.render_req) {
            self.render_export.open();
        }
        if !results.is_empty() {
            let c = self.anim_case.min(results.len() - 1);
            let cfd_slices = if self.render_export.open && crate::app::cfd3d::has_data(&results[c]) {
                let cfg = match self.cfd3.as_deref() {
                    Some(cfd3) => cfd3.slice_export_cfg(),
                    None => {
                        let mut tmp = crate::app::cfd3d::Cfd3d::default();
                        tmp.prepare(c, &results[c]);
                        tmp.slice_export_cfg()
                    }
                };
                Some(cfg)
            } else {
                None
            };
            if self.render_export.show(ui.ctx(), results_arc, c, &self.view, self.frame, cfd_slices)
                == crate::app::render_export::Action::Fallback
            {
                if self.tab == RTab::Animation {
                    let n = results[c].frame_count();
                    self.export.start(n, self.frame, self.playing);
                } else {
                    self.export.status_note("open the Animation tab and use Export… for the screen-capture export");
                }
            }
            if self.struct_post.open && has_structural_post(results) {
                let mut open = self.struct_post.open;
                let anim_case = self.anim_case;
                let sp = &mut self.struct_post;
                crate::app::detach::native_window(
                    ui.ctx(),
                    "results_structural_post",
                    "Structural Post-Processing",
                    [780.0, 580.0],
                    &mut open,
                    |ui| Self::structural_post_window(sp, anim_case, ui, results),
                );
                self.struct_post.open = open;
            }
        }
        viewkit::clear_reset_views(ui.ctx());
        ds_action
    }
}

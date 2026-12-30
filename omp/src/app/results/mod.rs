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
//! nothing is plotted until chosen. Exports are in the ribbon's Export sheet. The log colors errors,
//! warnings, progress and section lines.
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
use crate::app::view3d::Field;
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
        self.sync_selection(results_arc);
        let results: &[CaseResult] = results_arc;
        self.running = running;
        if self.export_opt.len() != opt_results.len()
            || !self.export_opt.iter().zip(opt_results).all(|(a, b)| Arc::ptr_eq(a, b))
        {
            self.export_opt = opt_results.to_vec();
        }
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
                if viewkit::empty_state_cta(
                    ui,
                    views::PLOT,
                    "No results yet",
                    "Run the active study to inspect plots, 3D views, and tables.",
                    Some("Run study"),
                ) {
                    viewkit::request_run(ui.ctx());
                }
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
        let max_side_w = (ui.ctx().content_rect().width() * 0.45).max(320.0);
        if is_3d_studio {
            egui::Panel::left("res_3d_inspector")
                .default_size(crate::app::theme::W_INSPECTOR)
                .min_size(260.0)
                .max_size(max_side_w)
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
                .max_size(max_side_w)
                .resizable(true)
                .frame(
                    egui::Frame::new()
                        .fill(crate::app::theme::panel_fill(dark))
                        .inner_margin(egui::Margin::symmetric(8, 8)),
                )
                .show(ui, |ui| self.tree(ui, results, opt_results, mc_results, topopt_result));
        }

        // Per-viewer toolbar (viewer switching lives in the Results ribbon), built from what the viewer
        // supports ([`toolbar_tools`])
        if !is_3d_studio {
            let tools = toolbar_tools(self.tab);
            egui::Frame::new().inner_margin(egui::Margin::symmetric(10, 5)).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    let sp = ui.spacing_mut();
                    sp.item_spacing = egui::vec2(5.0, 3.0);
                    sp.button_padding = egui::vec2(6.0, 3.0);
                    if self.tab == RTab::DesignSpace {
                        if ui
                            .add(icons::selectable(self.ds_tree, ui::SLIDERS, "Sidebar"))
                            .on_hover_text(if self.ds_tree {
                                "Hide the design space summary sidebar"
                            } else {
                                "Show the design space summary sidebar"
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
                    if tools.fit && viewkit::fit_button(ui).clicked() {
                        self.fit_views(ui.ctx());
                    }
                    if self.tab == RTab::Plots && self.plot_mode == PlotMode::TimeSweep && kind == StudyKind::Transient {
                        viewkit::toggle_chip(
                            ui,
                            &mut self.fft,
                            "FFT",
                            "Single-sided amplitude spectrum of the selected channels",
                        );
                        let ee_tip = if self.fft {
                            "Time-domain RMS / THD read-outs are unavailable while FFT is enabled"
                        } else {
                            "Mean, RMS, peak-to-peak, ripple, fundamental frequency and THD of the selected channels over the last full periods of their dominant frequency"
                        };
                        ui.add_enabled_ui(!self.fft, |ui| {
                            viewkit::toggle_chip(ui, &mut self.ee_on, "RMS / THD", ee_tip).on_disabled_hover_text(ee_tip);
                        });
                    }
                    if tools.legend && !(self.tab == RTab::Plots && self.plot_mode == PlotMode::Contour2d) {
                        viewkit::legend_checkbox(ui);
                    }
                    self.viewer_layout_ui(ui, results);
                    if !results.is_empty()
                        && has_structural_post(results)
                        && ui
                            .add(icons::selectable(self.struct_post.open, ui::SLIDERS, "Structural post"))
                            .on_hover_text("Open detachable structural post-processing window (ASME Sec. VIII linearization, load combinations, MAC matrix)")
                            .clicked()
                    {
                        self.struct_post.open = !self.struct_post.open;
                    }
                });
            });
            ui.separator();
        }
        if let Some((ok, msg)) = self.io_status.clone() {
            ui.horizontal(|ui| {
                let sev = if ok { viewkit::Severity::Success } else { viewkit::Severity::Warn };
                viewkit::status_banner(ui, sev, &msg);
                if viewkit::row_action(ui, crate::app::icons::ui::CLOSE, "Dismiss").clicked() {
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
        if self.failed_case_notice(ui, results) {
            viewkit::clear_reset_views(ui.ctx());
            return None;
        }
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
            RTab::Chemistry => {
                let now = (kind == StudyKind::Transient).then(|| self.cursor_time(results)).flatten();
                Self::ensure_chem(&mut self.chem, results).show(ui, results, &self.case_on, now);
            }
            RTab::Fields => {
                let c = self.anim_case.min(results.len() - 1);
                self.fields.get_or_insert_with(Default::default).show(ui, results, c, &mut self.export);
            }
            RTab::Flow => self.flow_tab(ui, results),
            RTab::Engine => self.engine_tab(ui, results),
            RTab::Cfd => self.cfd_tab(ui, results),
            RTab::Nozzle => self.nozzle_tab(ui, results),
            RTab::PdeField => self.pde_tab(ui, results),
            RTab::Rf => self.rf_tab(ui, results),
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
                egui::Frame::new().inner_margin(egui::Margin::symmetric(10, 5)).show(ui, |ui| {
                    ds_action = self.opt_view.show(ui, opt_results, mc_results, active_topopt);
                });
            }
        }
        // the render export dialog stays on screen (and its job is followed) whichever tab is open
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
                    self.export.status_note("open the Animation tab to capture the screen instead");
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

    /// Emits the unified `"Layout ▾"` toolbar control matching the active results viewer.
    fn viewer_layout_ui(&self, ui: &mut egui::Ui, results: &[CaseResult]) {
        use crate::app::viewer_layout::{self, LayoutOpts, PanelSpec};

        if results.is_empty()
            || matches!(
                self.tab,
                RTab::Table | RTab::Log | RTab::DesignSpace | RTab::Animation | RTab::Modes
            )
            || (self.tab == RTab::Plots && self.plot_mode == PlotMode::Contour2d)
        {
            return;
        }

        let active_ci = self.anim_case.min(results.len() - 1);
        let r = &results[active_ci];
        let is_transient_wf = r.kind == StudyKind::Transient && r.sample_count() >= 64;
        let enabled_count = results
            .iter()
            .enumerate()
            .filter(|(ci, _)| self.case_on.get(*ci).copied().unwrap_or(true))
            .count();

        let (viewer_id, panels, opts): (&str, Vec<PanelSpec>, LayoutOpts) = match self.tab {
            RTab::Rf => {
                let mut ps = vec![
                    PanelSpec::new("smith", "Smith chart"),
                    PanelSpec::new("sparam", "S-parameters"),
                ];
                let has_polar = r.curves.iter().any(|c| {
                    c.x_unit.trim().eq_ignore_ascii_case("deg")
                        && matches!(c.unit.trim(), "dBi" | "dBsm" | "dB")
                        && c.x.len() >= 3
                        && c.x.len() == c.y.len()
                });
                if has_polar {
                    ps.push(PanelSpec::new("polar", "Polar pattern"));
                }
                ("rf", ps, LayoutOpts { allow_arrange: true, allow_columns: false, allow_height: true })
            }
            RTab::Thermal => {
                let is_cycle = ui
                    .ctx()
                    .data(|d| d.get_temp::<bool>(egui::Id::unique("omp_thermal_is_cycle")))
                    .unwrap_or(false);
                if is_cycle {
                    (
                        "thermal_cycle",
                        vec![PanelSpec::new("ph", "p–h diagram"), PanelSpec::new("ts", "T–s diagram")],
                        LayoutOpts::default(),
                    )
                } else {
                    (
                        "thermal",
                        vec![
                            PanelSpec::new("schematic", "Schematic"),
                            PanelSpec::new("breakdown", "Heat breakdown"),
                            PanelSpec::new("coolant", "Coolant profile"),
                            PanelSpec::new("plots", "Checked plots"),
                        ],
                        LayoutOpts::default(),
                    )
                }
            }
            RTab::Circuit => (
                "circuit",
                vec![
                    PanelSpec::new("schematic", "Schematic"),
                    PanelSpec::new("losses", "Device losses"),
                    PanelSpec::new("plots", "Waveforms / analysis"),
                ],
                LayoutOpts::default(),
            ),
            RTab::Motor => {
                let mut ps = vec![
                    PanelSpec::new("cross_section", "Cross-section"),
                    PanelSpec::new("torque_speed", "Torque–speed"),
                    PanelSpec::new("waveforms", "Waveforms"),
                    PanelSpec::new("power", "Power balance"),
                ];
                if is_transient_wf {
                    ps.push(PanelSpec::new("waterfall", "Spectral waterfall"));
                }
                ("motor", ps, LayoutOpts::default())
            }
            RTab::Mechanics => {
                let mut ps = vec![
                    PanelSpec::new("schematic", "Schematic"),
                    PanelSpec::new("plots", "Checked plots"),
                    PanelSpec::new("energy", "System energy"),
                ];
                if is_transient_wf {
                    ps.push(PanelSpec::new("waterfall", "Vibration waterfall"));
                }
                ("mechanics", ps, LayoutOpts::default())
            }
            RTab::Engine => {
                let mut ps = vec![
                    PanelSpec::new("schematic", "Schematic"),
                    PanelSpec::new("plots", "Engine plots"),
                    PanelSpec::new("checked", "Checked plots"),
                    PanelSpec::new("table", "Cycle table"),
                ];
                if is_transient_wf {
                    ps.push(PanelSpec::new("waterfall", "Order waterfall"));
                }
                ("engine", ps, LayoutOpts::default())
            }
            RTab::Flow => (
                "flow",
                vec![
                    PanelSpec::new("network", "Flow network"),
                    PanelSpec::new("wave", "Wave / profile"),
                    PanelSpec::new("plots", "Checked plots"),
                ],
                LayoutOpts::default(),
            ),
            RTab::Cfd => {
                let mut ps = vec![
                    PanelSpec::new("slice", "2D flow slice"),
                    PanelSpec::new("profile", "Line profile"),
                ];
                let has_bpf = r
                    .channels
                    .iter()
                    .any(|c| c.name.starts_with("SPL BPF") || c.name.starts_with("tonal OASPL"));
                if has_bpf {
                    ps.push(PanelSpec::new("bpf", "BPF harmonics"));
                }
                ps.push(PanelSpec::new("plots", "Checked plots"));
                ("cfd", ps, LayoutOpts { allow_arrange: true, allow_columns: false, allow_height: true })
            }
            RTab::Nozzle => (
                "nozzle",
                vec![PanelSpec::new("profiles", "Axial profiles")],
                LayoutOpts { allow_arrange: false, allow_columns: true, allow_height: true },
            ),
            RTab::PdeField => (
                "pde",
                vec![
                    PanelSpec::new("field", "2D PDE field"),
                    PanelSpec::new("slice", "Line slice"),
                    PanelSpec::new("history", "Probe / history"),
                ],
                LayoutOpts::default(),
            ),
            RTab::Magnetics => (
                "magnetics",
                vec![
                    PanelSpec::new("network", "Network / devices"),
                    PanelSpec::new("overview", "Overview"),
                    PanelSpec::new("traces", "Traces"),
                    PanelSpec::new("bh", "B–H / ψ–i"),
                    PanelSpec::new("profile", "Air-gap / profile"),
                    PanelSpec::new("table", "Quantities table"),
                ],
                LayoutOpts::default(),
            ),
            RTab::Chemistry => (
                "chemistry",
                vec![PanelSpec::new("charts", "Charts")],
                LayoutOpts { allow_arrange: false, allow_columns: true, allow_height: true },
            ),
            RTab::Plc => (
                "plc",
                vec![PanelSpec::new("diagram", "Ladder / SFC"), PanelSpec::new("tags", "Live tags")],
                LayoutOpts::default(),
            ),
            RTab::Timing => (
                "timing",
                vec![PanelSpec::new("signals", "Signal lanes"), PanelSpec::new("kpi", "Timing KPIs")],
                LayoutOpts { allow_arrange: false, allow_columns: false, allow_height: true },
            ),
            RTab::Vehicle => (
                "vehicle",
                vec![
                    PanelSpec::new("plan", "Vehicle plan"),
                    PanelSpec::new("telemetry", "Telemetry"),
                    PanelSpec::hidden_default("friction", "Friction circle"),
                ],
                LayoutOpts::default(),
            ),
            RTab::Sensors => (
                "sensors",
                vec![
                    PanelSpec::new("instruments", "Instruments"),
                    PanelSpec::new("cameras", "Cameras"),
                    PanelSpec::new("lidar", "LiDAR / Radar"),
                    PanelSpec::new("telemetry", "Telemetry"),
                ],
                LayoutOpts { allow_arrange: false, allow_columns: true, allow_height: true },
            ),
            RTab::Audio => (
                "audio",
                vec![
                    PanelSpec::new("waveform", "Waveform"),
                    PanelSpec::new("spectrogram", "Spectrogram / Waterfall"),
                    PanelSpec::new("third_oct", "1/3-octave"),
                    PanelSpec::new("narrowband", "Narrowband"),
                ],
                LayoutOpts::default(),
            ),
            RTab::Fields => (
                "fields",
                vec![
                    PanelSpec::new("profile", "Cross-section profile"),
                    PanelSpec::new("summary", "Extrema / histogram"),
                ],
                LayoutOpts::default(),
            ),
            RTab::Curves => (
                "curves",
                vec![PanelSpec::new("curves", "Curve charts")],
                LayoutOpts { allow_arrange: false, allow_columns: true, allow_height: true },
            ),
            RTab::Plots => {
                let r0 = results
                    .iter()
                    .enumerate()
                    .filter(|(ci, _)| self.case_on.get(*ci).copied().unwrap_or(true))
                    .map(|(_, rc)| rc)
                    .find(|rc| !rc.channels.is_empty())
                    .unwrap_or(r);
                let mut ps = vec![PanelSpec::new("charts", "Plots")];
                if r0.kind == StudyKind::Transient && r0.sample_count() >= 64 {
                    ps.push(PanelSpec::hidden_default("waterfall", "STFT waterfall"));
                }
                if self.ee_on {
                    ps.push(PanelSpec::new("ee_table", "RMS / THD table"));
                }
                ("plots", ps, LayoutOpts { allow_arrange: false, allow_columns: true, allow_height: true })
            }
            RTab::Spectra => {
                let has_campbell = results
                    .iter()
                    .enumerate()
                    .filter(|(ci, _)| self.case_on.get(*ci).copied().unwrap_or(true))
                    .flat_map(|(_, rc)| rc.curves.iter())
                    .any(|c| {
                        let comp = c.comp.to_ascii_lowercase();
                        let name = c.name.to_ascii_lowercase();
                        let x = c.x_name.to_ascii_lowercase();
                        comp.contains("nvh")
                            || comp.contains("campbell")
                            || name.contains("campbell")
                            || name.contains("order")
                            || name.contains("whine")
                            || (x.contains("rpm")
                                && (name.contains("hz") || name.contains("db") || name.contains("gmf")))
                    });
                let mut ps = Vec::new();
                if has_campbell {
                    ps.push(PanelSpec::new("campbell", "Campbell map"));
                }
                ps.push(PanelSpec::new("spectra", "Amplitude spectra"));
                if enabled_count >= 2 || is_transient_wf {
                    ps.push(PanelSpec::new("waterfall", "Waterfall"));
                }
                ("spectra", ps, LayoutOpts { allow_arrange: false, allow_columns: true, allow_height: true })
            }
            RTab::Table | RTab::Log | RTab::DesignSpace | RTab::Animation | RTab::Modes => return,
        };

        ui.separator();
        viewer_layout::layout_toolbar_button(ui, viewer_id, &panels, opts);
    }

    /// Fits every plot and viewport of the current viewer again (pan and zoom only: selections,
    /// checked quantities and settings stay).
    fn fit_views(&mut self, ctx: &egui::Context) {
        viewkit::request_reset_views(ctx);
        match self.tab {
            RTab::Plots if self.plot_mode == PlotMode::Contour2d => {
                self.contour.pan = [0.0, 0.0];
                self.contour.zoom = 1.0;
            }
            RTab::Plots | RTab::Spectra => self.reset_plots = true,
            RTab::DesignSpace => self.opt_view.reset_views(),
            RTab::Audio => self.audio.reset_plots = true,
            RTab::Curves => _ = self.curves.as_mut().map(|v| v.reset_views()),
            RTab::Chemistry => _ = self.chem.as_mut().map(|v| v.reset_views()),
            RTab::PdeField => _ = self.pde.as_mut().map(|v| v.reset_views()),
            RTab::Rf => _ = self.rf.as_mut().map(|v| v.reset_views()),
            RTab::Fields => _ = self.fields.as_mut().map(|v| v.reset_views()),
            RTab::Flow => _ = self.flow.as_mut().map(|v| v.reset_views()),
            RTab::Engine => _ = self.engine.as_mut().map(|v| v.reset_views()),
            RTab::Vehicle => _ = self.vehicle.as_mut().map(|v| v.reset_views()),
            RTab::Magnetics => _ = self.mag.as_mut().map(|v| v.reset_views()),
            RTab::Circuit => _ = self.circuit.as_mut().map(|v| v.reset_views()),
            RTab::Motor => _ = self.motor.as_mut().map(|v| v.reset_views()),
            RTab::Mechanics => _ = self.mechanics.as_mut().map(|v| v.reset_views()),
            RTab::Thermal => _ = self.thermal.as_mut().map(|v| v.reset_views()),
            RTab::Cfd => _ = self.cfd.as_mut().map(|v| v.reset_views()),
            RTab::Timing => _ = self.timing.as_mut().map(|v| v.reset_views()),
            RTab::Sensors => _ = self.sensor.as_mut().map(|v| v.reset_views()),
            // the nozzle plots follow the one-frame pulse
            _ => {}
        }
    }

    /// The solver error of a failed shown case in a viewer: a banner above partial data, or in
    /// place of the viewer (true) when the case has nothing for it. The viewers of
    /// `tabs.rs` handle the empty case themselves.
    fn failed_case_notice(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) -> bool {
        let own_guard = matches!(
            self.tab,
            RTab::Flow
                | RTab::Engine
                | RTab::Cfd
                | RTab::Nozzle
                | RTab::PdeField
                | RTab::Rf
                | RTab::Magnetics
                | RTab::Timing
                | RTab::Circuit
                | RTab::Motor
                | RTab::Mechanics
                | RTab::Thermal
                | RTab::Vehicle
        );
        if !own_guard && !matches!(self.tab, RTab::Fields | RTab::Plc | RTab::Sensors | RTab::Audio) {
            return false;
        }
        let Some(r) = results.get(self.anim_case.min(results.len().saturating_sub(1))) else { return false };
        let Some(error) = &r.error else { return false };
        if tab_available_full(self.tab, std::slice::from_ref(r), false) {
            ui.horizontal(|ui| {
                let first = error.lines().next().unwrap_or_default();
                viewkit::status_banner(ui, viewkit::Severity::Warn, &format!("This case failed: {first}"));
                if ui.small_button("Show log").clicked() {
                    viewkit::request_show_log(ui.ctx());
                }
            });
            return false;
        }
        if own_guard {
            return false;
        }
        self.no_viewer_data(ui, results, views::PLOT, "This case failed", "");
        true
    }

    /// Why the 3D filter `filter` of the ribbon has nothing to act on for the shown case.
    pub fn filter_support(&self, results: &[CaseResult], filter: &str) -> Result<(), &'static str> {
        let Some(r) = results.get(self.anim_case.min(results.len().saturating_sub(1))) else {
            return Err("No results yet");
        };
        let harmonic = self.harmonic_mode(r);
        let cfd = !harmonic && crate::app::cfd3d::has_data(r);
        let volume = cfd
            && r.cfd.as_ref().is_some_and(|c| {
                c.domains.iter().any(|d| !d.dim3 || d.frames.iter().any(|f| f.vol.is_some()))
            });
        let supported = match filter {
            "slices" | "particles" => cfd,
            "iso" | "streamlines" => volume,
            "vectors" => volume || !r.arrows.is_empty() || r.has_contacts(),
            "section" => !harmonic && omp::mag::viz::has_mag3d_frames(&r.mag_3d),
            "deform" => {
                harmonic || self.tab == RTab::Modes || r_fields(r).iter().any(|(f, _)| *f == Field::Displacement)
            }
            _ => true,
        };
        if supported {
            return Ok(());
        }
        Err(match filter {
            "slices" => "Slice planes need a CFD flow field",
            "particles" => "Particles need a CFD flow field",
            "iso" => "Iso-surfaces need a CFD volume field",
            "streamlines" => "Streamlines need a CFD volume field",
            "vectors" => "No force, contact or velocity vectors in this result",
            "section" => "The section cut needs 3D magnetic field results",
            _ => "No displacement to amplify in this result",
        })
    }

    /// The CSV part of the Export sheet: the channel table and the design candidates.
    pub fn export_csv_ui(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        if !results.is_empty() {
            ui.label(RichText::new("Results").strong());
            ui.radio_value(&mut self.csv_single_table, true, "Single table (quantities checked in Plots)")
                .on_hover_text("One table with a header row and numeric columns, for spreadsheets and pandas");
            ui.radio_value(&mut self.csv_single_table, false, "All sections")
                .on_hover_text("Channels, metrics, modes, curves and spectra, separated by # comment lines");
            ui.horizontal(|ui| {
                if ui.button("Save CSV…").clicked() {
                    self.export_csv(ui.ctx(), results);
                }
                if ui
                    .button("Copy table")
                    .on_hover_text("Copy the quantities checked in Plots as one CSV table")
                    .clicked()
                {
                    self.io_status = Some(match self.build_single_table_csv(ui.ctx(), results) {
                        Ok(csv) => {
                            ui.ctx().copy_text(csv);
                            (true, "Copied the checked quantities as CSV.".into())
                        }
                        Err(msg) => (false, msg),
                    });
                }
            });
        }
        for (i, opt) in self.export_opt.iter().enumerate() {
            ui.add_space(crate::app::theme::SP_SM);
            let title = if self.export_opt.len() > 1 {
                format!("Design candidates, case {}", opt.case + 1)
            } else {
                "Design candidates".to_string()
            };
            ui.label(RichText::new(title).strong());
            ui.horizontal(|ui| {
                for (label, pareto, name) in
                    [("Save all…", false, "all_candidates.csv"), ("Save Pareto set…", true, "pareto_candidates.csv")]
                {
                    let has = if pareto { !opt.pareto_indices.is_empty() } else { !opt.candidates.is_empty() };
                    if ui
                        .push_id((i, pareto), |ui| {
                            ui.add_enabled(has, egui::Button::new(label))
                                .on_disabled_hover_text("No candidates in this set")
                                .clicked()
                        })
                        .inner
                        && let Some(path) = viewkit::save_dialog("CSV", &["csv"], name)
                    {
                        let csv = crate::app::opt_view::build_candidates_csv(opt, pareto);
                        self.io_status = Some(match std::fs::write(&path, csv) {
                            Ok(()) => (true, format!("Saved CSV to {}", path.display())),
                            Err(e) => (false, format!("Failed to write CSV: {e}")),
                        });
                    }
                }
            });
        }
        if let Some((ok, msg)) = &self.io_status {
            let sev = if *ok { viewkit::Severity::Success } else { viewkit::Severity::Warn };
            viewkit::status_banner(ui, sev, msg);
        }
    }

    /// Renders Structural Post-Processing (ASME Sec. VIII Div. 2 stress linearization, multi-case
    /// load combinations, and Modal Assurance Criterion) directly inside an embedded workspace tab.
    pub fn show_structural_post_contents(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let anim_case = self.anim_case;
        let sp = &mut self.struct_post;
        viewkit::page_column(ui, |ui| {
            viewkit::page_header(ui, "Structural codes", "Stress linearization and code checks of the results.");
            Self::structural_post_window(sp, anim_case, ui, results);
        });
    }
}

/// The topology part of the Export sheet: geometry and field files of the candidate shown in
/// Results, returned as the action the app carries out.
pub fn export_topology_ui(
    ui: &mut egui::Ui,
    view: &ResultsView,
    study: Option<&omp::topopt::TopOptStudyResult>,
) -> Option<crate::app::opt_view::DesignSpaceAction> {
    let Some(study) = study else {
        ui.label("Run a topology optimization study to export its geometry.");
        return None;
    };
    view.opt_view.topopt.export_ui(ui, study).map(crate::app::opt_view::DesignSpaceAction::TopOpt)
}

/// What the toolbar of a viewer offers besides the export button.
struct ToolbarTools {
    fit: bool,
    legend: bool,
}

fn toolbar_tools(tab: RTab) -> ToolbarTools {
    let (fit, legend) = match tab {
        // tables and text, and the PLC diagrams, which have no pan or zoom
        RTab::Table | RTab::Log | RTab::Plc => (false, false),
        RTab::Timing => (true, false),
        RTab::Animation | RTab::Modes => (false, false),
        RTab::Plots
        | RTab::Spectra
        | RTab::Curves
        | RTab::Chemistry
        | RTab::Fields
        | RTab::Flow
        | RTab::Engine
        | RTab::Cfd
        | RTab::Nozzle
        | RTab::PdeField
        | RTab::Rf
        | RTab::Magnetics
        | RTab::Circuit
        | RTab::Motor
        | RTab::Mechanics
        | RTab::Thermal
        | RTab::Vehicle
        | RTab::Sensors
        | RTab::Audio
        | RTab::DesignSpace => (true, true),
    };
    ToolbarTools { fit, legend }
}

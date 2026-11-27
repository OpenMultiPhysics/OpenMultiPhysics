//! Results view (post-processing): channel tree, overlaid plots per unit (time domain or
//! FFT), 3D animation colored by displacement / stress / temperature / scalar field, mode
//! table with mode-shape animation, frequency spectra of additional analyses (WBM), flow view
//! of gas networks (tubes, vessels, cylinders on the model-map layout), engine view of the cylinders
//! (p–V diagram, indicators over the crank angle, table), audio clips of acoustic
//! results, schematic views of circuits, machines, mechanics and heat networks with coolant
//! loops, summary table and run log.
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
//! Plot interactions (all plots, see `viewkit::plot`): drag pans, secondary-button drag zooms to a box,
//! Ctrl + wheel / pinch zooms, scrolling across an axis (below / left of the plot) zooms only that axis and scrolling along it pans, dragging along an axis scales it (zero always stays in view), double click resets; the wheel never pans a plot. The axis label of
//! every plot is a chip showing the displayed unit: click it to pick another unit of the family (data,
//! hover read-out and the Plots-tab CSV follow; the choice is kept per unit for the session). The
//! right-click menu of a plot offers "Show legend" and "X unit" / "Y unit" as well; the toolbars of
//! the Plots, Spectra and Curves tabs have a "legend" check box. The Animation tab only exists for
//! results with 3D geometry and frames to play.

use super::view3d::{DrawOpts, Field, View3D};
use omp::model::StudyKind;
use omp::run::{CaseResult, Snapshot};
use eframe::egui::{self, Color32, RichText};
use super::icons::{self, ui, views};
use super::viewkit::{self, Hover, Orders, UnitSel};
use egui_plot::LineStyle;
use std::collections::{BTreeSet, HashMap};

/// Plot style of the Spectra tab.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SpecMode {
    Amplitude,
    Bode,
    Nyquist,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RTab {
    Plots,
    Animation,
    Modes,
    Spectra,
    Curves,
    Fields,
    Flow,
    Engine,
    Cfd,
    Circuit,
    Motor,
    Mechanics,
    Thermal,
    Vehicle,
    Audio,
    Table,
    Log,
}

pub struct ResultsView {
    pub selected: BTreeSet<(String, String)>,
    pub case_on: Vec<bool>,
    pub tab: RTab,
    /// set by the "reset views" button: the plots of the Plots tab return to their automatic bounds
    reset_plots: bool,
    pub frame: usize,
    pub playing: bool,
    pub speed: f32,
    play_t: f64,
    pub mode: usize,
    mode_phase: f64,
    pub anim_case: usize,
    pub view: View3D,
    pub filter: String,
    /// plot channels as amplitude spectra (FFT) instead of time histories
    pub fft: bool,
    /// force / moment vectors in the animation
    pub forces: ForceOpts,
    /// 3D field viewer
    pub fields: super::fields::FieldView,
    /// harmonic animation of frequency-domain results
    pub harm: super::harmonic::HarmonicView,
    /// gas network flow view
    pub flow: super::flow::FlowView,
    /// combustion engine cylinders: p–V diagram, indicators over the crank angle, table
    pub engine: super::engine_view::EngineView,
    /// flow fields of the CFD domains
    pub cfd: super::cfd_view::CfdView,
    /// CFD domains, their objects and flow planes in the Animation tab
    pub cfd3: super::cfd3d::Cfd3d,
    /// electrical schematic, electric machines and mechanical power-flow views
    pub circuit: super::circuit_view::CircuitView,
    pub motor: super::motor_view::MotorView,
    pub mechanics: super::mech_view::MechView,
    /// heat network and coolant loops on the model map
    pub thermal: super::thermal_view::ThermView,
    /// vehicles by subsystem: plan view, dashboard and quantities
    pub vehicle: super::vehicle_view::VehicleView,
    /// frame of the Animation tab with the deformable terrain accumulated up to it: ((case, frame, frames), snapshot)
    soil_snap: Option<((usize, usize, usize), Snapshot)>,
    /// deformable terrain accumulated up to the frame shown last (stepped forward frame by frame)
    soil_acc: omp::run::SoilAccum,
    /// temperature range of the shown run: ((frames address, frame count), range)
    t_range_cache: std::cell::Cell<Option<((usize, usize), (f32, f32))>>,
    /// largest force / moment / contact vectors of the shown run: (key of run and settings, maxima)
    arrow_max: std::cell::Cell<Option<(u64, (f64, f64, f64))>>,
    /// audio clips of acoustic results
    pub audio: super::audio::AudioView,
    /// spectra shown in the Spectra tab: (component, name)
    pub spec_sel: BTreeSet<(String, String)>,
    /// amplitude spectra, or Bode / Nyquist plots of amplitude + phase pairs
    pub spec_mode: SpecMode,
    /// reference of the transfer functions of the Bode / Nyquist plots: (component, base name)
    spec_ref: Option<(String, String)>,
    /// RMS / ripple / THD read-outs below the plots
    pub ee_on: bool,
    ee: viewkit::EeCache,
    /// x–y curves of chemistry studies (Curves tab)
    pub curves: super::curves::CurveView,
    /// live log of the run in progress: (case name, time-stamped line)
    pub live: Vec<(String, String)>,
    /// progress of the run in progress: (case name, fraction done)
    pub live_progress: Vec<(String, f32)>,
    /// a run is in progress: the results shown are partial (previews of the running cases)
    running: bool,
}

/// 2 = error, 1 = warning, 0 = plain, judged from a (time-stamped) log line.
pub fn log_kind(l: &str) -> u8 {
    let t = l.split_once("] ").map(|x| x.1).unwrap_or(l);
    if t.starts_with("error") || t.contains("failed") || t.starts_with("cancelled") {
        2
    } else if t.starts_with("warning") {
        1
    } else {
        0
    }
}

pub fn log_label(ui: &mut egui::Ui, l: &str) {
    match log_kind(l) {
        2 => ui.label(RichText::new(l).monospace().small().color(Color32::from_rgb(235, 100, 80))),
        1 => ui.label(RichText::new(l).monospace().small().color(Color32::from_rgb(230, 170, 70))),
        _ => ui.label(RichText::new(l).monospace().small()),
    };
}

/// Display options of the force / moment vectors drawn in the animation.
pub struct ForceOpts {
    /// joint / motor / spring reaction forces
    pub forces: bool,
    pub moments: bool,
    /// contact forces (at the contact points)
    pub contacts: bool,
    /// automatic scale (largest vector = a quarter of the model size) times `factor`
    pub auto: bool,
    pub factor: f32,
    /// manual scale [m per N or N·m]
    pub manual: f64,
    /// 0 = full vector, 1/2/3 = only the x / y / z component
    pub component: usize,
    /// arrows hidden by name
    pub hidden: BTreeSet<String>,
}

impl Default for ForceOpts {
    fn default() -> Self {
        ForceOpts { forces: true, moments: false, contacts: true, auto: true, factor: 1.0, manual: 1e-3, component: 0, hidden: BTreeSet::new() }
    }
}

impl Default for ResultsView {
    fn default() -> Self {
        ResultsView {
            selected: BTreeSet::new(),
            case_on: vec![],
            tab: RTab::Plots,
            reset_plots: false,
            frame: 0,
            playing: false,
            speed: 1.0,
            play_t: 0.0,
            mode: 0,
            mode_phase: 0.0,
            anim_case: 0,
            view: View3D::default(),
            filter: String::new(),
            fft: false,
            forces: ForceOpts::default(),
            fields: Default::default(),
            harm: Default::default(),
            flow: Default::default(),
            engine: Default::default(),
            cfd: Default::default(),
            cfd3: Default::default(),
            circuit: Default::default(),
            motor: Default::default(),
            mechanics: Default::default(),
            thermal: Default::default(),
            vehicle: Default::default(),
            soil_snap: None,
            soil_acc: Default::default(),
            t_range_cache: Default::default(),
            arrow_max: Default::default(),
            audio: Default::default(),
            spec_sel: BTreeSet::new(),
            spec_mode: SpecMode::Amplitude,
            spec_ref: None,
            ee_on: false,
            ee: Default::default(),
            curves: Default::default(),
            live: vec![],
            live_progress: vec![],
            running: false,
        }
    }
}

const FORCE_COL: Color32 = Color32::from_rgb(255, 120, 60);
const CONTACT_COL: Color32 = Color32::from_rgb(90, 220, 120);
const MOMENT_COL: Color32 = Color32::from_rgb(200, 120, 255);

const PAL: [Color32; 8] = [
    Color32::from_rgb(86, 156, 236),
    Color32::from_rgb(236, 128, 72),
    Color32::from_rgb(110, 200, 110),
    Color32::from_rgb(214, 100, 200),
    Color32::from_rgb(230, 200, 70),
    Color32::from_rgb(80, 200, 200),
    Color32::from_rgb(210, 80, 90),
    Color32::from_rgb(160, 160, 240),
];

/// Search match: every word of `filter` (case-insensitive) occurs in one of `parts`.
fn matches_filter(filter: &str, parts: &[&str]) -> bool {
    let f = filter.to_lowercase();
    f.split_whitespace().all(|w| parts.iter().any(|p| p.to_lowercase().contains(w)))
}

impl ResultsView {
    /// The first partial results of a run in progress arrived: choose what is shown.
    pub fn live_begin(&mut self, results: &[CaseResult]) {
        self.reset(results);
        self.playing = false;
    }

    /// Partial results grew. The first spectra of a frequency response select themselves and open the
    /// Spectra tab (they do not exist when the run starts).
    pub fn live_update(&mut self, results: &[CaseResult]) {
        if self.case_on.len() != results.len() {
            self.case_on.resize(results.len(), true);
        }
        let Some(r) = results.first() else { return };
        if r.kind == StudyKind::Frequency && self.spec_sel.is_empty() && results.iter().any(|r| !r.spectra.is_empty()) {
            self.pick_spectra(results);
            self.spec_mode = if !freq_groups(r).is_empty() { SpecMode::Bode } else { SpecMode::Amplitude };
            self.tab = RTab::Spectra;
        }
        self.harm.freq = self.harm.freq.min(r.harmonics.len().saturating_sub(1));
    }

    /// Spectra shown in the Spectra tab: the ones still there, otherwise the spectra of the selected
    /// channels and the acoustic results.
    fn pick_spectra(&mut self, results: &[CaseResult]) {
        self.spec_sel.retain(|(c, n)| results.iter().any(|r| r.spectra.iter().any(|s| &s.comp == c && &s.name == n)));
        if self.spec_sel.is_empty() {
            let all: Vec<&omp::wbm_link::Spectrum> = results.iter().flat_map(|r| r.spectra.iter()).collect();
            let mut pick: Vec<(String, String)> = vec![];
            for s in &all {
                let key = (s.comp.clone(), s.name.clone());
                if s.name.ends_with(" phase") || pick.contains(&key) {
                    continue;
                }
                if s.unit == "dB" || self.selected.iter().any(|(c, n)| c == &s.comp && s.name == format!("{n} amplitude")) {
                    pick.push(key);
                }
            }
            if pick.is_empty() {
                pick = all.iter().filter(|s| !s.name.ends_with(" phase")).map(|s| (s.comp.clone(), s.name.clone())).take(4).collect();
            }
            pick.truncate(8);
            self.spec_sel.extend(pick);
        }
    }

    /// Called when a new set of results arrives.
    pub fn reset(&mut self, results: &[CaseResult]) {
        self.case_on = vec![true; results.len()];
        self.frame = results.first().filter(|r| r.kind == StudyKind::Static).map(|r| r.time.len().saturating_sub(1)).unwrap_or(0);
        self.ee.clear();
        self.spec_ref = None;
        self.play_t = 0.0;
        self.mode = 0;
        self.anim_case = 0;
        self.view.fitted = false;
        self.flow.fitted = false;
        let Some(r) = results.first() else { return };
        self.flow.reset_sel(r);
        self.engine.reset(r);
        self.selected.retain(|(c, n)| r.channels.iter().any(|ch| &ch.comp == c && &ch.name == n));

        if self.selected.is_empty() {
            // default selection: the most telling channel of each of the first components that has one.
            // Preference order of the channel names, over every physics of the library: motion, then
            // temperature, electrical, fluid and thermodynamic quantities, then loads.
            const PREFERRED: &[&str] = &[
                "speed (rpm)", "speed |v|", "speed", "displacement z", "displacement |u|", "angle", "length", "position z",
                "temperature max", "junction temperature", "winding temperature", "temperature", "voltage", "current",
                "pressure", "mass flow", "heat flow", "COP", "thrust", "drag", "lift", "force", "torque",
            ];
            let mut comps: Vec<&str> = vec![];
            for ch in &r.channels {
                if !comps.contains(&ch.comp.as_str()) {
                    comps.push(&ch.comp);
                }
            }
            let mut picks = 0;
            for c in comps.iter() {
                if picks >= 4 {
                    break;
                }
                // a channel that stays constant over the run (a fixed joint, a body at rest) tells nothing: the
                // next preferred channel of the component is taken, and a component with only such channels is skipped
                let moves = |ch: &omp::run::ChannelMeta| -> bool {
                    let Some(k) = r.channels.iter().position(|x| x.comp == ch.comp && x.name == ch.name) else { return true };
                    let d = &r.data[k];
                    let (lo, hi) = d.iter().filter(|v| v.is_finite()).fold((f64::INFINITY, f64::NEG_INFINITY), |a, v| (a.0.min(*v), a.1.max(*v)));
                    !(lo.is_finite() && hi - lo <= 1e-9 * (1.0 + lo.abs().max(hi.abs())))
                };
                let own: Vec<&omp::run::ChannelMeta> = r.channels.iter().filter(|ch| &ch.comp == c && !ch.name.starts_with("contact ")).collect();
                if let Some(ch) = PREFERRED.iter().find_map(|k| own.iter().find(|ch| ch.name.contains(k) && moves(ch))) {
                    self.selected.insert((ch.comp.clone(), ch.name.clone()));
                    picks += 1;
                }
            }
            if self.selected.is_empty()
                && let Some(ch) = r.channels.first() {
                    self.selected.insert((ch.comp.clone(), ch.name.clone()));
                }
        }
        self.pick_spectra(results);
        self.harm.freq = self.harm.freq.min(r.harmonics.len().saturating_sub(1));
        let hf = super::harmonic::fields(r);
        if !hf.iter().any(|x| x.0 == self.harm.field) {
            self.harm.field = hf.first().map(|x| x.0).unwrap_or(super::harmonic::HField::None);
        }
        // follow the model when it travels far (vehicles)
        if let (Some(a), Some(b)) = (r.frames.first(), r.frames.last()) {
            let (l0, h0) = super::view3d::bbox(&r.visuals, a);
            let (l1, h1) = super::view3d::bbox(&r.visuals, b);
            let d = (0..3).map(|k| ((l1[k] + h1[k]) - (l0[k] + h0[k])).powi(2) * 0.25).sum::<f64>().sqrt();
            self.view.follow = d > 2.0 * r.size;
            self.view.track = None;
        }
        let avail: Vec<Field> = r_fields(r).into_iter().map(|x| x.0).collect();
        self.view.field = [Field::Scalar, Field::Temperature, Field::Displacement].into_iter().find(|f| avail.contains(f)).unwrap_or(Field::None);
        self.playing = r.kind == StudyKind::Modal;
        // schematic views of results without 3D geometry, in the order of preference
        let schematic = |r: &CaseResult| -> Option<RTab> {
            if r.flow.is_some() && !r.flow_frames.is_empty() {
                Some(RTab::Flow)
            } else if super::thermal_view::has_loop(r) {
                Some(RTab::Thermal)
            } else if super::circuit_view::has_data(r) {
                Some(RTab::Circuit)
            } else if super::mech_view::has_data(r) {
                Some(RTab::Mechanics)
            } else if super::thermal_view::has_data(r) {
                Some(RTab::Thermal)
            } else {
                None
            }
        };
        self.tab = match r.kind {
            StudyKind::Modal => {
                if r.visuals.is_empty() && super::mech_view::has_data(r) { RTab::Mechanics } else { RTab::Modes }
            }
            StudyKind::Frequency => {
                if super::circuit_view::has_data(r) {
                    RTab::Circuit
                } else if r.spectra.is_empty() && r.visuals.is_empty() {
                    schematic(r).unwrap_or(RTab::Spectra)
                } else {
                    RTab::Spectra
                }
            }
            StudyKind::Static => {
                if r.visuals.is_empty() { schematic(r).unwrap_or(RTab::Table) } else { RTab::Table }
            }
            StudyKind::Transient => {
                if super::cfd_view::has_data(r) {
                    RTab::Cfd
                } else if super::motor_view::has_data(r) {
                    RTab::Motor
                } else if r.visuals.is_empty() {
                    if super::engine_view::has_data(r) {
                        RTab::Engine
                    } else if r.flow.is_some() && !r.flow_frames.is_empty() {
                        RTab::Flow
                    } else if super::thermal_view::has_loop(r) {
                        RTab::Thermal
                    } else if super::circuit_view::has_data(r) {
                        RTab::Circuit
                    } else if super::mech_view::has_data(r) {
                        RTab::Mechanics
                    } else if super::thermal_view::has_data(r) {
                        RTab::Thermal
                    } else {
                        RTab::Plots
                    }
                } else if self.tab == RTab::Flow && r.flow.is_none() {
                    RTab::Animation
                } else {
                    self.tab
                }
            }
        };
        // views of the schematic data need it
        if (self.tab == RTab::Circuit && !super::circuit_view::has_data(r)) || (self.tab == RTab::Motor && !super::motor_view::has_data(r)) || (self.tab == RTab::Mechanics && !super::mech_view::has_data(r)) || (self.tab == RTab::Thermal && !super::thermal_view::has_data(r)) {
            self.tab = if r.visuals.is_empty() { RTab::Plots } else { RTab::Animation };
        }
        self.circuit.refit();
        self.motor.refit();
        self.mechanics.refit();
        self.thermal.refit();
        self.vehicle.refit();
        self.soil_snap = None;
        self.soil_acc = Default::default();
        self.t_range_cache.set(None);
        self.arrow_max.set(None);
        if self.tab == RTab::Modes && r.kind != StudyKind::Modal {
            self.tab = RTab::Plots;
        }
        if !r.spectra.is_empty() && (r.channels.is_empty() || r.visuals.is_empty()) && !matches!(self.tab, RTab::Flow | RTab::Circuit | RTab::Mechanics | RTab::Thermal) {
            self.tab = RTab::Spectra;
        }
        // Bode plots for amplitude / phase pairs of a frequency study
        self.spec_mode = if r.kind == StudyKind::Frequency && !freq_groups(r).is_empty() { SpecMode::Bode } else { SpecMode::Amplitude };
        self.curves.reset(results);
        if super::curves::has_curves(results) && r.channels.is_empty() && self.tab != RTab::Flow {
            self.tab = RTab::Curves;
        }
        self.fields.view.fitted = false;
        if !tab_available(self.tab, results) {
            self.tab = fallback_tab(results);
        }
    }

    pub fn show(&mut self, ui: &mut egui::Ui, results: &[CaseResult], running: bool) {
        self.running = running;
        if running && results.is_empty() {
            self.live_view(ui);
            return;
        }
        if results.is_empty() {
            ui.centered_and_justified(|ui| {
                ui.add(egui::Button::new((RichText::new("No results yet — press").size(18.0).weak(), icons::atom_sized(ui::PLAY, 18.0), RichText::new("Run.").size(18.0).weak())).frame(false).sense(egui::Sense::hover()));
            });
            return;
        }
        if self.case_on.len() != results.len() {
            self.case_on = vec![true; results.len()];
        }
        let kind = results[0].kind;
        if !tab_available(self.tab, results) {
            self.tab = fallback_tab(results);
        }
        if running {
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
        egui::Panel::left("res_tree").default_size(290.0).resizable(true).show(ui, |ui| self.tree(ui, results));
        ui.horizontal(|ui| {
            for (t, icon, name) in [
                (RTab::Plots, views::PLOT, "Plots"),
                (RTab::Animation, views::ANIMATION, "Animation"),
                (RTab::Vehicle, views::VEHICLE, "Vehicle"),
                (RTab::Flow, views::FLOW, "Flow"),
                (RTab::Engine, views::ENGINE, "Engine"),
                (RTab::Cfd, views::FIELD, "CFD"),
                (RTab::Circuit, views::BOLT, "Circuit"),
                (RTab::Motor, views::MOTOR, "Motor"),
                (RTab::Mechanics, views::MECHANICS, "Mechanics"),
                (RTab::Thermal, views::THERMOMETER, "Thermal"),
                (RTab::Modes, views::MODES, "Modes"),
                (RTab::Spectra, views::SPECTRUM, "Spectra"),
                (RTab::Curves, views::CURVES, "Curves"),
                (RTab::Fields, views::FIELD, "Fields"),
                (RTab::Audio, views::SPEAKER, "Audio"),
                (RTab::Table, views::TABLE, "Summary"),
                (RTab::Log, views::LOG, "Log"),
            ] {
                if !tab_available(t, results) {
                    continue;
                }
                if ui.add(icons::selectable(self.tab == t, icon, name)).clicked() {
                    self.tab = t;
                }
            }
            ui.separator();
            if self.tab == RTab::Plots && ui.button("Reset views").on_hover_text("Fit every plot back to its data (undo panning and zooming)").clicked() {
                self.reset_plots = true;
            }
            if self.tab == RTab::Plots && kind == StudyKind::Transient {
                ui.checkbox(&mut self.fft, "FFT").on_hover_text("Single-sided amplitude spectrum of the selected channels");
                ui.checkbox(&mut self.ee_on, "RMS / THD").on_hover_text("Mean, RMS, peak-to-peak, ripple, fundamental frequency and THD of the selected channels over the last full periods of their dominant frequency");
            }
            if matches!(self.tab, RTab::Plots | RTab::Spectra | RTab::Curves | RTab::Flow | RTab::Engine | RTab::Circuit | RTab::Motor | RTab::Mechanics | RTab::Thermal | RTab::Vehicle) {
                viewkit::legend_checkbox(ui);
            }
            if ui.button("Export CSV…").on_hover_text("Selected channels of every case, in the units shown in the plots").clicked() {
                self.export_csv(ui.ctx(), results);
            }
        });
        ui.separator();
        let fft_view = (self.tab == RTab::Plots && self.fft && kind == StudyKind::Transient) || (self.tab == RTab::Spectra && self.spec_mode == SpecMode::Amplitude) || self.tab == RTab::Audio;
        if fft_view {
            let detected = if self.tab == RTab::Plots {
                self.selected.first().and_then(|(c, n)| results.iter().find_map(|r| r.channels.iter().position(|ch| &ch.comp == c && &ch.name == n).and_then(|k| viewkit::fundamental(&r.time, &r.data[k]))))
            } else {
                None
            };
            ui.horizontal_wrapped(|ui| {
                viewkit::orders_controls(ui, detected);
            });
            ui.separator();
        }
        match self.tab {
            RTab::Plots => self.plots(ui, results),
            RTab::Animation => self.animation(ui, results),
            RTab::Modes => self.modes(ui, results),
            RTab::Spectra => self.spectra(ui, results),
            RTab::Curves => self.curves.show(ui, results, &self.case_on),
            RTab::Fields => {
                let c = self.anim_case.min(results.len() - 1);
                self.fields.show(ui, results, c);
            }
            RTab::Flow => self.flow_tab(ui, results),
            RTab::Engine => self.engine_tab(ui, results),
            RTab::Cfd => self.cfd_tab(ui, results),
            RTab::Circuit | RTab::Motor | RTab::Mechanics | RTab::Thermal => self.schematic_tab(ui, results),
            RTab::Vehicle => self.vehicle_tab(ui, results),
            RTab::Audio => {
                let c = self.anim_case.min(results.len() - 1);
                self.audio.show(ui, results, c);
            }
            RTab::Table => self.table(ui, results),
            RTab::Log => self.log(ui, results),
        }
    }

    fn tree(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        ui.label(RichText::new("Cases").strong());
        let pick_3d = results.len() > 1 && matches!(self.tab, RTab::Animation | RTab::Modes | RTab::Fields | RTab::Flow | RTab::Engine | RTab::Cfd | RTab::Circuit | RTab::Motor | RTab::Mechanics | RTab::Thermal | RTab::Vehicle | RTab::Audio);
        for (i, r) in results.iter().enumerate() {
            ui.horizontal(|ui| {
                if pick_3d && ui.radio(self.anim_case == i, "").on_hover_text("Case shown in the 3D view").clicked() {
                    self.anim_case = i;
                    self.view.fitted = false;
                    self.fields.view.fitted = false;
                    self.flow.fitted = false;
                    self.flow.reset_sel(r);
                    self.engine.reset(r);
                    self.circuit.refit();
                    self.motor.refit();
                    self.mechanics.refit();
                    self.thermal.refit();
                }
                ui.checkbox(&mut self.case_on[i], &r.case_name);
                if let Some(e) = &r.error {
                    icons::show(ui, ui::WARNING, 14.0, Color32::from_rgb(230, 90, 70)).on_hover_text(e);
                } else {
                    ui.label(RichText::new(format!("{:.2} s", r.wall_time)).small().weak());
                }
            });
        }
        ui.separator();
        // the selector follows the open view
        match self.tab {
            RTab::Spectra => self.spec_tree(ui, results),
            RTab::Curves => self.curves.tree(ui, results),
            RTab::Fields => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("fields_tree").show(ui, |ui| self.fields.tree(ui, results, c));
            }
            RTab::Animation => {
                egui::ScrollArea::vertical().id_salt("anim_tree").show(ui, |ui| self.anim_tree(ui, results));
            }
            RTab::Flow => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("flow_tree").show(ui, |ui| self.flow.tree(ui, &results[c]));
            }
            RTab::Engine => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("engine_tree").show(ui, |ui| self.engine.tree(ui, &results[c]));
            }
            RTab::Cfd => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("cfd_tree").show(ui, |ui| self.cfd.tree(ui, &results[c]));
            }
            RTab::Circuit => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("circuit_tree").show(ui, |ui| self.circuit.tree(ui, &results[c]));
            }
            RTab::Motor => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("motor_tree").show(ui, |ui| self.motor.tree(ui, &results[c]));
            }
            RTab::Mechanics => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("mech_tree").show(ui, |ui| self.mechanics.tree(ui, &results[c]));
            }
            RTab::Thermal => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("therm_tree").show(ui, |ui| self.thermal.tree(ui, &results[c]));
            }
            RTab::Vehicle => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("veh_tree").show(ui, |ui| self.vehicle.tree(ui, c, &results[c]));
            }
            RTab::Audio => {
                let c = self.anim_case.min(results.len() - 1);
                self.audio.tree(ui, results, c);
            }
            RTab::Modes => {
                egui::ScrollArea::vertical().id_salt("anim_tree").show(ui, |ui| {
                    egui::CollapsingHeader::new(RichText::new("Modes").strong()).id_salt("mode_list").default_open(true).show(ui, |ui| self.mode_tree(ui, results));
                    ui.separator();
                    self.anim_tree(ui, results);
                });
            }
            _ => self.channel_tree(ui, results),
        }
    }

    fn channel_tree(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Channels").strong());
            if ui.small_button("clear").clicked() {
                self.selected.clear();
            }
        });
        ui.add(egui::TextEdit::singleline(&mut self.filter).hint_text("filter…"));
        let r = &results[0];
        let mut comps: Vec<&str> = vec![];
        for ch in &r.channels {
            if !comps.contains(&ch.comp.as_str()) {
                comps.push(&ch.comp);
            }
        }
        let f = self.filter.clone();
        egui::ScrollArea::vertical().show(ui, |ui| {
            for c in comps {
                let chans: Vec<_> = r.channels.iter().filter(|ch| ch.comp == c && matches_filter(&f, &[&ch.comp, &ch.name, &ch.unit])).collect();
                if chans.is_empty() {
                    continue;
                }
                let nsel = chans.iter().filter(|ch| self.selected.contains(&(ch.comp.clone(), ch.name.clone()))).count();
                let title = if nsel > 0 { format!("{c}  ({nsel})") } else { c.to_string() };
                egui::CollapsingHeader::new(title).id_salt(format!("tree_{c}")).default_open(nsel > 0 || !f.is_empty()).show(ui, |ui| {
                    for ch in chans {
                        let key = (ch.comp.clone(), ch.name.clone());
                        let mut on = self.selected.contains(&key);
                        if ui.checkbox(&mut on, format!("{} [{}]", ch.name, ch.unit)).changed() {
                            if on {
                                self.selected.insert(key);
                            } else {
                                self.selected.remove(&key);
                            }
                        }
                    }
                });
            }
        });
    }

    /// Spectra of all cases grouped by component, with check boxes choosing the plotted ones.
    fn spec_tree(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let mut all: Vec<(&str, &str, &str)> = vec![];
        for s in results.iter().flat_map(|r| r.spectra.iter()) {
            if !all.iter().any(|a| a.0 == s.comp && a.1 == s.name) {
                all.push((&s.comp, &s.name, &s.unit));
            }
        }
        let f = self.filter.to_lowercase();
        let hit = |a: &(&str, &str, &str)| f.is_empty() || a.0.to_lowercase().contains(&f) || a.1.to_lowercase().contains(&f);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Spectra").strong());
            if ui.small_button("all").on_hover_text("Select every spectrum matching the filter").clicked() {
                self.spec_sel.extend(all.iter().filter(|a| hit(a)).map(|a| (a.0.to_string(), a.1.to_string())));
            }
            if ui.small_button("clear").clicked() {
                self.spec_sel.clear();
            }
        });
        ui.add(egui::TextEdit::singleline(&mut self.filter).hint_text("filter…"));
        let mut comps: Vec<&str> = vec![];
        for a in &all {
            if !comps.contains(&a.0) {
                comps.push(a.0);
            }
        }
        egui::ScrollArea::vertical().id_salt("spec_tree").show(ui, |ui| {
            for c in comps {
                let items: Vec<_> = all.iter().filter(|a| a.0 == c && hit(a)).collect();
                if items.is_empty() {
                    continue;
                }
                let nsel = items.iter().filter(|a| self.spec_sel.contains(&(a.0.to_string(), a.1.to_string()))).count();
                let title = if nsel > 0 { format!("{c}  ({nsel})") } else { c.to_string() };
                egui::CollapsingHeader::new(title).id_salt(format!("spec_{c}")).default_open(nsel > 0 || !f.is_empty()).show(ui, |ui| {
                    for a in items {
                        let key = (a.0.to_string(), a.1.to_string());
                        let mut on = self.spec_sel.contains(&key);
                        if ui.checkbox(&mut on, format!("{} [{}]", a.1, a.2)).changed() {
                            if on {
                                self.spec_sel.insert(key);
                            } else {
                                self.spec_sel.remove(&key);
                            }
                        }
                    }
                });
            }
        });
    }

    /// True when the Animation tab shows the harmonic response of a frequency-domain study.
    fn harmonic_mode(&self, r: &CaseResult) -> bool {
        self.tab == RTab::Animation && r.kind == StudyKind::Frequency && !r.harmonics.is_empty() && !r.visuals.is_empty()
    }

    /// Animation / mode-shape settings: color quantity (and for harmonic results the component,
    /// quantity and frequency) and the force vectors.
    fn anim_tree(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        use super::harmonic::{self, HField};
        let r = &results[self.anim_case.min(results.len() - 1)];
        // only the quantities this result has data for
        let avail = r_fields(r);
        if self.view.field != Field::None && !avail.iter().any(|(f, _)| *f == self.view.field) {
            self.view.field = avail.first().map(|x| x.0).unwrap_or(Field::None);
        }
        ui.label(RichText::new("Color by").strong());
        if self.harmonic_mode(r) {
            let h = &mut self.harm;
            for (f, n) in harmonic::fields(r) {
                ui.radio_value(&mut h.field, f, n);
            }
            ui.radio_value(&mut h.field, HField::None, "none");
            if h.field == HField::Displacement {
                ui.separator();
                ui.label(RichText::new("Component").strong());
                ui.horizontal(|ui| {
                    for (i, n) in harmonic::COMPONENTS.iter().enumerate() {
                        ui.radio_value(&mut h.comp, i, *n);
                    }
                });
            }
            if h.field != HField::None {
                ui.separator();
                ui.label(RichText::new("Quantity").strong());
                let u = harmonic::unit(h.field, r);
                let before = h.quantity;
                for q in harmonic::QUANTITIES {
                    ui.radio_value(&mut h.quantity, q, q.name(&u));
                }
                if before != h.quantity && h.auto_cmap {
                    self.view.cmap = Some(h.quantity.default_cmap());
                }
            }
            ui.separator();
            egui::CollapsingHeader::new(RichText::new(format!("Frequencies ({})", r.harmonics.len())).strong()).id_salt("harm_freqs").default_open(true).show(ui, |ui| {
                egui::ScrollArea::vertical().id_salt("harm_freq_list").max_height(260.0).show(ui, |ui| {
                    for (k, hk) in r.harmonics.iter().enumerate() {
                        ui.selectable_value(&mut self.harm.freq, k, format!("{} Hz", omp::model::fmt_num(hk.freq)));
                    }
                });
            });
        } else {
            for (f, n) in &avail {
                ui.radio_value(&mut self.view.field, *f, n);
            }
            ui.radio_value(&mut self.view.field, Field::None, "none");
        }
        ui.separator();
        ui.label(RichText::new("Display").strong());
        ui.horizontal(|ui| {
            ui.label("Colormap");
            let cur = self.view.cmap.map(|c| c.name()).unwrap_or("Default");
            egui::ComboBox::from_id_salt("anim_cmap").selected_text(cur).width(110.0).show_ui(ui, |ui| {
                if ui.selectable_label(self.view.cmap.is_none(), "Default").clicked() {
                    self.view.cmap = None;
                    self.harm.auto_cmap = false;
                }
                for c in wbm::render::Colormap::ALL {
                    if ui.selectable_label(self.view.cmap == Some(c), c.name()).clicked() {
                        self.view.cmap = Some(c);
                        self.harm.auto_cmap = false;
                    }
                }
            });
        });
        if self.harmonic_mode(r) {
            let h = &mut self.harm;
            ui.checkbox(&mut h.auto_range, "auto range").on_hover_text("Color range from this frequency's values (fixed over the cycle while animating)");
            if !h.auto_range {
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut h.range.0).speed(0.01).prefix("min "));
                    ui.add(egui::DragValue::new(&mut h.range.1).speed(0.01).prefix("max "));
                });
            }
            ui.checkbox(&mut h.auto_scale, "auto deformation").on_hover_text("The largest displacement amplitude at this frequency is drawn as 8 % of the model size × the factor");
            if h.auto_scale {
                ui.add(egui::Slider::new(&mut h.factor, 0.0..=10.0).text("× factor"));
            } else {
                ui.add(egui::DragValue::new(&mut h.manual).speed(0.1).range(0.0..=1e9).prefix("deformation × ").max_decimals(4)).on_hover_text("Factor on the true displacement amplitude (1 = true scale)");
            }
        }
        ui.checkbox(&mut self.view.show_names, "labels");
        ui.checkbox(&mut self.view.show_ground, "ground").on_hover_text("Show floors and vehicle terrains (deformable soil included)");
        ui.checkbox(&mut self.view.show_axes, "joint axes").on_hover_text("Show each joint's axis direction");
        if !self.harmonic_mode(r) {
            self.cfd3.tree(ui, r);
        }
        if !r.arrows.is_empty() || r.frames.iter().any(|f| !f.contacts.is_empty()) {
            ui.separator();
            let f = &mut self.forces;
            ui.label(RichText::new("Vectors").strong());
            ui.checkbox(&mut f.forces, (icons::atom_colored(views::VECTOR, 14.0, FORCE_COL), RichText::new("forces").color(FORCE_COL))).on_hover_text("Joint, motor and spring reaction forces as arrows");
            ui.checkbox(&mut f.moments, (icons::atom_colored(views::MOMENT, 14.0, MOMENT_COL), RichText::new("moments").color(MOMENT_COL))).on_hover_text("Joint reaction moments as double-headed arrows");
            ui.checkbox(&mut f.contacts, (icons::atom_colored(views::DOT, 14.0, CONTACT_COL), RichText::new("contacts").color(CONTACT_COL))).on_hover_text("Contact forces as arrows at the contact points (the strongest ones of each frame), scaled on their own");
            ui.horizontal(|ui| {
                ui.label("Show");
                for (i, n) in ["vector", "x", "y", "z"].iter().enumerate() {
                    ui.selectable_value(&mut f.component, i, *n);
                }
            });
            ui.checkbox(&mut f.auto, "automatic scale").on_hover_text("The largest vector over the whole animation is drawn a quarter of the model size long (reaction forces, moments and contact forces are scaled separately)");
            if f.auto {
                ui.add(egui::Slider::new(&mut f.factor, 0.05..=20.0).logarithmic(true).text("× scale"));
            } else {
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut f.manual).speed(1e-5).range(1e-12..=1e6).max_decimals(8));
                    ui.label("m per N (N·m)");
                });
            }
            egui::CollapsingHeader::new(format!("individual vectors ({})", r.arrows.len())).id_salt("vec_list").show(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui.small_button("all").clicked() {
                        f.hidden.clear();
                    }
                    if ui.small_button("none").clicked() {
                        f.hidden.extend(r.arrows.iter().map(|a| a.name.clone()));
                    }
                });
                for a in &r.arrows {
                    let mut on = !f.hidden.contains(&a.name);
                    if ui.checkbox(&mut on, &a.name).changed() {
                        if on {
                            f.hidden.remove(&a.name);
                        } else {
                            f.hidden.insert(a.name.clone());
                        }
                    }
                }
            });
        }
    }

    fn cursor_time(&self, results: &[CaseResult]) -> Option<f64> {
        results.get(self.anim_case).and_then(|r| r.time.get(self.frame)).copied()
    }

    fn plots(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        if self.selected.is_empty() {
            ui.label(RichText::new("Select channels in the tree on the left.").weak());
            return;
        }
        let r0 = &results[0];
        let mut units: Vec<String> = vec![];
        for (c, n) in &self.selected {
            if let Some(ch) = r0.channels.iter().find(|ch| &ch.comp == c && &ch.name == n)
                && !units.contains(&ch.unit) {
                    units.push(ch.unit.clone());
                }
        }
        let h = ((ui.available_height() - 8.0 * units.len() as f32) / units.len().max(1) as f32).max(140.0);
        let reset = std::mem::take(&mut self.reset_plots);
        let ncases = results.iter().enumerate().filter(|(i, _)| self.case_on[*i]).count();
        let cursor = self.cursor_time(results);
        let static_x = r0.kind == StudyKind::Static;
        let ctx = ui.ctx().clone();
        // x axis: load step (no unit), frequency or time; both can be shown in other units of their family
        let (xn, xnative, xname) = if static_x { ("step", "", "load step (0 = initial, 1 = equilibrium)") } else if self.fft { ("f", "Hz", "frequency") } else { ("t", "s", "time") };
        let xs = if xnative.is_empty() { UnitSel::none("") } else { UnitSel::get(&ctx, xnative) };
        let ord = if self.fft && !static_x { Orders::get(&ctx) } else { Orders::default() };
        let xs = ord.x_sel(&xs);
        let (xname, xnative) = if ord.on_axis() { ("order", "") } else { (xname, xnative) };
        egui::ScrollArea::vertical().show(ui, |ui| {
            for unit in &units {
                let ys = UnitSel::get(&ctx, unit);
                let mut plot = viewkit::plot(("plot", unit, self.fft, &xs.shown, &ys.shown, if ord.on_axis() { ord.f0.to_bits() } else { 0 })).height(h).link_axis(egui::Id::unique(("time", self.fft, &xs.shown)), [true, false]);
                if reset {
                    plot = plot.reset();
                }
                let resp = viewkit::with_legend(ui, plot).show(ui, |pu| {
                    let mut hv = Hover::begin(pu, Some(egui::Id::unique(("time_cursor", self.fft, &xs.shown))));
                    let mut si = 0;
                    for (c, n) in &self.selected {
                        let mut any = false;
                        for (ci, r) in results.iter().enumerate() {
                            if !self.case_on[ci] {
                                continue;
                            }
                            let Some(k) = r.channels.iter().position(|ch| &ch.comp == c && &ch.name == n) else { continue };
                            if &r.channels[k].unit != unit {
                                continue;
                            }
                            any = true;
                            let pts: Vec<[f64; 2]> = if self.fft { ys.xy(&xs, amplitude_spectrum(&r.time, &r.data[k]).into_iter().map(|p| (p[0], p[1]))) } else { ys.xy(&xs, r.time.iter().zip(r.data[k].iter()).filter(|(_, y)| y.is_finite()).map(|(t, y)| (*t, *y))) };
                            let label = if ncases > 1 { format!("{c}: {n} — {}", r.case_name) } else { format!("{c}: {n}") };
                            let (col, style) = if ncases > 1 {
                                (
                                    PAL[ci % PAL.len()],
                                    match si % 3 {
                                        0 => LineStyle::Solid,
                                        1 => LineStyle::dashed_dense(),
                                        _ => LineStyle::dotted_dense(),
                                    },
                                )
                            } else {
                                (PAL[si % PAL.len()], LineStyle::Solid)
                            };
                            hv.line(pu, label, col, 2.0, style, &ys.shown, pts);
                        }
                        if any {
                            si += 1;
                        }
                    }
                    hv
                });
                if let Some(t) = cursor
                    && self.tab == RTab::Plots && self.frame > 0 && !self.fft && !static_x {
                        viewkit::now_line(ui, &resp.transform, xs.v(t), Color32::from_rgba_unmultiplied(255, 210, 60, 120));
                    }
                viewkit::order_lines(ui, &resp.transform, &ord, &xs);
                resp.inner.paint(ui, &resp.transform, if ord.on_axis() { "order" } else { xn }, if ord.on_axis() { "" } else { &xs.shown });
                viewkit::axis_chips(ui, &resp.response, &resp.transform, Some((xname, xnative)), Some(("", unit)));
                ui.add_space(8.0);
            }
            if self.ee_on && !static_x && !self.fft {
                let mut rows = vec![];
                for (n, (c, name)) in self.selected.iter().enumerate() {
                    for (ci, r) in results.iter().enumerate().filter(|(ci, _)| self.case_on[*ci]) {
                        let Some(k) = r.channels.iter().position(|ch| &ch.comp == c && &ch.name == name) else { continue };
                        let st = self.ee.get(&format!("{ci}:{k}:{}", r.time.len()), || viewkit::ee_stats(&r.time, &r.data[k], None));
                        let label = if ncases > 1 { format!("{c}: {name} — {}", r.case_name) } else { format!("{c}: {name}") };
                        rows.push(viewkit::EeRow { label, unit: r.channels[k].unit.clone(), color: PAL[n % PAL.len()], st });
                    }
                }
                ui.label(RichText::new("Read-outs of the selected channels").strong());
                viewkit::ee_table(ui, "plots_ee", &rows, 300.0);
            }
        });
    }

    /// Camera controls of the 3D views (everything else is in the tree on the left).
    fn anim_controls(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        ui.horizontal(|ui| {
            if let Some(r) = results.get(self.anim_case.min(results.len() - 1)) {
                self.view.follow_menu(ui, "anim_follow", &r.visuals);
            }
            if ui.button("Fit").on_hover_text("Fit the camera to the model").clicked() {
                self.view.fitted = false;
            }
        });
    }

    /// Force / moment / contact arrows of a frame: (point, vector [m], color, moment). The
    /// automatic scale is taken over `frames`.
    fn arrows(&self, r: &CaseResult, snap: &Snapshot, frames: &[Snapshot]) -> (Vec<([f64; 3], [f64; 3], Color32, bool)>, String) {
        let f = &self.forces;
        let pick = |v: [f32; 3]| -> [f64; 3] {
            match f.component {
                1 => [v[0] as f64, 0.0, 0.0],
                2 => [0.0, v[1] as f64, 0.0],
                3 => [0.0, 0.0, v[2] as f64],
                _ => [v[0] as f64, v[1] as f64, v[2] as f64],
            }
        };
        let is_contact = |a: &omp::assemble::ArrowMeta| matches!(a.src, omp::assemble::ArrowSrc::Contact(_));
        let shown = |a: &omp::assemble::ArrowMeta| !f.hidden.contains(&a.name) && if is_contact(a) { f.contacts } else { f.forces || f.moments };
        let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        // automatic scales from the largest vectors of the whole run: reaction forces, reaction
        // moments and contact forces separately (their magnitudes differ by orders of magnitude);
        // kept while the run and the vector settings stay the same
        let key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (frames.as_ptr() as usize, frames.len(), r.arrows.len(), f.component, f.forces, f.moments, f.contacts, &f.hidden).hash(&mut h);
            h.finish()
        };
        let cached = self.arrow_max.get().filter(|(k, _)| *k == key && frames.len() > 1).map(|x| x.1);
        let (mut fmax, mut mmax, mut cmax) = cached.unwrap_or((0.0f64, 0.0f64, 0.0f64));
        for fr in if cached.is_some() { &[][..] } else { frames } {
            for (a, v) in r.arrows.iter().zip(&fr.arrows) {
                if !shown(a) {
                    continue;
                }
                let m = norm(pick([v[3], v[4], v[5]]));
                if is_contact(a) {
                    cmax = cmax.max(norm(pick([v[0], v[1], v[2]])));
                    mmax = mmax.max(m);
                } else {
                    fmax = fmax.max(norm(pick([v[0], v[1], v[2]])));
                    mmax = mmax.max(m);
                }
            }
            if f.contacts {
                for c in &fr.contacts {
                    cmax = cmax.max(norm(pick([c[3], c[4], c[5]])));
                }
            }
        }
        if cached.is_none() && frames.len() > 1 {
            self.arrow_max.set(Some((key, (fmax, mmax, cmax))));
        }
        let len = 0.25 * r.size.max(1e-3) * f.factor as f64;
        let auto = |m: f64| if m > 0.0 { len / m } else { 0.0 };
        let (sf, sm, sc) = if f.auto { (auto(fmax), auto(mmax), auto(cmax)) } else { (f.manual, f.manual, f.manual) };
        let mut out = vec![];
        for (a, v) in r.arrows.iter().zip(&snap.arrows) {
            if !shown(a) {
                continue;
            }
            let p = super::view3d::anchor_point(&a.at, snap);
            let contact = is_contact(a);
            if f.forces && !contact || contact {
                let fv = pick([v[0], v[1], v[2]]);
                let top = if contact { cmax } else { fmax };
                if norm(fv) > 1e-9 * top.max(1e-30) {
                    out.push((p, fv.map(|x| x * if contact { sc } else { sf }), if contact { CONTACT_COL } else { FORCE_COL }, false));
                }
            }
            if f.moments {
                let mv = pick([v[3], v[4], v[5]]);
                if norm(mv) > 1e-9 * mmax.max(1e-30) {
                    out.push((p, mv.map(|x| x * sm), MOMENT_COL, true));
                }
            }
        }
        if f.contacts {
            for c in &snap.contacts {
                let cv = pick([c[3], c[4], c[5]]);
                if norm(cv) > 1e-9 * cmax.max(1e-30) {
                    out.push(([c[0] as f64, c[1] as f64, c[2] as f64], cv.map(|x| x * sc), CONTACT_COL, false));
                }
            }
        }
        let comp = ["", " (x)", " (y)", " (z)"][f.component];
        let mut parts = vec![];
        if f.forces && fmax > 0.0 {
            parts.push(format!("max force {} N", omp::model::fmt_num(fmax)));
        }
        if f.moments && mmax > 0.0 {
            parts.push(format!("max moment {} N·m", omp::model::fmt_num(mmax)));
        }
        if f.contacts && cmax > 0.0 {
            parts.push(format!("max contact force {} N", omp::model::fmt_num(cmax)));
        }
        let legend = if f.auto && !parts.is_empty() { format!("vectors{comp}: {}", parts.join(", ")) } else { String::new() };
        (out, legend)
    }

    /// Temperature range of the multiphysics nodes over the whole run (computed once per run).
    fn t_range(&self, r: &CaseResult) -> (f32, f32) {
        let key = (r.frames.as_ptr() as usize, r.frames.len());
        if let Some((k, v)) = self.t_range_cache.get()
            && k == key {
                return v;
            }
        let v = Self::t_range_of(r);
        self.t_range_cache.set(Some((key, v)));
        v
    }

    fn t_range_of(r: &CaseResult) -> (f32, f32) {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for f in &r.frames {
            for m in &f.mp {
                for p in m {
                    lo = lo.min(p[3]);
                    hi = hi.max(p[3]);
                }
            }
        }
        if !lo.is_finite() || hi <= lo { (lo.min(0.0), lo.max(0.0) + 1.0) } else { (lo, hi) }
    }

    fn animation(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if r.frames.is_empty() || (r.visuals.is_empty() && !super::cfd3d::has_data(r)) {
            ui.label(RichText::new("This model has no 3D geometry (0D power-train models are shown as plots).").weak());
            return;
        }
        if self.harmonic_mode(r) {
            self.harmonic_animation(ui, results);
            return;
        }
        self.anim_controls(ui, results);
        let times: Vec<f64> = r.frames.iter().map(|f| f.t).collect();
        self.playback(ui, &times, false);
        // deformable terrain: the frames store the changed tiles only, the shown ground accumulates them
        let key = (self.anim_case, self.frame, r.frames.len());
        let mut soil = self.soil_snap.take().filter(|(k, _)| *k == key);
        if soil.is_none() && r.frames[0].soil.iter().any(|t| !t.is_empty()) {
            let mut s = r.frames[self.frame].clone();
            s.soil = self.soil_acc.at(&r.frames, self.frame);
            soil = Some((key, s));
        }
        let snap = soil.as_ref().map(|(_, s)| s).unwrap_or(&r.frames[self.frame]);
        let overlay = format!("{} · t = {:.4} s", r.case_name, snap.t);
        let (arrows, vlegend) = if r.arrows.is_empty() && snap.contacts.is_empty() { (vec![], String::new()) } else { self.arrows(r, snap, &r.frames) };
        let overlay = if vlegend.is_empty() { overlay } else { format!("{overlay}\n{vlegend}") };
        // CFD domains: objects and probes at their poses, box outlines, the flow quantity on the output planes
        self.cfd3.prepare(self.anim_case, r);
        let cmap = self.view.cmap;
        let cm = move |t: f32| -> Color32 {
            match cmap {
                Some(c) => {
                    let x = c.eval(t as f64);
                    Color32::from_rgb(x[0], x[1], x[2])
                }
                None => super::view3d::colormap(t),
            }
        };
        let dark = ui.visuals().dark_mode;
        let mut cfd = self.cfd3.frame(r, snap, &cm, dark);
        let snap = cfd.snap.as_ref().unwrap_or(snap);
        // tracer particles are traced a little every frame until done
        let overlay = match cfd.tracing {
            Some((k, n)) => {
                ui.ctx().request_repaint();
                format!("{overlay}\ntracing particles … {k} / {n} frames")
            }
            None => overlay,
        };
        let o = DrawOpts {
            reference: Some(&r.frames[0]),
            t_range: self.t_range(r),
            animating: self.playing,
            overlay,
            arrows,
            field_label: r.field_name.clone(),
            surfaces: std::mem::take(&mut cfd.surfaces),
            lines3d: std::mem::take(&mut cfd.lines),
            legend: cfd.legend.take(),
            legends: std::mem::take(&mut cfd.legends),
            meshes: std::mem::take(&mut cfd.meshes),
            dots: std::mem::take(&mut cfd.dots),
            values: cfd.values.as_ref(),
            bounds: cfd.bounds,
            ..Default::default()
        };
        let view_rect = egui::Rect::from_min_size(ui.cursor().min, ui.available_size());
        let ev = self.view.show(ui, self.cfd3.visuals(r), snap, &o);
        // read-out of the flow quantity under the pointer
        if let (Some(p), Some(pos)) = (ev.hover_point, ui.input(|i| i.pointer.hover_pos()))
            && view_rect.contains(pos)
            && let Some(text) = self.cfd3.readout(r, &cfd, p) {
                super::viewkit::tip(&ui.painter().with_clip_rect(view_rect), view_rect, pos, &text, dark);
            }
        self.soil_snap = soil;
    }

    /// Play / pause, speed and frame slider over frames at `times`. `short` runs (gas dynamics:
    /// milliseconds) play in slow motion: the whole run takes a few seconds at speed 1.
    fn playback(&mut self, ui: &mut egui::Ui, times: &[f64], short: bool) {
        let n = times.len();
        if n == 0 {
            return;
        }
        self.frame = self.frame.min(n - 1);
        let span = times[n - 1] - times[0];
        // long simulations (e.g. thermal) play in ~10 s, very short ones (shock waves) in ~6 s
        let rate = if span > 20.0 || (short && span < 3.0) { span / if short { 6.0 } else { 10.0 } } else { 1.0 };
        ui.horizontal(|ui| {
            if ui.button(icons::atom(if self.playing { ui::PAUSE } else { ui::PLAY })).clicked() {
                self.playing = !self.playing;
                if self.frame + 1 >= n {
                    self.frame = 0;
                }
                self.play_t = times[self.frame];
            }
            if ui.button(icons::atom(views::SKIP_START)).clicked() {
                self.frame = 0;
                self.playing = false;
            }
            ui.add(egui::Slider::new(&mut self.speed, 0.05..=20.0).logarithmic(true).text("× speed")).on_hover_text(if (rate - 1.0).abs() > 1e-12 { format!("at 1× the run plays at {} × real time", omp::model::fmt_num(rate)) } else { "1× = real time".into() });
            let mut f = self.frame;
            ui.spacing_mut().slider_width = (ui.available_width() - 120.0).max(100.0);
            if ui.add(egui::Slider::new(&mut f, 0..=n - 1).text("frame")).changed() {
                self.frame = f;
                self.playing = false;
            }
        });
        if self.playing {
            let dt = ui.ctx().input(|i| i.stable_dt).min(0.1) as f64;
            self.play_t += dt * self.speed as f64 * rate;
            while self.frame + 1 < n && times[self.frame + 1] <= self.play_t {
                self.frame += 1;
            }
            if self.frame + 1 >= n {
                self.playing = false;
            }
            ui.ctx().request_repaint();
        }
    }

    /// Initial / equilibrium switch of the schematic views of a static study.
    fn state_toggle(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("state");
            ui.selectable_value(&mut self.frame, 0, "initial");
            ui.selectable_value(&mut self.frame, 1, "equilibrium");
            self.playing = false;
        });
    }

    /// Gas network flow view with playback.
    fn flow_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if r.flow.is_none() || r.flow_frames.is_empty() {
            ui.label(RichText::new("This case has no gas network.").weak());
            return;
        }
        let times: Vec<f64> = r.flow_frames.iter().map(|f| f.t).collect();
        ui.horizontal(|ui| {
            if ui.button("Fit").on_hover_text("Fit the view to the network (or double-click it)").clicked() {
                self.flow.fitted = false;
            }
            if r.kind == StudyKind::Frequency {
                ui.label(RichText::new("state the acoustic network is linearized about").weak());
            }
        });
        if r.kind == StudyKind::Static && times.len() == 2 {
            self.state_toggle(ui);
        } else if times.len() > 1 {
            self.playback(ui, &times, true);
        }
        let k = self.frame.min(times.len() - 1);
        self.flow.show(ui, self.anim_case, r, k);
    }

    /// Engine view (cylinder indicators of the gas network) with playback.
    fn engine_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if !super::engine_view::has_data(r) {
            ui.label(RichText::new("This case has no engine cylinders with stored states (a transient run with Engine Cylinder components).").weak());
            return;
        }
        let times = super::engine_view::times(r);
        self.playback(ui, &times, true);
        let k = self.frame.min(times.len() - 1);
        self.engine.show(ui, self.anim_case, r, k);
    }

    /// CFD view (flow field of a CFD domain) with playback.
    fn cfd_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if !super::cfd_view::has_data(r) {
            ui.label(RichText::new("This case has no CFD flow-field frames to show.").weak());
            return;
        }
        let times = super::cfd_view::times(r);
        if times.len() > 1 {
            self.playback(ui, &times, true);
        }
        let k = self.frame.min(times.len().saturating_sub(1));
        self.cfd.show(ui, self.anim_case, r, k);
    }

    /// Circuit, Motor, Mechanics and Thermal views (schematics on the model-map layout) with playback.
    fn schematic_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        let (ok, times, what) = match self.tab {
            RTab::Circuit => (super::circuit_view::has_data(r), super::circuit_view::times(r), "an electrical circuit"),
            RTab::Motor => (super::motor_view::has_data(r), super::motor_view::times(r), "an electric machine"),
            RTab::Thermal => (super::thermal_view::has_data(r), super::thermal_view::times(r), "a heat transfer network"),
            _ => (super::mech_view::has_data(r), super::mech_view::times(r), "a mechanical system"),
        };
        if !ok {
            ui.label(RichText::new(format!("This case has no {what} with results to show.")).weak());
            return;
        }
        ui.horizontal(|ui| {
            if ui.button("Fit").on_hover_text("Fit the view (or double-click it)").clicked() {
                self.circuit.refit_view();
                self.motor.refit();
                self.mechanics.refit_view();
                self.thermal.refit_view();
            }
            if self.tab == RTab::Circuit && r.kind == StudyKind::Frequency {
                ui.label(RichText::new("AC steady state: the frame slider sweeps the frequency; amplitudes oscillate at a slow animation rate").weak());
            } else if self.tab == RTab::Mechanics && r.kind == StudyKind::Frequency && times.len() > 1 {
                ui.label(RichText::new("frequency response: the frame slider sweeps the frequency (rings: response amplitude of the checked quantities)").weak());
            }
        });
        if r.kind == StudyKind::Static && times.len() == 2 {
            self.state_toggle(ui);
        } else if times.len() > 1 {
            self.playback(ui, &times, true);
        }
        let k = self.frame.min(times.len() - 1);
        match self.tab {
            RTab::Circuit => self.circuit.show(ui, self.anim_case, r, k),
            RTab::Motor => self.motor.show(ui, self.anim_case, r, k),
            RTab::Thermal => self.thermal.show(ui, self.anim_case, r, k),
            _ => self.mechanics.show(ui, self.anim_case, r, k),
        }
    }

    /// Vehicle view (plan view of a vehicle by subsystem) with playback.
    fn vehicle_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if !super::vehicle_view::has_data(r) {
            ui.label(RichText::new("This case has no vehicle with results to show.").weak());
            return;
        }
        let times = super::vehicle_view::times(r);
        if r.kind == StudyKind::Static && times.len() == 2 {
            self.state_toggle(ui);
        } else if times.len() > 1 {
            self.playback(ui, &times, false);
        }
        let k = self.frame.min(times.len() - 1);
        self.vehicle.show(ui, self.anim_case, r, k);
    }

    /// Opens the tab named like the Results view tabs (scripted checks, `OMP_RESULTS_TAB`).
    pub fn set_tab_named(&mut self, name: &str) {
        self.tab = match name.to_ascii_lowercase().as_str() {
            "plots" => RTab::Plots,
            "animation" => RTab::Animation,
            "modes" => RTab::Modes,
            "spectra" => RTab::Spectra,
            "curves" => RTab::Curves,
            "fields" => RTab::Fields,
            "flow" => RTab::Flow,
            "engine" | "cylinders" => RTab::Engine,
            "circuit" => RTab::Circuit,
            "motor" => RTab::Motor,
            "mechanics" | "mech" => RTab::Mechanics,
            "thermal" | "coolant" | "heat" => RTab::Thermal,
            "vehicle" | "vehicles" => RTab::Vehicle,
            "audio" => RTab::Audio,
            "table" | "summary" => RTab::Table,
            "log" => RTab::Log,
            _ => self.tab,
        };
    }

    /// Harmonic response of a frequency-domain study at any frequency of the sweep: the
    /// deformed shape x0 + s·Re(X e^{jωt}) animated over one period, colored by the real /
    /// imaginary part, amplitude or phase of the quantity chosen in the tree.
    fn harmonic_animation(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        use super::harmonic::{self, HField};
        let r = &results[self.anim_case];
        self.anim_controls(ui, results);
        let nf = r.harmonics.len();
        self.harm.freq = self.harm.freq.min(nf - 1);
        ui.horizontal_wrapped(|ui| {
            let h = &mut self.harm;
            ui.label("Frequency");
            let mut k = h.freq;
            ui.spacing_mut().slider_width = (ui.available_width() - 380.0).clamp(120.0, 600.0);
            let fr: Vec<f64> = r.harmonics.iter().map(|x| x.freq).collect();
            ui.add(egui::Slider::new(&mut k, 0..=nf - 1).custom_formatter(|v, _| format!("{} Hz", omp::model::fmt_num(fr[(v as usize).min(nf - 1)]))));
            h.freq = k;
            if ui.button(icons::atom(if h.animate { ui::PAUSE } else { ui::PLAY })).on_hover_text("Time-harmonic animation over one period: the response rotates as X·e^{jωt}; the shape is x0 + s·Re(X e^{jωt})").clicked() {
                h.animate = !h.animate;
            }
            ui.add(egui::Slider::new(&mut h.anim_speed, 0.05..=3.0).logarithmic(true).text("cycles/s"));
            let mut deg = h.phase.to_degrees();
            if ui.add(egui::DragValue::new(&mut deg).range(0.0..=360.0).suffix("°").prefix("ωt ")).changed() {
                h.phase = deg.to_radians();
                h.animate = false;
            }
        });
        if self.harm.animate {
            let dt = ui.ctx().input(|i| i.stable_dt).min(0.1) as f64;
            self.harm.phase = (self.harm.phase + dt * std::f64::consts::TAU * self.harm.anim_speed as f64) % std::f64::consts::TAU;
            ui.ctx().request_repaint();
        }
        let hk = &r.harmonics[self.harm.freq];
        let dmax = harmonic::disp_max(hk, r.size);
        let s = if self.harm.auto_scale {
            if dmax > 0.0 { 0.08 * r.size.max(1e-6) * self.harm.factor as f64 / dmax } else { 0.0 }
        } else {
            self.harm.manual
        };
        let snap = harmonic::snapshot(r, hk, self.harm.phase, s);
        let (nv, body_vals) = harmonic::values(hk, &mut self.harm);
        let h = &self.harm;
        let cmap = self.view.cmap;
        let (lo, hi) = h.range;
        let cm = |x: f64| -> Color32 {
            let t = ((x - lo) / (hi - lo).max(1e-300)).clamp(0.0, 1.0);
            match cmap {
                Some(c) => {
                    let v = c.eval(t);
                    Color32::from_rgb(v[0], v[1], v[2])
                }
                None => super::view3d::colormap(t as f32),
            }
        };
        let mut comp_colors = vec![];
        if h.field == HField::Displacement {
            for v in &r.visuals {
                if let omp::assemble::Visual::Body { id, comp, .. } = v
                    && let Some(x) = body_vals.get(*id as usize).filter(|x| x.is_finite()) {
                        comp_colors.push((*comp, cm(*x)));
                    }
            }
        }
        let (arrows, vlegend) = if r.arrows.is_empty() {
            (vec![], String::new())
        } else {
            let amps = harmonic::arrow_amplitudes(hk);
            self.arrows(r, &snap, std::slice::from_ref(&amps))
        };
        let mut overlay = format!("{} · {} Hz · ωt = {:.0}° · deformation ×{}", r.case_name, omp::model::fmt_num(hk.freq), h.phase.to_degrees(), omp::model::fmt_num(s));
        if dmax > 0.0 {
            overlay.push_str(&format!("\nmax displacement amplitude {} m", omp::model::fmt_num(dmax)));
        }
        if !vlegend.is_empty() {
            overlay = format!("{overlay}\n{vlegend} (dynamic part)");
        }
        let colored = h.field != HField::None;
        let legend = colored.then(|| (h.quantity.label(&harmonic::unit(h.field, r), h.animate), lo as f32, hi as f32));
        let o = DrawOpts { reference: r.frames.first(), t_range: self.t_range(r), overlay, arrows, field_label: r.field_name.clone(), legend, comp_colors, values: Some(&nv), animating: self.harm.animate, ..Default::default() };
        // meshes are colored by the harmonic values only (no coloring of their own)
        let own = self.view.field;
        self.view.field = Field::None;
        self.view.show(ui, &r.visuals, &snap, &o);
        self.view.field = own;
    }

    /// Mode table of every shown case; clicking a mode animates it.
    fn mode_tree(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        for (ci, r) in results.iter().enumerate() {
            if !self.case_on[ci] {
                continue;
            }
            ui.label(RichText::new(&r.case_name).strong());
            if r.modes.is_empty() {
                ui.label(RichText::new(r.error.clone().unwrap_or_else(|| "no modes".into())).weak());
            }
            egui::Grid::new(format!("modes_{ci}")).striped(true).num_columns(3).show(ui, |ui| {
                ui.label(RichText::new("Mode").strong());
                ui.label(RichText::new("Frequency [Hz]").strong());
                ui.label(RichText::new("Damping ζ").strong());
                ui.end_row();
                for (i, m) in r.modes.iter().enumerate() {
                    let sel = self.anim_case == ci && self.mode == i;
                    if ui.selectable_label(sel, format!("{}", i + 1)).clicked() {
                        self.anim_case = ci;
                        self.mode = i;
                    }
                    ui.label(format!("{:.5}", m.freq));
                    ui.label(format!("{:.4}", m.damping));
                    ui.end_row();
                }
            });
            ui.add_space(8.0);
        }
        ui.label(RichText::new("Computed by Chrono::Modal (Krylov-Schur shift-and-invert on the constrained assembly).").small().weak());
    }

    fn modes(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        let Some(m) = r.modes.get(self.mode) else { return };
        if r.visuals.is_empty() {
            ui.label(RichText::new("No 3D geometry to animate — see the frequency table.").weak());
            return;
        }
        self.anim_controls(ui, results);
        ui.horizontal(|ui| {
            if ui.button(icons::atom(if self.playing { ui::PAUSE } else { ui::PLAY })).clicked() {
                self.playing = !self.playing;
            }
            ui.add(egui::Slider::new(&mut self.speed, 0.05..=5.0).logarithmic(true).text("speed"));
        });
        if self.playing || self.mode_phase == 0.0 {
            let dt = ui.ctx().input(|i| i.stable_dt).min(0.1) as f64;
            self.mode_phase = (self.mode_phase + dt * self.speed as f64) % 1.0;
            ui.ctx().request_repaint();
        }
        let k = ((self.mode_phase * m.frames.len() as f64) as usize).min(m.frames.len().saturating_sub(1));
        let snap: &Snapshot = &m.frames[k];
        let reference = r.frames.first().unwrap_or(snap);
        let overlay = format!("{} · mode {} · {:.4} Hz · ζ = {:.4}", r.case_name, self.mode + 1, m.freq, m.damping);
        let o = DrawOpts { reference: Some(reference), t_range: self.t_range(r), overlay, field_label: r.field_name.clone(), animating: self.playing, ..Default::default() };
        self.view.show(ui, &r.visuals, snap, &o);
    }

    fn spectra(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let has_pairs = results.iter().any(|r| !freq_groups(r).is_empty());
        if has_pairs {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.spec_mode, SpecMode::Amplitude, "Spectra");
                ui.selectable_value(&mut self.spec_mode, SpecMode::Bode, "Bode");
                ui.selectable_value(&mut self.spec_mode, SpecMode::Nyquist, "Nyquist");
                if self.spec_mode != SpecMode::Amplitude {
                    ui.separator();
                    ui.label("reference");
                    let groups: Vec<(String, String)> = results.iter().find(|r| !freq_groups(r).is_empty()).map(|r| freq_groups(r).into_iter().map(|g| (g.comp, g.base)).collect()).unwrap_or_default();
                    let cur = self.spec_ref.as_ref().map(|(c, b)| format!("{c}: {b}")).unwrap_or_else(|| "none (absolute)".into());
                    egui::ComboBox::from_id_salt("spec_ref").selected_text(cur).width(220.0).show_ui(ui, |ui| {
                        if ui.selectable_label(self.spec_ref.is_none(), "none (absolute)").clicked() {
                            self.spec_ref = None;
                        }
                        for g in &groups {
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
            self.spectra_complex(ui, results);
            return;
        }
        let on = |s: &omp::wbm_link::Spectrum| self.spec_sel.contains(&(s.comp.clone(), s.name.clone()));
        if !results.iter().flat_map(|r| r.spectra.iter()).any(on) {
            ui.label(RichText::new("Select spectra in the tree on the left.").weak());
            return;
        }
        let mut units: Vec<String> = vec![];
        for r in results {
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
        egui::ScrollArea::vertical().show(ui, |ui| {
            for unit in &units {
                let ys = UnitSel::get(&ctx, unit);
                let resp = viewkit::with_legend(ui, viewkit::plot(("spec", unit, &xs.shown, &ys.shown, if ord.on_axis() { ord.f0.to_bits() } else { 0 })).height(h)).show(ui, |pu| {
                    let mut hv = Hover::begin(pu, None);
                    let mut si = 0;
                    for (ci, r) in results.iter().enumerate() {
                        if !self.case_on[ci] {
                            continue;
                        }
                        for s in r.spectra.iter().filter(|s| &s.unit == unit && on(s)) {
                            let pts: Vec<[f64; 2]> = ys.xy(&xs, s.freq.iter().zip(&s.data).filter(|(_, y)| y.is_finite()).map(|(f, y)| (*f, *y)));
                            let label = if results.len() > 1 { format!("{}: {} — {}", s.comp, s.name, r.case_name) } else { format!("{}: {}", s.comp, s.name) };
                            hv.line(pu, label, PAL[si % PAL.len()], 2.0, LineStyle::Solid, &ys.shown, pts);
                            si += 1;
                        }
                    }
                    hv
                });
                viewkit::order_lines(ui, &resp.transform, &ord, &xs);
                resp.inner.paint(ui, &resp.transform, if ord.on_axis() { "order" } else { "f" }, if ord.on_axis() { "" } else { &xs.shown });
                viewkit::axis_chips(ui, &resp.response, &resp.transform, Some(if ord.on_axis() { ("order", "") } else { ("frequency", "Hz") }), Some(("", unit)));
                ui.add_space(8.0);
            }
        });
    }

    /// Bode / Nyquist plots of the selected spectra that come as amplitude + phase pairs.
    fn spectra_complex(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let mut curves: Vec<viewkit::FreqCurve> = vec![];
        let mut units: Vec<String> = vec![];
        let refz = self.spec_ref.as_ref().and_then(|(c, b)| results.iter().filter_map(|r| freq_groups(r).into_iter().find(|g| &g.comp == c && &g.base == b)).next());
        for (_, r) in results.iter().enumerate().filter(|(ci, _)| self.case_on[*ci]) {
            for g in freq_groups(r) {
                let picked = g.members.iter().any(|m| self.spec_sel.contains(&(g.comp.clone(), m.clone())));
                if !picked || refz.as_ref().is_some_and(|z| z.comp == g.comp && z.base == g.base) {
                    continue;
                }
                let mut label = format!("{}: {}", g.comp, g.base);
                if results.len() > 1 {
                    label += &format!(" — {}", r.case_name);
                }
                let z: Vec<[f64; 2]> = match &refz {
                    Some(rz) if rz.f.len() == g.f.len() => {
                        label += &format!(" / {}", rz.base);
                        g.z.iter().zip(&rz.z).map(|(a, b)| {
                            let d = b[0] * b[0] + b[1] * b[1];
                            [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d]
                        }).collect()
                    }
                    _ => g.z.clone(),
                };
                let (f, z): (Vec<f64>, Vec<[f64; 2]>) = g.f.iter().zip(&z).filter(|(_, z)| z[0].is_finite() && z[1].is_finite()).map(|(f, z)| (*f, *z)).unzip();
                units.push(g.unit.clone());
                curves.push(viewkit::FreqCurve { label, f, z, color: viewkit::pal(curves.len()) });
            }
        }
        if curves.is_empty() {
            ui.label(RichText::new("Select spectra in the tree on the left: a response (amplitude, phase or magnitude [dB] spectrum of a quantity) is drawn when its amplitude and phase spectra both exist.").weak());
            return;
        }
        let h = (ui.available_height() - 6.0).max(240.0);
        if self.spec_mode == SpecMode::Bode {
            egui::ScrollArea::vertical().show(ui, |ui| viewkit::bode(ui, "spec_bode", &curves, None, h));
        } else {
            let unit = if refz.is_none() && units.windows(2).all(|w| w[0] == w[1]) { units.first().cloned().unwrap_or_default() } else { String::new() };
            viewkit::nyquist(ui, "spec_nyq", &curves, &unit, None, ui.available_width().min(h * 1.5), h);
        }
    }

    fn table(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let r0 = &results[0];
        let static_mode = r0.kind == StudyKind::Static;
        let f = self.filter.clone();
        let n_all = r0.channels.len() + r0.metrics.len();
        let n_hit = r0.channels.iter().filter(|ch| matches_filter(&f, &[&ch.comp, &ch.name, &ch.unit])).count() + r0.metrics.iter().filter(|m| matches_filter(&f, &[&m.0, &m.1, &m.3])).count();
        ui.horizontal(|ui| {
            ui.label("Search");
            let resp = ui.add(egui::TextEdit::singleline(&mut self.filter).hint_text("quantity, component or unit (several words narrow the search)…").desired_width(340.0));
            if ui.input(|i| i.modifiers.command && i.key_pressed(egui::Key::F)) {
                resp.request_focus();
            }
            if !self.filter.is_empty() && ui.small_button("clear").clicked() {
                self.filter.clear();
            }
            ui.label(RichText::new(if f.trim().is_empty() { format!("{n_all} quantities") } else { format!("{n_hit} of {n_all} quantities") }).weak());
        });
        ui.separator();
        egui::ScrollArea::both().show(ui, |ui| {
            if n_hit == 0 && !f.trim().is_empty() {
                ui.label(RichText::new("Nothing matches the search.").weak());
            }
            if results.iter().any(|r| r.metrics.iter().any(|m| matches_filter(&f, &[&m.0, &m.1, &m.3]))) {
                ui.label(RichText::new("Metrics").strong());
                egui::Grid::new("metrics").striped(true).spacing([14.0, 4.0]).show(ui, |ui| {
                    ui.label(RichText::new("Component").strong());
                    ui.label(RichText::new("Metric").strong());
                    ui.label(RichText::new("Unit").strong());
                    for (ci, r) in results.iter().enumerate() {
                        if self.case_on[ci] {
                            ui.label(RichText::new(&r.case_name).strong());
                        }
                    }
                    ui.end_row();
                    for (c, n, _, u) in r0.metrics.iter().filter(|m| matches_filter(&f, &[&m.0, &m.1, &m.3])) {
                        ui.label(c);
                        ui.label(n);
                        ui.label(RichText::new(u).weak());
                        for (ci, r) in results.iter().enumerate() {
                            if self.case_on[ci] {
                                let v = r.metrics.iter().find(|m| &m.0 == c && &m.1 == n).map(|m| omp::model::fmt_num(m.2)).unwrap_or("–".into());
                                ui.label(v);
                            }
                        }
                        ui.end_row();
                    }
                });
                ui.add_space(10.0);
            }
            egui::Grid::new("summary").striped(true).spacing([14.0, 4.0]).show(ui, |ui| {
                ui.label(RichText::new("Component").strong());
                ui.label(RichText::new("Channel").strong());
                ui.label(RichText::new("Unit").strong());
                for (ci, r) in results.iter().enumerate() {
                    if !self.case_on[ci] {
                        continue;
                    }
                    if static_mode {
                        ui.label(RichText::new(format!("{} initial", r.case_name)).strong());
                        ui.label(RichText::new(format!("{} equilibrium", r.case_name)).strong());
                    } else {
                        ui.label(RichText::new(format!("{} final", r.case_name)).strong());
                        ui.label(RichText::new("min").strong());
                        ui.label(RichText::new("max").strong());
                    }
                }
                ui.end_row();
                for (k, ch) in r0.channels.iter().enumerate() {
                    if !matches_filter(&f, &[&ch.comp, &ch.name, &ch.unit]) {
                        continue;
                    }
                    ui.label(&ch.comp);
                    ui.label(&ch.name);
                    ui.label(RichText::new(&ch.unit).weak());
                    for (ci, r) in results.iter().enumerate() {
                        if !self.case_on[ci] {
                            continue;
                        }
                        let d = r.data.get(k).cloned().unwrap_or_default();
                        let fm = |v: f64| omp::model::fmt_num(v);
                        if d.is_empty() {
                            ui.label("–");
                            ui.label("–");
                            if !static_mode {
                                ui.label("–");
                            }
                            continue;
                        }
                        if static_mode {
                            ui.label(fm(d[0]));
                            ui.label(fm(*d.last().unwrap()));
                        } else {
                            ui.label(fm(*d.last().unwrap()));
                            ui.label(fm(d.iter().cloned().fold(f64::INFINITY, f64::min)));
                            ui.label(fm(d.iter().cloned().fold(f64::NEG_INFINITY, f64::max)));
                        }
                    }
                    ui.end_row();
                }
            });
        });
    }

    /// Progress and log of the run in progress (shown until the results are available).
    fn live_view(&mut self, ui: &mut egui::Ui) {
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
        let multi = self.live_progress.len() > 1;
        egui::ScrollArea::vertical().id_salt("live_log").auto_shrink([false, false]).stick_to_bottom(true).show(ui, |ui| {
            for (case, l) in &self.live {
                if multi {
                    log_label(ui, &format!("{case}: {l}"));
                } else {
                    log_label(ui, l);
                }
            }
        });
    }

    fn log(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        if self.running {
            let multi = self.live_progress.len() > 1;
            egui::ScrollArea::vertical().id_salt("live_log").auto_shrink([false, false]).stick_to_bottom(true).show(ui, |ui| {
                for (case, l) in &self.live {
                    if multi {
                        log_label(ui, &format!("{case}: {l}"));
                    } else {
                        log_label(ui, l);
                    }
                }
            });
            return;
        }
        egui::ScrollArea::vertical().show(ui, |ui| {
            for r in results {
                ui.label(RichText::new(format!("{} — {:?}, {:.3} s wall time", r.case_name, r.kind, r.wall_time)).strong());
                for l in &r.log {
                    log_label(ui, l);
                }
                if let Some(e) = &r.error {
                    ui.colored_label(Color32::from_rgb(230, 90, 70), format!("error: {e}"));
                }
                ui.add_space(8.0);
            }
        });
    }

    /// Writes the selected channels, curves and spectra of the shown cases; values are in the units
    /// currently displayed in the plots (the header of every column states the unit).
    fn export_csv(&self, ctx: &egui::Context, results: &[CaseResult]) {
        let Some(path) = rfd::FileDialog::new().add_filter("CSV", &["csv"]).set_file_name("results.csv").save_file() else { return };
        let mut s = String::from("# values in the units shown in the plots (unit of every column in its header)\n");
        let ts = UnitSel::get(ctx, "s");
        let sel: Vec<_> = if self.selected.is_empty() {
            results[0].channels.iter().map(|c| (c.comp.clone(), c.name.clone())).collect()
        } else {
            self.selected.iter().cloned().collect()
        };
        for (ci, r) in results.iter().enumerate() {
            if !self.case_on[ci] {
                continue;
            }
            s.push_str(&format!("# case: {}\ntime [{}]", r.case_name, ts.shown));
            let idx: Vec<usize> = sel.iter().filter_map(|(c, n)| r.channels.iter().position(|ch| &ch.comp == c && &ch.name == n)).collect();
            let us: Vec<UnitSel> = idx.iter().map(|k| UnitSel::get(ctx, &r.channels[*k].unit)).collect();
            for (k, u) in idx.iter().zip(&us) {
                s.push_str(&format!(",{}: {} [{}]", r.channels[*k].comp, r.channels[*k].name, u.shown));
            }
            s.push('\n');
            for (i, t) in r.time.iter().enumerate() {
                s.push_str(&format!("{}", ts.v(*t)));
                for (k, u) in idx.iter().zip(&us) {
                    s.push_str(&format!(",{}", u.v(r.data[*k].get(i).copied().unwrap_or(f64::NAN))));
                }
                s.push('\n');
            }
            s.push('\n');
            for cv in &r.curves {
                let (xu, yu) = (UnitSel::get(ctx, &cv.x_unit), UnitSel::get(ctx, &cv.unit));
                s.push_str(&format!("# curve: {}: {} [{}] over {} [{}]\nx,value\n", cv.comp, cv.name, yu.shown, cv.x_name, xu.shown));
                for (x, v) in cv.x.iter().zip(&cv.y) {
                    s.push_str(&format!("{},{}\n", xu.v(*x), yu.v(*v)));
                }
                s.push('\n');
            }
            for sp in &r.spectra {
                let (fu, yu) = (UnitSel::get(ctx, "Hz"), UnitSel::get(ctx, &sp.unit));
                s.push_str(&format!("# spectrum: {}: {} [{}]\nfrequency [{}],value\n", sp.comp, sp.name, yu.shown, fu.shown));
                for (f, v) in sp.freq.iter().zip(&sp.data) {
                    s.push_str(&format!("{},{}\n", fu.v(*f), yu.v(*v)));
                }
                s.push('\n');
            }
        }
        let _ = std::fs::write(path, s);
    }
}

/// True when the case has 3D geometry and frames to show / animate (the Animation tab).
pub fn has_animation(r: &CaseResult) -> bool {
    !r.visuals.is_empty() && !r.frames.is_empty()
}

/// Whether tab `t` has anything to show for `results` (tabs without are hidden): Animation needs a
/// case with 3D geometry and frames ([`has_animation`]) and is replaced by Modes for modal studies,
/// the schematic / flow / audio / spectra / curves / fields tabs need their data.
pub fn tab_available(t: RTab, results: &[CaseResult]) -> bool {
    let any = |f: &dyn Fn(&CaseResult) -> bool| results.iter().any(f);
    match t {
        RTab::Plots | RTab::Table | RTab::Log => true,
        RTab::Animation => results.first().is_some_and(|r| r.kind != StudyKind::Modal) && any(&has_animation),
        RTab::Modes => results.first().is_some_and(|r| r.kind == StudyKind::Modal),
        RTab::Spectra => any(&|r| !r.spectra.is_empty()),
        RTab::Curves => super::curves::has_curves(results),
        RTab::Fields => any(&|r| !r.fields.is_empty()),
        RTab::Flow => any(&|r| r.flow.is_some() && !r.flow_frames.is_empty()),
        RTab::Engine => any(&super::engine_view::has_data),
        RTab::Cfd => any(&super::cfd_view::has_data),
        RTab::Circuit => any(&super::circuit_view::has_data),
        RTab::Motor => any(&super::motor_view::has_data),
        RTab::Mechanics => any(&super::mech_view::has_data),
        RTab::Thermal => any(&super::thermal_view::has_data),
        RTab::Vehicle => any(&super::vehicle_view::has_data),
        RTab::Audio => any(&super::audio::has_audio),
    }
}

/// Tab to show when the current one is not available: Plots, or for results without channels the
/// first tab with data.
fn fallback_tab(results: &[CaseResult]) -> RTab {
    if results.iter().any(|r| !r.channels.is_empty()) {
        return RTab::Plots;
    }
    [RTab::Spectra, RTab::Curves, RTab::Fields, RTab::Flow, RTab::Audio, RTab::Table].into_iter().find(|t| tab_available(*t, results)).unwrap_or(RTab::Table)
}

/// Single-sided amplitude spectrum of a (possibly non-uniformly) sampled signal; the mean
/// is removed. Uses a direct DFT on a uniform resampling (≤ 4096 points).
pub fn amplitude_spectrum(t: &[f64], y: &[f64]) -> Vec<[f64; 2]> {
    let n0 = t.len().min(y.len());
    if n0 < 4 {
        return vec![];
    }
    let n = n0.min(4096);
    let (t0, t1) = (t[0], t[n0 - 1]);
    let dt = (t1 - t0) / (n - 1) as f64;
    if dt <= 0.0 {
        return vec![];
    }
    let mut v = Vec::with_capacity(n);
    let mut j = 0;
    for i in 0..n {
        let ti = t0 + i as f64 * dt;
        while j + 1 < n0 - 1 && t[j + 1] < ti {
            j += 1;
        }
        let s = if t[j + 1] > t[j] { ((ti - t[j]) / (t[j + 1] - t[j])).clamp(0.0, 1.0) } else { 0.0 };
        v.push(y[j] + s * (y[j + 1] - y[j]));
    }
    let mean = v.iter().sum::<f64>() / n as f64;
    let nf = n / 2;
    (0..=nf)
        .map(|k| {
            let w = -2.0 * std::f64::consts::PI * k as f64 / n as f64;
            let (mut re, mut im) = (0.0, 0.0);
            for (i, x) in v.iter().enumerate() {
                let (s, c) = (w * i as f64).sin_cos();
                re += (x - mean) * c;
                im += (x - mean) * s;
            }
            let a = (re * re + im * im).sqrt() * if k == 0 { 1.0 } else { 2.0 } / n as f64;
            [k as f64 / (n as f64 * dt), a]
        })
        .collect()
}

/// Color quantities a result has data for (with their display names): nodal displacement of FE
/// parts, von Mises stress, multiphysics temperature and the scalar node field.
fn r_fields(r: &CaseResult) -> Vec<(Field, String)> {
    let mut v = vec![];
    let f0 = r.frames.first();
    let has_nodes = f0.map(|f| !f.nodes.is_empty() || !f.mp.is_empty()).unwrap_or(false);
    if has_nodes {
        v.push((Field::Displacement, "displacement |u|".to_string()));
    }
    if r.frames.iter().any(|f| f.stress.iter().any(|s| s.iter().any(|x| *x != 0.0))) {
        v.push((Field::Stress, "von Mises stress".to_string()));
    }
    if f0.map(|f| !f.mp.is_empty()).unwrap_or(false) && r.channels.iter().any(|c| c.unit == "K") {
        v.push((Field::Temperature, "temperature".to_string()));
    }
    if f0.map(|f| !f.field.is_empty()).unwrap_or(false) {
        v.push((Field::Scalar, if r.field_name.is_empty() { "scalar field".to_string() } else { r.field_name.clone() }));
    }
    v
}

/// A complex response of one quantity assembled from its amplitude and phase spectra (and dB twin).
pub struct FreqGroup {
    pub comp: String,
    pub base: String,
    pub unit: String,
    pub f: Vec<f64>,
    pub z: Vec<[f64; 2]>,
    /// names of the spectra of the group (any of them selects it)
    pub members: Vec<String>,
}

/// Base name and kind (0 amplitude, 1 phase, 2 dB) of a spectrum name of a frequency study: "X amplitude",
/// "X phase", "X magnitude", and the impedance probes' "|Z|", "Z phase", "|Z| (dBΩ)".
fn spec_base(name: &str) -> Option<(String, u8)> {
    if let Some(b) = name.strip_suffix(" amplitude") {
        return Some((b.to_string(), 0));
    }
    if name == "|Z|" {
        return Some(("Z".into(), 0));
    }
    if name == "Z phase" {
        return Some(("Z".into(), 1));
    }
    if name == "|Z| (dBΩ)" {
        return Some(("Z".into(), 2));
    }
    if let Some(b) = name.strip_suffix(" phase") {
        return Some((b.to_string(), 1));
    }
    name.strip_suffix(" magnitude").map(|b| (b.to_string(), 2))
}

/// Responses of `r` that have a phase spectrum next to their amplitude (or dB magnitude) spectrum.
pub fn freq_groups(r: &CaseResult) -> Vec<FreqGroup> {
    let mut m: HashMap<(String, String), [Option<&omp::wbm_link::Spectrum>; 3]> = HashMap::new();
    let mut order: Vec<(String, String)> = vec![];
    for s in &r.spectra {
        let Some((b, k)) = spec_base(&s.name) else { continue };
        let key = (s.comp.clone(), b);
        if !m.contains_key(&key) {
            order.push(key.clone());
        }
        m.entry(key).or_default()[k as usize] = Some(s);
    }
    let mut out = vec![];
    for key in order {
        let [a, p, d] = m[&key];
        let Some(p) = p else { continue };
        let (amp, unit): (Vec<f64>, String) = match (a, d) {
            (Some(a), _) => (a.data.clone(), a.unit.clone()),
            (None, Some(d)) => (d.data.iter().map(|x| 10f64.powf(x / 20.0)).collect(), String::new()),
            _ => continue,
        };
        if amp.len() != p.data.len() {
            continue;
        }
        let z = amp.iter().zip(&p.data).map(|(a, ph)| [a * ph.to_radians().cos(), a * ph.to_radians().sin()]).collect();
        let f = p.freq.clone();
        let members = [a, Some(p), d].into_iter().flatten().map(|s| s.name.clone()).collect();
        out.push(FreqGroup { comp: key.0, base: key.1, unit, f, z, members });
    }
    out
}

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
//! Plot interactions (all plots, see `viewkit::plot`): drag pans, secondary-button drag zooms to a box,
//! Ctrl + wheel / pinch zooms, scrolling across an axis (below / left of the plot) zooms only that axis and scrolling along it pans, dragging along an axis scales it (zero always stays in view), double click resets; the wheel never pans a plot. The axis label of
//! every plot is a chip showing the displayed unit: click it to pick another unit of the family (data,
//! hover read-out and the Plots-tab CSV follow; the choice is kept per unit for the session). The
//! right-click menu of a plot offers "Show legend" and "X unit" / "Y unit" as well; the toolbars of
//! the Plots, Spectra and Curves tabs have a "legend" check box. The Animation tab only exists for
//! results with 3D geometry and frames to play.

use super::view3d::{DrawOpts, Field, View3D};
use omp::model::{CaseParam, CaseSetup, StudyKind};
use omp::opt::schema::{MonteCarloResult, OptimizationResult};
use omp::post::{
    CombinationRule, LoadCombinationResult, StressLinearizationResult, combine_load_cases,
    extract_mode_vectors, linearize_stress_path, mac_matrix,
};
use omp::run::{CaseResult, Snapshot};
use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Stroke, StrokeKind, Vec2};
use super::icons::{self, ui, views};
use super::viewkit::{self, Hover, Orders, UnitSel};
use egui_plot::LineStyle;
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

/// Plot mode inside `RTab::Plots`: standard time/sweep traces or 2D operating-point contour/carpet map.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PlotMode {
    #[default]
    TimeSweep,
    Contour2d,
}

/// Scalar reduction applied to a channel time series when building a 2D operating-point contour map.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum ContourStat {
    #[default]
    Final,
    Max,
    Min,
    Mean,
    Rms,
}

impl ContourStat {
    pub const ALL: [ContourStat; 5] = [
        ContourStat::Final,
        ContourStat::Max,
        ContourStat::Min,
        ContourStat::Mean,
        ContourStat::Rms,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Final => "Final",
            Self::Max => "Max",
            Self::Min => "Min",
            Self::Mean => "Mean",
            Self::Rms => "RMS",
        }
    }

    /// Evaluates this statistic over the finite samples of `data`.
    pub fn eval(self, data: &[f64]) -> Option<f64> {
        match self {
            Self::Final => data.iter().rev().copied().find(|v| v.is_finite()),
            Self::Max => data.iter().copied().filter(|v| v.is_finite()).reduce(f64::max),
            Self::Min => data.iter().copied().filter(|v| v.is_finite()).reduce(f64::min),
            Self::Mean => {
                let (mut sum, mut n) = (0.0, 0usize);
                for &v in data {
                    if v.is_finite() {
                        sum += v;
                        n += 1;
                    }
                }
                (n > 0).then(|| sum / n as f64)
            }
            Self::Rms => {
                let (mut sum2, mut n) = (0.0, 0usize);
                for &v in data {
                    if v.is_finite() {
                        sum2 += v * v;
                        n += 1;
                    }
                }
                (n > 0).then(|| (sum2 / n as f64).sqrt())
            }
        }
    }
}

/// Z-axis quantity selected for the 2D Contour / Carpet Map.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ContourZ {
    Channel(String, String),
    Metric(String, String),
}

impl ContourZ {
    pub fn comp(&self) -> &str {
        match self {
            Self::Channel(c, _) | Self::Metric(c, _) => c.as_str(),
        }
    }

    pub fn name(&self) -> &str {
        match self {
            Self::Channel(_, n) | Self::Metric(_, n) => n.as_str(),
        }
    }

    pub fn is_metric(&self) -> bool {
        matches!(self, Self::Metric(_, _))
    }

    pub fn label(&self, unit: &str) -> String {
        let prefix = if self.is_metric() { "Metric · " } else { "" };
        if unit.trim().is_empty() || unit.trim() == "-" {
            format!("{prefix}{}: {}", self.comp(), self.name())
        } else {
            format!("{prefix}{}: {} [{unit}]", self.comp(), self.name())
        }
    }
}

struct ContourSample {
    x: f64,
    y: f64,
    z: f64,
    case_idx: usize,
    case_name: String,
}

struct ContourLevel {
    value: f64,
    t: f32,
    /// Segments in normalized `(u, v) in [0, 1]^2` plot coordinates (`v = 0` bottom, `v = 1` top).
    segs: Vec<([f32; 2], [f32; 2])>,
    label_pos: Option<[f32; 2]>,
}

struct ContourCache {
    key: u64,
    tex: egui::TextureHandle,
    gx: usize,
    gy: usize,
    /// Row-major `iy * gx + ix` (`iy = 0` is `y_min`, `iy = gy - 1` is `y_max`).
    grid: Vec<f64>,
    samples: Vec<ContourSample>,
    x_range: (f64, f64),
    y_range: (f64, f64),
    z_range: (f64, f64),
    z_unit: String,
    is_tensor_grid: bool,
    levels: Vec<ContourLevel>,
}

/// State of the 2D operating-point contour / carpet plot in `RTab::Plots`.
pub struct Contour2dState {
    pub x_param: usize,
    pub y_param: usize,
    pub z_sel: Option<ContourZ>,
    pub stat: ContourStat,
    pub cmap: wbm::render::Colormap,
    pub n_levels: usize,
    pub show_markers: bool,
    pub show_labels: bool,
    pan: [f64; 2],
    zoom: f64,
    selected_case: Option<usize>,
    z_search: String,
    cache: Option<ContourCache>,
}

impl Default for Contour2dState {
    fn default() -> Self {
        Self {
            x_param: 0,
            y_param: 1,
            z_sel: None,
            stat: ContourStat::Final,
            cmap: wbm::render::Colormap::Turbo,
            n_levels: 6,
            show_markers: true,
            show_labels: true,
            pan: [0.0, 0.0],
            zoom: 1.0,
            selected_case: None,
            z_search: String::new(),
            cache: None,
        }
    }
}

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
    Nozzle,
    PdeField,
    Magnetics,
    Circuit,
    Timing,
    Plc,
    Motor,
    Mechanics,
    Thermal,
    Chemistry,
    Vehicle,
    Sensors,
    Audio,
    Table,
    Log,
    DesignSpace,
}

/// State for the compact Structural Post-Processing utility (ASME Sec. VIII linearization,
/// load-case combination, and Modal Assurance Criterion matrix) in the results inspector.
pub struct StructPostState {
    /// Detached Structural Post-Processing window visibility.
    open: bool,
    // ASME Sec. VIII Div. 2 Stress Classification Line (SCL)
    scl_start: [f64; 3],
    scl_end: [f64; 3],
    scl_samples: usize,
    scl_mem_mpa: f64,
    scl_bend_mpa: f64,
    scl_peak_mpa: f64,
    scl_result: Option<Result<StressLinearizationResult, String>>,
    // Multi-case load combination
    comb_rule: CombinationRule,
    comb_factors: Vec<f64>,
    comb_result: Option<Result<LoadCombinationResult, String>>,
    // MAC matrix comparison
    mac_case_a: usize,
    mac_case_b: usize,
    mac_matrix: Option<(String, String, Vec<f64>, Vec<f64>, Vec<Vec<f64>>)>,
    /// Status banner for CSV export/copy inside the Structural Post window.
    export_status: Option<(bool, String)>,
}

impl Default for StructPostState {
    fn default() -> Self {
        Self {
            open: false,
            scl_start: [0.0, 0.0, -0.01],
            scl_end: [0.0, 0.0, 0.01],
            scl_samples: 51,
            scl_mem_mpa: 100.0,
            scl_bend_mpa: 45.0,
            scl_peak_mpa: 15.0,
            scl_result: None,
            comb_rule: CombinationRule::Linear,
            comb_factors: Vec::new(),
            comb_result: None,
            mac_case_a: 0,
            mac_case_b: 1,
            mac_matrix: None,
            export_status: None,
        }
    }
}

impl StructPostState {
    fn reset(&mut self) {
        self.scl_result = None;
        self.comb_factors.clear();
        self.comb_result = None;
        self.mac_matrix = None;
        self.export_status = None;
    }
}

pub struct ResultsView {
    pub selected: BTreeSet<(String, String)>,
    pub case_on: Vec<bool>,
    pub tab: RTab,
    /// set by the "reset views" button: the plots of the Plots tab return to their automatic bounds
    reset_plots: bool,
    pub frame: usize,
    pub playing: bool,
    /// wrap to the first frame when playback reaches the last one (default on)
    pub loop_play: bool,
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
    /// 3D field viewer (lazy-boxed on first open)
    fields: Option<Box<super::fields::FieldView>>,
    /// harmonic animation of frequency-domain results (lazy-boxed on first open)
    harm: Option<Box<super::harmonic::HarmonicView>>,
    /// gas network flow view (lazy-boxed on first open)
    flow: Option<Box<super::flow::FlowView>>,
    /// combustion engine cylinders: p–V diagram, indicators over the crank angle, table (lazy-boxed)
    engine: Option<Box<super::engine_view::EngineView>>,
    /// flow fields of the CFD domains (lazy-boxed on first open)
    cfd: Option<Box<super::cfd_view::CfdView>>,
    /// CFD domains, their objects and flow planes in the Animation tab (lazy-boxed)
    cfd3: Option<Box<super::cfd3d::Cfd3d>>,
    /// 2D / 3D rocket nozzle fields: the Nozzle tab and the nozzle in the Animation (lazy-boxed)
    nozzle: Option<Box<super::nozzle_view::NozzleView>>,
    /// 2D finite-element PDE node fields (`pde_field_2d`): the PDE tab (lazy-boxed)
    pde: Option<Box<super::pde_view::PdeView>>,
    /// arc-length static: Plots use the load factor λ as x axis (else the path point)
    pub arc_lambda_x: bool,
    /// 2D/axi magnetic fields and hysteresis loops (lazy-boxed on first open)
    mag: Option<Box<super::mag_view::MagView>>,
    /// magnetics overlays in the 3D Animation (2D planar, 2D axisymmetric, 3D coils/probes, actuators; lazy-boxed)
    mag3: Option<Box<super::mag3d::MagOverlay3d>>,
    /// digital timing / logic analyzer view (lazy-boxed on first open)
    timing: Option<Box<super::timing_view::TimingView>>,
    /// IEC 61131-3 PLC Ladder / SFC / I/O monitor (lazy-boxed on first open)
    plc: Option<Box<super::plc_view::PlcView>>,
    /// electrical schematic, electric machines and mechanical power-flow views (lazy-boxed)
    circuit: Option<Box<super::circuit_view::CircuitView>>,
    motor: Option<Box<super::motor_view::MotorView>>,
    mechanics: Option<Box<super::mech_view::MechView>>,
    /// heat network and coolant loops on the model map (lazy-boxed)
    thermal: Option<Box<super::thermal_view::ThermView>>,
    /// vehicles by subsystem: plan view, dashboard and quantities (lazy-boxed)
    vehicle: Option<Box<super::vehicle_view::VehicleView>>,
    /// raw camera RGBA/depth frames and LiDAR point clouds (`CaseResult::sensor_raw`; lazy-boxed)
    sensor: Option<Box<super::sensor_view::SensorView>>,
    /// frame of the Animation tab with the deformable terrain accumulated up to it: ((case, frame, frames), snapshot)
    soil_snap: Option<((usize, usize, usize), Snapshot)>,
    /// deformable terrain accumulated up to the frame shown last (stepped forward frame by frame)
    soil_acc: omp::run::SoilAccum,
    /// temperature range of the shown run: ((frames address, frame count), range)
    t_range_cache: std::cell::Cell<Option<((usize, usize), (f32, f32))>>,
    /// largest force / moment / contact vectors of the shown run: (key of run and settings, maxima)
    arrow_max: std::cell::Cell<Option<(u64, (f64, f64, f64))>>,
    /// audio clips of acoustic results (boxed off `ResultsView` stack frame)
    pub audio: Box<super::audio::AudioView>,
    /// spectra shown in the Spectra tab: (component, name)
    pub spec_sel: BTreeSet<(String, String)>,
    /// amplitude spectra, or Bode / Nyquist plots of amplitude + phase pairs
    pub spec_mode: SpecMode,
    /// reference of the transfer functions of the Bode / Nyquist plots: (component, base name)
    spec_ref: Option<(String, String)>,
    /// RMS / ripple / THD read-outs below the plots
    pub ee_on: bool,
    ee: viewkit::EeCache,
    /// x–y curves of chemistry studies (Curves tab; lazy-boxed)
    curves: Option<Box<super::curves::CurveView>>,
    /// chemistry results: species histories, composition, sweeps (Chemistry tab; lazy-boxed)
    chem: Option<Box<super::chem_view::ChemView>>,
    /// optimization / DOE / Monte Carlo design-space post-processor (boxed off `ResultsView` stack frame)
    pub opt_view: Box<super::opt_view::DesignSpaceView>,
    /// the Design Space summary sidebar is shown (clicking the open Design Space tab toggles it)
    ds_tree: bool,
    /// live log of the run in progress: (case name, time-stamped line)
    pub live: Vec<(String, String)>,
    /// case tab selected in the log (None: all cases) and the cached (line count, (warnings, errors) per case)
    log_tab: Option<String>,
    log_counts: (usize, Vec<(u32, u32)>),
    /// progress of the run in progress: (case name, fraction done)
    pub live_progress: Vec<(String, f32)>,
    /// a run is in progress: the results shown are partial (previews of the running cases)
    running: bool,
    /// channel tree grouped by quantity type (position, velocity, force, ...), else by component
    pub by_type: bool,
    /// view mode inside `RTab::Plots` (Time / Sweep vs 2D Contour / Carpet Map)
    pub plot_mode: PlotMode,
    /// settings and cached grid/texture for the 2D Operating-Point Contour / Carpet Map
    pub contour: Contour2dState,
    /// snapshot of project numeric case parameters for 2D contour axis selection
    case_params: Vec<CaseParam>,
    /// snapshot of project case names for index fallback
    case_names: Vec<String>,
    /// video / GIF / PNG frame export of the animations (see [`playback`](ResultsView::playback))
    export: anim_export::State,
    /// dialog of the render export (headless renderer) of the 3D animation tab
    render_export: super::render_export::RenderExport,
    /// compact structural post-processing utility (ASME / load comb / MAC)
    struct_post: StructPostState,
    /// robotics TCP trajectory & live continuum/contact HUD overlay state
    robotics_ov: super::robotics_viz::RoboticsOverlayState,
    /// Per-tab isolated search filters (self.filter serves Plots channel tree)
    filter_parts: String,
    filter_spectra: String,
    filter_contour: String,
    filter_summary: String,
    filter_log: String,
    spec_ref_search: String,
    /// Component hovered in the Animation parts tree (highlighted in Raster mode)
    hover_part_comp: Option<u32>,
    /// Deferred camera focus request from the Animation parts tree context menu
    pending_focus_part: Option<super::view3d::PartKey>,
    /// Plot enhancements: X-vs-Y channel plotting, subplot splitting, log-Y axis, dual A/B cursors
    xy_mode: bool,
    xy_x_chan: Option<(String, String)>,
    split_subplots: bool,
    log_y: bool,
    cursors_on: bool,
    cursor_a: Option<f64>,
    cursor_b: Option<f64>,
    cursor_drag: Option<u8>,
    /// Summary table sorting (0=Component, 1=Name, 2=Unit, 3=First case value)
    summary_sort_col: usize,
    summary_sort_asc: bool,
    /// Log severity filter: 0 = all, 1 = warnings & errors, 2 = errors only
    log_sev_filter: u8,
    /// CSV export mode & last I/O status banner `(is_ok, message)`
    csv_single_table: bool,
    io_status: Option<(bool, String)>,
    /// Cached FFT spectra keyed by `(case_idx, channel_idx, time_ptr, sample_len)`
    fft_cache: HashMap<(usize, usize, usize, usize), Vec<[f64; 2]>>,
    /// Cached dominant fundamental frequency for `orders_controls`
    fundamental_cache: Option<((String, String, usize, usize), Option<f64>)>,
}

/// Judges a (time-stamped) log line: 2 = error, 1 = warning, 3 = progress / time-step line (dimmed),
/// 4 = section header (a phase that starts, the study header), 5 = a step that finished, 0 = plain.
pub fn log_kind(l: &str) -> u8 {
    let t = l.split_once("] ").map(|x| x.1).unwrap_or(l).trim_start();
    let low = t.to_lowercase();
    if low.starts_with("error") || low.contains(": error") || low.contains("failed") || low.starts_with("cancelled") || low.contains("cancelled at") {
        2
    } else if low.starts_with("warning") || low.contains(": warning") || low.contains("warning(s)") {
        1
    } else if low.contains(" %") || low.contains("% ") || low.starts_with("frequency ") && low.contains("post-processed") || (low.contains("step") && low.contains(" of ") && low.contains("t =")) || low.contains("frames stored") && low.contains("time stepping") {
        3
    } else if low.contains("study of '") || low.starts_with("outputs (") || low.ends_with(" …") || low.ends_with("...") {
        4
    } else if low.contains("passed") || low.contains(" done") || low.contains("finished") || low.contains("reached") || low.contains("initialized in") || low.contains("modes found") || low.contains("analysis done") {
        5
    } else {
        0
    }
}

/// Wall-clock part of a line's stamp ("HH:MM:SS.mmm"; empty without one), the sort key that interleaves
/// the logs of parallel cases.
fn wall_stamp(l: &str) -> &str {
    match l.strip_prefix('[').and_then(|r| r.split_once([' ', ']'])) {
        Some((w, _)) if w.len() == 12 => w,
        _ => "",
    }
}

/// `l` with the case name after its time stamp: "[stamp] case: text".
fn tag_case(l: &str, case: &str) -> String {
    match l.split_once("] ") {
        Some((a, b)) if a.starts_with('[') => format!("{a}] {case}: {b}"),
        _ => format!("{case}: {l}"),
    }
}

/// Color of a log line of kind [`log_kind`] (`None`: the default text color); the theme's error,
/// warning and accent colors, a green for finished steps and the weak text color for progress.
pub fn log_color(kind: u8, ui: &egui::Ui) -> Option<Color32> {
    let dark = ui.visuals().dark_mode;
    match kind {
        2 => Some(super::theme::error(dark)),
        1 => Some(super::theme::warn(dark)),
        3 => Some(ui.visuals().weak_text_color()),
        4 => Some(super::theme::accent(dark)),
        5 => Some(super::theme::success(dark)),
        _ => None,
    }
}

/// Human-readable study kind name (avoids raw `Debug` formatting in headers).
fn study_kind_label(kind: StudyKind) -> &'static str {
    match kind {
        StudyKind::Transient => "Transient",
        StudyKind::Static => "Static",
        StudyKind::Modal => "Modal",
        StudyKind::Buckling => "Buckling",
        StudyKind::Frequency => "Frequency Response",
        StudyKind::DcSweep => "DC Sweep",
    }
}

/// True when any structural post-processing tool applies (FEA stress, multi-case load combination, or 2+ modal cases).
fn has_structural_post(results: &[CaseResult]) -> bool {
    let has_stress = results.iter().any(|r| {
        r.frames.iter().any(|f| f.stress.iter().any(|s| s.iter().any(|x| x.is_finite() && *x != 0.0)))
    });
    let modal_count = results.iter().filter(|r| !r.modes.is_empty()).count();
    has_stress || results.len() >= 2 || modal_count >= 2
}

/// One line of a run log, colored by its kind: the time stamp is always dimmed, errors are red,
/// warnings amber, section headers accented (and bold), finished steps green, progress lines weak.
pub fn log_label(ui: &mut egui::Ui, l: &str) {
    use egui::text::{LayoutJob, TextFormat};
    let kind = log_kind(l);
    let font = egui::TextStyle::Monospace.resolve(ui.style());
    let font = egui::FontId::monospace((font.size * 0.9).max(super::theme::FONT_MIN));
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
        ui.painter().line_segment([r.left_top() + egui::vec2(-4.0, 1.0), r.left_bottom() + egui::vec2(-4.0, -1.0)], egui::Stroke::new(2.0, color));
    }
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
            loop_play: true,
            speed: 1.0,
            play_t: 0.0,
            mode: 0,
            mode_phase: 0.0,
            anim_case: 0,
            view: View3D::default(),
            filter: String::new(),
            fft: false,
            forces: ForceOpts::default(),
            fields: None,
            harm: None,
            flow: None,
            engine: None,
            cfd: None,
            cfd3: None,
            nozzle: None,
            pde: None,
            arc_lambda_x: true,
            mag: None,
            mag3: None,
            timing: None,
            plc: None,
            circuit: None,
            motor: None,
            mechanics: None,
            thermal: None,
            vehicle: None,
            sensor: None,
            soil_snap: None,
            soil_acc: Default::default(),
            t_range_cache: Default::default(),
            arrow_max: Default::default(),
            audio: Box::new(Default::default()),
            spec_sel: BTreeSet::new(),
            spec_mode: SpecMode::Amplitude,
            spec_ref: None,
            ee_on: false,
            ee: Default::default(),
            curves: None,
            chem: None,
            opt_view: Box::new(Default::default()),
            ds_tree: true,
            live: vec![],
            log_tab: None,
            log_counts: (0, vec![]),
            live_progress: vec![],
            running: false,
            by_type: true,
            plot_mode: PlotMode::TimeSweep,
            contour: Contour2dState::default(),
            case_params: vec![],
            case_names: vec![],
            export: Default::default(),
            render_export: Default::default(),
            struct_post: StructPostState::default(),
            robotics_ov: Default::default(),
            filter_parts: String::new(),
            filter_spectra: String::new(),
            filter_contour: String::new(),
            filter_summary: String::new(),
            filter_log: String::new(),
            spec_ref_search: String::new(),
            hover_part_comp: None,
            pending_focus_part: None,
            xy_mode: false,
            xy_x_chan: None,
            split_subplots: false,
            log_y: false,
            cursors_on: false,
            cursor_a: None,
            cursor_b: None,
            cursor_drag: None,
            summary_sort_col: 0,
            summary_sort_asc: true,
            log_sev_filter: 0,
            csv_single_table: false,
            io_status: None,
            fft_cache: HashMap::new(),
            fundamental_cache: None,
        }
    }
}

fn force_col(dark: bool) -> Color32 {
    super::theme::series_line(1, dark)
}
fn contact_col(dark: bool) -> Color32 {
    super::theme::series_line(2, dark)
}
fn moment_col(dark: bool) -> Color32 {
    super::theme::series_line(3, dark)
}
fn force_text_col(dark: bool) -> Color32 {
    super::theme::series_text(1, dark)
}
fn contact_text_col(dark: bool) -> Color32 {
    super::theme::series_text(2, dark)
}
fn moment_text_col(dark: bool) -> Color32 {
    super::theme::series_text(3, dark)
}

/// Search match: every word of `filter` (case-insensitive) occurs in one of `parts`.
fn matches_filter(filter: &str, parts: &[&str]) -> bool {
    let f = filter.to_lowercase();
    f.split_whitespace().all(|w| parts.iter().any(|p| p.to_lowercase().contains(w)))
}

impl ResultsView {
    // ---- Lazy-boxed domain sub-view accessors ----

    fn flow_for_mut(&mut self, r: &CaseResult) -> &mut super::flow::FlowView {
        self.flow.get_or_insert_with(|| {
            let mut v = Box::new(super::flow::FlowView::default());
            v.reset_sel(r);
            v
        })
    }

    fn engine_for_mut(&mut self, r: &CaseResult) -> &mut super::engine_view::EngineView {
        self.engine.get_or_insert_with(|| {
            let mut v = Box::new(super::engine_view::EngineView::default());
            v.reset(r);
            v
        })
    }

    fn cfd_mut(&mut self) -> &mut super::cfd_view::CfdView {
        self.cfd.get_or_insert_with(Default::default)
    }

    fn cfd3_mut(&mut self) -> &mut super::cfd3d::Cfd3d {
        self.cfd3.get_or_insert_with(Default::default)
    }

    fn nozzle_mut(&mut self) -> &mut super::nozzle_view::NozzleView {
        self.nozzle.get_or_insert_with(Default::default)
    }

    fn pde_mut(&mut self) -> &mut super::pde_view::PdeView {
        self.pde.get_or_insert_with(Default::default)
    }

    fn mag_mut(&mut self) -> &mut super::mag_view::MagView {
        self.mag.get_or_insert_with(Default::default)
    }

    fn timing_for_mut(&mut self, results: &[CaseResult]) -> &mut super::timing_view::TimingView {
        self.timing.get_or_insert_with(|| {
            let mut v = Box::new(super::timing_view::TimingView::default());
            v.reset(results);
            v
        })
    }

    fn plc_mut(&mut self) -> &mut super::plc_view::PlcView {
        self.plc.get_or_insert_with(Default::default)
    }

    fn circuit_mut(&mut self) -> &mut super::circuit_view::CircuitView {
        self.circuit.get_or_insert_with(Default::default)
    }

    fn motor_mut(&mut self) -> &mut super::motor_view::MotorView {
        self.motor.get_or_insert_with(Default::default)
    }

    fn mechanics_mut(&mut self) -> &mut super::mech_view::MechView {
        self.mechanics.get_or_insert_with(Default::default)
    }

    fn thermal_mut(&mut self) -> &mut super::thermal_view::ThermView {
        self.thermal.get_or_insert_with(Default::default)
    }

    fn vehicle_mut(&mut self) -> &mut super::vehicle_view::VehicleView {
        self.vehicle.get_or_insert_with(Default::default)
    }

    fn sensor_mut(&mut self) -> &mut super::sensor_view::SensorView {
        self.sensor.get_or_insert_with(Default::default)
    }

    fn ensure_curves<'a>(slot: &'a mut Option<Box<super::curves::CurveView>>, results: &[CaseResult]) -> &'a mut super::curves::CurveView {
        slot.get_or_insert_with(|| {
            let mut v = Box::new(super::curves::CurveView::default());
            v.reset(results);
            v
        })
    }

    fn ensure_chem<'a>(slot: &'a mut Option<Box<super::chem_view::ChemView>>, results: &[CaseResult]) -> &'a mut super::chem_view::ChemView {
        slot.get_or_insert_with(|| {
            let mut v = Box::new(super::chem_view::ChemView::default());
            v.reset(results);
            v
        })
    }

    /// Updates the cached numeric case parameters from `project.cases` for the 2D Contour / Carpet Map.
    /// Call right before [`ResultsView::show`].
    pub fn set_cases(&mut self, cases: &CaseSetup) {
        if self.case_params != cases.params {
            self.case_params = cases.params.clone();
            self.contour.cache = None;
        }
        let names_differ = self.case_names.len() != cases.cases.len()
            || self.case_names.iter().zip(&cases.cases).any(|(a, b)| a != &b.name);
        if names_differ {
            self.case_names = cases.cases.iter().map(|c| c.name.clone()).collect();
            self.contour.cache = None;
        }
    }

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
        if r.kind == StudyKind::Frequency && !r.harmonics.is_empty() {
            let h = self.harm.get_or_insert_with(Default::default);
            h.freq = h.freq.min(r.harmonics.len().saturating_sub(1));
            h.sync_cmap(&mut self.view.cmap);
        } else if let Some(h) = &mut self.harm {
            h.freq = h.freq.min(r.harmonics.len().saturating_sub(1));
        }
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
        self.struct_post.reset();
        self.export.reset_range();
        self.frame = results.first().filter(|r| r.kind == StudyKind::Static).map(|r| r.time.len().saturating_sub(1)).unwrap_or(0);
        self.ee.clear();
        self.spec_ref = None;
        self.play_t = 0.0;
        self.mode = 0;
        self.anim_case = 0;
        self.view.fitted = false;
        // Release all lazy-boxed domain sub-views so unused viewers occupy zero heap memory.
        self.fields = None;
        self.harm = None;
        self.flow = None;
        self.engine = None;
        self.cfd = None;
        self.cfd3 = None;
        self.nozzle = None;
        self.pde = None;
        self.mag = None;
        self.mag3 = None;
        self.timing = None;
        self.circuit = None;
        self.motor = None;
        self.mechanics = None;
        self.thermal = None;
        self.vehicle = None;
        self.sensor = None;
        self.curves = None;
        self.chem = None;
        let Some(r) = results.first() else { return };
        self.selected.retain(|(c, n)| r.channels.iter().any(|ch| &ch.comp == c && &ch.name == n));
        self.view.hidden_parts.retain(|k| {
            r.visuals.iter().any(|v| super::view3d::part_key(v) == *k)
                || r.cfd.as_ref().is_some_and(|c| {
                    c.domains.iter().any(|d| {
                        d.shapes.iter().any(|s| *k == super::view3d::PartKey::Named { comp: s.id, name: s.comp.clone() })
                            || d.probes3.iter().any(|p| *k == super::view3d::PartKey::Named { comp: p.id, name: p.comp.clone() })
                    })
                })
        });
        self.hover_part_comp = None;
        self.pending_focus_part = None;

        // every plotted quantity starts hidden: the tree on the left (grouped by quantity type) switches
        // whole groups or single quantities on; a selection of the previous run stays for the channels it still has
        self.pick_spectra(results);
        if r.kind == StudyKind::Frequency && !r.harmonics.is_empty() {
            let h = self.harm.get_or_insert_with(Default::default);
            h.freq = h.freq.min(r.harmonics.len().saturating_sub(1));
            h.sync_cmap(&mut self.view.cmap);
            let hf = super::harmonic::fields(r);
            if !hf.iter().any(|x| x.0 == h.field) {
                h.field = hf.first().map(|x| x.0).unwrap_or(super::harmonic::HField::None);
            }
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
        self.view.field = [Field::Scalar, Field::EField, Field::MagB, Field::Temperature, Field::Displacement].into_iter().find(|f| avail.contains(f)).unwrap_or(Field::None);
        self.playing = r.kind == StudyKind::Modal;
        // schematic views of results without 3D geometry, in the order of preference
        let schematic = |r: &CaseResult| -> Option<RTab> {
            if r.flow.is_some() && !r.flow_frames.is_empty() {
                Some(RTab::Flow)
            } else if super::mag_view::has_data(r) && r.mag.as_ref().is_some_and(|m| !m.domains.is_empty()) {
                Some(RTab::Magnetics)
            } else if super::thermal_view::has_loop(r) {
                Some(RTab::Thermal)
            } else if super::circuit_view::has_data(r) {
                Some(RTab::Circuit)
            } else if omp::mag::viz::has_primary_mag(&r.mag, &r.mag_3d) {
                Some(RTab::Magnetics)
            } else if super::mech_view::has_data(r) {
                Some(RTab::Mechanics)
            } else if super::thermal_view::has_data(r) {
                Some(RTab::Thermal)
            } else {
                None
            }
        };
        // valvetrain visuals alone do not make an animation-first run
        let has_vis = r.visuals.iter().any(|v| !matches!(v, omp::assemble::Visual::Valvetrain { .. }));
        self.tab = match r.kind {
            StudyKind::Modal | StudyKind::Buckling => {
                if !has_vis && super::mech_view::has_data(r) { RTab::Mechanics } else { RTab::Modes }
            }
            StudyKind::Frequency => {
                if super::mag_view::has_data(r) && r.mag.as_ref().is_some_and(|m| !m.domains.is_empty()) && r.circ.is_none() {
                    RTab::Magnetics
                } else if super::circuit_view::has_data(r) {
                    RTab::Circuit
                } else if r.spectra.is_empty() && !has_vis {
                    schematic(r).unwrap_or(RTab::Spectra)
                } else {
                    RTab::Spectra
                }
            }
            StudyKind::Static => {
                if arc_load_factor(r).is_some() && has_animation(r) {
                    // arc-length path: one frame per converged point, shown as an animation
                    RTab::Animation
                } else if !has_vis && super::pde_view::has_data(r) {
                    RTab::PdeField
                } else if !has_vis {
                    schematic(r).unwrap_or(RTab::Table)
                } else {
                    RTab::Table
                }
            }
            StudyKind::Transient => {
                if super::cfd_view::has_data(r) {
                    RTab::Cfd
                } else if super::motor_view::has_data(r) {
                    RTab::Motor
                } else if !has_vis {
                    if super::nozzle_view::has_data(r) {
                        RTab::Nozzle
                    } else if super::mag_view::has_data(r) && r.mag.as_ref().is_some_and(|m| !m.domains.is_empty()) {
                        RTab::Magnetics
                    } else if super::engine_view::has_data(r) {
                        RTab::Engine
                    } else if r.flow.is_some() && !r.flow_frames.is_empty() {
                        RTab::Flow
                    } else if super::thermal_view::has_loop(r) {
                        RTab::Thermal
                    } else if super::circuit_view::has_data(r) {
                        RTab::Circuit
                    } else if omp::mag::viz::has_primary_mag(&r.mag, &r.mag_3d) {
                        RTab::Magnetics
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
            StudyKind::DcSweep => {
                if super::circuit_view::has_data(r) {
                    RTab::Circuit
                } else if super::curves::has_curves(results) {
                    RTab::Curves
                } else {
                    RTab::Table
                }
            }
        };
        if self.tab == RTab::Plots && super::vehicle_view::has_data(r) {
            self.tab = RTab::Vehicle;
        }
        // 2D PDE components: the field first (their Modal / Frequency studies have no mode shapes or spectra tab content)
        if !has_vis && super::pde_view::has_data(r) && matches!(self.tab, RTab::Plots | RTab::Modes | RTab::Spectra | RTab::Table) {
            self.tab = RTab::PdeField;
        }
        // views of the schematic data need it
        if (self.tab == RTab::Circuit && !super::circuit_view::has_data(r))
            || (self.tab == RTab::Timing && !super::timing_view::has_data(r))
            || (self.tab == RTab::Plc && !super::plc_view::has_data(r))
            || (self.tab == RTab::Magnetics && !super::mag_view::has_data(r))
            || (self.tab == RTab::Motor && !super::motor_view::has_data(r))
            || (self.tab == RTab::Mechanics && !super::mech_view::has_data(r))
            || (self.tab == RTab::Thermal && !super::thermal_view::has_data(r))
            || (self.tab == RTab::Vehicle && !super::vehicle_view::has_data(r))
            || (self.tab == RTab::Sensors && !super::sensor_view::has_data(r))
        {
            self.tab = if !has_vis { RTab::Plots } else { RTab::Animation };
        }
        self.audio.reset();
        self.view.mag3d.active_domain = None;
        self.soil_snap = None;
        self.soil_acc = Default::default();
        self.t_range_cache.set(None);
        self.arrow_max.set(None);
        self.contour.cache = None;
        self.contour.pan = [0.0, 0.0];
        self.contour.zoom = 1.0;
        self.contour.selected_case = None;
        self.fft_cache.clear();
        self.fundamental_cache = None;
        self.cursor_a = None;
        self.cursor_b = None;
        self.cursor_drag = None;
        if self.tab == RTab::Modes && !tab_available(RTab::Modes, results) {
            self.tab = RTab::Plots;
        }
        if !r.spectra.is_empty()
            && (r.channels.is_empty() || r.visuals.is_empty())
            && !matches!(
                self.tab,
                RTab::Flow | RTab::Magnetics | RTab::Circuit | RTab::Mechanics | RTab::Thermal | RTab::Cfd | RTab::Nozzle | RTab::PdeField | RTab::Engine | RTab::Motor | RTab::Vehicle | RTab::Chemistry
            )
        {
            self.tab = RTab::Spectra;
        }
        // Bode plots for amplitude / phase pairs of a frequency study
        self.spec_mode = if r.kind == StudyKind::Frequency && !freq_groups(r).is_empty() { SpecMode::Bode } else { SpecMode::Amplitude };
        if super::curves::has_curves(results)
            && r.channels.is_empty()
            && !matches!(
                self.tab,
                RTab::Flow | RTab::Circuit | RTab::Thermal | RTab::Nozzle | RTab::PdeField | RTab::Magnetics | RTab::Mechanics | RTab::Engine | RTab::Motor | RTab::Vehicle | RTab::Cfd
            )
        {
            self.tab = RTab::Curves;
        }
        // chemistry studies and stirred reactors: the dedicated viewer first (unless a flow / CFD / circuit / 3D view applies)
        if super::chem_view::has_data(results) && r.flow.is_none() && r.visuals.is_empty() && !super::cfd_view::has_data(r) && !super::circuit_view::has_data(r) {
            self.tab = RTab::Chemistry;
        }
        // topology optimization studies: open straight to the Topology Morph inspector
        if let Some((ti, study)) = results
            .iter()
            .enumerate()
            .find_map(|(i, c)| c.topopt.as_ref().map(|t| (i, t)))
        {
            self.opt_view.sync_topopt(Some(study));
            if r.flow.is_none() && r.visuals.is_empty() {
                self.anim_case = ti;
                self.tab = RTab::DesignSpace;
            }
        } else {
            self.opt_view.sync_topopt(None);
        }
        if self.tab != RTab::DesignSpace && !tab_available(self.tab, results) {
            self.tab = fallback_tab(results);
        }
    }

    /// Stops everything that plays or captures: the animation, a running frame export and the audio
    /// player. Called when the model is switched or the Results view is left.
    pub fn pause(&mut self) {
        self.playing = false;
        self.export.cancel();
        self.audio.stop();
        self.opt_view.topopt.pause();
    }

    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        results: &[CaseResult],
        running: bool,
        opt_results: &[Arc<OptimizationResult>],
        mc_results: &[Arc<MonteCarloResult>],
        topopt_result: Option<&omp::topopt::TopOptStudyResult>,
    ) -> Option<super::opt_view::DesignSpaceAction> {
        self.running = running;
        self.export.render_ok = false;
        self.export.view_3d = false;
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
                ui.add(egui::Button::new((RichText::new("No results yet — press").size(18.0).weak(), icons::atom_sized(ui::PLAY, 18.0), RichText::new("Run.").size(18.0).weak())).frame(false).sense(egui::Sense::hover()));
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
        let can_contour = results.len() >= 2 && self.case_params.len() >= 2;
        if !can_contour && self.plot_mode == PlotMode::Contour2d {
            self.plot_mode = PlotMode::TimeSweep;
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
        if self.tab != RTab::DesignSpace || self.ds_tree {
            egui::Panel::left("res_tree")
                .default_size(290.0)
                .resizable(true)
                .show(ui, |ui| self.tree(ui, results, opt_results, mc_results, topopt_result));
        }
        ui.scope(|ui| {
            let sp = ui.spacing_mut();
            sp.item_spacing = egui::vec2(4.0, 3.0);
            sp.button_padding = egui::vec2(6.0, 3.0);
            ui.horizontal_wrapped(|ui| {
                for (t, icon, name) in [
                    (RTab::Plots, views::PLOT, "Plots"),
                    (RTab::Animation, views::ANIMATION, "Animation"),
                    (RTab::Vehicle, views::VEHICLE, "Vehicle"),
                    (RTab::Flow, views::FLOW, "Flow"),
                    (RTab::Engine, views::ENGINE, "Engine"),
                    (RTab::Cfd, ui::PHYS_CFD, "CFD"),
                    (RTab::Nozzle, views::NOZZLE, "Nozzle"),
                    (RTab::PdeField, views::FIELD, "PDE Field"),
                    (RTab::Magnetics, views::MAGNET, "Magnetics"),
                    (RTab::Circuit, views::BOLT, "Circuit"),
                    (RTab::Timing, views::TIMING, "Timing"),
                    (RTab::Plc, views::TIMING, "PLC"),
                    (RTab::Motor, views::MOTOR, "Motor"),
                    (RTab::Mechanics, views::MECHANICS, "Mechanics"),
                    (RTab::Thermal, views::THERMOMETER, "Thermal"),
                    (RTab::Chemistry, ui::PHYS_CHEMISTRY, "Chemistry"),
                    (RTab::Modes, views::MODES, "Modes"),
                    (RTab::Spectra, views::SPECTRUM, "Spectra"),
                    (RTab::Curves, views::CURVES, "Curves"),
                    (RTab::Fields, views::FIELD, "Fields"),
                    (RTab::Sensors, views::DOT_CROSS, "Sensors"),
                    (RTab::Audio, views::SPEAKER, "Audio"),
                    (RTab::Table, views::TABLE, "Summary"),
                    (RTab::Log, views::LOG, "Log"),
                    (RTab::DesignSpace, views::TARGET, "Design Space"),
                ] {
                    if !tab_available_full(t, results, has_opt_mc) {
                        continue;
                    }
                    if ui.add(icons::selectable(self.tab == t, icon, name)).clicked() {
                        self.tab = t;
                    }
                }
                if self.tab == RTab::DesignSpace {
                    ui.separator();
                    if ui
                        .add(icons::selectable(self.ds_tree, ui::SLIDERS, "Sidebar"))
                        .on_hover_text(if self.ds_tree { "Hide the Design Space summary sidebar" } else { "Show the Design Space summary sidebar" })
                        .clicked()
                    {
                        self.ds_tree = !self.ds_tree;
                    }
                }
                ui.separator();
                if self.tab == RTab::Plots {
                    ui.selectable_value(&mut self.plot_mode, PlotMode::TimeSweep, "Time / Sweep");
                    let c_resp = ui
                        .add_enabled(
                            can_contour,
                            egui::Button::selectable(self.plot_mode == PlotMode::Contour2d, "2D Contour Map"),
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
                    RTab::Plots | RTab::Spectra | RTab::Curves | RTab::Chemistry | RTab::DesignSpace | RTab::Audio | RTab::PdeField
                ) && ui
                    .button("Reset Views")
                    .on_hover_text("Fit every plot / viewport back to its data (undo panning and zooming)")
                    .clicked()
                {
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
                                v.cam.fitted = false;
                            }
                        }
                        _ => {}
                    }
                }
                if self.tab == RTab::Plots && self.plot_mode == PlotMode::TimeSweep && kind == StudyKind::Transient {
                    ui.checkbox(&mut self.fft, "FFT").on_hover_text("Single-sided amplitude spectrum of the selected channels");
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
                        .add(icons::selectable(self.struct_post.open, ui::SLIDERS, "Structural Post"))
                        .on_hover_text("Open detachable Structural Post-Processing window (ASME Sec. VIII linearization, load combinations, MAC matrix)")
                        .clicked()
                    {
                        self.struct_post.open = !self.struct_post.open;
                    }
                }
                if !results.is_empty() && self.tab != RTab::DesignSpace {
                    let menu = egui::containers::menu::MenuButton::new("Export CSV…").config(
                        egui::containers::menu::MenuConfig::new().close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside),
                    );
                    menu.ui(ui, |ui| {
                        ui.label(RichText::new("CSV Export Format").strong());
                        ui.radio_value(&mut self.csv_single_table, true, "Clean Single Table (selected channels)")
                            .on_hover_text("One rectangular table with header row and numeric columns (no # section comments) for spreadsheets / pandas");
                        ui.radio_value(&mut self.csv_single_table, false, "Full Multi-Section Export")
                            .on_hover_text("Includes channels, metrics, modes, curves and spectra separated by # section comments");
                        ui.separator();
                        if ui.button("Save CSV…").clicked() {
                            ui.close();
                            self.export_csv(ui.ctx(), results);
                        }
                        if ui.button("Copy Plot CSV").on_hover_text("Copy selected channels as a clean single-table CSV to clipboard").clicked() {
                            ui.close();
                            match self.build_single_table_csv(ui.ctx(), results) {
                                Ok(csv) => {
                                    ui.ctx().copy_text(csv);
                                    self.io_status = Some((true, "Copied selected plot channels as CSV to clipboard.".into()));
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
        if let Some((ok, msg)) = self.io_status.clone() {
            ui.horizontal(|ui| {
                let sev = if ok { viewkit::Severity::Success } else { viewkit::Severity::Warn };
                viewkit::status_banner(ui, sev, &msg);
                if ui.small_button("×").on_hover_text("Dismiss").clicked() {
                    self.io_status = None;
                }
            });
        }
        ui.separator();
        let fft_view = (self.tab == RTab::Plots && self.plot_mode == PlotMode::TimeSweep && self.fft && kind == StudyKind::Transient)
            || (self.tab == RTab::Spectra && self.spec_mode == SpecMode::Amplitude)
            || self.tab == RTab::Audio;
        if fft_view {
            let detected = if self.tab == RTab::Plots {
                self.cached_fundamental(results)
            } else {
                None
            };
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
                if let Some(t) = self.cursor_time(results) {
                    self.plc_mut().sync_time(t);
                }
                self.plc_mut().show(ui, c, &results[c], None);
            }
            RTab::Circuit | RTab::Motor | RTab::Mechanics | RTab::Thermal => self.schematic_tab(ui, results),
            RTab::Vehicle => self.vehicle_tab(ui, results),
            RTab::Sensors => {
                let c = self.anim_case.min(results.len() - 1);
                if let Some(t) = self.cursor_time(results) {
                    self.sensor_mut().sync_anim_time(t);
                }
                self.sensor_mut().show(ui, results, c);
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
                    let eff_case = if results
                        .get(self.anim_case)
                        .is_some_and(|r| r.topopt.is_some())
                    {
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
            let cfd_slices = if self.render_export.open && super::cfd3d::has_data(&results[c]) {
                let cfg = match self.cfd3.as_deref() {
                    Some(cfd3) => cfd3.slice_export_cfg(),
                    None => {
                        let mut tmp = super::cfd3d::Cfd3d::default();
                        tmp.prepare(c, &results[c]);
                        tmp.slice_export_cfg()
                    }
                };
                Some(cfg)
            } else {
                None
            };
            if self.render_export.show(ui.ctx(), &results[c], &self.view, self.frame, cfd_slices) == super::render_export::Action::Fallback {
                if self.tab == RTab::Animation {
                    let n = results[c].frames.len();
                    self.export.start(n, self.frame, self.playing);
                } else {
                    self.export.status_note("open the Animation tab and use Export… for the screen-capture export");
                }
            }
            if self.struct_post.open && has_structural_post(results) {
                let mut open = self.struct_post.open;
                let anim_case = self.anim_case;
                let sp = &mut self.struct_post;
                super::detach::native_window(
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
        ds_action
    }

    /// Cached dominant fundamental frequency of the first selected channel (avoids per-frame recompute).
    fn cached_fundamental(&mut self, results: &[CaseResult]) -> Option<f64> {
        let (c, n) = self.selected.first()?.clone();
        let (r, k) = results.iter().find_map(|r| {
            r.channels.iter().position(|ch| ch.comp == c && ch.name == n).map(|k| (r, k))
        })?;
        let key = (c, n, r.time.as_ptr() as usize, r.data[k].len());
        if let Some((ref ck, val)) = self.fundamental_cache
            && *ck == key
        {
            return val;
        }
        let val = viewkit::fundamental(&r.time, &r.data[k]);
        self.fundamental_cache = Some((key, val));
        val
    }

    fn tree(
        &mut self,
        ui: &mut egui::Ui,
        results: &[CaseResult],
        opt_results: &[Arc<OptimizationResult>],
        mc_results: &[Arc<MonteCarloResult>],
        topopt_result: Option<&omp::topopt::TopOptStudyResult>,
    ) {
        if self.tab == RTab::DesignSpace {
            egui::ScrollArea::vertical().id_salt("ds_tree_scroll").show(ui, |ui| {
                self.opt_view.tree_summary(ui, opt_results, mc_results, topopt_result);
            });
            return;
        }
        let dark = ui.visuals().dark_mode;
        let single_case_view = matches!(
            self.tab,
            RTab::Animation
                | RTab::Modes
                | RTab::Fields
                | RTab::Flow
                | RTab::Engine
                | RTab::Cfd
                | RTab::Nozzle
                | RTab::PdeField
                | RTab::Magnetics
                | RTab::Circuit
                | RTab::Timing
                | RTab::Plc
                | RTab::Motor
                | RTab::Mechanics
                | RTab::Thermal
                | RTab::Vehicle
                | RTab::Sensors
                | RTab::Audio
        );
        ui.horizontal(|ui| {
            ui.label(RichText::new("Cases").strong());
            if results.len() > 1 {
                ui.label(RichText::new(format!("({})", results.len())).small().weak());
            }
        });
        egui::ScrollArea::vertical()
            .id_salt("res_cases")
            .max_height(180.0)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                for (i, r) in results.iter().enumerate() {
                    ui.horizontal(|ui| {
                        if single_case_view {
                            let picked = if results.len() > 1 {
                                ui.radio(self.anim_case == i, &r.case_name)
                                    .on_hover_text("Case shown in this single-case viewer")
                                    .clicked()
                            } else {
                                ui.label(&r.case_name);
                                false
                            };
                            if picked {
                                self.anim_case = i;
                                self.mode = self.mode.min(r.modes.len().saturating_sub(1));
                                self.view.fitted = false;
                                if let Some(v) = &mut self.fields { v.view.fitted = false; }
                                if let Some(v) = &mut self.flow {
                                    v.fitted = false;
                                    v.reset_sel(r);
                                }
                                if let Some(v) = &mut self.engine { v.reset(r); }
                                if let Some(v) = &mut self.cfd { v.reset(); }
                                if let Some(v) = &mut self.cfd3 { v.reset(); }
                                if let Some(v) = &mut self.nozzle { v.reset(); }
                                if let Some(v) = &mut self.pde { v.reset(); }
                                self.audio.reset();
                                if let Some(v) = &mut self.mag { v.refit(); }
                                if let Some(v) = &mut self.timing { v.refit(); }
                                if let Some(v) = &mut self.circuit { v.refit(); }
                                if let Some(v) = &mut self.motor { v.refit(); }
                                if let Some(v) = &mut self.mechanics { v.refit(); }
                                if let Some(v) = &mut self.thermal { v.refit(); }
                                if let Some(v) = &mut self.vehicle { v.refit(); }
                                if let Some(v) = &mut self.sensor { v.reset(); }
                            }
                        } else {
                            ui.checkbox(&mut self.case_on[i], &r.case_name);
                        }
                        if let Some(e) = &r.error {
                            icons::show(ui, ui::WARNING, 14.0, super::theme::error(dark)).on_hover_text(e);
                        } else {
                            ui.label(RichText::new(viewkit::fmt_time(r.wall_time)).small().weak());
                        }
                    });
                }
            });
        ui.separator();
        // the selector follows the open view
        match self.tab {
            RTab::Spectra => self.spec_tree(ui, results),
            RTab::Curves => Self::ensure_curves(&mut self.curves, results).tree(ui, results),
            RTab::Chemistry => Self::ensure_chem(&mut self.chem, results).tree(ui, results, &self.case_on),
            RTab::Fields => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("fields_tree").show(ui, |ui| self.fields.get_or_insert_with(Default::default).tree(ui, results, c));
            }
            RTab::Animation => {
                egui::ScrollArea::vertical().id_salt("anim_tree").show(ui, |ui| self.anim_tree(ui, results));
            }
            RTab::Flow => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("flow_tree").show(ui, |ui| self.flow_for_mut(&results[c]).tree(ui, &results[c]));
            }
            RTab::Engine => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("engine_tree").show(ui, |ui| self.engine_for_mut(&results[c]).tree(ui, &results[c]));
            }
            RTab::Cfd => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("cfd_tree").show(ui, |ui| self.cfd_mut().tree(ui, &results[c]));
            }
            RTab::Nozzle => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("nozzle_tree").show(ui, |ui| self.nozzle_mut().tree(ui, &results[c]));
            }
            RTab::PdeField => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("pde_tree").show(ui, |ui| self.pde_mut().tree(ui, &results[c]));
            }
            RTab::Magnetics => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("mag_tree").show(ui, |ui| self.mag_mut().tree(ui, &results[c]));
            }
            RTab::Timing => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("timing_tree").show(ui, |ui| self.timing_for_mut(results).tree(ui, &results[c]));
            }
            RTab::Plc => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("plc_tree").show(ui, |ui| self.plc_mut().tree(ui, &results[c]));
            }
            RTab::Circuit => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("circuit_tree").show(ui, |ui| self.circuit_mut().tree(ui, &results[c]));
            }
            RTab::Motor => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("motor_tree").show(ui, |ui| self.motor_mut().tree(ui, &results[c]));
            }
            RTab::Mechanics => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("mech_tree").show(ui, |ui| self.mechanics_mut().tree(ui, &results[c]));
            }
            RTab::Thermal => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("therm_tree").show(ui, |ui| self.thermal_mut().tree(ui, &results[c]));
            }
            RTab::Vehicle => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("veh_tree").show(ui, |ui| self.vehicle_mut().tree(ui, c, &results[c]));
            }
            RTab::Sensors => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("sensor_tree").show(ui, |ui| self.sensor_mut().tree(ui, &results[c]));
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
            RTab::Plots if self.plot_mode == PlotMode::Contour2d => self.contour_tree(ui, results),
            _ => self.channel_tree(ui, results),
        }
    }

    /// Detachable Structural Post-Processing utility (ASME Sec. VIII Div. 2 stress linearization,
    /// multi-case load combination, and full-size Modal Assurance Criterion matrix with CSV export).
    fn structural_post_window(sp: &mut StructPostState, anim_case: usize, ui: &mut egui::Ui, results: &[CaseResult]) {
        let dark = ui.visuals().dark_mode;
        let ctx = ui.ctx().clone();
        let len_u = UnitSel::get(&ctx, "m");
        let str_u = UnitSel::get(&ctx, "MPa");
        let freq_u = UnitSel::get(&ctx, "Hz");
        let unit_inv = |u: &UnitSel, shown: f64| -> f64 {
            if u.a.abs() > 1e-30 { (shown - u.b) / u.a } else { shown }
        };

        if let Some((ok, msg)) = sp.export_status.clone() {
            ui.horizontal(|ui| {
                let sev = if ok { viewkit::Severity::Success } else { viewkit::Severity::Error };
                viewkit::status_banner(ui, sev, &msg);
                if ui.small_button("×").clicked() {
                    sp.export_status = None;
                }
            });
            ui.add_space(4.0);
        }

        let save_or_copy = |ui: &mut egui::Ui, sp_status: &mut Option<(bool, String)>, default_name: &str, csv: String| {
            if ui.small_button("Copy CSV").clicked() {
                ui.ctx().copy_text(csv);
                *sp_status = Some((true, format!("Copied {default_name} to clipboard.")));
            } else if ui.small_button("Export CSV…").clicked() {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("CSV", &["csv"])
                    .set_file_name(default_name)
                    .save_file()
                {
                    match std::fs::write(&path, csv) {
                        Ok(()) => *sp_status = Some((true, format!("Saved {}", path.display()))),
                        Err(e) => *sp_status = Some((false, format!("Failed to save CSV: {e}"))),
                    }
                }
            }
        };

        egui::ScrollArea::vertical().id_salt("struct_post_win_scroll").auto_shrink([false, false]).show(ui, |ui| {
            // 1. ASME Sec. VIII Div. 2 Stress Linearization
            egui::CollapsingHeader::new(RichText::new("ASME Sec. VIII Div. 2 Stress Linearization").strong())
                .id_salt("g1_asme_scl")
                .default_open(true)
                .show(ui, |ui| {
                    let case_peak_mpa = results
                        .get(anim_case.min(results.len().saturating_sub(1)))
                        .and_then(|r| r.frames.last())
                        .map(|f| {
                            f.stress
                                .iter()
                                .flat_map(|v| v.iter())
                                .copied()
                                .filter(|v| v.is_finite())
                                .fold(0.0f32, f32::max) as f64
                                * 1e-6
                        })
                        .unwrap_or(0.0);
                    if case_peak_mpa > 0.0 {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "Active FE peak: {}",
                                    viewkit::fmt_unit(str_u.v(case_peak_mpa), &str_u.shown)
                                ))
                                .weak(),
                            );
                            if ui
                                .small_button("Seed from Peak")
                                .on_hover_text("Seed membrane, bending and peak stress from active case peak FE von Mises stress")
                                .clicked()
                            {
                                sp.scl_mem_mpa = case_peak_mpa * 0.65;
                                sp.scl_bend_mpa = case_peak_mpa * 0.25;
                                sp.scl_peak_mpa = case_peak_mpa * 0.10;
                            }
                        });
                    }
                    egui::Grid::new("g1_scl_grid").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
                        ui.label(format!("Start [{}]", len_u.shown));
                        ui.horizontal_wrapped(|ui| {
                            for (axis, c) in ["x ", "y ", "z "].into_iter().zip(&mut sp.scl_start) {
                                let mut disp = len_u.v(*c);
                                if super::numfield::bounded_drag(ui, &mut disp, -1e6, 1e6, |dv| dv.speed(0.001).prefix(axis).max_decimals(4)).changed() {
                                    *c = unit_inv(&len_u, disp);
                                }
                            }
                        });
                        ui.end_row();
                        ui.label(format!("End [{}]", len_u.shown));
                        ui.horizontal_wrapped(|ui| {
                            for (axis, c) in ["x ", "y ", "z "].into_iter().zip(&mut sp.scl_end) {
                                let mut disp = len_u.v(*c);
                                if super::numfield::bounded_drag(ui, &mut disp, -1e6, 1e6, |dv| dv.speed(0.001).prefix(axis).max_decimals(4)).changed() {
                                    *c = unit_inv(&len_u, disp);
                                }
                            }
                        });
                        ui.end_row();
                        ui.label("Samples");
                        super::numfield::bounded_drag(ui, &mut sp.scl_samples, 3.0, 201.0, |dv| dv);
                        ui.end_row();
                        ui.label(format!("σ_m / σ_b / σ_F [{}]", str_u.shown))
                            .on_hover_text("Membrane, bending, and quadratic peak stress profile sampled along the Stress Classification Line");
                        ui.horizontal_wrapped(|ui| {
                            let mut sm_d = str_u.v(sp.scl_mem_mpa);
                            if super::numfield::bounded_drag(ui, &mut sm_d, -1e9, 1e9, |dv| dv.speed(1.0).prefix("σ_m ")).changed() {
                                sp.scl_mem_mpa = unit_inv(&str_u, sm_d);
                            }
                            let mut sb_d = str_u.v(sp.scl_bend_mpa);
                            if super::numfield::bounded_drag(ui, &mut sb_d, -1e9, 1e9, |dv| dv.speed(1.0).prefix("σ_b ")).changed() {
                                sp.scl_bend_mpa = unit_inv(&str_u, sb_d);
                            }
                            let mut sf_d = str_u.v(sp.scl_peak_mpa);
                            if super::numfield::bounded_drag(ui, &mut sf_d, -1e9, 1e9, |dv| dv.speed(1.0).prefix("σ_F ")).changed() {
                                sp.scl_peak_mpa = unit_inv(&str_u, sf_d);
                            }
                        });
                        ui.end_row();
                    });
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("Linearize SCL").clicked() {
                            let p0 = sp.scl_start;
                            let p1 = sp.scl_end;
                            let dx = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                            let len2 = (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]).max(1e-24);
                            let sm = sp.scl_mem_mpa * 1e6;
                            let sb = sp.scl_bend_mpa * 1e6;
                            let sf = sp.scl_peak_mpa * 1e6;
                            sp.scl_result = Some(linearize_stress_path(p0, p1, sp.scl_samples, |pt| {
                                let t_frac = ((pt[0] - p0[0]) * dx[0]
                                    + (pt[1] - p0[1]) * dx[1]
                                    + (pt[2] - p0[2]) * dx[2])
                                    / len2;
                                let xi = 2.0 * t_frac - 1.0;
                                // Quadratic Legendre peak (3*xi^2 - 1)/2 has zero membrane & bending integral
                                let sxx = sm + sb * xi + sf * 0.5 * (3.0 * xi * xi - 1.0);
                                [sxx, 0.0, 0.0, 0.0, 0.0, 0.0]
                            }));
                        }
                        if let Some(Ok(r)) = &sp.scl_result {
                            let mut csv = format!("category,von_mises [{}],stress_intensity [{}]\n", str_u.shown, str_u.shown);
                            csv.push_str(&format!("P_m,{},{}\n", str_u.v(r.membrane.von_mises * 1e-6), str_u.v(r.membrane.stress_intensity * 1e-6)));
                            csv.push_str(&format!("P_b,{},{}\n", str_u.v(r.bending.von_mises * 1e-6), str_u.v(r.bending.stress_intensity * 1e-6)));
                            csv.push_str(&format!("P_m+P_b (end),{},{}\n", str_u.v(r.membrane_plus_bending_end.von_mises * 1e-6), str_u.v(r.membrane_plus_bending_end.stress_intensity * 1e-6)));
                            csv.push_str(&format!("F (end),{},{}\n", str_u.v(r.peak_end.von_mises * 1e-6), str_u.v(r.peak_end.stress_intensity * 1e-6)));
                            save_or_copy(ui, &mut sp.export_status, "scl_linearization.csv", csv);
                        }
                    });
                    if let Some(res) = &sp.scl_result {
                        match res {
                            Ok(r) => {
                                ui.label(
                                    RichText::new(format!(
                                        "Thickness t = {} ({} pts)",
                                        viewkit::fmt_unit(len_u.v(r.thickness), &len_u.shown),
                                        r.samples.len()
                                    ))
                                    .weak(),
                                );
                                ui.horizontal_wrapped(|ui| {
                                    viewkit::kpi_card(ui, "P_m (vM)", &viewkit::fmt2(str_u.v(r.membrane.von_mises * 1e-6)), &str_u.shown, None);
                                    viewkit::kpi_card(ui, "P_m (S_int)", &viewkit::fmt2(str_u.v(r.membrane.stress_intensity * 1e-6)), &str_u.shown, None);
                                    viewkit::kpi_card(ui, "P_b (vM)", &viewkit::fmt2(str_u.v(r.bending.von_mises * 1e-6)), &str_u.shown, None);
                                    viewkit::kpi_card(ui, "P_m + P_b", &viewkit::fmt2(str_u.v(r.membrane_plus_bending_end.von_mises * 1e-6)), &str_u.shown, None);
                                    viewkit::kpi_card(ui, "Peak F", &viewkit::fmt2(str_u.v(r.peak_end.von_mises * 1e-6)), &str_u.shown, None);
                                });
                            }
                            Err(e) => {
                                viewkit::status_banner(ui, viewkit::Severity::Error, e);
                            }
                        }
                    }
                });

            ui.separator();

            // 2. Multi-case Load Combination
            if !results.is_empty() {
                if sp.comb_factors.len() != results.len() {
                    sp.comb_factors = vec![1.0; results.len()];
                }
                egui::CollapsingHeader::new(RichText::new("Load Combination").strong())
                    .id_salt("g1_load_comb")
                    .default_open(results.len() >= 2)
                    .show(ui, |ui| {
                        let rule_name = |r: CombinationRule| match r {
                            CombinationRule::Linear => "Linear (Σ α·v)",
                            CombinationRule::Srss => "SRSS (√Σ (α·v)²)",
                            CombinationRule::Abs => "Abs (Σ |α·v|)",
                            CombinationRule::Min => "Min Envelope",
                            CombinationRule::Max => "Max Envelope",
                        };
                        ui.horizontal_wrapped(|ui| {
                            ui.label("Rule");
                            egui::ComboBox::from_id_salt("g1_comb_rule")
                                .selected_text(rule_name(sp.comb_rule))
                                .width(180.0)
                                .show_ui(ui, |ui| {
                                    for r in [
                                        CombinationRule::Linear,
                                        CombinationRule::Srss,
                                        CombinationRule::Abs,
                                        CombinationRule::Min,
                                        CombinationRule::Max,
                                    ] {
                                        ui.selectable_value(&mut sp.comb_rule, r, rule_name(r));
                                    }
                                });
                            if ui.button("Combine Load Cases").clicked() {
                                let weighted: Vec<(f64, &CaseResult)> = results
                                    .iter()
                                    .enumerate()
                                    .map(|(i, r)| (sp.comb_factors[i], r))
                                    .collect();
                                sp.comb_result = Some(combine_load_cases(&weighted, sp.comb_rule));
                            }
                            if let Some(Ok(c)) = &sp.comb_result {
                                let mut csv = String::from("kind,component,name,value,unit\n");
                                for (comp, name, val, unit) in &c.metrics {
                                    let us = UnitSel::get(&ctx, unit);
                                    csv.push_str(&format!("metric,{comp},{name},{},{}\n", us.v(*val), us.shown));
                                }
                                for (ch, series) in c.channels.iter().zip(&c.data) {
                                    let us = UnitSel::get(&ctx, &ch.unit);
                                    let peak = series.iter().copied().filter(|v| v.is_finite()).fold(0.0f64, |m, v| m.max(v.abs()));
                                    csv.push_str(&format!("channel_peak,{},{},{},{}\n", ch.comp, ch.name, us.v(peak), us.shown));
                                }
                                save_or_copy(ui, &mut sp.export_status, "load_combination.csv", csv);
                            }
                        });
                        egui::ScrollArea::vertical().id_salt("g1_comb_factors").max_height(130.0).show(ui, |ui| {
                            egui::Grid::new("g1_comb_grid").num_columns(2).spacing([8.0, 3.0]).show(ui, |ui| {
                                for (i, r) in results.iter().enumerate() {
                                    super::numfield::bounded_drag(ui, &mut sp.comb_factors[i], -1e4, 1e4, |dv| dv.speed(0.05).prefix("α = "));
                                    ui.label(&r.case_name);
                                    ui.end_row();
                                }
                            });
                        });
                        if let Some(res) = &sp.comb_result {
                            match res {
                                Ok(c) => {
                                    let max_u = c
                                        .nodal_displacements
                                        .iter()
                                        .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
                                        .fold(0.0f64, f64::max);
                                    ui.label(
                                        RichText::new(format!(
                                            "{} channels · {} metrics · max |u| = {}",
                                            c.channels.len(),
                                            c.metrics.len(),
                                            viewkit::fmt_unit(len_u.v(max_u), &len_u.shown)
                                        ))
                                        .weak(),
                                    );
                                    for (comp, name, val, unit) in c.metrics.iter().take(12) {
                                        let us = UnitSel::get(&ctx, unit);
                                        ui.label(format!("{comp}.{name}: {}", viewkit::fmt_unit(us.v(*val), &us.shown)));
                                    }
                                    if c.metrics.is_empty() {
                                        for (ch, series) in c.channels.iter().zip(&c.data).take(12) {
                                            let us = UnitSel::get(&ctx, &ch.unit);
                                            let peak = series.iter().copied().filter(|v| v.is_finite()).fold(0.0f64, |m, v| m.max(v.abs()));
                                            ui.label(format!("{}.{}: peak {}", ch.comp, ch.name, viewkit::fmt_unit(us.v(peak), &us.shown)));
                                        }
                                    }
                                }
                                Err(e) => {
                                    viewkit::status_banner(ui, viewkit::Severity::Error, e);
                                }
                            }
                        }
                    });
            }

            // 3. Modal Assurance Criterion (MAC) matrix when 2+ modal cases exist (no 8x8 cap!)
            let modal_cases: Vec<usize> = results
                .iter()
                .enumerate()
                .filter(|(_, r)| !r.modes.is_empty())
                .map(|(i, _)| i)
                .collect();
            if modal_cases.len() >= 2 {
                ui.separator();
                if !modal_cases.contains(&sp.mac_case_a) {
                    sp.mac_case_a = modal_cases[0];
                }
                if !modal_cases.contains(&sp.mac_case_b) {
                    sp.mac_case_b = modal_cases[1];
                }
                egui::CollapsingHeader::new(RichText::new("MAC Matrix (Modal Correlation)").strong())
                    .id_salt("g1_mac_matrix")
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            egui::ComboBox::from_id_salt("g1_mac_a")
                                .selected_text(&results[sp.mac_case_a].case_name)
                                .width(140.0)
                                .show_ui(ui, |ui| {
                                    for &ci in &modal_cases {
                                        ui.selectable_value(&mut sp.mac_case_a, ci, &results[ci].case_name);
                                    }
                                });
                            ui.label("vs");
                            egui::ComboBox::from_id_salt("g1_mac_b")
                                .selected_text(&results[sp.mac_case_b].case_name)
                                .width(140.0)
                                .show_ui(ui, |ui| {
                                    for &ci in &modal_cases {
                                        ui.selectable_value(&mut sp.mac_case_b, ci, &results[ci].case_name);
                                    }
                                });
                            if ui.button("Compute MAC").clicked() {
                                let ra = &results[sp.mac_case_a];
                                let rb = &results[sp.mac_case_b];
                                let va = extract_mode_vectors(&ra.modes);
                                let vb = extract_mode_vectors(&rb.modes);
                                let mat = mac_matrix(&va, &vb);
                                let fa: Vec<f64> = ra.modes.iter().map(|m| m.freq).collect();
                                let fb: Vec<f64> = rb.modes.iter().map(|m| m.freq).collect();
                                sp.mac_matrix = Some((ra.case_name.clone(), rb.case_name.clone(), fa, fb, mat));
                            }
                            if let Some((_, _, fa, fb, mat)) = &sp.mac_matrix {
                                let mut csv = String::from("Mode_A\\Mode_B");
                                for (j, f) in fb.iter().enumerate() {
                                    csv.push_str(&format!(",M{} ({} {})", j + 1, viewkit::fmt2(freq_u.v(*f)), freq_u.shown));
                                }
                                csv.push('\n');
                                for (i, row) in mat.iter().enumerate() {
                                    let f = fa.get(i).copied().unwrap_or(0.0);
                                    csv.push_str(&format!("M{} ({} {})", i + 1, viewkit::fmt2(freq_u.v(f)), freq_u.shown));
                                    for &v in row {
                                        csv.push_str(&format!(",{v:.6}"));
                                    }
                                    csv.push('\n');
                                }
                                save_or_copy(ui, &mut sp.export_status, "mac_matrix.csv", csv);
                            }
                        });
                        if let Some((na, nb, fa, fb, mat)) = &sp.mac_matrix {
                            ui.label(RichText::new(format!("{na} ({} modes) × {nb} ({} modes)", fa.len(), fb.len())).weak());
                            egui::ScrollArea::both().id_salt("g1_mac_scroll").max_height(320.0).show(ui, |ui| {
                                egui::Grid::new("g1_mac_grid").striped(true).spacing([6.0, 3.0]).show(ui, |ui| {
                                    ui.label(RichText::new("A \\ B").strong().weak());
                                    for (j, f) in fb.iter().enumerate() {
                                        ui.label(RichText::new(format!("M{}", j + 1)).strong().weak())
                                            .on_hover_text(viewkit::fmt_unit(freq_u.v(*f), &freq_u.shown));
                                    }
                                    ui.end_row();
                                    for (i, row) in mat.iter().enumerate() {
                                        let fi = fa.get(i).copied().unwrap_or(0.0);
                                        ui.label(RichText::new(format!("M{}", i + 1)).strong().weak())
                                            .on_hover_text(viewkit::fmt_unit(freq_u.v(fi), &freq_u.shown));
                                        for &v in row {
                                            let col = if v >= 0.85 {
                                                super::theme::success(dark)
                                            } else if v >= 0.4 {
                                                super::theme::warn(dark)
                                            } else {
                                                ui.visuals().weak_text_color()
                                            };
                                            ui.label(RichText::new(format!("{v:.2}")).monospace().color(col));
                                        }
                                        ui.end_row();
                                    }
                                });
                            });
                        }
                    });
            }
        });
    }

    /// Channel selector of the Plots tab (and the other tabs without a tree of their own). Quantities are
    /// grouped by type (position, velocity, force, voltage, temperature, ...): the check box of a group
    /// shows or hides all of its quantities, its arrow opens the list of single quantities. "by component"
    /// lists the quantities of each component instead. Everything starts hidden.
    fn channel_tree(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let mut all_ch: Vec<(&str, &str, &str)> = vec![];
        let mut seen_ch: BTreeSet<(String, String)> = BTreeSet::new();
        // (any_finite, any_nonzero) across all enabled cases
        let mut ch_stats: HashMap<(&str, &str), (bool, bool)> = HashMap::new();
        for (ci, r) in results.iter().enumerate() {
            if !self.case_on[ci] {
                continue;
            }
            for (k, ch) in r.channels.iter().enumerate() {
                if seen_ch.insert((ch.comp.clone(), ch.name.clone())) {
                    all_ch.push((ch.comp.as_str(), ch.name.as_str(), ch.unit.as_str()));
                }
                let entry = ch_stats.entry((ch.comp.as_str(), ch.name.as_str())).or_insert((false, false));
                if !entry.1
                    && let Some(vals) = r.data.get(k)
                {
                    for &v in vals {
                        if v.is_finite() {
                            entry.0 = true;
                            if v.abs() > viewkit::NEAR_ZERO_TOL {
                                entry.1 = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
        let n_all_ch = all_ch.len();
        let f_now = self.filter.clone();
        let matching_keys: Vec<(String, String)> = all_ch
            .iter()
            .filter(|(comp, name, unit)| matches_filter(&f_now, &[comp, name, unit, quantity_group(name, unit)]))
            .map(|(comp, name, _)| (comp.to_string(), name.to_string()))
            .collect();
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Quantities").strong());
            if ui
                .small_button("Select All Matching")
                .on_hover_text("Show every quantity matching the current filter")
                .clicked()
            {
                self.selected.extend(matching_keys.iter().cloned());
            }
            if ui.small_button("Clear").on_hover_text("Hide every quantity").clicked() {
                self.selected.clear();
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Group by").weak());
            ui.selectable_value(&mut self.by_type, true, "Type");
            ui.selectable_value(&mut self.by_type, false, "Component");
        });
        viewkit::search_box(
            ui,
            ui.make_persistent_id("plots_ch_filter"),
            &mut self.filter,
            "Filter quantities…",
            None,
        );
        let f = self.filter.clone();
        // (group title, hover text, members as (component, name, unit)), groups in a fixed order of quantity types
        type ChGroup<'a> = (String, String, Vec<(&'a str, &'a str, &'a str)>);
        let mut nonzero_groups: Vec<ChGroup<'_>> = vec![];
        let mut zero_groups: Vec<ChGroup<'_>> = vec![];
        for (comp, name, unit) in all_ch.into_iter().filter(|(comp, name, unit)| matches_filter(&f, &[comp, name, unit, quantity_group(name, unit)])) {
            let is_zero = ch_stats.get(&(comp, name)).is_some_and(|&(any_finite, any_nonzero)| any_finite && !any_nonzero);
            let target = if is_zero { &mut zero_groups } else { &mut nonzero_groups };
            let title = if self.by_type { quantity_group(name, unit).to_string() } else { comp.to_string() };
            match target.iter_mut().find(|g| g.0 == title) {
                Some(g) => g.2.push((comp, name, unit)),
                None => target.push((title, String::new(), vec![(comp, name, unit)])),
            }
        }
        let sort_groups = |groups: &mut Vec<ChGroup<'_>>, by_type: bool| {
            if by_type {
                groups.sort_by_key(|g| (QUANTITY_GROUPS.iter().position(|q| *q == g.0).unwrap_or(QUANTITY_GROUPS.len()), g.0.clone()));
                for g in groups.iter_mut() {
                    g.2.sort();
                }
            } else {
                groups.sort_by(|a, b| a.0.cmp(&b.0));
            }
        };
        sort_groups(&mut nonzero_groups, self.by_type);
        sort_groups(&mut zero_groups, self.by_type);
        let zero_total: usize = zero_groups.iter().map(|g| g.2.len()).sum();
        let total: usize = nonzero_groups.iter().map(|g| g.2.len()).sum::<usize>() + zero_total;
        let nsel_all = self.selected.len();
        let ch_count_label = if f.is_empty() {
            format!("{nsel_all} of {n_all_ch} selected")
        } else {
            format!("{nsel_all} selected · {total} of {n_all_ch} matching")
        };
        ui.label(RichText::new(ch_count_label).small().weak());
        let by_type = self.by_type;
        let render_group = |ui: &mut egui::Ui, selected: &mut BTreeSet<(String, String)>, id_tag: &'static str, title: &str, members: &[(&str, &str, &str)]| {
            let keys: Vec<(String, String)> = members.iter().map(|m| (m.0.to_string(), m.1.to_string())).collect();
            let nsel = keys.iter().filter(|k| selected.contains(*k)).count();
            let all = nsel == keys.len();
            let id = ui.make_persistent_id((id_tag, by_type, title));
            let state = egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, !f.is_empty());
            let head = state.show_header(ui, |ui| {
                let mut on = all;
                let text = if nsel > 0 { format!("{title}  ({nsel}/{})", keys.len()) } else { format!("{title}  ({})", keys.len()) };
                let resp = ui.add(egui::Checkbox::new(&mut on, RichText::new(text).strong()).indeterminate(nsel > 0 && !all)).on_hover_text(if by_type { "Show / hide every quantity of this type; the arrow lists them one by one" } else { "Show / hide every quantity of this component; the arrow lists them one by one" });
                if resp.changed() {
                    if on {
                        selected.extend(keys.iter().cloned());
                    } else {
                        for k in &keys {
                            selected.remove(k);
                        }
                    }
                }
            });
            head.body(|ui| {
                for (comp, name, unit) in members {
                    let key = (comp.to_string(), name.to_string());
                    let mut on = selected.contains(&key);
                    let label = if by_type { format!("{comp}: {name} [{unit}]") } else { format!("{name} [{unit}]") };
                    if ui.checkbox(&mut on, label).changed() {
                        if on {
                            selected.insert(key);
                        } else {
                            selected.remove(&key);
                        }
                    }
                }
            });
        };
        egui::ScrollArea::vertical().id_salt("plots_ch_tree").show(ui, |ui| {
            if total == 0 {
                ui.label(RichText::new("No quantity matches the filter.").weak());
            }
            for (title, _, members) in &nonzero_groups {
                render_group(ui, &mut self.selected, "tree_group", title, members);
            }
            if !zero_groups.is_empty() {
                let zero_keys: Vec<(String, String)> = zero_groups.iter().flat_map(|g| g.2.iter().map(|m| (m.0.to_string(), m.1.to_string()))).collect();
                let zero_nsel = zero_keys.iter().filter(|k| self.selected.contains(*k)).count();
                let zero_all = zero_nsel == zero_keys.len();
                let id = ui.make_persistent_id(("tree_zero_group", by_type));
                let state = egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, !f.is_empty() || zero_nsel > 0);
                let head = state.show_header(ui, |ui| {
                    let mut on = zero_all;
                    let text = if zero_nsel > 0 { format!("Zero value  ({zero_nsel}/{zero_total})") } else { format!("Zero value  ({zero_total})") };
                    let resp = ui
                        .add(egui::Checkbox::new(&mut on, RichText::new(text).strong().weak()).indeterminate(zero_nsel > 0 && !zero_all))
                        .on_hover_text(viewkit::ZERO_VALUE_HOVER);
                    if resp.changed() {
                        if on {
                            self.selected.extend(zero_keys.iter().cloned());
                        } else {
                            for k in &zero_keys {
                                self.selected.remove(k);
                            }
                        }
                    }
                });
                head.body(|ui| {
                    for (title, _, members) in &zero_groups {
                        render_group(ui, &mut self.selected, "tree_zero_sub", title, members);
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
        // (any_finite, any_nonzero) across all enabled cases
        let mut spec_stats: HashMap<(&str, &str), (bool, bool)> = HashMap::new();
        for (ci, r) in results.iter().enumerate() {
            if !self.case_on.get(ci).copied().unwrap_or(true) {
                continue;
            }
            for s in &r.spectra {
                let entry = spec_stats.entry((s.comp.as_str(), s.name.as_str())).or_insert((false, false));
                if !entry.1 {
                    for &v in &s.data {
                        if v.is_finite() {
                            entry.0 = true;
                            if v.abs() > viewkit::NEAR_ZERO_TOL {
                                entry.1 = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
        let f_snap = self.filter_spectra.clone();
        let hit_snap = |a: &(&str, &str, &str)| matches_filter(&f_snap, &[a.0, a.1, a.2]);
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Spectra").strong());
            if ui.small_button("All Matching").on_hover_text("Select every spectrum matching the filter").clicked() {
                self.spec_sel.extend(all.iter().filter(|a| hit_snap(a)).map(|a| (a.0.to_string(), a.1.to_string())));
            }
            if ui.small_button("Clear").clicked() {
                self.spec_sel.clear();
            }
        });
        viewkit::search_box(
            ui,
            ui.make_persistent_id("spec_tree_filter"),
            &mut self.filter_spectra,
            "Filter spectra…",
            None,
        );
        let f = self.filter_spectra.clone();
        let hit = |a: &(&str, &str, &str)| matches_filter(&f, &[a.0, a.1, a.2]);
        let mut comps: Vec<&str> = vec![];
        for a in &all {
            if !comps.contains(&a.0) {
                comps.push(a.0);
            }
        }
        let mut nz: Vec<(&str, &str, &str)> = vec![];
        let mut zr: Vec<(&str, &str, &str)> = vec![];
        for &a in all.iter().filter(|a| hit(a)) {
            if spec_stats.get(&(a.0, a.1)).is_some_and(|&(any_finite, any_nonzero)| any_finite && !any_nonzero) {
                zr.push(a);
            } else {
                nz.push(a);
            }
        }
        let render_spec_comps = |ui: &mut egui::Ui, spec_sel: &mut BTreeSet<(String, String)>, items_all: &[(&str, &str, &str)], id_prefix: &str| {
            for &c in &comps {
                let items: Vec<_> = items_all.iter().filter(|a| a.0 == c).copied().collect();
                if items.is_empty() {
                    continue;
                }
                let nsel = items.iter().filter(|a| spec_sel.contains(&(a.0.to_string(), a.1.to_string()))).count();
                let title = if nsel > 0 { format!("{c}  ({nsel})") } else { c.to_string() };
                egui::CollapsingHeader::new(title).id_salt(format!("{id_prefix}{c}")).default_open(nsel > 0 || !f.is_empty()).show(ui, |ui| {
                    for a in items {
                        let key = (a.0.to_string(), a.1.to_string());
                        let mut on = spec_sel.contains(&key);
                        if ui.checkbox(&mut on, format!("{} [{}]", a.1, a.2)).changed() {
                            if on {
                                spec_sel.insert(key);
                            } else {
                                spec_sel.remove(&key);
                            }
                        }
                    }
                });
            }
        };
        egui::ScrollArea::vertical().id_salt("spec_tree").show(ui, |ui| {
            render_spec_comps(ui, &mut self.spec_sel, &nz, "spec_");
            if !zr.is_empty() {
                let z_nsel = zr.iter().filter(|a| self.spec_sel.contains(&(a.0.to_string(), a.1.to_string()))).count();
                let z_title = if z_nsel > 0 { format!("Zero value  ({z_nsel}/{})", zr.len()) } else { format!("Zero value  ({})", zr.len()) };
                ui.add_space(4.0);
                let resp = egui::CollapsingHeader::new(RichText::new(z_title).strong().weak())
                    .id_salt("spec_zero_value")
                    .default_open(z_nsel > 0 || !f.is_empty())
                    .show(ui, |ui| {
                        render_spec_comps(ui, &mut self.spec_sel, &zr, "spec_zero_");
                    });
                resp.header_response.on_hover_text(viewkit::ZERO_VALUE_HOVER);
            }
        });
    }

    /// True when the Animation tab shows the harmonic response of a frequency-domain study.
    fn harmonic_mode(&self, r: &CaseResult) -> bool {
        self.tab == RTab::Animation && r.kind == StudyKind::Frequency && !r.harmonics.is_empty() && !r.visuals.is_empty()
    }

    /// Collapsible Parts tree in the Animation sidebar allowing users to toggle visibility of
    /// individual parts, sub-assemblies, or categories (and isolate / focus via right-click).
    fn parts_tree(&mut self, ui: &mut egui::Ui, r: &CaseResult, anim_case: usize) {
        use omp::assemble::{LinkStyle, Visual};
        use super::view3d::{PartKey, part_key};

        if super::cfd3d::has_data(r) {
            self.cfd3_mut().prepare(anim_case, r);
        }
        let visuals: &[Visual] = self.cfd3.as_deref().map_or(r.visuals.as_slice(), |c| c.visuals(r));
        if visuals.is_empty() {
            return;
        }

        const CAT_NAMES: [&str; 8] = [
            "Bodies",
            "Flexible / Meshes",
            "Particles",
            "Valvetrains",
            "Joints & Drives",
            "Links & Springs",
            "Markers & Probes",
            "Environment",
        ];

        struct PartEntry {
            key: PartKey,
            comp: Option<u32>,
            label: String,
            cat: usize,
            color: Option<Color32>,
            body_instances: usize,
            can_follow: bool,
        }

        let arrow_name_for = |comp: u32| -> Option<&str> {
            r.arrows.iter().find(|a| a.comp == comp && !a.name.is_empty()).map(|a| a.name.as_str())
        };

        let mut entries: Vec<PartEntry> = Vec::new();
        let mut idx_by_key: HashMap<PartKey, usize> = HashMap::new();
        for v in visuals {
            let key = part_key(v);
            let (comp, label, cat, rgb, is_body, can_follow) = match v {
                Visual::Body { comp, color, name, .. } => (
                    Some(*comp),
                    if name.is_empty() { format!("Body #{comp}") } else { name.clone() },
                    0,
                    Some(*color),
                    true,
                    true,
                ),
                Visual::Mesh { comp, color, name, .. } => (
                    Some(*comp),
                    if name.is_empty() { format!("Mesh #{comp}") } else { name.clone() },
                    1,
                    Some(*color),
                    false,
                    true,
                ),
                Visual::Particles { comp, color, name, .. } => (
                    Some(*comp),
                    if name.is_empty() { format!("Particles #{comp}") } else { name.clone() },
                    2,
                    Some(*color),
                    false,
                    true,
                ),
                Visual::Valvetrain { comp, name, .. } => (
                    Some(*comp),
                    if name.is_empty() { format!("Valvetrain #{comp}") } else { name.clone() },
                    3,
                    None,
                    false,
                    false,
                ),
                Visual::Joint { comp, name, .. } | Visual::Glyph { comp, name, .. } => (
                    Some(*comp),
                    if name.is_empty() { format!("Joint #{comp}") } else { name.clone() },
                    4,
                    None,
                    false,
                    false,
                ),
                Visual::Link { comp, style, .. } => {
                    let kind = match style {
                        LinkStyle::Spring => "Spring",
                        LinkStyle::Rod => "Rod",
                        LinkStyle::Actuator => "Actuator",
                    };
                    let lbl = arrow_name_for(*comp)
                        .map(|n| n.to_string())
                        .unwrap_or_else(|| format!("{kind} #{comp}"));
                    (Some(*comp), lbl, 5, None, false, false)
                }
                Visual::Marker { comp, name, .. } => (
                    Some(*comp),
                    if name.is_empty() { format!("Marker #{comp}") } else { name.clone() },
                    6,
                    None,
                    false,
                    false,
                ),
                Visual::Terrain { comp, deformable, .. } => (
                    Some(*comp),
                    if *deformable { "Deformable soil".to_string() } else { "Terrain".to_string() },
                    7,
                    None,
                    false,
                    false,
                ),
                Visual::Floor { .. } => (None, "Floor".to_string(), 7, None, false, false),
            };
            let swatch = comp
                .and_then(|c| self.view.comp_appearances.get(&c))
                .map(|a| Color32::from_rgb(a.color[0], a.color[1], a.color[2]))
                .or_else(|| rgb.map(|c| Color32::from_rgb(c[0], c[1], c[2])));
            if let Some(&idx) = idx_by_key.get(&key) {
                let e = &mut entries[idx];
                if is_body {
                    e.body_instances += 1;
                }
                if cat < e.cat {
                    e.cat = cat;
                }
                if e.color.is_none() {
                    e.color = swatch;
                }
                e.can_follow |= can_follow;
            } else {
                let idx = entries.len();
                idx_by_key.insert(key.clone(), idx);
                entries.push(PartEntry {
                    key,
                    comp,
                    label,
                    cat,
                    color: swatch,
                    body_instances: usize::from(is_body),
                    can_follow,
                });
            }
        }
        if entries.is_empty() {
            return;
        }

        let n_total = entries.len();
        let n_vis = entries.iter().filter(|e| !self.view.hidden_parts.contains(&e.key)).count();
        let header_title = if n_vis < n_total {
            format!("Parts ({n_vis}/{n_total})")
        } else {
            format!("Parts ({n_total})")
        };

        let all_keys: Vec<PartKey> = entries.iter().map(|e| e.key.clone()).collect();
        let draw_leaf = |ui: &mut egui::Ui,
                         e: &PartEntry,
                         view: &mut super::view3d::View3D,
                         hover_comp: &mut Option<u32>,
                         pending_focus: &mut Option<PartKey>| {
            let mut vis = !view.hidden_parts.contains(&e.key);
            let display = if e.body_instances > 1 {
                format!("{} ({})", e.label, e.body_instances)
            } else {
                e.label.clone()
            };
            let text = if vis {
                RichText::new(display)
            } else {
                RichText::new(display).weak()
            };
            let resp = ui
                .horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    let cb = ui.checkbox(&mut vis, "");
                    if cb.changed() {
                        if vis {
                            view.hidden_parts.remove(&e.key);
                        } else {
                            view.hidden_parts.insert(e.key.clone());
                        }
                    }
                    if let Some(col) = e.color {
                        let (sr, _) = ui.allocate_exact_size(egui::vec2(9.0, 9.0), egui::Sense::hover());
                        let fill = if vis { col } else { col.gamma_multiply(0.35) };
                        ui.painter().rect_filled(sr, 2.0, fill);
                        ui.painter().rect_stroke(
                            sr,
                            2.0,
                            egui::Stroke::new(0.75, ui.visuals().widgets.noninteractive.bg_stroke.color),
                            egui::StrokeKind::Inside,
                        );
                    }
                    let lbl = ui.add(egui::Label::new(text).sense(egui::Sense::click()).truncate());
                    if lbl.clicked() {
                        vis = !vis;
                        if vis {
                            view.hidden_parts.remove(&e.key);
                        } else {
                            view.hidden_parts.insert(e.key.clone());
                        }
                    }
                    cb.union(lbl)
                })
                .inner;
            if resp.hovered() {
                *hover_comp = e.comp;
            }
            resp.on_hover_text("Toggle part visibility · right-click for Isolate / Focus")
                .context_menu(|ui| {
                    if ui.button("Isolate (show only this)").clicked() {
                        view.hidden_parts.clear();
                        for k in &all_keys {
                            if *k != e.key {
                                view.hidden_parts.insert(k.clone());
                            }
                        }
                        ui.close();
                    }
                    if ui.button("Show all parts").clicked() {
                        view.hidden_parts.clear();
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Focus camera here").clicked() {
                        *pending_focus = Some(e.key.clone());
                        ui.close();
                    }
                    if e.can_follow
                        && let Some(c) = e.comp
                        && ui.button("Follow with camera").clicked()
                    {
                        view.follow = true;
                        view.track = Some(c);
                        ui.close();
                    }
                });
        };

        egui::CollapsingHeader::new(RichText::new(header_title).strong())
            .id_salt("anim_sec_parts")
            .default_open(false)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui.add_enabled(n_vis < n_total, egui::Button::new("Show all").small()).clicked() {
                        for k in &all_keys {
                            self.view.hidden_parts.remove(k);
                        }
                    }
                    if ui.add_enabled(n_vis > 0, egui::Button::new("Hide all").small()).clicked() {
                        for k in &all_keys {
                            self.view.hidden_parts.insert(k.clone());
                        }
                    }
                });
                if n_total > 6 {
                    viewkit::search_box(
                        ui,
                        ui.make_persistent_id("anim_parts_filter"),
                        &mut self.filter_parts,
                        "Filter parts…",
                        None,
                    );
                }
                let q = self.filter_parts.clone();
                let mut by_cat: [Vec<usize>; 8] = Default::default();
                for (i, e) in entries.iter().enumerate() {
                    if !q.trim().is_empty() && !matches_filter(&q, &[&e.label, CAT_NAMES[e.cat]]) {
                        continue;
                    }
                    by_cat[e.cat].push(i);
                }
                let active_cats: Vec<usize> = (0..8).filter(|&c| !by_cat[c].is_empty()).collect();
                if active_cats.is_empty() {
                    ui.label(RichText::new("No part matches the filter.").weak());
                    return;
                }

                // Helper to render items inside one category, grouping multi-part sub-assemblies
                // (multiple distinct named visuals sharing one component id, e.g. a vehicle).
                let draw_cat_items = |ui: &mut egui::Ui,
                                      cat: usize,
                                      idxs: &[usize],
                                      view: &mut super::view3d::View3D,
                                      hover_comp: &mut Option<u32>,
                                      pending_focus: &mut Option<PartKey>| {
                    let mut groups: Vec<(Option<u32>, Vec<usize>)> = Vec::new();
                    for &idx in idxs {
                        let c = entries[idx].comp;
                        if let Some(comp_id) = c
                            && let Some(g) = groups.iter_mut().find(|g| g.0 == Some(comp_id))
                        {
                            g.1.push(idx);
                        } else {
                            groups.push((c, vec![idx]));
                        }
                    }
                    for (comp_opt, members) in groups {
                        if members.len() == 1 {
                            draw_leaf(ui, &entries[members[0]], view, hover_comp, pending_focus);
                        } else {
                            let n_sub = members.len();
                            let n_sub_vis = members.iter().filter(|&&i| !view.hidden_parts.contains(&entries[i].key)).count();
                            let all_on = n_sub_vis == n_sub;
                            let first_lbl = &entries[members[0]].label;
                            let sub_title = if n_sub_vis < n_sub {
                                format!("{first_lbl} ({n_sub_vis}/{n_sub})")
                            } else {
                                format!("{first_lbl} ({n_sub})")
                            };
                            let id = ui.make_persistent_id(("anim_parts_sub", cat, comp_opt.unwrap_or(0)));
                            let state = egui::collapsing_header::CollapsingState::load_with_default_open(
                                ui.ctx(),
                                id,
                                !q.trim().is_empty(),
                            );
                            let head = state.show_header(ui, |ui| {
                                let mut on = all_on;
                                let resp = ui.add(
                                    egui::Checkbox::new(&mut on, RichText::new(sub_title))
                                        .indeterminate(n_sub_vis > 0 && !all_on),
                                );
                                if resp.changed() {
                                    for &i in &members {
                                        if on {
                                            view.hidden_parts.remove(&entries[i].key);
                                        } else {
                                            view.hidden_parts.insert(entries[i].key.clone());
                                        }
                                    }
                                }
                                if resp.hovered() {
                                    *hover_comp = comp_opt;
                                }
                            });
                            head.body(|ui| {
                                for &i in &members {
                                    draw_leaf(ui, &entries[i], view, hover_comp, pending_focus);
                                }
                            });
                        }
                    }
                };

                egui::ScrollArea::vertical().id_salt("anim_parts_scroll").max_height(260.0).show(ui, |ui| {
                    if active_cats.len() == 1 {
                        let cat = active_cats[0];
                        draw_cat_items(ui, cat, &by_cat[cat], &mut self.view, &mut self.hover_part_comp, &mut self.pending_focus_part);
                    } else {
                        for &cat in &active_cats {
                            let idxs = &by_cat[cat];
                            let n_cat = idxs.len();
                            let n_cat_vis = idxs.iter().filter(|&&i| !self.view.hidden_parts.contains(&entries[i].key)).count();
                            let all_on = n_cat_vis == n_cat;
                            let title = if n_cat_vis < n_cat {
                                format!("{} ({n_cat_vis}/{n_cat})", CAT_NAMES[cat])
                            } else {
                                format!("{} ({n_cat})", CAT_NAMES[cat])
                            };
                            let id = ui.make_persistent_id(("anim_parts_cat", cat));
                            let state = egui::collapsing_header::CollapsingState::load_with_default_open(
                                ui.ctx(),
                                id,
                                true,
                            );
                            let head = state.show_header(ui, |ui| {
                                let mut on = all_on;
                                let resp = ui
                                    .add(
                                        egui::Checkbox::new(&mut on, RichText::new(title).strong())
                                            .indeterminate(n_cat_vis > 0 && !all_on),
                                    )
                                    .on_hover_text("Toggle visibility of all parts in this category");
                                if resp.changed() {
                                    for &i in idxs {
                                        if on {
                                            self.view.hidden_parts.remove(&entries[i].key);
                                        } else {
                                            self.view.hidden_parts.insert(entries[i].key.clone());
                                        }
                                    }
                                }
                            });
                            head.body(|ui| {
                                draw_cat_items(ui, cat, idxs, &mut self.view, &mut self.hover_part_comp, &mut self.pending_focus_part);
                            });
                        }
                    }
                });
            });
        ui.separator();
    }

    /// Animation / mode-shape settings: parts tree, color quantity (and for harmonic results the
    /// component, quantity and frequency), display options, overlays and force vectors.
    fn anim_tree(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        use super::harmonic::{self, HField};
        let anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[anim_case];
        self.hover_part_comp = None;
        self.parts_tree(ui, r, anim_case);
        // only the quantities this result has data for
        let avail = r_fields(r);
        if self.view.field != Field::None && !avail.iter().any(|(f, _)| *f == self.view.field) {
            self.view.field = avail.first().map(|x| x.0).unwrap_or(Field::None);
        }
        egui::CollapsingHeader::new(RichText::new("Color by").strong())
            .id_salt("anim_sec_color_by")
            .default_open(false)
            .show(ui, |ui| {
                if self.harmonic_mode(r) {
                    let h = self.harm.get_or_insert_with(Default::default);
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
                        if before != h.quantity {
                            h.sync_cmap(&mut self.view.cmap);
                        }
                        if h.quantity == super::fields::Quantity::Magnitude {
                            ui.checkbox(&mut h.hold_amp, "hold peak |X|")
                                .on_hover_text("Keep the peak amplitude contour |X| fixed while animating the deformed shape");
                        }
                    }
                    ui.separator();
                    let freq_u = UnitSel::get(ui.ctx(), "Hz");
                    egui::CollapsingHeader::new(RichText::new(format!("Frequencies ({})", r.harmonics.len())).strong())
                        .id_salt("harm_freqs")
                        .default_open(true)
                        .show(ui, |ui| {
                            viewkit::search_box(
                                ui,
                                ui.make_persistent_id("harm_freq_search"),
                                &mut h.freq_search,
                                "Filter frequency…",
                                None,
                            );
                            let fq = h.freq_search.clone();
                            egui::ScrollArea::vertical().id_salt("harm_freq_list").max_height(260.0).show(ui, |ui| {
                                let mut shown_any = false;
                                for (k, hk) in r.harmonics.iter().enumerate() {
                                    let lbl = viewkit::fmt_unit(freq_u.v(hk.freq), &freq_u.shown);
                                    if !fq.trim().is_empty() && !matches_filter(&fq, &[&lbl, &format!("{} Hz", viewkit::fmt2(hk.freq))]) {
                                        continue;
                                    }
                                    shown_any = true;
                                    ui.selectable_value(&mut h.freq, k, lbl);
                                }
                                if !shown_any {
                                    ui.label(RichText::new("No frequency matches the filter.").weak());
                                }
                            });
                        });
                } else {
                    for (f, n) in &avail {
                        ui.radio_value(&mut self.view.field, *f, n);
                    }
                    ui.radio_value(&mut self.view.field, Field::None, "none");
                }
            });
        ui.separator();
        let is_harm = self.harmonic_mode(r);
        egui::CollapsingHeader::new(RichText::new("Display").strong())
            .id_salt("anim_sec_display")
            .default_open(false)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label("Colormap");
                    let auto_cmap = is_harm && self.harm.as_ref().map_or(true, |h| h.auto_cmap);
                    let cur = if auto_cmap {
                        format!("Auto ({})", self.view.cmap.map(|c| c.name()).unwrap_or("Default"))
                    } else {
                        self.view.cmap.map(|c| c.name()).unwrap_or("Default").to_string()
                    };
                    egui::ComboBox::from_id_salt("anim_cmap").selected_text(cur).width(120.0).show_ui(ui, |ui| {
                        if is_harm
                            && ui
                                .selectable_label(auto_cmap, "Auto (match quantity)")
                                .clicked()
                        {
                            let h = self.harm.get_or_insert_with(Default::default);
                            h.auto_cmap = true;
                            h.sync_cmap(&mut self.view.cmap);
                        }
                        if ui.selectable_label(!auto_cmap && self.view.cmap.is_none(), "Default").clicked() {
                            self.view.cmap = None;
                            if is_harm {
                                self.harm.get_or_insert_with(Default::default).auto_cmap = false;
                            }
                        }
                        for c in wbm::render::Colormap::ALL {
                            if ui.selectable_label(!auto_cmap && self.view.cmap == Some(c), c.name()).clicked() {
                                self.view.cmap = Some(c);
                                if is_harm {
                                    self.harm.get_or_insert_with(Default::default).auto_cmap = false;
                                }
                            }
                        }
                    });
                });
                if is_harm {
                    let h = self.harm.get_or_insert_with(Default::default);
                    if ui
                        .checkbox(&mut h.auto_cmap, "Auto colormap")
                        .on_hover_text("Automatically switch colormap for signed (Coolwarm), phase (Twilight), and magnitude quantities")
                        .changed()
                        && h.auto_cmap
                    {
                        h.sync_cmap(&mut self.view.cmap);
                    }
                    ui.checkbox(&mut h.auto_range, "Auto range").on_hover_text("Color range from this frequency's values (fixed over the cycle while animating)");
                    if !h.auto_range {
                        let step = 0.01 * (h.range.1 - h.range.0).abs().max(1e-6);
                        super::numfield::bounded_range_pair(
                            ui,
                            &mut h.range.0,
                            &mut h.range.1,
                            f64::NEG_INFINITY,
                            f64::INFINITY,
                            step,
                        );
                    }
                    ui.checkbox(&mut h.auto_scale, "Auto deformation").on_hover_text("The largest displacement amplitude at this frequency is drawn as 8 % of the model size × the factor");
                    if h.auto_scale {
                        ui.add(egui::Slider::new(&mut h.factor, 0.0..=10.0).text("× factor").max_decimals(2));
                    } else {
                        super::numfield::bounded_drag(ui, &mut h.manual, 0.0, 1e9, |dv| dv.speed(0.1).prefix("deformation × ").custom_formatter(|v, _| viewkit::fmt2(v))).on_hover_text("Factor on the true displacement amplitude (1 = true scale)");
                    }
                }
                ui.checkbox(&mut self.view.show_names, "Labels");
                ui.checkbox(&mut self.view.show_ground, "Ground").on_hover_text("Show floors and vehicle terrains (deformable soil included)");
                ui.checkbox(&mut self.view.show_axes, "Joint axes").on_hover_text("Show each joint's axis direction");
                ui.checkbox(&mut self.view.show_glyphs, "Joint / drive glyphs").on_hover_text("Revolute, prismatic and spherical joints, motors, gears and belts drawn as parts that turn and slide with the bodies");
            });
        if !is_harm {
            if super::cfd3d::has_data(r) {
                self.cfd3_mut().tree(ui, r);
            }
            if !r.nozzle_fields.is_empty() {
                self.nozzle_mut().anim_tree(ui, r);
            }
            if super::mag3d::MagOverlay3d::has_data(r.mag.as_ref(), r.mag_3d.as_ref()) {
                ui.separator();
                self.mag3.get_or_insert_with(Default::default).tree_with_3d(ui, r.mag.as_ref(), r.mag_3d.as_ref(), &mut self.view.mag3d);
            }
            if super::sensor_view::has_data(r) {
                self.sensor_mut().anim_controls(ui, r);
            }
            super::robotics_viz::anim_controls(&mut self.robotics_ov, ui, r);
        }
        if !r.arrows.is_empty() || r.frames.iter().any(|f| !f.contacts.is_empty()) {
            ui.separator();
            let dark = ui.visuals().dark_mode;
            let fc = force_text_col(dark);
            let mc = moment_text_col(dark);
            let cc = contact_text_col(dark);
            let f = &mut self.forces;
            egui::CollapsingHeader::new(RichText::new("Vectors").strong())
                .id_salt("anim_sec_vectors")
                .default_open(false)
                .show(ui, |ui| {
                    ui.checkbox(&mut f.forces, (icons::atom_colored(views::VECTOR, 14.0, fc), RichText::new("forces").color(fc))).on_hover_text("Joint, motor and spring reaction forces as arrows");
                    ui.checkbox(&mut f.moments, (icons::atom_colored(views::MOMENT, 14.0, mc), RichText::new("moments").color(mc))).on_hover_text("Joint reaction moments as double-headed arrows");
                    ui.checkbox(&mut f.contacts, (icons::atom_colored(views::DOT, 14.0, cc), RichText::new("contacts").color(cc))).on_hover_text("Contact forces as arrows at the contact points (the strongest ones of each frame), scaled on their own");
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Show");
                        for (i, n) in ["vector", "x", "y", "z"].iter().enumerate() {
                            ui.selectable_value(&mut f.component, i, *n);
                        }
                    });
                    ui.checkbox(&mut f.auto, "automatic scale").on_hover_text("The largest vector over the whole animation is drawn a quarter of the model size long (reaction forces, moments and contact forces are scaled separately)");
                    if f.auto {
                        ui.add(egui::Slider::new(&mut f.factor, 0.05..=20.0).logarithmic(true).text("× scale").max_decimals(2));
                    } else {
                        ui.horizontal(|ui| {
                            super::numfield::bounded_drag(ui, &mut f.manual, (1e-12) as f64, (1e6) as f64, |dv| dv.speed(1e-5).custom_formatter(|v, _| viewkit::fmt2(v)));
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
                });
        }
    }

    fn cursor_time(&self, results: &[CaseResult]) -> Option<f64> {
        results.get(self.anim_case).and_then(|r| r.time.get(self.frame)).copied()
    }

    /// Cached single-sided amplitude spectrum via radix-2 Cooley-Tukey FFT.
    fn cached_fft(&mut self, ci: usize, ch_idx: usize, t: &[f64], y: &[f64]) -> Vec<[f64; 2]> {
        let key = (ci, ch_idx, t.as_ptr() as usize, y.len());
        if let Some(hit) = self.fft_cache.get(&key) {
            return hit.clone();
        }
        let spec = amplitude_spectrum(t, y);
        if self.fft_cache.len() > 256 {
            self.fft_cache.clear();
        }
        self.fft_cache.insert(key, spec.clone());
        spec
    }

    fn plots(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let dark = ui.visuals().dark_mode;
        let Some(r0) = results
            .iter()
            .enumerate()
            .filter(|(ci, _)| self.case_on[*ci])
            .map(|(_, r)| r)
            .find(|r| !r.channels.is_empty())
            .or_else(|| results.iter().enumerate().find(|(ci, _)| self.case_on[*ci]).map(|(_, r)| r))
        else {
            viewkit::empty_state(ui, views::PLOT, "No case enabled", "Enable at least one case in the Cases list on the left.");
            return;
        };
        super::robotics_viz::plot_preset_bar(ui, r0, &mut self.selected);
        if self.selected.is_empty() {
            viewkit::empty_state(
                ui,
                views::PLOT,
                "No quantities selected",
                "Tick a quantity type (position, velocity, force, …) or individual channels in the tree on the left.",
            );
            return;
        }
        let static_x = r0.kind == StudyKind::Static;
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
            let valid = self
                .xy_x_chan
                .as_ref()
                .is_some_and(|(c, n)| all_x_ch.iter().any(|x| &x.0 == c && &x.1 == n));
            if !valid {
                self.xy_x_chan = self
                    .selected
                    .first()
                    .cloned()
                    .or_else(|| all_x_ch.first().map(|x| (x.0.clone(), x.1.clone())));
            }
        }

        // Compact plot controls bar: X-vs-Y, Split Subplots, Log Y, Dual A/B Cursors
        ui.horizontal_wrapped(|ui| {
            if allow_xy {
                ui.selectable_value(&mut self.xy_mode, false, "Y vs Time");
                ui.selectable_value(&mut self.xy_mode, true, "X vs Y")
                    .on_hover_text("Plot selected channels against another channel instead of time (phase portraits, hysteresis, torque-speed)");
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
                                let lbl = if u.is_empty() { format!("{c}: {n}") } else { format!("{c}: {n} [{u}]") };
                                if ui.selectable_label(sel, lbl).clicked() {
                                    self.xy_x_chan = Some((c.clone(), n.clone()));
                                }
                            }
                        });
                }
                ui.separator();
            }
            ui.checkbox(&mut self.split_subplots, "Split Subplots")
                .on_hover_text("Draw each selected channel in its own subplot instead of grouping by unit");
            ui.checkbox(&mut self.log_y, "Log Y")
                .on_hover_text("Logarithmic vertical axis (plots positive values on a base-10 log scale)");
            if !self.xy_mode {
                ui.checkbox(&mut self.cursors_on, "Cursors A/B")
                    .on_hover_text("Interactive dual vertical cursors (drag A/B lines on the plot to measure Δx and Δy)");
                if self.cursors_on && ui.small_button("Reset A/B").clicked() {
                    self.cursor_a = None;
                    self.cursor_b = None;
                }
            }
            if static_x && arc_load_factor(r0).is_some() {
                ui.separator();
                ui.checkbox(&mut self.arc_lambda_x, "X Axis: Load Factor λ")
                    .on_hover_text("Arc-length (Riks) study: plot against load factor λ or path point");
            }
        });

        // Build subplot groups: either by unique unit, or one subplot per selected channel
        enum PlotGroup {
            ByUnit(String),
            SingleChannel(String, String, String),
        }
        let mut groups: Vec<PlotGroup> = vec![];
        if self.split_subplots {
            for (c, n) in &self.selected {
                let unit = results
                    .iter()
                    .enumerate()
                    .filter(|(ci, _)| self.case_on[*ci])
                    .find_map(|(_, r)| r.channels.iter().find(|ch| &ch.comp == c && &ch.name == n).map(|ch| ch.unit.clone()));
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

        let h = ((ui.available_height() - 10.0 * groups.len() as f32) / groups.len().max(1) as f32).clamp(150.0, 520.0);
        let reset = std::mem::take(&mut self.reset_plots);
        let ncases = results.iter().enumerate().filter(|(i, _)| self.case_on[*i]).count();
        let cursor = self.cursor_time(results);
        let arc_x = static_x && self.arc_lambda_x && arc_load_factor(r0).is_some();

        let (xn, xnative, xname): (String, String, String) = if self.xy_mode {
            if let Some((xc, xn_ch)) = &self.xy_x_chan {
                let xu = all_x_ch
                    .iter()
                    .find(|x| &x.0 == xc && &x.1 == xn_ch)
                    .map(|x| x.2.clone())
                    .unwrap_or_default();
                (xn_ch.clone(), xu, format!("{xc}: {xn_ch}"))
            } else {
                ("x".into(), String::new(), "x".into())
            }
        } else if arc_x {
            ("λ".into(), String::new(), "load factor λ".into())
        } else if static_x && arc_load_factor(r0).is_some() {
            ("point".into(), String::new(), "path point (converged point of the arc-length path)".into())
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

        let mut cursor_traces: Vec<(String, Color32, String, Vec<[f64; 2]>)> = vec![];
        let mut x_bounds_all: Option<(f64, f64)> = None;

        egui::ScrollArea::vertical().id_salt("plots_main_scroll").show(ui, |ui| {
            for (gi, grp) in groups.iter().enumerate() {
                let (unit, title_opt): (&str, Option<String>) = match grp {
                    PlotGroup::ByUnit(u) => (u.as_str(), None),
                    PlotGroup::SingleChannel(c, n, u) => (u.as_str(), Some(format!("{c}: {n}"))),
                };
                if let Some(t) = &title_opt {
                    ui.label(RichText::new(t).strong());
                }
                let ys = UnitSel::get(&ctx, unit);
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

                // Precompute traces outside plot closure so cached_fft can borrow &mut self cleanly
                let mut prepared: Vec<(String, Color32, LineStyle, Vec<[f64; 2]>)> = vec![];
                let mut si = 0usize;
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
                        let raw_pts: Vec<[f64; 2]> = if xy_mode {
                            if let Some((xc, xn_ch)) = &xy_x_chan
                                && let Some(xk) = r.channels.iter().position(|ch| &ch.comp == xc && &ch.name == xn_ch)
                            {
                                ys.xy(
                                    &xs,
                                    r.data[xk]
                                        .iter()
                                        .zip(r.data[k].iter())
                                        .filter(|(x, y)| x.is_finite() && y.is_finite())
                                        .map(|(x, y)| (*x, *y)),
                                )
                            } else {
                                vec![]
                            }
                        } else if let Some(l) = if arc_x { arc_load_factor(r) } else { None } {
                            ys.xy(&xs, l.iter().zip(r.data[k].iter()).filter(|(x, y)| x.is_finite() && y.is_finite()).map(|(x, y)| (*x, *y)))
                        } else if self.fft {
                            let spec = self.cached_fft(ci, k, &r.time, &r.data[k]);
                            ys.xy(&xs, spec.into_iter().map(|p| (p[0], p[1])))
                        } else {
                            ys.xy(&xs, r.time.iter().zip(r.data[k].iter()).filter(|(_, y)| y.is_finite()).map(|(t, y)| (*t, *y)))
                        };
                        for p in &raw_pts {
                            if p[0].is_finite() {
                                x_bounds_all = Some(match x_bounds_all {
                                    Some((lo, hi)) => (lo.min(p[0]), hi.max(p[0])),
                                    None => (p[0], p[0]),
                                });
                            }
                        }
                        let plot_pts: Vec<[f64; 2]> = if log_y {
                            raw_pts
                                .iter()
                                .filter(|p| p[0].is_finite() && p[1].is_finite() && p[1] > 0.0)
                                .map(|p| [p[0], p[1].log10()])
                                .collect()
                        } else {
                            raw_pts.clone()
                        };
                        let label = if ncases > 1 { format!("{c}: {n} — {}", r.case_name) } else { format!("{c}: {n}") };
                        let (col, style) = if ncases > 1 {
                            (
                                viewkit::pal_for(ci, dark),
                                match si % 3 {
                                    0 => LineStyle::Solid,
                                    1 => LineStyle::dashed_dense(),
                                    _ => LineStyle::dotted_dense(),
                                },
                            )
                        } else {
                            (viewkit::pal_for(si, dark), LineStyle::Solid)
                        };
                        if cursors_on {
                            cursor_traces.push((label.clone(), col, ys.shown.clone(), raw_pts));
                        }
                        prepared.push((label, col, style, plot_pts));
                    }
                    if any {
                        si += 1;
                    }
                }

                let resp = viewkit::with_legend(ui, plot).show(ui, |pu| {
                    let group_id = (!xy_mode).then(|| egui::Id::unique(("time_cursor", self.fft, &xs.shown)));
                    let mut hv = Hover::begin(pu, group_id);
                    for (label, col, style, pts) in prepared {
                        hv.line(pu, label, col, 2.0, style, &ys.shown, pts);
                    }
                    hv
                });

                if let Some(t) = cursor
                    && self.tab == RTab::Plots
                    && self.frame > 0
                    && !self.fft
                    && !static_x
                    && !xy_mode
                {
                    viewkit::now_line_themed(ui, &resp.transform, xs.v(t));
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
                        ("A", self.cursor_a, super::theme::accent(dark)),
                        ("B", self.cursor_b, super::theme::warn(dark)),
                    ] {
                        if let Some(x) = x_opt {
                            let px = resp.transform.position_from_point_x(x);
                            if px.is_finite() && px >= frame.left() && px <= frame.right() {
                                painter.line_segment([Pos2::new(px, frame.top()), Pos2::new(px, frame.bottom())], Stroke::new(1.5, col));
                                let badge = Rect::from_min_size(Pos2::new((px - 8.0).clamp(frame.left() + 2.0, frame.right() - 18.0), frame.top() + 3.0), Vec2::new(16.0, 15.0));
                                painter.rect_filled(badge, CornerRadius::same(3), col);
                                painter.text(badge.center(), Align2::CENTER_CENTER, tag, FontId::proportional(super::theme::FONT_MIN), super::theme::on_solid(col));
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
                viewkit::axis_chips(ui, &resp.response, &resp.transform, Some((xname_eff, xnative_eff)), Some((y_chip_lbl, unit)));
                ui.add_space(8.0);
            }

            // Dual A/B cursor readout table
            if cursors_on
                && let (Some(xa), Some(xb)) = (self.cursor_a, self.cursor_b)
            {
                let dx = xb - xa;
                let x_unit_str = if ord.on_axis() { "" } else { xs.shown.as_str() };
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Cursors A/B").strong());
                    let mut a_val = xa;
                    if super::numfield::bounded_drag(ui, &mut a_val, f64::NEG_INFINITY, f64::INFINITY, |dv| dv.speed((dx.abs() * 0.005).max(1e-6)).prefix("A = ").custom_formatter(|v, _| viewkit::fmt2(v))).changed() {
                        self.cursor_a = Some(a_val);
                    }
                    let mut b_val = xb;
                    if super::numfield::bounded_drag(ui, &mut b_val, f64::NEG_INFINITY, f64::INFINITY, |dv| dv.speed((dx.abs() * 0.005).max(1e-6)).prefix("B = ").custom_formatter(|v, _| viewkit::fmt2(v))).changed() {
                        self.cursor_b = Some(b_val);
                    }
                    ui.label(RichText::new(format!("Δx = {}", viewkit::fmt_unit(dx, x_unit_str))).strong());
                    if dx.abs() > 1e-15 && x_unit_str == "s" {
                        ui.label(RichText::new(format!("1/|Δx| = {} Hz", viewkit::fmt2(1.0 / dx.abs()))).weak());
                    }
                });
                let interp = |pts: &[[f64; 2]], x: f64| -> Option<f64> {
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
                egui::Grid::new("plots_ab_cursors").striped(true).spacing([12.0, 3.0]).show(ui, |ui| {
                    ui.label(RichText::new("Trace").strong());
                    ui.label(RichText::new("y(A)").strong());
                    ui.label(RichText::new("y(B)").strong());
                    ui.label(RichText::new("Δy = y(B) − y(A)").strong());
                    ui.end_row();
                    for (lbl, col, u, pts) in &cursor_traces {
                        let ya = interp(pts, xa);
                        let yb = interp(pts, xb);
                        ui.label(RichText::new(lbl).color(super::theme::adapt_text_for_theme(*col, dark)));
                        ui.label(ya.map(|v| viewkit::fmt_unit(v, u)).unwrap_or_else(|| "–".into()));
                        ui.label(yb.map(|v| viewkit::fmt_unit(v, u)).unwrap_or_else(|| "–".into()));
                        ui.label(match (ya, yb) {
                            (Some(a), Some(b)) => viewkit::fmt_unit(b - a, u),
                            _ => "–".into(),
                        });
                        ui.end_row();
                    }
                });
                ui.add_space(8.0);
            }

            if self.ee_on && !static_x && !self.fft {
                let mut rows = vec![];
                for (n, (c, name)) in selected_list.iter().enumerate() {
                    for (ci, r) in results.iter().enumerate().filter(|(ci, _)| self.case_on[*ci]) {
                        let Some(k) = r.channels.iter().position(|ch| &ch.comp == c && &ch.name == name) else { continue };
                        let st = self.ee.get(&format!("{ci}:{k}:{}", r.time.len()), || viewkit::ee_stats(&r.time, &r.data[k], None));
                        let label = if ncases > 1 { format!("{c}: {name} — {}", r.case_name) } else { format!("{c}: {name}") };
                        rows.push(viewkit::EeRow { label, unit: r.channels[k].unit.clone(), color: viewkit::pal_for(n, dark), st });
                    }
                }
                ui.label(RichText::new("Read-outs of the selected channels").strong());
                viewkit::ee_table(ui, "plots_ee", &rows, 300.0);
            }
        });
    }

    /// Collects all unique channels and scalar metrics across enabled cases, sorted predictably.
    fn contour_z_options(&self, results: &[CaseResult]) -> Vec<(ContourZ, String, bool)> {
        // (ContourZ, native_unit, any_nonzero)
        let mut map: HashMap<ContourZ, (String, bool)> = HashMap::new();
        for (ci, r) in results.iter().enumerate() {
            if !self.case_on.get(ci).copied().unwrap_or(true) {
                continue;
            }
            for (k, ch) in r.channels.iter().enumerate() {
                let key = ContourZ::Channel(ch.comp.clone(), ch.name.clone());
                let entry = map.entry(key).or_insert_with(|| (ch.unit.clone(), false));
                if !entry.1
                    && let Some(vals) = r.data.get(k)
                    && vals.iter().any(|v| v.is_finite() && v.abs() > viewkit::NEAR_ZERO_TOL)
                {
                    entry.1 = true;
                }
            }
            for (comp, name, val, unit) in &r.metrics {
                if !val.is_finite() {
                    continue;
                }
                let key = ContourZ::Metric(comp.clone(), name.clone());
                let entry = map.entry(key).or_insert_with(|| (unit.clone(), false));
                if val.abs() > viewkit::NEAR_ZERO_TOL {
                    entry.1 = true;
                }
            }
        }
        let mut out: Vec<(ContourZ, String, bool)> = map.into_iter().map(|(z, (u, nz))| (z, u, nz)).collect();
        out.sort_by(|a, b| {
            a.0.is_metric()
                .cmp(&b.0.is_metric())
                .then_with(|| a.0.comp().cmp(b.0.comp()))
                .then_with(|| a.0.name().cmp(b.0.name()))
        });
        out
    }

    /// Ensures `self.contour.z_sel` points to a valid channel or metric in `z_opts`.
    fn ensure_contour_z(&mut self, z_opts: &[(ContourZ, String, bool)]) {
        if let Some(cur) = &self.contour.z_sel
            && z_opts.iter().any(|(z, _, _)| z == cur)
        {
            return;
        }
        // Prefer any channel already selected in Time / Sweep
        for (c, n) in &self.selected {
            let cand = ContourZ::Channel(c.clone(), n.clone());
            if z_opts.iter().any(|(z, _, _)| z == &cand) {
                self.contour.z_sel = Some(cand);
                return;
            }
        }
        // Else prefer the first nonzero quantity, falling back to the first available
        self.contour.z_sel = z_opts
            .iter()
            .find(|(_, _, nz)| *nz)
            .or_else(|| z_opts.first())
            .map(|(z, _, _)| z.clone());
    }

    /// Sidebar single-select Z quantity / metric picker shown when `RTab::Plots` is in 2D Contour mode.
    fn contour_tree(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let z_opts = self.contour_z_options(results);
        self.ensure_contour_z(&z_opts);
        ui.label(RichText::new("Contour Z Quantity").strong());
        viewkit::search_box(
            ui,
            ui.make_persistent_id("contour_z_filter"),
            &mut self.filter_contour,
            "Filter Z quantities…",
            None,
        );
        let f = self.filter_contour.clone();
        egui::ScrollArea::vertical().id_salt("contour_z_tree").show(ui, |ui| {
            let metrics: Vec<&(ContourZ, String, bool)> = z_opts
                .iter()
                .filter(|(z, u, _)| z.is_metric() && matches_filter(&f, &[z.comp(), z.name(), u, "metric"]))
                .collect();
            let channels: Vec<&(ContourZ, String, bool)> = z_opts
                .iter()
                .filter(|(z, u, _)| !z.is_metric() && matches_filter(&f, &[z.comp(), z.name(), u, quantity_group(z.name(), u)]))
                .collect();
            if !metrics.is_empty() {
                egui::CollapsingHeader::new(RichText::new(format!("Metrics ({})", metrics.len())).strong())
                    .id_salt("contour_metrics_hdr")
                    .default_open(true)
                    .show(ui, |ui| {
                        for (z, u, _) in metrics {
                            let sel = self.contour.z_sel.as_ref() == Some(z);
                            let lbl = if u.trim().is_empty() || u.trim() == "-" {
                                format!("{}: {}", z.comp(), z.name())
                            } else {
                                format!("{}: {} [{u}]", z.comp(), z.name())
                            };
                            if ui.selectable_label(sel, lbl).clicked() {
                                self.contour.z_sel = Some(z.clone());
                            }
                        }
                    });
            }
            if !channels.is_empty() {
                // Group channels by component (alphabetical, already sorted)
                let mut comps: Vec<&str> = Vec::new();
                for (z, _, _) in &channels {
                    if comps.last().copied() != Some(z.comp()) {
                        comps.push(z.comp());
                    }
                }
                for comp in comps {
                    let members: Vec<&(ContourZ, String, bool)> = channels.iter().copied().filter(|(z, _, _)| z.comp() == comp).collect();
                    let has_sel = members.iter().any(|(z, _, _)| self.contour.z_sel.as_ref() == Some(z));
                    egui::CollapsingHeader::new(RichText::new(format!("{comp} ({})", members.len())).strong())
                        .id_salt(("contour_comp", comp))
                        .default_open(has_sel || !f.is_empty())
                        .show(ui, |ui| {
                            for (z, u, _) in members {
                                let sel = self.contour.z_sel.as_ref() == Some(z);
                                let lbl = if u.trim().is_empty() || u.trim() == "-" {
                                    z.name().to_string()
                                } else {
                                    format!("{} [{u}]", z.name())
                                };
                                if ui.selectable_label(sel, lbl).clicked() {
                                    self.contour.z_sel = Some(z.clone());
                                }
                            }
                        });
                }
            }
            if z_opts.is_empty() {
                ui.label(RichText::new("No channels or metrics available.").weak());
            }
        });
    }

    /// 2D Operating-Point Contour / Carpet Map rendered cleanly with `egui::Painter`:
    /// bilinear interpolation on regular tensor-product grids or normalized Shepard IDW on scattered
    /// DOE grids, marching-squares iso-contours with inline labels, case markers, axis ticks,
    /// vertical colorbar legend, and interactive hover readout.
    fn contour_plot(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        if self.case_params.len() < 2 || results.len() < 2 {
            ui.label(RichText::new("2D Contour Map requires at least 2 simulated cases and 2 numeric case parameters.").weak());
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

        // Controls toolbar for X, Y, Z, Stat, Colormap, Contour levels, and overlays
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("X:").strong());
            let x_lbl = param_label(&self.case_params[self.contour.x_param]);
            let mut new_x = self.contour.x_param;
            egui::ComboBox::from_id_salt("contour_x_param")
                .selected_text(x_lbl)
                .width(126.0)
                .show_ui(ui, |ui| {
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

            ui.label(RichText::new("Y:").strong());
            let y_lbl = param_label(&self.case_params[self.contour.y_param]);
            let mut new_y = self.contour.y_param;
            egui::ComboBox::from_id_salt("contour_y_param")
                .selected_text(y_lbl)
                .width(126.0)
                .show_ui(ui, |ui| {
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

            ui.label(RichText::new("Z:").strong());
            let cur_z_lbl = self
                .contour
                .z_sel
                .as_ref()
                .and_then(|cur| z_opts.iter().find(|(z, _, _)| z == cur).map(|(z, u, _)| z.label(u)))
                .unwrap_or_else(|| "Select quantity".into());
            egui::ComboBox::from_id_salt("contour_z_sel")
                .selected_text(cur_z_lbl)
                .width(190.0)
                .show_ui(ui, |ui| {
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

            egui::ComboBox::from_id_salt("contour_cmap")
                .selected_text(self.contour.cmap.name())
                .width(88.0)
                .show_ui(ui, |ui| {
                    for c in wbm::render::Colormap::ALL {
                        ui.selectable_value(&mut self.contour.cmap, c, c.name());
                    }
                });

            super::numfield::bounded_drag(ui, &mut self.contour.n_levels, 3.0, 12.0, |dv| dv.speed(0.1).prefix("levels "))
                .on_hover_text("Number of evenly spaced iso-contour levels");
            ui.checkbox(&mut self.contour.show_markers, "Cases")
                .on_hover_text("Show simulated operating-point markers (click a marker to select that case)");
            ui.checkbox(&mut self.contour.show_labels, "Labels")
                .on_hover_text("Show inline iso-contour level values");
            if (self.contour.zoom - 1.0).abs() > 1e-3 || self.contour.pan[0].abs() > 1e-4 || self.contour.pan[1].abs() > 1e-4 {
                if ui.small_button("Fit").on_hover_text("Reset pan and zoom (or double-click map)").clicked() {
                    self.contour.pan = [0.0, 0.0];
                    self.contour.zoom = 1.0;
                }
            }
        });
        ui.separator();

        let Some(z_sel) = self.contour.z_sel.clone() else {
            ui.label(RichText::new("No finite channel or metric is available for the enabled cases.").weak());
            return;
        };
        let z_native_unit = z_opts
            .iter()
            .find(|(z, _, _)| z == &z_sel)
            .map(|(_, u, _)| u.as_str())
            .unwrap_or("");
        let z_usel = UnitSel::get(ui.ctx(), z_native_unit);

        let xp = &self.case_params[self.contour.x_param];
        let yp = &self.case_params[self.contour.y_param];

        // Compute cache key for the interpolated field, texture, and marching-squares contours
        let cache_key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (results.as_ptr() as usize, results.len()).hash(&mut h);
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
                    (r.case, r.time.len(), r.channels.len(), r.metrics.len()).hash(&mut h);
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
                        .and_then(|k| r.data.get(k))
                        .and_then(|vals| self.contour.stat.eval(vals)),
                    ContourZ::Metric(comp, name) => r
                        .metrics
                        .iter()
                        .find(|(c, n, _, _)| c == comp && n == name)
                        .map(|(_, _, v, _)| *v),
                };
                let Some(zv) = z_raw.map(|v| z_usel.v(v)).filter(|v| v.is_finite()) else {
                    continue;
                };
                samples.push(ContourSample {
                    x,
                    y,
                    z: zv,
                    case_idx: ci,
                    case_name: r.case_name.clone(),
                });
            }

            if samples.len() < 2 {
                self.contour.cache = None;
                ui.label(
                    RichText::new("Need at least 2 enabled cases with finite X, Y, and Z values to render a 2D contour map.")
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
                    let rgb = self.contour.cmap.eval(t);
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

        let avail = ui.available_size().max(Vec2::new(300.0, 240.0));
        let (outer, resp) = ui.allocate_exact_size(avail, egui::Sense::click_and_drag());
        let painter = ui.painter_at(outer);
        painter.rect_filled(outer, CornerRadius::same(4), bg);

        let tick_font = FontId::proportional(super::theme::FONT_MIN);
        let (zlo, zhi) = cache.z_range;
        let z_hdr = if cache.z_unit.trim().is_empty() || cache.z_unit.trim() == "-" {
            if z_sel.is_metric() { z_sel.name().to_string() } else { format!("{} ({})", z_sel.name(), self.contour.stat.name()) }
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

        // Interactive pan & zoom on the 2D contour canvas
        if resp.double_clicked() {
            self.contour.pan = [0.0, 0.0];
            self.contour.zoom = 1.0;
        }
        if resp.dragged() {
            let d = resp.drag_delta();
            self.contour.pan[0] = (self.contour.pan[0] - (d.x as f64 / plot_rect.width() as f64) / zoom).clamp(-0.6, 0.6);
            self.contour.pan[1] = (self.contour.pan[1] + (d.y as f64 / plot_rect.height() as f64) / zoom).clamp(-0.6, 0.6);
        }
        if resp.hovered() {
            let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll_y.abs() > 0.1 {
                let factor = (1.0 + scroll_y as f64 * 0.0025).clamp(0.75, 1.35);
                self.contour.zoom = (self.contour.zoom * factor).clamp(0.5, 16.0);
            }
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
            Pos2::new(
                plot_rect.left() + su * plot_rect.width(),
                plot_rect.bottom() - sv * plot_rect.height(),
            )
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
            let rgb = self.contour.cmap.eval(lv.t as f64);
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
                    let g = plot_painter.layout_no_wrap(txt, FontId::proportional(super::theme::FONT_MIN), lbl_fg);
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
        let sel_col = super::theme::vp_select(dark);
        let accent_col = super::theme::accent(dark);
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
                plot_painter.circle_filled(sp, if is_sel { 4.8 } else { 3.8 }, if is_sel { accent_col } else { dot_fill });
                plot_painter.circle_stroke(sp, if is_sel { 4.8 } else { 3.8 }, Stroke::new(1.3, dot_ring));
            }
        }

        // 4. Plot frame, X/Y ticks, and parameter unit labels
        painter.rect_stroke(plot_rect, 0.0, Stroke::new(1.0, wall), StrokeKind::Outside);
        let tick_stroke = Stroke::new(1.0, wall);

        let (x_ticks, x_step) = contour_nice_ticks(x_vis_lo, x_vis_hi, ((plot_rect.width() / 78.0) as usize).clamp(3, 9));
        for xv in x_ticks {
            let su = ((xv - x_vis_lo) / (x_vis_hi - x_vis_lo)) as f32;
            if !(-0.001..=1.001).contains(&su) {
                continue;
            }
            let sx = plot_rect.left() + su * plot_rect.width();
            painter.line_segment([Pos2::new(sx, plot_rect.bottom()), Pos2::new(sx, plot_rect.bottom() + 4.5)], tick_stroke);
            painter.text(
                Pos2::new(sx, plot_rect.bottom() + 7.0),
                Align2::CENTER_TOP,
                viewkit::fmt_tick(xv, x_step),
                tick_font.clone(),
                tc,
            );
        }

        let (y_ticks, y_step) = contour_nice_ticks(y_vis_lo, y_vis_hi, ((plot_rect.height() / 46.0) as usize).clamp(3, 8));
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
            FontId::proportional(super::theme::FONT_MIN),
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
            let rgb = self.contour.cmap.eval((0.5 * (t0 + t1)) as f64);
            painter.rect_filled(
                Rect::from_min_max(Pos2::new(bar.left(), y0), Pos2::new(bar.right(), y1)),
                0.0,
                Color32::from_rgb(rgb[0], rgb[1], rgb[2]),
            );
        }
        // Mark iso-contour levels on the colorbar
        for lv in &cache.levels {
            let sy = bar.bottom() - lv.t * bar_h;
            let rgb = self.contour.cmap.eval(lv.t as f64);
            let lum = 0.299 * rgb[0] as f32 + 0.587 * rgb[1] as f32 + 0.114 * rgb[2] as f32;
            let lcol = if lum > 135.0 { Color32::from_black_alpha(170) } else { Color32::from_white_alpha(200) };
            painter.line_segment([Pos2::new(bar.left(), sy), Pos2::new(bar.right(), sy)], Stroke::new(1.0, lcol));
        }
        painter.rect_stroke(bar, 0.0, Stroke::new(1.0, wall), StrokeKind::Outside);

        let title_px = 5.0_f32;
        let title_py = 2.0_f32;
        let g_hdr = painter.layout_no_wrap(z_hdr, FontId::proportional(super::theme::FONT_MIN), tc);
        let hdr_w = (g_hdr.size().x + 2.0 * title_px).min((outer.right() - 4.0 - bar_box.left()).max(32.0));
        let hdr_h = g_hdr.size().y + 2.0 * title_py;
        let hdr_top = (bar_box.top() - 4.0 - hdr_h).max(outer.top() + 2.0);
        let hdr_box = Rect::from_min_size(Pos2::new(bar_box.left(), hdr_top), Vec2::new(hdr_w, hdr_h));
        viewkit::paint_colorbar_pill(&painter, hdr_box, dark);
        let hdr_clip = Rect::from_min_max(
            Pos2::new(hdr_box.left() + title_px, hdr_box.top()),
            Pos2::new((hdr_box.right() - title_px).max(hdr_box.left() + title_px), hdr_box.bottom()),
        );
        painter
            .with_clip_rect(hdr_clip)
            .galley(Pos2::new(hdr_clip.left(), hdr_box.center().y - 0.5 * g_hdr.size().y), g_hdr, tc);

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
            painter
                .with_clip_rect(clip)
                .galley(Pos2::new(clip.left(), pill.center().y - 0.5 * gt.size().y), gt, tc);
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
            let cross_col = super::theme::contrast_ink(bg).gamma_multiply(0.65);
            plot_painter.line_segment([Pos2::new(hp.x, plot_rect.top()), Pos2::new(hp.x, plot_rect.bottom())], Stroke::new(1.0, cross_col));
            plot_painter.line_segment([Pos2::new(plot_rect.left(), hp.y), Pos2::new(plot_rect.right(), hp.y)], Stroke::new(1.0, cross_col));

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

    /// Camera controls of the 3D views (everything else is in the tree on the left).
    fn anim_controls(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        ui.horizontal_wrapped(|ui| {
            self.anim_controls_inline(ui, results);
        });
    }

    fn anim_controls_inline(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        if let Some(r) = results.get(self.anim_case.min(results.len() - 1)) {
            self.view.follow_menu(ui, "anim_follow", &r.visuals);
        }
        if ui.button("Fit").on_hover_text("Fit the camera to the model").clicked() {
            self.view.fitted = false;
        }
    }

    /// Force / moment / contact arrows of a frame: (point, vector [m], color, moment). The
    /// automatic scale is taken over `frames`.
    fn arrows(&self, r: &CaseResult, snap: &Snapshot, frames: &[Snapshot], dark: bool) -> (Vec<([f64; 3], [f64; 3], Color32, bool)>, String) {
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
        let fc = force_col(dark);
        let mc = moment_col(dark);
        let cc = contact_col(dark);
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
                    out.push((p, fv.map(|x| x * if contact { sc } else { sf }), if contact { cc } else { fc }, false));
                }
            }
            if f.moments {
                let mv = pick([v[3], v[4], v[5]]);
                if norm(mv) > 1e-9 * mmax.max(1e-30) {
                    out.push((p, mv.map(|x| x * sm), mc, true));
                }
            }
        }
        if f.contacts {
            for c in &snap.contacts {
                let cv = pick([c[3], c[4], c[5]]);
                if norm(cv) > 1e-9 * cmax.max(1e-30) {
                    out.push(([c[0] as f64, c[1] as f64, c[2] as f64], cv.map(|x| x * sc), cc, false));
                }
            }
        }
        let comp = ["", " (x)", " (y)", " (z)"][f.component];
        let mut parts = vec![];
        if f.forces && fmax > 0.0 {
            parts.push(format!("max force {} N", viewkit::fmt2(fmax)));
        }
        if f.moments && mmax > 0.0 {
            parts.push(format!("max moment {} N·m", viewkit::fmt2(mmax)));
        }
        if f.contacts && cmax > 0.0 {
            parts.push(format!("max contact force {} N", viewkit::fmt2(cmax)));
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
        let has_m3d = omp::mag::viz::has_mag3d_frames(&r.mag_3d);
        let has_mag_ov = super::mag3d::MagOverlay3d::has_data(r.mag.as_ref(), r.mag_3d.as_ref());
        if (r.frames.is_empty() && !has_m3d && !has_mag_ov)
            || (r.visuals.is_empty()
                && !super::cfd3d::has_data(r)
                && !super::nozzle_view::has_data(r)
                && !has_m3d
                && !has_mag_ov)
        {
            ui.label(RichText::new("This model has no 3D geometry (0D power-train models are shown as plots).").weak());
            return;
        }
        if self.harmonic_mode(r) {
            self.harmonic_animation(ui, results);
            return;
        }
        self.export.render_ok = true;
        self.export.view_3d = true;
        let mag_times = if has_m3d || has_mag_ov {
            super::mag_view::times(r)
        } else {
            vec![]
        };
        let times: Vec<f64> = if r.frames.len() > 1 || (r.frames.len() == 1 && mag_times.len() <= 1) {
            r.frames.iter().map(|f| f.t).collect()
        } else if !mag_times.is_empty() {
            mag_times
        } else {
            vec![0.0]
        };
        if times.len() > 1 {
            let short = r.frames.len() <= 1 && (has_m3d || has_mag_ov);
            self.playback_with(ui, &times, short, |this, ui| {
                this.anim_controls_inline(ui, results);
                ui.separator();
            });
        } else {
            self.anim_controls(ui, results);
        }
        let dummy_snap = Snapshot::default();
        let (snap, ref_snap) = if r.frames.is_empty() {
            (&dummy_snap, &dummy_snap)
        } else {
            let sf = self.frame.min(r.frames.len() - 1);
            // deformable terrain: the frames store the changed tiles only, the shown ground accumulates them
            let key = (self.anim_case, sf, r.frames.len());
            let mut soil = self.soil_snap.take().filter(|(k, _)| *k == key);
            let has_soil = r.visuals.iter().any(|v| matches!(v, omp::assemble::Visual::Terrain { dynamic: Some(_), .. }))
                || r.frames[0].soil.iter().any(|t| !t.is_empty());
            if soil.is_none() && has_soil {
                let mut s = r.frames[sf].clone();
                s.soil = self.soil_acc.at(&r.frames, sf);
                soil = Some((key, s));
            }
            self.soil_snap = soil;
            (self.soil_snap.as_ref().map(|(_, s)| s).unwrap_or(&r.frames[sf]), &r.frames[0])
        };
        let m3d_freq = r
            .mag_3d
            .as_ref()
            .and_then(|m| m.domains.first())
            .and_then(|d| d.frames.get(self.frame.min(d.frames.len().saturating_sub(1))))
            .and_then(|f| f.freq)
            .or_else(|| {
                r.mag
                    .as_ref()
                    .and_then(|m| m.domains.first())
                    .and_then(|d| d.frames.get(self.frame.min(d.frames.len().saturating_sub(1))))
                    .and_then(|f| f.freq)
            });
        let m3d_harm_anim = !self.export.full_quality_active()
            && self.view.mag3d.animate_harmonic
            && r.mag_3d.as_ref().is_some_and(|m| {
                m.domains.iter().any(|d| {
                    d.frames
                        .get(self.frame.min(d.frames.len().saturating_sub(1)))
                        .is_some_and(|fr| fr.freq.is_some() && (!fr.bx_im.is_empty() || !fr.by_im.is_empty() || !fr.bz_im.is_empty()))
                })
            });
        let t_now = times.get(self.frame.min(times.len().saturating_sub(1))).copied().unwrap_or(snap.t);
        let overlay = if let Some(fhz) = m3d_freq {
            format!("{} · {} Hz", r.case_name, viewkit::fmt2(fhz))
        } else if r.kind == StudyKind::DcSweep
            && let Some(m) = r.mag.as_ref().filter(|m| !m.sweep_name.is_empty())
        {
            format!("{} · {} = {}", r.case_name, m.sweep_name, viewkit::fmt_unit(t_now, &m.sweep_unit))
        } else {
            format!("{} · t = {}", r.case_name, viewkit::fmt_time(t_now))
        };
        let dark = ui.visuals().dark_mode;
        let (mut arrows, vlegend) = if r.arrows.is_empty() && snap.contacts.is_empty() { (vec![], String::new()) } else { self.arrows(r, snap, &r.frames, dark) };
        let overlay = if vlegend.is_empty() { overlay } else { format!("{overlay}\n{vlegend}") };
        // CFD domains: objects and probes at their poses, box outlines, the flow quantity on the output planes
        let has_cfd3 = super::cfd3d::has_data(r);
        let anim_case = self.anim_case;
        if has_cfd3 {
            self.cfd3.get_or_insert_with(Default::default).prepare(anim_case, r);
        }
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
        let ui_time = ui.input(|i| i.time);
        let hide_primary = has_cfd3 && !self.cfd3.get_or_insert_with(Default::default).cfg.vis.primary;
        let live_on = self.view.live_active();
        let mut cfd = if has_cfd3 {
            self.cfd3.get_or_insert_with(Default::default).frame(r, snap, &cm, dark, live_on)
        } else {
            Default::default()
        };
        let noz = if !r.nozzle_fields.is_empty() {
            self.nozzle.get_or_insert_with(Default::default).frame3(anim_case, r, snap, &cm)
        } else {
            Default::default()
        };
        let cfd_legend = cfd.legend.is_some();
        let snap = cfd.snap.as_ref().unwrap_or(snap);
        let visuals: &[omp::assemble::Visual] = self.cfd3.as_deref().map_or(r.visuals.as_slice(), |c| c.visuals(r));
        let mag_out = if has_mag_ov {
            self.mag3.get_or_insert_with(Default::default).frame(r.mag.as_ref(), r.mag_3d.as_ref(), self.frame, visuals, snap, &cm, dark, ui_time)
        } else {
            Default::default()
        };
        if mag_out.animating_harmonic || m3d_harm_anim {
            ui.ctx().request_repaint();
        }
        let mag_3d_phase = if m3d_harm_anim {
            Some((ui_time as f32) * std::f32::consts::TAU * 0.35)
        } else {
            None
        };
        arrows.extend(mag_out.arrows);
        // tracer particles are traced a little every frame until done
        let overlay = match cfd.tracing {
            Some((k, n)) => {
                ui.ctx().request_repaint();
                format!("{overlay}\ntracing particles … {k} / {n} frames")
            }
            None => overlay,
        };
        let merge_bounds = |a: Option<([f64; 3], [f64; 3])>, b: Option<([f64; 3], [f64; 3])>| match (a, b) {
            (Some((la, ha)), Some((lb, hb))) => Some((
                [la[0].min(lb[0]), la[1].min(lb[1]), la[2].min(lb[2])],
                [ha[0].max(hb[0]), ha[1].max(hb[1]), ha[2].max(hb[2])],
            )),
            (a, b) => a.or(b),
        };
        let rob_ov = super::robotics_viz::anim_overlay(r, self.frame, &self.robotics_ov);
        let overlay = if rob_ov.hud_lines.is_empty() {
            overlay
        } else {
            format!("{overlay}\n{}", rob_ov.hud_lines.join("\n"))
        };
        let sensor_ov = if super::sensor_view::has_data(r) {
            self.sensor.get_or_insert_with(Default::default).anim_overlay(r, t_now, &cm)
        } else {
            Default::default()
        };
        let base_legend = cfd.legend.take().or(noz.legend.clone());
        let had_base_legend = base_legend.is_some();
        let main_legend = base_legend.or(mag_out.legend.clone()).or(sensor_ov.legend.clone());
        let had_mag_or_base = had_base_legend || mag_out.legend.is_some();
        let highlight: Vec<u32> = if !self.view.live_active() {
            self.hover_part_comp.into_iter().collect()
        } else {
            Vec::new()
        };
        let o = DrawOpts {
            reference: Some(ref_snap),
            t_range: self.t_range(r),
            highlight,
            animating: self.playing && !self.export.active(),
            full_quality_export: self.export.full_quality_active(),
            overlay,
            arrows,
            field_label: r.field_name.clone(),
            surfaces: std::mem::take(&mut cfd.surfaces).into_iter().chain(noz.surfaces).chain(mag_out.surfaces).collect(),
            lines3d: std::mem::take(&mut cfd.lines).into_iter().chain(noz.lines).chain(mag_out.lines3d).collect(),
            polylines: mag_out.polylines.into_iter().chain(rob_ov.polylines).collect(),
            legend: main_legend,
            legends: std::mem::take(&mut cfd.legends)
                .into_iter()
                .chain(if cfd_legend { noz.legend.clone() } else { None })
                .chain(noz.legend_plane)
                .chain(if had_base_legend { mag_out.legend } else { None })
                .chain(if had_mag_or_base { sensor_ov.legend } else { None })
                .collect(),
            meshes: std::mem::take(&mut cfd.meshes).into_iter().chain(mag_out.meshes).collect(),
            liquids: std::mem::take(&mut cfd.liquids),
            dots: std::mem::take(&mut cfd.dots).into_iter().chain(mag_out.dots).chain(sensor_ov.dots).chain(rob_ov.dots).collect(),
            spheres: std::mem::take(&mut cfd.spheres),
            sphere_batches: std::mem::take(&mut cfd.sphere_batches),
            values: if hide_primary { None } else { cfd.values.as_ref() },
            paint: if hide_primary { None } else { cfd.paint.as_ref() },
            bounds: merge_bounds(merge_bounds(cfd.bounds.or(noz.bounds), mag_out.bounds), sensor_ov.bounds),
            mag_3d: self.mag3.as_ref().map_or(true, |m| m.enabled).then_some(r.mag_3d.as_ref()).flatten(),
            mag_3d_frame: self.frame,
            mag_3d_phase,
            // the rendered volume of the CFD or magnetics panel (Enhanced / Path traced presets only)
            media: cfd.media.take().or(mag_out.media),
            ..Default::default()
        };
        let view_rect = egui::Rect::from_min_size(ui.cursor().min, ui.available_size());
        let shown_field = self.view.field;
        if hide_primary {
            self.view.field = Field::None;
        }
        let visuals: &[omp::assemble::Visual] = self.cfd3.as_deref().map_or(r.visuals.as_slice(), |c| c.visuals(r));
        if let Some(pk) = self.pending_focus_part.take()
            && let Some((lo, hi)) = omp::render::scene::bbox_iter_opt(
                visuals.iter().filter(|v| super::view3d::part_key(v) == pk),
                snap,
            )
        {
            self.view.follow = false;
            self.view.fit_box(lo, hi);
        }
        let ev = self.view.show(ui, visuals, snap, &o);
        self.view.field = shown_field;
        if super::sensor_view::has_data(r) {
            self.sensor.get_or_insert_with(Default::default).draw_camera_pip(ui, view_rect, r, anim_case, t_now);
        }
        // read-out of the flow or magnetic quantity under the pointer
        let cur_frame = self.frame;
        if let (Some(p), Some(pos)) = (ev.hover_point, ui.input(|i| i.pointer.hover_pos()))
            && view_rect.contains(pos)
            && let Some(text) = (if has_cfd3 { self.cfd3.as_mut().and_then(|c| c.readout(r, &cfd, p)) } else { None })
                .or_else(|| {
                    (has_m3d || has_mag_ov)
                        .then(|| self.mag3.get_or_insert_with(Default::default).readout(r.mag.as_ref(), r.mag_3d.as_ref(), cur_frame, p, ui_time))
                        .flatten()
                })
        {
            super::viewkit::tip(&ui.painter().with_clip_rect(view_rect), view_rect, pos, &text, dark);
        }
    }

    /// Play / pause, speed and frame slider over frames at `times`. `short` runs (gas dynamics:
    /// milliseconds) play in slow motion: the whole run takes a few seconds at speed 1. The bar also
    /// carries the "Export…" menu (PNG frames, GIF, MP4) that captures the viewer below it frame by frame,
    /// so every animated viewer that shows this bar can be exported.
    fn playback(&mut self, ui: &mut egui::Ui, times: &[f64], short: bool) {
        self.playback_with(ui, times, short, |_, _| {});
    }

    /// Single-row playback bar with optional leading viewer controls (e.g. camera / Fit) placed on the same row.
    fn playback_with(
        &mut self,
        ui: &mut egui::Ui,
        times: &[f64],
        short: bool,
        prefix: impl FnOnce(&mut Self, &mut egui::Ui),
    ) {
        let n = times.len();
        if n == 0 {
            return;
        }
        self.export.touched = true;
        self.export.cyclic = false;
        let live_state = self.export.view_3d.then(|| self.view.live_export_state());
        match self.export.pre(ui.ctx(), live_state) {
            anim_export::Step::Frame(k) => {
                self.frame = k.min(n - 1);
                self.playing = false;
            }
            anim_export::Step::Done(f, p) => {
                self.frame = f.min(n - 1);
                self.playing = p;
                self.play_t = times[self.frame];
            }
            anim_export::Step::Idle => {}
        }
        let exporting = self.export.active();
        let locked_frame = self.frame;
        self.frame = self.frame.min(n - 1);
        let span = times[n - 1] - times[0];
        let uniform_idx = !(span > 0.0);
        let idx_time = |k: usize| -> f64 { if uniform_idx { k as f64 } else { times[k] } };
        // long simulations (e.g. thermal) play in ~10 s, very short ones (shock waves) in ~6 s
        let rate = if uniform_idx {
            if n <= 6 {
                1.0
            } else {
                ((n - 1) as f64 / 6.0).max(0.5)
            }
        } else if span > 20.0 || (short && span < 3.0) {
            span / if short { 6.0 } else { 10.0 }
        } else {
            1.0
        };
        let clip_r = ui.clip_rect().right();
        let row_right = if clip_r.is_finite() { ui.max_rect().right().min(clip_r) } else { ui.max_rect().right() };
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            prefix(self, ui);
            if ui.button(icons::atom(if self.playing { ui::PAUSE } else { ui::PLAY })).on_hover_text("Play / Pause (Space)").clicked()
                || (!exporting && viewkit::playback_space_pressed(ui))
            {
                self.playing = !self.playing;
                if self.frame + 1 >= n {
                    self.frame = 0;
                }
                self.play_t = idx_time(self.frame);
            }
            if ui.button(icons::atom(views::SKIP_START)).on_hover_text("Jump to first frame").clicked() {
                self.frame = 0;
                self.playing = false;
            }
            viewkit::loop_toggle(ui, &mut self.loop_play);
            ui.spacing_mut().slider_width = 56.0;
            ui.add(egui::Slider::new(&mut self.speed, 0.05..=20.0).logarithmic(true).text("×").max_decimals(2))
                .on_hover_text(if uniform_idx {
                    format!("Playback speed (at 1× advances at {} frames/s)", viewkit::fmt2(rate))
                } else if (rate - 1.0).abs() > 1e-12 {
                    format!("Playback speed (at 1× plays at {} × real time)", viewkit::fmt2(rate))
                } else {
                    "Playback speed (1× = real time)".into()
                });
            let mut f = self.frame;
            let export_reserve = if self.export.full_quality_active() {
                240.0
            } else if self.export.active() || self.export.is_encoding() {
                185.0
            } else {
                84.0
            };
            // Measure remaining width on the current line (not full container width) so the slider
            // never pushes Export… or the 3D viewport's right-side legends/controls off-screen.
            let rem = row_right - ui.cursor().min.x;
            ui.spacing_mut().slider_width = (rem - export_reserve - 104.0).max(44.0);
            if ui.add(egui::Slider::new(&mut f, 0..=n - 1).text("frame")).changed() {
                self.frame = f;
                self.playing = false;
            }
            if let Some((f, p)) = self.export.controls(ui, n, times, self.frame, self.playing) {
                self.frame = f.min(n - 1);
                self.playing = p;
            }
        });
        if exporting && self.export.active() {
            // the bar is locked while frames are captured
            self.frame = locked_frame.min(n - 1);
            self.playing = false;
        }
        // the viewer below the bar is what an export captures
        self.export.set_area(ui);
        if self.playing {
            let dt = ui.ctx().input(|i| i.stable_dt).min(0.1) as f64;
            self.play_t += dt * self.speed as f64 * rate;
            if uniform_idx {
                self.frame = (self.play_t.floor().max(0.0) as usize).min(n - 1);
            } else {
                while self.frame + 1 < n && times[self.frame + 1] <= self.play_t {
                    self.frame += 1;
                }
            }
            if self.frame + 1 >= n && !self.export.active() {
                if self.loop_play && n > 1 {
                    self.frame = 0;
                    self.play_t = idx_time(0);
                } else {
                    self.playing = false;
                }
            } else if self.frame + 1 >= n {
                self.playing = false;
            }
            ui.ctx().request_repaint();
        }
    }

    /// Initial / equilibrium switch of the schematic views of a static study.
    fn state_toggle(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            self.state_toggle_inline(ui);
        });
    }

    fn state_toggle_inline(&mut self, ui: &mut egui::Ui) {
        ui.label("state");
        ui.selectable_value(&mut self.frame, 0, "initial");
        ui.selectable_value(&mut self.frame, 1, "equilibrium");
        self.playing = false;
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
        let case = self.anim_case;
        self.engine_for_mut(r).show(ui, case, r, k);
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
        let case = self.anim_case;
        self.cfd_mut().show(ui, case, r, k);
    }

    fn nozzle_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if !super::nozzle_view::has_data(r) {
            ui.label(RichText::new("This case has no nozzle field frames to show.").weak());
            return;
        }
        let times = super::nozzle_view::times(r);
        if times.len() > 1 {
            self.playback(ui, &times, true);
        }
        let k = self.frame.min(times.len().saturating_sub(1));
        let case = self.anim_case;
        self.nozzle_mut().show(ui, case, r, times[k]);
    }

    fn pde_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if !super::pde_view::has_data(r) {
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
                    ui.label(if kind == "mode" { format!("{} of {}", self.frame + 1, axis.len()) } else { format!("{} Hz", viewkit::fmt2(axis[self.frame])) });
                });
            }
        }
        let k = self.frame.min(axis.len().saturating_sub(1));
        let case = self.anim_case;
        self.pde_mut().show(ui, case, r, k);
    }

    fn mag_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if !super::mag_view::has_data(r) {
            ui.label(RichText::new("This case has no magnetics field or B-H trajectory data to show.").weak());
            return;
        }
        let times = super::mag_view::times(r);
        if r.kind == StudyKind::Static && times.len() == 2 {
            self.state_toggle(ui);
        } else if times.len() > 1 {
            self.playback(ui, &times, true);
        }
        let k = self.frame.min(times.len().saturating_sub(1));
        let case = self.anim_case;
        self.mag_mut().show(ui, case, r, k);
    }

    fn timing_tab(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if !super::timing_view::has_data(r) {
            ui.label(RichText::new("This case has no digital timing or logic signals to show.").weak());
            return;
        }
        let case = self.anim_case;
        self.timing_for_mut(results).show(ui, case, r);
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
        let fit_label = if self.tab == RTab::Motor { "Reset Plot" } else { "Fit" };
        let fit_tip = if self.tab == RTab::Motor {
            "Reset the torque-speed plot bounds"
        } else {
            "Fit the view (or double-click it)"
        };
        let freq_note = if self.tab == RTab::Circuit && r.kind == StudyKind::Frequency {
            Some("AC steady state: the frame slider sweeps the frequency; amplitudes oscillate at a slow animation rate")
        } else if self.tab == RTab::Mechanics && r.kind == StudyKind::Frequency && times.len() > 1 {
            Some("frequency response: the frame slider sweeps the frequency (rings: response amplitude of the checked quantities)")
        } else {
            None
        };
        if r.kind == StudyKind::Static && times.len() == 2 {
            ui.horizontal(|ui| {
                if ui.button(fit_label).on_hover_text(fit_tip).clicked() {
                    if let Some(v) = &mut self.circuit { v.refit_view(); }
                    if let Some(v) = &mut self.motor { v.refit_view(); }
                    if let Some(v) = &mut self.mechanics { v.refit_view(); }
                    if let Some(v) = &mut self.thermal { v.refit_view(); }
                }
                ui.separator();
                self.state_toggle_inline(ui);
            });
        } else if times.len() > 1 {
            self.playback_with(ui, &times, true, |this, ui| {
                if ui.button(fit_label).on_hover_text(fit_tip).clicked() {
                    if let Some(v) = &mut this.circuit { v.refit_view(); }
                    if let Some(v) = &mut this.motor { v.refit_view(); }
                    if let Some(v) = &mut this.mechanics { v.refit_view(); }
                    if let Some(v) = &mut this.thermal { v.refit_view(); }
                }
                ui.separator();
            });
            if let Some(note) = freq_note {
                ui.label(RichText::new(note).small().weak());
            }
        } else {
            ui.horizontal_wrapped(|ui| {
                if ui.button(fit_label).on_hover_text(fit_tip).clicked() {
                    if let Some(v) = &mut self.circuit { v.refit_view(); }
                    if let Some(v) = &mut self.motor { v.refit_view(); }
                    if let Some(v) = &mut self.mechanics { v.refit_view(); }
                    if let Some(v) = &mut self.thermal { v.refit_view(); }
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
        let case = self.anim_case;
        self.vehicle_mut().show(ui, case, r, k);
    }

    /// Opens the tab named like the Results view tabs (scripted checks, `OMP_RESULTS_TAB`).
    pub fn set_tab_named(&mut self, name: &str) {
        self.tab = match name.to_ascii_lowercase().as_str() {
            "plots" => RTab::Plots,
            "animation" => RTab::Animation,
            "modes" => RTab::Modes,
            "spectra" => RTab::Spectra,
            "curves" => RTab::Curves,
            "chemistry" | "chem" => RTab::Chemistry,
            "fields" => RTab::Fields,
            "flow" => RTab::Flow,
            "engine" | "cylinders" => RTab::Engine,
            "cfd" => RTab::Cfd,
            "circuit" => RTab::Circuit,
            "motor" => RTab::Motor,
            "mechanics" | "mech" => RTab::Mechanics,
            "thermal" | "coolant" | "heat" => RTab::Thermal,
            "vehicle" | "vehicles" => RTab::Vehicle,
            "audio" => RTab::Audio,
            "nozzle" => RTab::Nozzle,
            "pde" | "pde_field" | "pde_fields" => RTab::PdeField,
            "magnetics" | "mag" => RTab::Magnetics,
            "timing" | "logic" => RTab::Timing,
            "table" | "summary" => RTab::Table,
            "log" => RTab::Log,
            "design_space" | "designspace" | "opt" => RTab::DesignSpace,
            _ => self.tab,
        };
    }

    /// Harmonic response of a frequency-domain study at any frequency of the sweep: the
    /// deformed shape x0 + s·Re(X e^{jωt}) animated over one period, colored by the real /
    /// imaginary part, amplitude or phase of the quantity chosen in the tree.
    fn harmonic_animation(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        use super::harmonic::{self, HField};
        let r = &results[self.anim_case];
        self.export.view_3d = true;
        let nf = r.harmonics.len();
        {
            let h = self.harm.get_or_insert_with(Default::default);
            h.freq = h.freq.min(nf - 1);
        }
        // an export of one cycle steps the phase
        let live_state = Some(self.view.live_export_state());
        if let Some(f) = self.export.cycle_pre(ui.ctx(), live_state) {
            self.harm.get_or_insert_with(Default::default).phase = f * std::f64::consts::TAU;
        }
        let exporting = self.export.active();
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            self.anim_controls_inline(ui, results);
            ui.separator();
            let h = self.harm.get_or_insert_with(Default::default);
            harmonic::freq_slider(ui, h, &r.harmonics);
            if ui.button(icons::atom(if h.animate { ui::PAUSE } else { ui::PLAY })).on_hover_text("Time-harmonic animation over one period (Space): the response rotates as X·e^{jωt}; the shape is x0 + s·Re(X e^{jωt})").clicked()
                || (!exporting && viewkit::playback_space_pressed(ui))
            {
                h.animate = !h.animate;
            }
            ui.spacing_mut().slider_width = 56.0;
            ui.add(egui::Slider::new(&mut h.anim_speed, 0.05..=3.0).logarithmic(true).text("cyc/s").max_decimals(2))
                .on_hover_text("Harmonic animation speed in cycles per second");
            let mut deg = h.phase.to_degrees();
            if super::numfield::bounded_drag(ui, &mut deg, (0.0) as f64, (360.0) as f64, |dv| dv.suffix("°").prefix("ωt ").max_decimals(2)).changed() {
                h.phase = deg.to_radians();
                h.animate = false;
            }
            if let Some(f) = self.export.cycle_controls(ui, h.phase / std::f64::consts::TAU) {
                h.phase = f * std::f64::consts::TAU;
            }
        });
        self.export.set_area(ui);
        let export_active = self.export.active();
        let (freq_idx, phase, s, nv, body_vals) = {
            let h = self.harm.get_or_insert_with(Default::default);
            if h.animate && !export_active {
                let dt = ui.ctx().input(|i| i.stable_dt).min(0.1) as f64;
                h.phase = (h.phase + dt * std::f64::consts::TAU * h.anim_speed as f64) % std::f64::consts::TAU;
                ui.ctx().request_repaint();
            }
            let hk = &r.harmonics[h.freq];
            let dmax = harmonic::disp_max(hk, r.size);
            let s = if h.auto_scale {
                if dmax > 0.0 { 0.08 * r.size.max(1e-6) * h.factor as f64 / dmax } else { 0.0 }
            } else {
                h.manual
            };
            let (nv, body_vals) = harmonic::values(hk, h);
            (h.freq, h.phase, s, nv, body_vals)
        };
        let hk = &r.harmonics[freq_idx];
        let dmax = harmonic::disp_max(hk, r.size);
        let snap = harmonic::snapshot(r, hk, phase, s);
        let h = self.harm.as_deref().expect("harmonic view initialized above");
        let cmap = h.effective_cmap(self.view.cmap);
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
        let dark = ui.visuals().dark_mode;
        let (arrows, vlegend) = if r.arrows.is_empty() {
            (vec![], String::new())
        } else {
            let amps = harmonic::arrow_amplitudes(hk);
            self.arrows(r, &snap, std::slice::from_ref(&amps), dark)
        };
        let freq_u = UnitSel::get(ui.ctx(), "Hz");
        let len_u = UnitSel::get(ui.ctx(), "m");
        let mut overlay = format!(
            "{} · {} · ωt = {} · deformation ×{}",
            r.case_name,
            viewkit::fmt_unit(freq_u.v(hk.freq), &freq_u.shown),
            viewkit::fmt_deg(h.phase.to_degrees()),
            viewkit::fmt2(s)
        );
        if dmax > 0.0 {
            overlay.push_str(&format!("\nmax displacement amplitude {}", viewkit::fmt_unit(len_u.v(dmax), &len_u.shown)));
        }
        if !vlegend.is_empty() {
            overlay = format!("{overlay}\n{vlegend} (dynamic part)");
        }
        let colored = h.field != HField::None;
        let legend = colored.then(|| (h.quantity.label(&harmonic::unit(h.field, r), h.color_animating()), lo as f32, hi as f32));
        let animating = h.animate && !self.export.active();
        let highlight: Vec<u32> = if !self.view.live_active() {
            self.hover_part_comp.into_iter().collect()
        } else {
            Vec::new()
        };
        let o = DrawOpts { reference: r.frames.first(), t_range: self.t_range(r), overlay, highlight, arrows, field_label: r.field_name.clone(), legend, comp_colors, values: Some(&nv), animating, full_quality_export: self.export.full_quality_active(), ..Default::default() };
        if let Some(pk) = self.pending_focus_part.take()
            && let Some((lo, hi)) = omp::render::scene::bbox_iter_opt(
                r.visuals.iter().filter(|v| super::view3d::part_key(v) == pk),
                &snap,
            )
        {
            self.view.follow = false;
            self.view.fit_box(lo, hi);
        }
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
            // buckling: Mode::freq holds the load factor λ (dimensionless); no damping or effective mass
            let buck = r.kind == StudyKind::Buckling;
            let has_eff = !buck && r.modes.iter().any(|m| m.eff_mass.iter().any(|&v| v.abs() > 0.0));
            let ncols = if buck { 2 } else if has_eff { 4 } else { 3 };
            egui::Grid::new(format!("modes_{ci}")).striped(true).num_columns(ncols).show(ui, |ui| {
                ui.label(RichText::new("Mode").strong());
                ui.label(RichText::new(if buck { "Load factor λ" } else { "Frequency [Hz]" }).strong());
                if !buck {
                    ui.label(RichText::new("Damping ζ").strong());
                }
                if has_eff {
                    ui.label(RichText::new("Eff. mass x/y/z [kg]").strong());
                }
                ui.end_row();
                for (i, m) in r.modes.iter().enumerate() {
                    let sel = self.anim_case == ci && self.mode == i;
                    if ui.selectable_label(sel, format!("{}", i + 1)).clicked() {
                        self.anim_case = ci;
                        self.mode = i;
                    }
                    ui.label(viewkit::fmt2(m.freq));
                    if !buck {
                        ui.label(viewkit::fmt2(m.damping));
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
            });
            ui.add_space(8.0);
        }
        ui.label(RichText::new("Computed by Chrono::Modal (Krylov-Schur shift-and-invert on the constrained assembly).").small().weak());
    }

    fn modes(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if r.modes.is_empty() {
            ui.label(RichText::new("This case has no computed modes.").weak());
            return;
        }
        self.mode = self.mode.min(r.modes.len() - 1);
        let m = &r.modes[self.mode];
        if r.visuals.is_empty() {
            ui.label(RichText::new("No 3D geometry to animate — see the frequency table.").weak());
            return;
        }
        if m.frames.is_empty() {
            ui.label(RichText::new("No deformed shape frames stored for this mode — see the mode table on the left.").weak());
            return;
        }
        self.export.view_3d = true;
        // an export of one cycle steps the phase
        let live_state = Some(self.view.live_export_state());
        if let Some(f) = self.export.cycle_pre(ui.ctx(), live_state) {
            self.mode_phase = f;
        }
        let exporting = self.export.active();
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            self.anim_controls_inline(ui, results);
            ui.separator();
            if ui.button(icons::atom(if self.playing { ui::PAUSE } else { ui::PLAY })).on_hover_text("Play / Pause (Space)").clicked()
                || (!exporting && viewkit::playback_space_pressed(ui))
            {
                self.playing = !self.playing;
            }
            ui.spacing_mut().slider_width = 72.0;
            ui.add(egui::Slider::new(&mut self.speed, 0.05..=5.0).logarithmic(true).text("×").max_decimals(2))
                .on_hover_text("Mode animation speed");
            if let Some(f) = self.export.cycle_controls(ui, self.mode_phase) {
                self.mode_phase = f;
            }
        });
        self.export.set_area(ui);
        if self.playing && !self.export.active() {
            let dt = ui.ctx().input(|i| i.stable_dt).min(0.1) as f64;
            self.mode_phase = (self.mode_phase + dt * self.speed as f64) % 1.0;
            ui.ctx().request_repaint();
        }
        let k = ((self.mode_phase * m.frames.len() as f64) as usize).min(m.frames.len() - 1);
        let snap: &Snapshot = &m.frames[k];
        let reference = r.frames.first().unwrap_or(snap);
        let overlay = if r.kind == StudyKind::Buckling {
            format!("{} · buckling mode {} · load factor λ = {}", r.case_name, self.mode + 1, viewkit::fmt2(m.freq))
        } else {
            format!("{} · mode {} · {} Hz · ζ = {}", r.case_name, self.mode + 1, viewkit::fmt2(m.freq), viewkit::fmt2(m.damping))
        };
        let highlight: Vec<u32> = if !self.view.live_active() {
            self.hover_part_comp.into_iter().collect()
        } else {
            Vec::new()
        };
        let o = DrawOpts { reference: Some(reference), t_range: self.t_range(r), overlay, highlight, field_label: r.field_name.clone(), animating: self.playing && !self.export.active(), full_quality_export: self.export.full_quality_active(), ..Default::default() };
        if let Some(pk) = self.pending_focus_part.take()
            && let Some((lo, hi)) = omp::render::scene::bbox_iter_opt(
                r.visuals.iter().filter(|v| super::view3d::part_key(v) == pk),
                snap,
            )
        {
            self.view.follow = false;
            self.view.fit_box(lo, hi);
        }
        self.view.show(ui, &r.visuals, snap, &o);
    }

    fn spectra(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let dark = ui.visuals().dark_mode;
        let reset = std::mem::take(&mut self.reset_plots);
        let has_pairs = results.iter().any(|r| !freq_groups(r).is_empty());
        if has_pairs {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut self.spec_mode, SpecMode::Amplitude, "Spectra");
                ui.selectable_value(&mut self.spec_mode, SpecMode::Bode, "Bode");
                ui.selectable_value(&mut self.spec_mode, SpecMode::Nyquist, "Nyquist");
                if self.spec_mode != SpecMode::Amplitude {
                    ui.separator();
                    ui.label("Reference");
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
                    let cur = self.spec_ref.as_ref().map(|(c, b)| format!("{c}: {b}")).unwrap_or_else(|| "None (absolute)".into());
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
            self.spectra_complex(ui, results, reset);
            return;
        }
        let ncases = results.iter().enumerate().filter(|(ci, _)| self.case_on[*ci]).count();
        if ncases == 0 {
            viewkit::empty_state(ui, views::SPECTRUM, "No case enabled", "Enable at least one case in the Cases list on the left.");
            return;
        }
        let on = |s: &omp::wbm_link::Spectrum| self.spec_sel.contains(&(s.comp.clone(), s.name.clone()));
        if !results
            .iter()
            .enumerate()
            .filter(|(ci, _)| self.case_on[*ci])
            .flat_map(|(_, r)| r.spectra.iter())
            .any(on)
        {
            viewkit::empty_state(ui, views::SPECTRUM, "No spectra selected", "Select spectra in the tree on the left.");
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
        let h = ((ui.available_height() - 8.0 * units.len() as f32) / units.len().max(1) as f32).max(160.0);
        let ctx = ui.ctx().clone();
        let ord = Orders::get(&ctx);
        let xs = ord.x_sel(&UnitSel::get(&ctx, "Hz"));
        egui::ScrollArea::vertical().id_salt("spec_amp_scroll").show(ui, |ui| {
            for unit in &units {
                let ys = UnitSel::get(&ctx, unit);
                let mut plot = viewkit::plot(("spec", unit, &xs.shown, &ys.shown, if ord.on_axis() { ord.f0.to_bits() } else { 0 })).height(h);
                if reset {
                    plot = plot.reset();
                }
                let resp = viewkit::with_legend(ui, plot).show(ui, |pu| {
                    let mut hv = Hover::begin(pu, None);
                    let mut seen: Vec<(String, String)> = vec![];
                    for (ci, r) in results.iter().enumerate() {
                        if !self.case_on[ci] {
                            continue;
                        }
                        for s in r.spectra.iter().filter(|s| &s.unit == unit && on(s)) {
                            let k = (s.comp.clone(), s.name.clone());
                            if !seen.contains(&k) {
                                seen.push(k.clone());
                            }
                            let si = seen.iter().position(|x| *x == k).unwrap_or(0);
                            let pts: Vec<[f64; 2]> = ys.xy(&xs, s.freq.iter().zip(&s.data).filter(|(_, y)| y.is_finite()).map(|(f, y)| (*f, *y)));
                            let label = if ncases > 1 { format!("{}: {} — {}", s.comp, s.name, r.case_name) } else { format!("{}: {}", s.comp, s.name) };
                            let (col, style) = if ncases > 1 {
                                (
                                    viewkit::pal_for(ci, dark),
                                    match si % 3 {
                                        0 => LineStyle::Solid,
                                        1 => LineStyle::dashed_dense(),
                                        _ => LineStyle::dotted_dense(),
                                    },
                                )
                            } else {
                                (viewkit::pal_for(si, dark), LineStyle::Solid)
                            };
                            hv.line(pu, label, col, 2.0, style, &ys.shown, pts);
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
    fn spectra_complex(&mut self, ui: &mut egui::Ui, results: &[CaseResult], reset: bool) {
        let dark = ui.visuals().dark_mode;
        let mut curves: Vec<viewkit::FreqCurve> = vec![];
        let mut units: Vec<String> = vec![];
        let ncases = results.iter().enumerate().filter(|(ci, _)| self.case_on[*ci]).count();
        for (_, r) in results.iter().enumerate().filter(|(ci, _)| self.case_on[*ci]) {
            let refz = self.spec_ref.as_ref().and_then(|(c, b)| freq_groups(r).into_iter().find(|g| &g.comp == c && &g.base == b));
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
                let (f, z): (Vec<f64>, Vec<[f64; 2]>) = g.f.iter().zip(&z).filter(|(_, z)| z[0].is_finite() && z[1].is_finite()).map(|(f, z)| (*f, *z)).unzip();
                units.push(if is_ratio { String::new() } else { g.unit.clone() });
                curves.push(viewkit::FreqCurve { label, f, z, color: viewkit::pal_for(curves.len(), dark) });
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
        let h = (ui.available_height() - 6.0).max(240.0);
        if self.spec_mode == SpecMode::Bode {
            egui::ScrollArea::vertical()
                .id_salt("spec_bode_scroll")
                .show(ui, |ui| viewkit::bode_ex(ui, "spec_bode", &curves, None, h, reset));
        } else {
            let unit = if self.spec_ref.is_none() && units.windows(2).all(|w| w[0] == w[1]) { units.first().cloned().unwrap_or_default() } else { String::new() };
            viewkit::nyquist_ex(ui, "spec_nyq", &curves, &unit, None, ui.available_width().min(h * 1.5), h, reset);
        }
    }

    fn table(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let enabled: Vec<&CaseResult> = results.iter().enumerate().filter(|(ci, _)| self.case_on[*ci]).map(|(_, r)| r).collect();
        if enabled.is_empty() {
            viewkit::empty_state(ui, views::TABLE, "No case enabled", "Enable at least one case in the Cases list on the left.");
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
                if !unique_curves.iter().any(|c| c.0 == cv.comp && c.1 == cv.name && c.3 == cv.x_unit && c.4 == cv.unit) {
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

        let mut metric_hits: Vec<_> = unique_metrics.iter().copied().filter(|m| matches_filter(&f, &[m.0, m.1, m.2])).collect();
        let mut channel_hits: Vec<_> = unique_channels.iter().copied().filter(|c| matches_filter(&f, &[c.0, c.1, c.2])).collect();
        let curve_hits: Vec<_> = unique_curves.iter().copied().filter(|c| matches_filter(&f, &[c.0, c.1, c.2, c.3, c.4])).collect();
        let spec_hits: Vec<_> = unique_spectra.iter().copied().filter(|s| matches_filter(&f, &[s.0, s.1, s.2])).collect();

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
                            .and_then(|k| r0.data.get(k))
                            .and_then(|d| d.last().copied())
                            .unwrap_or(f64::NAN)
                    };
                    last_v(a.0, a.1).total_cmp(&last_v(b.0, b.1))
                }
                _ => a.0.cmp(b.0).then_with(|| a.1.cmp(b.1)),
            };
            if sort_asc { ord } else { ord.reverse() }
        });

        let n_all = unique_metrics.len() + unique_channels.len() + unique_curves.len() + unique_spectra.len() + n_modes_all;
        let n_hit = metric_hits.len() + channel_hits.len() + curve_hits.len() + spec_hits.len() + n_modes_hit;
        let match_lbl = if f.trim().is_empty() {
            format!("{n_all} quantities")
        } else {
            format!("{n_hit} of {n_all} quantities")
        };

        let mut copy_csv = false;
        ui.horizontal_wrapped(|ui| {
            viewkit::search_box(
                ui,
                ui.make_persistent_id("summary_search"),
                &mut self.filter_summary,
                "Quantity, component or unit…",
                Some(&match_lbl),
            );
            if ui.small_button("Copy CSV").on_hover_text("Copy the filtered summary table as CSV to clipboard").clicked() {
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
                    let v = r.metrics.iter().find(|m| m.0 == *c && m.1 == *n).map(|m| format!("{}", us.v(m.2))).unwrap_or_default();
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
                        .and_then(|k| r.data.get(k))
                        .and_then(|d| d.last().copied())
                        .map(|val| format!("{}", us.v(val)))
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
                            let v = r.metrics.iter().find(|m| m.0 == *c && m.1 == *n).map(|m| viewkit::fmt2(us.v(m.2))).unwrap_or("–".into());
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
                                sort_hdr(ui, &mut self.summary_sort_col, &mut self.summary_sort_asc, 3, &format!("{} equilibrium", r.case_name));
                            } else {
                                ui.label(RichText::new(format!("{} equilibrium", r.case_name)).strong());
                            }
                        } else {
                            if ri == 0 {
                                sort_hdr(ui, &mut self.summary_sort_col, &mut self.summary_sort_asc, 3, &format!("{} final", r.case_name));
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
                            let d = r
                                .channels
                                .iter()
                                .position(|ch| ch.comp == *comp && ch.name == *name)
                                .and_then(|k| r.data.get(k));
                            let Some(d) = d.filter(|d| !d.is_empty()) else {
                                ui.label("–");
                                ui.label("–");
                                if !static_mode {
                                    ui.label("–");
                                }
                                continue;
                            };
                            let fm = |v: f64| viewkit::fmt2(us.v(v));
                            if static_mode {
                                ui.label(fm(d[0]));
                                ui.label(fm(*d.last().unwrap()));
                            } else {
                                let lo = d.iter().copied().filter(|x| x.is_finite()).fold(f64::INFINITY, f64::min);
                                let hi = d.iter().copied().filter(|x| x.is_finite()).fold(f64::NEG_INFINITY, f64::max);
                                ui.label(fm(*d.last().unwrap()));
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
                        ui.label(if xs.shown.is_empty() { (*x_name).to_string() } else { format!("{x_name} [{}]", xs.shown) });
                        ui.label(RichText::new(if ys.shown.is_empty() { "–" } else { &ys.shown }).weak());
                        for r in &enabled {
                            let cv = r.curves.iter().find(|cv| cv.comp == *comp && cv.name == *name && cv.x_unit == *x_unit && cv.unit == *unit);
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
                let has_eff = enabled.iter().any(|r| r.kind != StudyKind::Buckling && r.modes.iter().any(|m| m.eff_mass.iter().any(|&v| v.abs() > 0.0)));
                // buckling modes hold the load factor λ (dimensionless) instead of a frequency
                let with_modes: Vec<&&CaseResult> = enabled.iter().filter(|r| !r.modes.is_empty()).collect();
                let all_buck = !with_modes.is_empty() && with_modes.iter().all(|r| r.kind == StudyKind::Buckling);
                let any_buck = with_modes.iter().any(|r| r.kind == StudyKind::Buckling);
                egui::Grid::new("summary_modes").striped(true).spacing([14.0, 4.0]).show(ui, |ui| {
                    ui.label(RichText::new("Case").strong());
                    ui.label(RichText::new("Mode").strong());
                    ui.label(RichText::new(if all_buck { "Load factor λ".to_string() } else if any_buck { format!("Frequency [{}] / load factor λ", fs.shown) } else { format!("Frequency [{}]", fs.shown) }).strong());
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
        self.log_panel(ui, &[]);
    }

    fn log(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.log_panel(ui, results);
    }

    /// The run log: plain with one case, else tabs "All" and one per case, each with its warning / error
    /// counts. A running study shows the streamed lines (`live`), a finished one the logs of `results`.
    fn log_panel(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let running = self.running;
        // (case name, its lines, error of the case)
        let groups: Vec<(&str, Vec<&str>, Option<&str>)> = if running {
            self.live_progress.iter().map(|(n, _)| (n.as_str(), self.live.iter().filter(|(c, _)| c == n).map(|(_, l)| l.as_str()).collect(), None)).collect()
        } else {
            results.iter().map(|r| (r.case_name.as_str(), r.log.iter().map(|l| l.as_str()).collect(), r.error.as_deref())).collect()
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
            egui::ScrollArea::vertical().id_salt("log_plain").auto_shrink([false, false]).stick_to_bottom(running).show(ui, |ui| {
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
                    if !running
                        && let Some(r) = results.first()
                    {
                        let hdr = format!("{name} — {}, {} wall time", study_kind_label(r.kind), viewkit::fmt_time(r.wall_time));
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
                            ui.colored_label(super::theme::error(dark), em);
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
                ui.label(RichText::new(format!("{e} err")).small().color(super::theme::error(dark)));
            }
            if w > 0 {
                ui.label(RichText::new(format!("{w} warn")).small().color(super::theme::warn(dark)));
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
        egui::ScrollArea::vertical().id_salt(("log_tabs", running)).auto_shrink([false, false]).stick_to_bottom(running).show(ui, |ui| match &pick {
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
                            ui.colored_label(super::theme::error(dark), em);
                        }
                    }
                }
            }
            None => {
                // every case's lines in the order they happened (the wall-clock stamps), tagged with the case
                let mut all: Vec<(&str, &str)> = groups.iter().flat_map(|g| g.1.iter().map(move |l| (g.0, *l))).collect();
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
                            ui.colored_label(super::theme::error(dark), em);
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
    fn build_single_table_csv(&self, ctx: &egui::Context, results: &[CaseResult]) -> Result<String, String> {
        if self.selected.is_empty() {
            return Err("No channels selected — select quantities in the channel tree first, or choose Full Multi-Section Export.".into());
        }
        let enabled: Vec<&CaseResult> = results.iter().enumerate().filter(|(ci, _)| self.case_on[*ci]).map(|(_, r)| r).collect();
        if enabled.is_empty() {
            return Err("No cases are enabled for export.".into());
        }
        let csv_cell = |s: &str| -> String {
            if s.contains([',', '"', '\n', '\r']) {
                format!("\"{}\"", s.replace('"', "\"\""))
            } else {
                s.to_string()
            }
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
                    .find_map(|r| r.channels.iter().find(|ch| &ch.comp == c && &ch.name == n).map(|ch| ch.unit.as_str()))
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
            let idx: Vec<Option<usize>> = sel.iter().map(|(c, n)| r.channels.iter().position(|ch| &ch.comp == c && &ch.name == n)).collect();
            for (i, t) in r.time.iter().enumerate() {
                if multi {
                    s.push_str(&format!("{},", csv_cell(&r.case_name)));
                }
                let xv = if is_static { *t } else { ts.v(*t) };
                s.push_str(&format!("{xv}"));
                for (k_opt, u) in idx.iter().zip(&units) {
                    let v = k_opt.and_then(|k| r.data.get(k)).and_then(|d| d.get(i)).copied().unwrap_or(f64::NAN);
                    s.push_str(&format!(",{}", u.v(v)));
                }
                s.push('\n');
            }
        }
        Ok(s)
    }

    /// Writes the selected channels, curves and spectra of the shown cases; values are in the units
    /// currently displayed in the plots (the header of every column states the unit).
    fn export_csv(&mut self, ctx: &egui::Context, results: &[CaseResult]) {
        if self.csv_single_table {
            let csv = match self.build_single_table_csv(ctx, results) {
                Ok(s) => s,
                Err(msg) => {
                    self.io_status = Some((false, msg));
                    return;
                }
            };
            let Some(path) = rfd::FileDialog::new().add_filter("CSV", &["csv"]).set_file_name("plot_results.csv").save_file() else { return };
            match std::fs::write(&path, csv) {
                Ok(()) => self.io_status = Some((true, format!("Saved CSV to {}", path.display()))),
                Err(e) => self.io_status = Some((false, format!("Failed to write CSV: {e}"))),
            }
            return;
        }
        let Some(path) = rfd::FileDialog::new().add_filter("CSV", &["csv"]).set_file_name("results.csv").save_file() else { return };
        let csv_cell = |s: &str| -> String {
            if s.contains([',', '"', '\n', '\r']) {
                format!("\"{}\"", s.replace('"', "\"\""))
            } else {
                s.to_string()
            }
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
            let idx: Vec<usize> = sel.iter().filter_map(|(c, n)| r.channels.iter().position(|ch| &ch.comp == c && &ch.name == n)).collect();
            if !r.time.is_empty() && !idx.is_empty() {
                let is_static = r.kind == StudyKind::Static;
                let x_hdr = if is_static { "step".to_string() } else { format!("time [{}]", ts.shown) };
                s.push_str(&csv_cell(&x_hdr));
                let us: Vec<UnitSel> = idx.iter().map(|k| UnitSel::get(ctx, &r.channels[*k].unit)).collect();
                for (k, u) in idx.iter().zip(&us) {
                    let hdr = format!("{}: {} [{}]", r.channels[*k].comp, r.channels[*k].name, u.shown);
                    s.push_str(&format!(",{}", csv_cell(&hdr)));
                }
                s.push('\n');
                for (i, t) in r.time.iter().enumerate() {
                    let xv = if is_static { *t } else { ts.v(*t) };
                    s.push_str(&format!("{xv}"));
                    for (k, u) in idx.iter().zip(&us) {
                        s.push_str(&format!(",{}", u.v(r.data[*k].get(i).copied().unwrap_or(f64::NAN))));
                    }
                    s.push('\n');
                }
                s.push('\n');
            }
            if !r.metrics.is_empty() {
                s.push_str("# metrics\ncomponent,metric,value,unit\n");
                for (comp, name, val, unit) in &r.metrics {
                    let u = UnitSel::get(ctx, unit);
                    s.push_str(&format!("{},{},{},{}\n", csv_cell(comp), csv_cell(name), u.v(*val), csv_cell(&u.shown)));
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
            for cv in r.curves.iter().filter(|cv| self.curves.as_ref().is_none_or(|c| c.sel.is_empty() || c.sel.contains(&(cv.comp.clone(), cv.name.clone())))) {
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
            for sp in r.spectra.iter().filter(|sp| self.spec_sel.is_empty() || self.spec_sel.contains(&(sp.comp.clone(), sp.name.clone()))) {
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

/// Evaluates a `gx × gy` scalar grid over `(x_range, y_range)` from `samples`.
/// Uses exact bilinear interpolation if `samples` forms a complete regular tensor-product grid,
/// otherwise falls back to normalized Shepard inverse-distance weighting (IDW, p = 2).
/// Returns `(grid, is_tensor_grid)` with `grid` stored row-major (`iy * gx + ix`, `iy = 0` at `y_min`).
fn eval_contour_grid(
    samples: &[ContourSample],
    x_range: (f64, f64),
    y_range: (f64, f64),
    gx: usize,
    gy: usize,
) -> (Vec<f64>, bool) {
    let x_span = (x_range.1 - x_range.0).max(1e-30);
    let y_span = (y_range.1 - y_range.0).max(1e-30);

    let unique_sorted = |vals: Vec<f64>, tol: f64| -> Vec<f64> {
        let mut v = vals;
        v.sort_by(f64::total_cmp);
        let mut out: Vec<f64> = Vec::new();
        for x in v {
            if out.last().is_none_or(|&prev| (x - prev).abs() > tol) {
                out.push(x);
            }
        }
        out
    };

    let tol_x = 1e-6 * x_span;
    let tol_y = 1e-6 * y_span;
    let ux = unique_sorted(samples.iter().map(|s| s.x).collect(), tol_x);
    let uy = unique_sorted(samples.iter().map(|s| s.y).collect(), tol_y);

    // Check if samples fill every (ix, iy) slot of ux × uy
    let tensor_table: Option<Vec<f64>> = if ux.len() >= 2 && uy.len() >= 2 && samples.len() >= ux.len() * uy.len() {
        let nx = ux.len();
        let ny = uy.len();
        let mut sums = vec![0.0_f64; nx * ny];
        let mut counts = vec![0usize; nx * ny];
        for s in samples {
            let ix = ux.iter().enumerate().min_by(|(_, a), (_, b)| (s.x - **a).abs().total_cmp(&(s.x - **b).abs())).map(|(i, _)| i);
            let iy = uy.iter().enumerate().min_by(|(_, a), (_, b)| (s.y - **a).abs().total_cmp(&(s.y - **b).abs())).map(|(i, _)| i);
            if let (Some(ix), Some(iy)) = (ix, iy)
                && (s.x - ux[ix]).abs() <= tol_x * 10.0
                && (s.y - uy[iy]).abs() <= tol_y * 10.0
            {
                sums[iy * nx + ix] += s.z;
                counts[iy * nx + ix] += 1;
            }
        }
        if counts.iter().all(|&c| c > 0) {
            Some(sums.into_iter().zip(counts).map(|(s, c)| s / c as f64).collect())
        } else {
            None
        }
    } else {
        None
    };

    let mut grid = vec![0.0_f64; gx * gy];
    if let Some(table) = tensor_table {
        let nx = ux.len();
        let ny = uy.len();
        for iy in 0..gy {
            let y = y_range.0 + (iy as f64 / (gy - 1).max(1) as f64) * y_span;
            let jy = uy.partition_point(|&v| v <= y).saturating_sub(1).min(ny - 2);
            let ty = ((y - uy[jy]) / (uy[jy + 1] - uy[jy]).max(1e-30)).clamp(0.0, 1.0);
            for ix in 0..gx {
                let x = x_range.0 + (ix as f64 / (gx - 1).max(1) as f64) * x_span;
                let jx = ux.partition_point(|&v| v <= x).saturating_sub(1).min(nx - 2);
                let tx = ((x - ux[jx]) / (ux[jx + 1] - ux[jx]).max(1e-30)).clamp(0.0, 1.0);
                let z00 = table[jy * nx + jx];
                let z10 = table[jy * nx + (jx + 1)];
                let z01 = table[(jy + 1) * nx + jx];
                let z11 = table[(jy + 1) * nx + (jx + 1)];
                let z0 = z00 + tx * (z10 - z00);
                let z1 = z01 + tx * (z11 - z01);
                grid[iy * gx + ix] = z0 + ty * (z1 - z0);
            }
        }
        (grid, true)
    } else {
        // Normalized Shepard inverse-distance weighting (p = 2) on [0, 1]^2
        let norm_pts: Vec<(f64, f64, f64)> = samples
            .iter()
            .map(|s| ((s.x - x_range.0) / x_span, (s.y - y_range.0) / y_span, s.z))
            .collect();
        for iy in 0..gy {
            let v = iy as f64 / (gy - 1).max(1) as f64;
            for ix in 0..gx {
                let u = ix as f64 / (gx - 1).max(1) as f64;
                let mut w_sum = 0.0;
                let mut wz_sum = 0.0;
                let mut exact = None;
                for &(uk, vk, zk) in &norm_pts {
                    let du = u - uk;
                    let dv = v - vk;
                    let d2 = du * du + dv * dv;
                    if d2 < 1e-18 {
                        exact = Some(zk);
                        break;
                    }
                    let w = 1.0 / d2;
                    w_sum += w;
                    wz_sum += w * zk;
                }
                grid[iy * gx + ix] = exact.unwrap_or_else(|| if w_sum > 0.0 { wz_sum / w_sum } else { 0.0 });
            }
        }
        (grid, false)
    }
}

/// Bilinearly samples `grid` (`gx × gy`) at normalized coordinates `(u, v) in [0, 1]^2`.
fn sample_bilinear_grid(grid: &[f64], gx: usize, gy: usize, u: f64, v: f64) -> f64 {
    if gx < 2 || gy < 2 || grid.len() < gx * gy {
        return grid.first().copied().unwrap_or(0.0);
    }
    let fx = u.clamp(0.0, 1.0) * (gx - 1) as f64;
    let fy = v.clamp(0.0, 1.0) * (gy - 1) as f64;
    let ix = (fx.floor() as usize).min(gx - 2);
    let iy = (fy.floor() as usize).min(gy - 2);
    let tx = (fx - ix as f64).clamp(0.0, 1.0);
    let ty = (fy - iy as f64).clamp(0.0, 1.0);
    let z00 = grid[iy * gx + ix];
    let z10 = grid[iy * gx + (ix + 1)];
    let z01 = grid[(iy + 1) * gx + ix];
    let z11 = grid[(iy + 1) * gx + (ix + 1)];
    let z0 = z00 + tx * (z10 - z00);
    let z1 = z01 + tx * (z11 - z01);
    z0 + ty * (z1 - z0)
}

/// Extracts `n_levels` evenly spaced marching-squares iso-contour levels in normalized `[0, 1]^2` coordinates.
fn build_marching_squares(grid: &[f64], gx: usize, gy: usize, z_range: (f64, f64), n_levels: usize) -> Vec<ContourLevel> {
    let (z_lo, z_hi) = z_range;
    let z_span = z_hi - z_lo;
    if gx < 2 || gy < 2 || n_levels == 0 || !z_span.is_finite() || z_span <= 1e-12 * z_hi.abs().max(z_lo.abs()).max(1.0) {
        return vec![];
    }
    let inv_x = 1.0 / (gx - 1) as f32;
    let inv_y = 1.0 / (gy - 1) as f32;
    let lerp_edge = |pa: [f32; 2], pb: [f32; 2], va: f64, vb: f64, lv: f64| -> [f32; 2] {
        let d = vb - va;
        let t = if d.abs() > 1e-30 { ((lv - va) / d).clamp(0.0, 1.0) as f32 } else { 0.5 };
        [pa[0] + (pb[0] - pa[0]) * t, pa[1] + (pb[1] - pa[1]) * t]
    };

    let mut levels = Vec::with_capacity(n_levels);
    for k in 0..n_levels {
        let frac = (k + 1) as f64 / (n_levels + 1) as f64;
        let lv = z_lo + frac * z_span;
        let mut segs: Vec<([f32; 2], [f32; 2])> = Vec::new();
        for iy in 0..(gy - 1) {
            let v0_y = iy as f32 * inv_y;
            let v1_y = (iy + 1) as f32 * inv_y;
            for ix in 0..(gx - 1) {
                let v0 = grid[iy * gx + ix];
                let v1 = grid[iy * gx + (ix + 1)];
                let v2 = grid[(iy + 1) * gx + (ix + 1)];
                let v3 = grid[(iy + 1) * gx + ix];
                let mask = u8::from(v0 >= lv)
                    | (u8::from(v1 >= lv) << 1)
                    | (u8::from(v2 >= lv) << 2)
                    | (u8::from(v3 >= lv) << 3);
                if mask == 0 || mask == 15 {
                    continue;
                }
                let u0 = ix as f32 * inv_x;
                let u1 = (ix + 1) as f32 * inv_x;
                let p0 = [u0, v0_y];
                let p1 = [u1, v0_y];
                let p2 = [u1, v1_y];
                let p3 = [u0, v1_y];
                let e0 = lerp_edge(p0, p1, v0, v1, lv); // bottom
                let e1 = lerp_edge(p1, p2, v1, v2, lv); // right
                let e2 = lerp_edge(p3, p2, v3, v2, lv); // top
                let e3 = lerp_edge(p0, p3, v0, v3, lv); // left
                match mask {
                    1 | 14 => segs.push((e3, e0)),
                    2 | 13 => segs.push((e0, e1)),
                    3 | 12 => segs.push((e3, e1)),
                    4 | 11 => segs.push((e1, e2)),
                    6 | 9 => segs.push((e0, e2)),
                    7 | 8 => segs.push((e3, e2)),
                    5 => {
                        if 0.25 * (v0 + v1 + v2 + v3) >= lv {
                            segs.push((e3, e2));
                            segs.push((e0, e1));
                        } else {
                            segs.push((e3, e0));
                            segs.push((e1, e2));
                        }
                    }
                    10 => {
                        if 0.25 * (v0 + v1 + v2 + v3) >= lv {
                            segs.push((e3, e0));
                            segs.push((e1, e2));
                        } else {
                            segs.push((e3, e2));
                            segs.push((e0, e1));
                        }
                    }
                    _ => {}
                }
            }
        }
        // Pick an interior segment midpoint closest to plot center for the inline value label
        let label_pos = segs
            .iter()
            .map(|(a, b)| [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])])
            .filter(|m| m[0] >= 0.08 && m[0] <= 0.92 && m[1] >= 0.08 && m[1] <= 0.92)
            .min_by(|a, b| {
                let da = (a[0] - 0.5).powi(2) + (a[1] - 0.5).powi(2);
                let db = (b[0] - 0.5).powi(2) + (b[1] - 0.5).powi(2);
                da.total_cmp(&db)
            })
            .or_else(|| {
                segs.get(segs.len() / 2)
                    .map(|(a, b)| [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])])
            });
        levels.push(ContourLevel {
            value: lv,
            t: frac as f32,
            segs,
            label_pos,
        });
    }
    levels
}

/// Computes nicely spaced axis ticks inside `[lo, hi]` with approximately `target` intervals.
fn contour_nice_ticks(lo: f64, hi: f64, target: usize) -> (Vec<f64>, f64) {
    let span = hi - lo;
    if !(span > 0.0) || !span.is_finite() {
        return (vec![lo], 1.0);
    }
    let raw = span / target.max(2) as f64;
    let step = viewkit::nice_length(raw * 1.5);
    let k0 = (lo / step).ceil() as i64;
    let k1 = (hi / step).floor() as i64;
    let mut ticks = Vec::new();
    if k1 >= k0 && (k1 - k0) <= 32 {
        for k in k0..=k1 {
            let v = k as f64 * step;
            if v >= lo - 1e-9 * span && v <= hi + 1e-9 * span {
                ticks.push(if v.abs() < 1e-12 * step { 0.0 } else { v });
            }
        }
    }
    if ticks.len() < 2 {
        ticks = vec![lo, 0.5 * (lo + hi), hi];
    }
    (ticks, step)
}

/// Quantity types of the channel tree, in display order ("Other" last).
pub const QUANTITY_GROUPS: &[&str] = &[
    "Position", "Angle", "Velocity", "Angular velocity", "Acceleration", "Force", "Torque", "Pressure", "Stress / strain", "Mass / density", "Time", "Voltage", "Current",
    "Charge", "Power", "Energy", "Temperature", "Heat flow", "Transport", "Flow rate", "Frequency", "Resistance / impedance", "Flux", "Acoustic", "Ratio / efficiency",
    "Solver convergence", "Other",
];

/// Quantity type of a channel (one of [`QUANTITY_GROUPS`]), judged from its unit and, for dimensionless or
/// ambiguous units, from its name.
pub fn quantity_group(name: &str, unit: &str) -> &'static str {
    let n = name.to_lowercase();
    let has = |ks: &[&str]| ks.iter().any(|k| n.contains(k));
    if has(&[
        "residual",
        "iteration",
        "constraint violation",
        "non-converged",
        "unconverged",
        "rejected step",
        "step size",
        "wall time per step",
        "real-time factor",
        "continuity error",
        "courant",
        "lattice velocity",
        "power-bond",
    ]) {
        return "Solver convergence";
    }
    match unit.trim() {
        "m" | "mm" | "cm" | "km" | "µm" | "um" | "in" | "ft" | "m²" | "m³" => return "Position",
        "rad" | "deg" | "°" | "deg BTDC" | "deg ATDC" | "rev" => return "Angle",
        "m/s" | "mm/s" | "km/h" | "mph" => return "Velocity",
        "rad/s" | "rpm" | "deg/s" | "rev/s" => return "Angular velocity",
        "m/s²" | "m/s2" | "mm/s²" | "rad/s²" => return "Acceleration",
        "g" => return if has(&["accel", "g-force", "g_force", "shock"]) { "Acceleration" } else { "Mass / density" },
        "kg" | "mg" | "kg/m³" | "mol" => return "Mass / density",
        "s" | "ms" | "µs" | "us" | "ns" => return "Time",
        "N" | "kN" | "MN" | "mN" | "lbf" | "N/m" | "N·s/m" => return "Force",
        "N·m" | "Nm" | "kN·m" | "mN·m" | "N·mm" | "lbf·ft" => return "Torque",
        "Pa" | "kPa" | "MPa" | "GPa" | "bar" | "mbar" | "psi" | "atm" => return if has(&["stress", "strain", "von mises"]) { "Stress / strain" } else { "Pressure" },
        "V" | "mV" | "kV" | "µV" | "uV" | "nV" | "V/m" => return "Voltage",
        "A" | "mA" | "kA" | "µA" | "uA" | "nA" | "pA" | "A/m²" => return "Current",
        "C" | "mC" | "µC" | "uC" | "nC" | "C/m²" | "C/m³" | "A·h" => return "Charge",
        "W" | "kW" | "MW" | "mW" | "hp" | "var" | "VA" => return if has(&["heat"]) { "Heat flow" } else { "Power" },
        "W/m²" | "W/m2" | "W/m³" => return "Heat flow",
        "J" | "kJ" | "MJ" | "Wh" | "kWh" | "mJ" => return "Energy",
        "K" | "°C" | "degC" | "°F" => return "Temperature",
        "Pa·s" | "W/(m·K)" | "W/(m²·K)" | "J/(kg·K)" | "kJ/(kg·K)" | "kJ/kg" | "g/kWh" => return "Transport",
        "kg/s" | "g/s" | "m³/s" | "m3/s" | "L/min" | "L/s" | "mL/min" | "mg/s" | "kg/h" => return "Flow rate",
        "Hz" | "kHz" | "MHz" | "GHz" => return "Frequency",
        "Ω" | "kΩ" | "MΩ" | "mΩ" | "Ohm" | "S" | "S/m" | "H" | "mH" | "µH" | "uH" | "nH" | "1/H" | "F" | "µF" | "uF" | "mF" | "nF" | "pF" | "K/W" => {
            return "Resistance / impedance";
        }
        "Wb" | "mWb" | "Wb/m" | "Wb/(2π)" | "T" | "mT" | "Vs" | "A/m" | "A·turns" => return "Flux",
        "dB" | "dB(A)" | "dBΩ" => return "Acoustic",
        "%" | "-" | "" | "1" => {}
        _ => {}
    }
    if has(&["temperature"]) {
        "Temperature"
    } else if has(&["angle"]) {
        "Angle"
    } else if has(&["torque", "moment"]) {
        "Torque"
    } else if has(&["force", "thrust", "drag", "lift"]) {
        "Force"
    } else if has(&["speed", "velocity"]) {
        "Velocity"
    } else if has(&["acceleration"]) {
        "Acceleration"
    } else if has(&["voltage"]) {
        "Voltage"
    } else if has(&["current"]) {
        "Current"
    } else if has(&["pressure"]) {
        "Pressure"
    } else if has(&["power"]) {
        "Power"
    } else if has(&["energy", "work"]) {
        "Energy"
    } else if has(&["magnet", "reluctance", "mmf", "co-energy", "coenergy", "demag", "permeability", "flux"]) {
        "Flux"
    } else if has(&["position", "displacement", "length", "stroke", "height"]) {
        "Position"
    } else if has(&["efficiency", "cop", "ratio", "fraction", "slip", "factor", "duty", "soc", "charge", "lambda", "mach", "humidity", "quality"]) {
        "Ratio / efficiency"
    } else {
        "Other"
    }
}

/// Load factor of each path point of an arc-length (Riks) static run (channel "study / load factor",
/// one value per result frame); `None` for any other result.
pub fn arc_load_factor(r: &CaseResult) -> Option<&Vec<f64>> {
    if r.kind != StudyKind::Static {
        return None;
    }
    let k = r.channels.iter().position(|c| c.comp == "study" && c.name == "load factor")?;
    r.data.get(k).filter(|d| d.len() > 1)
}

/// Caption of frame `k` of a static result: initial / equilibrium state, or the load factor and path
/// point of an arc-length run.
pub fn static_caption(r: &CaseResult, k: usize) -> String {
    match arc_load_factor(r).and_then(|l| l.get(k)) {
        Some(l) => format!("λ = {} (path point {k})", viewkit::fmt2(*l)),
        None if k == 0 => "initial state".into(),
        None => "static equilibrium".into(),
    }
}

/// True when the case has 3D geometry and frames to show / animate (the Animation tab): Chrono visuals,
/// CFD / rocket-nozzle domains, or 2D / axisymmetric / 3D magnetics overlays.
pub fn has_animation(r: &CaseResult) -> bool {
    (!r.frames.is_empty() && (!r.visuals.is_empty() || super::cfd3d::has_data(r) || super::nozzle_view::has_data(r)))
        || omp::mag::viz::has_mag_3d_overlay(&r.mag, &r.mag_3d)
}

/// Whether tab `t` has anything to show for `results` (tabs without are hidden): Animation needs a
/// case with 3D geometry and frames ([`has_animation`]) and is replaced by Modes for modal studies,
/// the schematic / flow / audio / spectra / curves / fields tabs need their data.
pub fn tab_available(t: RTab, results: &[CaseResult]) -> bool {
    tab_available_full(t, results, false)
}

pub fn tab_available_full(t: RTab, results: &[CaseResult], has_opt_mc: bool) -> bool {
    let any = |f: &dyn Fn(&CaseResult) -> bool| results.iter().any(f);
    match t {
        RTab::DesignSpace => has_opt_mc,
        RTab::Plots => any(&|r| !r.channels.is_empty()),
        RTab::Table | RTab::Log => !results.is_empty(),
        RTab::Animation => results.first().is_some_and(|r| r.kind != StudyKind::Modal) && any(&has_animation),
        RTab::Modes => any(&|r| !r.modes.is_empty()) || results.first().is_some_and(|r| r.kind == StudyKind::Modal),
        RTab::Spectra => any(&|r| !r.spectra.is_empty()),
        RTab::Curves => super::curves::has_curves(results),
        RTab::Chemistry => super::chem_view::has_data(results),
        RTab::Fields => any(&|r| !r.fields.is_empty()),
        RTab::Flow => any(&|r| r.flow.is_some() && !r.flow_frames.is_empty()),
        RTab::Engine => any(&super::engine_view::has_data),
        RTab::Cfd => any(&super::cfd_view::has_data),
        RTab::Nozzle => any(&super::nozzle_view::has_data),
        RTab::PdeField => any(&super::pde_view::has_data),
        RTab::Magnetics => any(&super::mag_view::has_data),
        RTab::Timing => any(&super::timing_view::has_data),
        RTab::Plc => any(&super::plc_view::has_data),
        RTab::Circuit => any(&super::circuit_view::has_data),
        RTab::Motor => any(&super::motor_view::has_data),
        RTab::Mechanics => any(&super::mech_view::has_data),
        RTab::Thermal => any(&super::thermal_view::has_data),
        RTab::Vehicle => any(&super::vehicle_view::has_data),
        RTab::Sensors => any(&super::sensor_view::has_data),
        RTab::Audio => any(&super::audio::has_audio),
    }
}

/// Tab to show when the current one is not available: Plots, or for results without channels the
/// first tab with data.
fn fallback_tab(results: &[CaseResult]) -> RTab {
    fallback_tab_full(results, false)
}

fn fallback_tab_full(results: &[CaseResult], has_opt_mc: bool) -> RTab {
    if results.is_empty() && has_opt_mc {
        return RTab::DesignSpace;
    }
    if results.iter().any(|r| !r.channels.is_empty()) {
        return RTab::Plots;
    }
    [
        RTab::Chemistry, RTab::Cfd, RTab::Nozzle, RTab::PdeField, RTab::Animation, RTab::Modes, RTab::Engine, RTab::Vehicle, RTab::Circuit, RTab::Motor, RTab::Mechanics, RTab::Thermal, RTab::Spectra,
        RTab::Curves, RTab::Magnetics, RTab::Timing, RTab::Plc, RTab::Fields, RTab::Flow, RTab::Sensors, RTab::Audio, RTab::Table, RTab::DesignSpace,
    ]
    .into_iter()
    .find(|t| tab_available_full(*t, results, has_opt_mc))
    .unwrap_or(RTab::Table)
}

/// Single-sided amplitude spectrum of a (possibly non-uniformly) sampled signal; the mean
/// is removed and a Hann window with coherent-gain amplitude correction is applied.
/// Uses an in-place O(N log N) radix-2 Cooley-Tukey FFT on a uniform power-of-two resampling (≤ 8192 points).
pub fn amplitude_spectrum(t: &[f64], y: &[f64]) -> Vec<[f64; 2]> {
    let n0 = t.len().min(y.len());
    if n0 < 4 {
        return vec![];
    }
    let n = n0.min(8192).next_power_of_two().min(8192);
    let (t0, t1) = (t[0], t[n0 - 1]);
    let dt = (t1 - t0) / (n - 1) as f64;
    if !(dt > 0.0) || !dt.is_finite() {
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
        let val = y[j] + s * (y[j + 1] - y[j]);
        v.push(if val.is_finite() { val } else { 0.0 });
    }
    let mean = v.iter().sum::<f64>() / n as f64;

    // Hann window with coherent amplitude gain correction so a sine of amplitude A peaks at A
    let mut buf: Vec<(f64, f64)> = Vec::with_capacity(n);
    let mut w_sum = 0.0;
    let denom = (n - 1).max(1) as f64;
    for (i, &x) in v.iter().enumerate() {
        let w = 0.5 * (1.0 - (std::f64::consts::TAU * i as f64 / denom).cos());
        w_sum += w;
        buf.push(((x - mean) * w, 0.0));
    }
    if !(w_sum > 0.0) {
        return vec![];
    }

    // Bit-reversal permutation
    let mut rev = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (rev & bit) != 0 {
            rev ^= bit;
            bit >>= 1;
        }
        rev ^= bit;
        if i < rev {
            buf.swap(i, rev);
        }
    }

    // Iterative radix-2 Cooley-Tukey butterflies
    let mut len = 2usize;
    while len <= n {
        let ang = -std::f64::consts::TAU / len as f64;
        let (wlen_im, wlen_re) = ang.sin_cos();
        let half = len >> 1;
        for start in (0..n).step_by(len) {
            let (mut wre, mut wim) = (1.0, 0.0);
            for k in 0..half {
                let u = buf[start + k];
                let (vr, vi) = buf[start + k + half];
                let tr = vr * wre - vi * wim;
                let ti = vr * wim + vi * wre;
                buf[start + k] = (u.0 + tr, u.1 + ti);
                buf[start + k + half] = (u.0 - tr, u.1 - ti);
                let nwre = wre * wlen_re - wim * wlen_im;
                wim = wre * wlen_im + wim * wlen_re;
                wre = nwre;
            }
        }
        len <<= 1;
    }

    let nf = n / 2;
    let df = 1.0 / (n as f64 * dt);
    (0..=nf)
        .map(|k| {
            let (re, im) = buf[k];
            let scale = if k == 0 || k == nf { 1.0 } else { 2.0 } / w_sum;
            [k as f64 * df, (re * re + im * im).sqrt() * scale]
        })
        .collect()
}

/// Color quantities a result has data for (with their display names): nodal displacement of FE
/// parts, von Mises stress, multiphysics temperature and the scalar node field.
fn r_fields(r: &CaseResult) -> Vec<(Field, String)> {
    let mut v = vec![];
    if r.frames.iter().any(|f| !f.nodes.is_empty() || !f.mp.is_empty() || f.particles.iter().any(|p| !p.is_empty())) {
        v.push((Field::Displacement, "displacement |u|".to_string()));
    }
    if r.frames.iter().any(|f| f.stress.iter().any(|s| s.iter().any(|x| *x != 0.0))) {
        v.push((Field::Stress, "von Mises stress".to_string()));
    }
    let thermal_mp: Vec<usize> = r
        .visuals
        .iter()
        .filter_map(|vis| match vis {
            omp::assemble::Visual::Mesh { src: omp::assemble::NodeSrc::Mp(m), scalar: false, .. } => Some(*m),
            _ => None,
        })
        .collect();
    let (mut t_lo, mut t_hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for f in &r.frames {
        for &mi in &thermal_mp {
            if let Some(m) = f.mp.get(mi) {
                for p in m {
                    if p[3].is_finite() {
                        t_lo = t_lo.min(p[3]);
                        t_hi = t_hi.max(p[3]);
                    }
                }
            }
        }
    }
    if t_lo.is_finite() && (t_hi - t_lo) > 1e-5 {
        v.push((Field::Temperature, "temperature".to_string()));
    }
    if r.frames.iter().any(|f| !f.field.is_empty())
        || r.visuals.iter().any(|vis| matches!(vis, omp::assemble::Visual::Mesh { src: omp::assemble::NodeSrc::Mp(_), scalar: true, .. }))
    {
        v.push((Field::Scalar, if r.field_name.is_empty() { "scalar field".to_string() } else { r.field_name.clone() }));
    }
    if r.frames.iter().any(|f| f.plastic.iter().any(|e| e.iter().any(|x| *x > 0.0))) {
        v.push((Field::Plastic, "equivalent plastic strain".to_string()));
    }
    if r.frames.iter().any(|f| f.efield.iter().any(|e| !e.is_empty())) {
        v.push((Field::EField, "electric field |E|".to_string()));
    }
    if omp::mag::viz::has_mag3d_frames(&r.mag_3d) {
        v.push((Field::MagB, "|B| (3D magnetics)".to_string()));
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

/// Export of the animations as PNG frames, an animated GIF or an MP4 video (the latter through `ffmpeg`
/// when it is installed). Every viewer with a playback bar gets it from [`ResultsView::playback`]: the
/// export steps through the frames, asks the viewport for a screenshot of each one and crops it to the
/// area below the playback bar (the viewer). PNG files are written while capturing, GIF and MP4 are
/// encoded on a worker thread at the end from the frames kept in a temporary folder.
pub(super) mod anim_export {
    use eframe::egui::{self, ColorImage, Rect};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum Fmt {
        Png,
        Gif,
        Mp4,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum RangeMode {
        Frames,
        Duration,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Stage {
        /// show the next frame
        Set,
        /// wait for the live 3D renderer to converge at full quality before capturing
        Refine,
        /// the frame has been drawn once: ask for the screenshot
        Rendered,
        /// waiting for the screenshot (passes waited)
        Wait(u32),
    }

    /// What the playback bar does with the shown frame this pass.
    pub enum Step {
        Idle,
        /// show this frame (and do not advance)
        Frame(usize),
        /// the export ended: back to this frame and play state
        Done(usize, bool),
    }

    type Slot = Arc<Mutex<Option<Arc<ColorImage>>>>;

    struct Job {
        fmt: Fmt,
        /// chosen folder (PNG), file (GIF, MP4)
        dest: PathBuf,
        /// folder of the frame files
        dir: PathBuf,
        frames: Vec<usize>,
        pos: usize,
        stage: Stage,
        slot: Slot,
        rect: Rect,
        ppp: f32,
        /// pixel size of the frames (the first capture decides; even for video)
        size: Option<[usize; 2]>,
        fps: f32,
        full_quality: bool,
        refine_spp: Option<(u32, u32)>,
        restore: (usize, bool),
        pending: Arc<AtomicUsize>,
        written: usize,
    }

    #[derive(Default)]
    pub struct Status {
        pub busy: bool,
        pub text: String,
    }

    pub struct State {
        pub fmt: Fmt,
        /// every n-th frame (0: chosen from the number of frames when the menu opens)
        pub every: usize,
        pub fps: f32,
        /// range input mode: frame indices or simulation time in seconds
        pub range_mode: RangeMode,
        /// inclusive 0-based start/end frame indices for non-cyclic exports
        pub start_frame: usize,
        pub end_frame: usize,
        /// start/end simulation time in seconds (used when `range_mode == RangeMode::Duration`)
        pub start_time: f64,
        pub end_time: f64,
        /// `(n, t0_bits, t1_bits)` of the animation the current range was initialized for
        range_key: Option<(usize, u64, u64)>,
        job: Option<Job>,
        /// the render export can start from this tab (set by the animation tab each pass)
        pub render_ok: bool,
        /// the active tab renders a 3D view that supports full-quality per-frame refinement
        pub view_3d: bool,
        /// wait for each frame to finish refining at full render quality before capturing
        pub full_quality: bool,
        /// the "Render export…" menu entry was chosen
        pub render_req: bool,
        /// the playback bar was drawn this pass (the export stops when no bar follows it)
        pub touched: bool,
        /// area below the playback bar of the last pass: what is captured
        pub rect: Rect,
        pub status: Arc<Mutex<Status>>,
        encode_cancel: Option<Arc<AtomicBool>>,
        ffmpeg: Option<Option<PathBuf>>,
        /// the bar of the last pass belongs to a cyclic (phase) animation: one cycle is exported
        pub cyclic: bool,
        /// images per cycle of a cyclic animation
        pub cycle_n: usize,
        /// phase (fraction of a cycle) to go back to when a cyclic export ends
        restore_phase: f64,
    }

    impl Default for State {
        fn default() -> Self {
            State {
                fmt: Fmt::Gif,
                every: 0,
                fps: 20.0,
                range_mode: RangeMode::Frames,
                start_frame: 0,
                end_frame: 0,
                start_time: 0.0,
                end_time: 0.0,
                range_key: None,
                job: None,
                render_ok: false,
                view_3d: false,
                full_quality: false,
                render_req: false,
                touched: false,
                rect: Rect::NOTHING,
                status: Default::default(),
                encode_cancel: None,
                ffmpeg: None,
                cyclic: false,
                cycle_n: 48,
                restore_phase: 0.0,
            }
        }
    }

    /// `ffmpeg` of the package or the system (see [`omp::versions::find_ffmpeg`]).
    fn find_ffmpeg() -> Option<PathBuf> {
        omp::versions::find_ffmpeg()
    }

    const NO_FFMPEG: &str = "ffmpeg was not found. Install it (macOS: brew install ffmpeg, Linux: your package manager, Windows: winget install ffmpeg; or, in a build from source, run scripts/fetch_ffmpeg.sh) and restart the program";

    fn say(status: &Arc<Mutex<Status>>, busy: bool, text: impl Into<String>) {
        if let Ok(mut s) = status.lock() {
            s.busy = busy;
            s.text = text.into();
        }
    }

    /// RGB bytes of the part of a screenshot covering `rect` (points); `size` fixes the pixel size
    /// (None: the rectangle's, made even).
    fn crop(img: &ColorImage, rect: Rect, ppp: f32, size: Option<[usize; 2]>) -> Option<([usize; 2], Vec<u8>)> {
        let [iw, ih] = img.size;
        let x0 = ((rect.min.x * ppp).round().max(0.0)) as usize;
        let y0 = ((rect.min.y * ppp).round().max(0.0)) as usize;
        let [w, h] = match size {
            Some(s) => s,
            None => [(((rect.width() * ppp).round().max(0.0)) as usize).min(iw.saturating_sub(x0)) & !1, (((rect.height() * ppp).round().max(0.0)) as usize).min(ih.saturating_sub(y0)) & !1],
        };
        if w < 2 || h < 2 || x0 + w > iw || y0 + h > ih {
            return None;
        }
        let mut out = Vec::with_capacity(w * h * 3);
        for y in y0..y0 + h {
            for c in &img.pixels[y * iw + x0..y * iw + x0 + w] {
                let [r, g, b, _] = c.to_array();
                out.extend_from_slice(&[r, g, b]);
            }
        }
        Some(([w, h], out))
    }

    /// Nearest frame index in a non-decreasing `times` slice for simulation time `t`.
    fn nearest_frame(times: &[f64], t: f64) -> usize {
        if times.len() <= 1 {
            return 0;
        }
        let idx = times.partition_point(|&x| x < t);
        if idx == 0 {
            0
        } else if idx >= times.len() {
            times.len() - 1
        } else if (t - times[idx - 1]) <= (times[idx] - t) {
            idx - 1
        } else {
            idx
        }
    }

    impl State {
        /// Resets the selected export range and stride so the next animation defaults to its full range.
        pub fn reset_range(&mut self) {
            self.range_key = None;
            self.start_frame = 0;
            self.end_frame = 0;
            self.start_time = 0.0;
            self.end_time = 0.0;
            self.every = 0;
        }

        /// Ensures the stored frame/time range is initialized for `(n, times)` and validly clamped.
        fn sync_range(&mut self, n: usize, times: &[f64]) -> (f64, f64, bool) {
            let last = n.saturating_sub(1);
            let t0 = times.first().copied().unwrap_or(0.0);
            let t1 = times.last().copied().unwrap_or(0.0);
            let has_time = times.len() == n && n >= 2 && t0.is_finite() && t1.is_finite() && t1 > t0;
            let key = (n, t0.to_bits(), t1.to_bits());
            if self.range_key != Some(key) {
                self.range_key = Some(key);
                self.start_frame = 0;
                self.end_frame = last;
                self.start_time = if has_time { t0 } else { 0.0 };
                self.end_time = if has_time { t1 } else { 0.0 };
            } else {
                self.start_frame = self.start_frame.min(last);
                self.end_frame = self.end_frame.min(last).max(self.start_frame);
                if has_time {
                    self.start_time = self.start_time.clamp(t0, t1);
                    self.end_time = self.end_time.clamp(self.start_time, t1);
                }
            }
            (t0, t1, has_time)
        }

        fn sync_frames_from_times(&mut self, times: &[f64]) {
            if times.is_empty() {
                return;
            }
            let s = nearest_frame(times, self.start_time);
            let e = nearest_frame(times, self.end_time).max(s);
            self.start_frame = s;
            self.end_frame = e;
        }

        pub fn active(&self) -> bool {
            self.job.is_some()
        }

        pub fn full_quality_active(&self) -> bool {
            self.job.as_ref().is_some_and(|j| j.full_quality)
        }

        pub fn is_encoding(&self) -> bool {
            self.status.lock().is_ok_and(|s| s.busy)
        }

        /// Stops background GIF/MP4 encoding if running.
        pub fn cancel_encoding(&mut self) {
            if let Some(flag) = &self.encode_cancel {
                flag.store(true, Ordering::Relaxed);
                say(&self.status, true, "stopping export …");
            }
        }

        /// (frames done, frames in total) of the running export.
        pub fn progress(&self) -> Option<(usize, usize)> {
            self.job.as_ref().map(|j| (j.pos, j.frames.len()))
        }

        pub fn has_ffmpeg(&mut self) -> bool {
            self.ffmpeg.get_or_insert_with(find_ffmpeg).is_some()
        }

        /// Stops a running export; returns the frame and play state to go back to.
        pub fn cancel(&mut self) -> Option<(usize, bool)> {
            let job = self.job.take()?;
            say(&self.status, false, "export cancelled");
            // the frame files of a video / GIF export are not wanted any more (PNG files stay)
            if job.fmt != Fmt::Png {
                let (dir, pending) = (job.dir.clone(), job.pending.clone());
                std::thread::spawn(move || {
                    while pending.load(Ordering::SeqCst) > 0 {
                        std::thread::sleep(std::time::Duration::from_millis(20));
                    }
                    let _ = std::fs::remove_dir_all(dir);
                });
            }
            Some(job.restore)
        }

        /// Shows `text` in the status line next to the Export… menu.
        pub fn status_note(&self, text: &str) {
            say(&self.status, false, text);
        }

        /// Asks for the destination and starts exporting every `every`-th frame in the selected range;
        /// the shown frame and play state are restored at the end.
        pub fn start(&mut self, n: usize, frame: usize, playing: bool) {
            if n == 0 {
                return;
            }
            let last = n - 1;
            let (lo, hi) = if self.cyclic {
                (0, last)
            } else {
                let lo = self.start_frame.min(last);
                let hi = self.end_frame.min(last).max(lo);
                (lo, hi)
            };
            let step = if self.cyclic { 1 } else { self.every.max(1) };
            let frames: Vec<usize> = (lo..=hi).step_by(step).collect();
            let (dest, dir) = match self.fmt {
                Fmt::Png => {
                    let Some(d) = rfd::FileDialog::new().set_title("Folder for the PNG frames").pick_folder() else { return };
                    (d.clone(), d)
                }
                f => {
                    let (ext, name) = if f == Fmt::Gif { ("gif", "animation.gif") } else { ("mp4", "animation.mp4") };
                    let Some(d) = rfd::FileDialog::new().add_filter(ext.to_uppercase(), &[ext]).set_file_name(name).save_file() else { return };
                    let tmp = std::env::temp_dir().join(format!("omp_export_{}_{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|t| t.as_millis()).unwrap_or(0)));
                    (d, tmp)
                }
            };
            if let Err(e) = std::fs::create_dir_all(&dir) {
                say(&self.status, false, format!("export: cannot create {}: {e}", dir.display()));
                return;
            }
            say(&self.status, false, "");
            self.job = Some(Job { fmt: self.fmt, dest, dir, frames, pos: 0, stage: Stage::Set, slot: Default::default(), rect: self.rect, ppp: 1.0, size: None, fps: self.fps, full_quality: self.full_quality && self.view_3d, refine_spp: None, restore: (frame, playing), pending: Default::default(), written: 0 });
        }

        /// Called at the start of the playback bar: which frame to show while exporting.
        pub fn pre(&mut self, ctx: &egui::Context, live_state: Option<super::super::view3d::LiveExportState>) -> Step {
            if self.job.is_some() && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                let restore = self.cancel().unwrap_or((0, false));
                return Step::Done(restore.0, restore.1);
            }
            let Some(job) = self.job.as_mut() else { return Step::Idle };
            ctx.request_repaint();
            job.rect = self.rect;
            let cur = job.frames[job.pos.min(job.frames.len() - 1)];
            match job.stage {
                Stage::Set => {
                    job.refine_spp = None;
                    job.stage = if job.full_quality { Stage::Refine } else { Stage::Rendered };
                    Step::Frame(cur)
                }
                Stage::Refine => {
                    if let Some(ls) = live_state
                        && ls.live_active
                        && !ls.converged
                    {
                        job.refine_spp = Some((ls.spp, ls.max_spp));
                        return Step::Frame(cur);
                    }
                    job.refine_spp = None;
                    if let Ok(mut g) = job.slot.lock() {
                        *g = None;
                    }
                    let slot = job.slot.clone();
                    job.ppp = ctx.pixels_per_point();
                    ctx.request_screenshot(move |img| {
                        if let Ok(mut g) = slot.lock() {
                            *g = Some(img);
                        }
                    });
                    job.stage = Stage::Wait(0);
                    Step::Frame(cur)
                }
                Stage::Rendered => {
                    if let Ok(mut g) = job.slot.lock() {
                        *g = None;
                    }
                    let slot = job.slot.clone();
                    job.ppp = ctx.pixels_per_point();
                    ctx.request_screenshot(move |img| {
                        if let Ok(mut g) = slot.lock() {
                            *g = Some(img);
                        }
                    });
                    job.stage = Stage::Wait(0);
                    Step::Frame(cur)
                }
                Stage::Wait(k) => {
                    let got = job.slot.lock().ok().and_then(|mut g| g.take());
                    let Some(img) = got else {
                        if k > 300 {
                            return self.abort("export: no screenshot received (does this window system support them?)");
                        }
                        job.stage = Stage::Wait(k + 1);
                        return Step::Frame(cur);
                    };
                    let Some((size, rgb)) = crop(&img, job.rect, job.ppp, job.size) else {
                        return self.abort("export: the viewer area changed size or left the window; export stopped");
                    };
                    job.size = Some(size);
                    let path = job.dir.join(format!("frame_{:05}.png", job.written));
                    job.written += 1;
                    job.pending.fetch_add(1, Ordering::SeqCst);
                    let pending = job.pending.clone();
                    std::thread::spawn(move || {
                        let _ = image::save_buffer(&path, &rgb, size[0] as u32, size[1] as u32, image::ExtendedColorType::Rgb8);
                        pending.fetch_sub(1, Ordering::SeqCst);
                    });
                    job.pos += 1;
                    job.refine_spp = None;
                    if job.pos < job.frames.len() {
                        job.stage = if job.full_quality { Stage::Refine } else { Stage::Rendered };
                        return Step::Frame(job.frames[job.pos]);
                    }
                    let job = self.job.take().unwrap();
                    let restore = job.restore;
                    self.finish(job);
                    Step::Done(restore.0, restore.1)
                }
            }
        }

        fn abort(&mut self, msg: &str) -> Step {
            let restore = self.cancel().unwrap_or((0, false));
            say(&self.status, false, msg);
            Step::Done(restore.0, restore.1)
        }

        /// Encoding of the captured frames on a worker thread.
        fn finish(&mut self, job: Job) {
            let status = self.status.clone();
            let ffmpeg = if job.fmt == Fmt::Mp4 { self.ffmpeg.get_or_insert_with(find_ffmpeg).clone() } else { None };
            let cancel = Arc::new(AtomicBool::new(false));
            self.encode_cancel = Some(cancel.clone());
            say(&status, true, "encoding the export …");
            std::thread::spawn(move || {
                while job.pending.load(Ordering::SeqCst) > 0 {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                let n = job.written;
                let was_cancelled = || cancel.load(Ordering::Relaxed);
                let result = if was_cancelled() {
                    Ok(None)
                } else {
                    match job.fmt {
                        Fmt::Png => Ok(Some(format!("{n} PNG frame(s) written to {}", job.dest.display()))),
                        Fmt::Gif => write_gif(&job.dir, n, job.fps, &job.dest, &cancel)
                            .map(|done| done.then(|| format!("saved {} ({n} frames)", job.dest.display()))),
                        Fmt::Mp4 => match ffmpeg {
                            Some(f) => run_ffmpeg(&f, &job.dir, job.fps, &job.dest, &cancel)
                                .map(|done| done.then(|| format!("saved {} ({n} frames)", job.dest.display()))),
                            None => Err(NO_FFMPEG.to_string()),
                        },
                    }
                };
                let cancelled = matches!(result, Ok(None));
                if cancelled && job.fmt != Fmt::Png {
                    let _ = std::fs::remove_file(&job.dest);
                }
                if job.fmt != Fmt::Png {
                    // keep the frames of a failed video export: they can be encoded by hand
                    if result.is_ok() || job.fmt == Fmt::Gif {
                        let _ = std::fs::remove_dir_all(&job.dir);
                    }
                }
                match result {
                    Ok(Some(m)) => say(&status, false, m),
                    Ok(None) => say(&status, false, "export cancelled"),
                    Err(e) => say(&status, false, format!("export failed: {e}{}", if job.fmt == Fmt::Mp4 { format!(" (the PNG frames are in {})", job.dir.display()) } else { String::new() })),
                }
            });
        }

        /// Cyclic (phase) animations: call before the animation state is used. While an export runs, or
        /// in the pass it ends, returns the phase (fraction of a cycle, 0..1) to show; the caller then
        /// does not advance its own animation while [`active`](Self::active).
        pub fn cycle_pre(&mut self, ctx: &egui::Context, live_state: Option<super::super::view3d::LiveExportState>) -> Option<f64> {
            self.touched = true;
            self.cyclic = true;
            self.cycle_n = self.cycle_n.clamp(4, 360);
            let n = self.cycle_n as f64;
            match self.pre(ctx, live_state) {
                Step::Frame(k) => Some(k as f64 / n),
                Step::Done(..) => Some(self.restore_phase),
                Step::Idle => None,
            }
        }

        /// Export menu or progress in the control row of a cyclic animation at phase `frac` (0..1).
        /// Returns the phase to go back to when the export was cancelled.
        pub fn cycle_controls(&mut self, ui: &mut egui::Ui, frac: f64) -> Option<f64> {
            self.cyclic = true;
            if !self.active() {
                self.restore_phase = frac;
            }
            let n = self.cycle_n;
            self.controls(ui, n, &[], 0, false).map(|_| self.restore_phase)
        }

        /// Marks the area below the control row as the part to capture.
        pub fn set_area(&mut self, ui: &egui::Ui) {
            let mut avail = ui.available_size();
            if ui.clip_rect().right().is_finite() {
                avail.x = avail.x.min((ui.clip_rect().right() - ui.cursor().min.x).max(0.0));
            }
            self.rect = Rect::from_min_size(ui.cursor().min, avail);
        }

        /// Export menu (idle) or progress and Cancel (running) in the playback bar. Returns the frame and
        /// play state to go back to when the export was cancelled.
        pub fn controls(&mut self, ui: &mut egui::Ui, n: usize, times: &[f64], frame: usize, playing: bool) -> Option<(usize, bool)> {
            let mut back = None;
            if let Some((k, total)) = self.progress() {
                if ui.button("Stop").on_hover_text("Stop export immediately (Esc)").clicked() {
                    back = self.cancel();
                }
                let (bar_w, label) = match self.job.as_ref().and_then(|j| j.refine_spp) {
                    Some((spp, max_spp)) => (175.0, format!("export {k}/{total} ({spp}/{max_spp} spp)")),
                    None => (110.0, format!("export {k}/{total}")),
                };
                ui.add(egui::ProgressBar::new(k as f32 / total.max(1) as f32).desired_width(bar_w).text(label));
                return back;
            }
            if self.is_encoding() {
                if ui.button("Stop").on_hover_text("Stop video encoding (Esc)").clicked()
                    || ui.ctx().input(|i| i.key_pressed(egui::Key::Escape))
                {
                    self.cancel_encoding();
                }
                ui.spinner();
                if let Ok(s) = self.status.lock() {
                    ui.label(egui::RichText::new(s.text.clone()).small().weak());
                }
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
                return back;
            }
            self.encode_cancel = None;
            let ffmpeg = self.has_ffmpeg();
            if !ffmpeg && self.fmt == Fmt::Mp4 {
                self.fmt = Fmt::Gif;
            }
            let menu = egui::containers::menu::MenuButton::new("Export…").config(
                egui::containers::menu::MenuConfig::new().close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside),
            );
            menu.ui(ui, |ui| {
                ui.label(egui::RichText::new("Export the animation").strong());
                if ui
                    .add_enabled(self.render_ok, egui::Button::new("Render export…"))
                    .on_hover_text("Stills, image sequences (PNG, 16-bit PNG, EXR with AOVs) and videos made by the renderer at a chosen size, preset and camera path")
                    .on_disabled_hover_text("Available in the Animation tab")
                    .clicked()
                {
                    self.render_req = true;
                    ui.close();
                }
                ui.separator();
                ui.label(egui::RichText::new("Screen capture").strong());
                ui.label(egui::RichText::new("the area below this bar is captured frame by frame").small().weak());
                ui.radio_value(&mut self.fmt, Fmt::Png, "PNG frames (folder)");
                ui.radio_value(&mut self.fmt, Fmt::Gif, "animated GIF");
                ui.add_enabled_ui(ffmpeg, |ui| ui.radio_value(&mut self.fmt, Fmt::Mp4, "MP4 video")).response.on_hover_text(if ffmpeg { "Encoded with ffmpeg (H.264 when available)" } else { NO_FFMPEG });
                if !ffmpeg {
                    ui.label(egui::RichText::new("MP4 needs ffmpeg: macOS brew install ffmpeg,\nLinux apt / dnf install ffmpeg, Windows winget install ffmpeg\n(then restart); release packages bundle it").small().weak());
                }
                if self.cyclic {
                    ui.horizontal(|ui| {
                        ui.label("one cycle in");
                        crate::app::numfield::bounded_drag(ui, &mut self.cycle_n, (4) as f64, (360) as f64, |dv| dv.speed(0.5).suffix(" images"));
                    });
                } else {
                    let last = n.saturating_sub(1);
                    let (t0, t1, has_time) = self.sync_range(n, times);
                    let mode = if has_time { self.range_mode } else { RangeMode::Frames };
                    ui.horizontal(|ui| {
                        ui.label("range");
                        if ui.selectable_label(mode == RangeMode::Frames, "Frames").clicked() {
                            self.range_mode = RangeMode::Frames;
                        }
                        ui.add_enabled_ui(has_time, |ui| {
                            let r = ui
                                .selectable_label(mode == RangeMode::Duration, "Duration")
                                .on_disabled_hover_text("No time span available for this animation");
                            if r.clicked() {
                                self.range_mode = RangeMode::Duration;
                                self.start_time = times[self.start_frame];
                                self.end_time = times[self.end_frame];
                            }
                        });
                        if (self.start_frame > 0 || self.end_frame < last)
                            && ui.small_button("Full").on_hover_text("Reset to full animation range").clicked()
                        {
                            self.start_frame = 0;
                            self.end_frame = last;
                            if has_time {
                                self.start_time = t0;
                                self.end_time = t1;
                            }
                        }
                    });
                    match mode {
                        RangeMode::Frames => {
                            ui.horizontal(|ui| {
                                ui.label("start");
                                if crate::app::numfield::bounded_drag(ui, &mut self.start_frame, 0.0, last as f64, |dv| dv.speed(0.5)).changed() {
                                    if self.start_frame > self.end_frame {
                                        self.end_frame = self.start_frame;
                                    }
                                    if has_time {
                                        self.start_time = times[self.start_frame];
                                        self.end_time = times[self.end_frame];
                                    }
                                }
                                ui.label("end");
                                if crate::app::numfield::bounded_drag(ui, &mut self.end_frame, 0.0, last as f64, |dv| dv.speed(0.5)).changed() {
                                    if self.end_frame < self.start_frame {
                                        self.start_frame = self.end_frame;
                                    }
                                    if has_time {
                                        self.start_time = times[self.start_frame];
                                        self.end_time = times[self.end_frame];
                                    }
                                }
                                ui.label(egui::RichText::new(format!("/ {last}")).small().weak());
                            });
                            if has_time {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "time {} s – {} s",
                                        omp::model::fmt_sci(times[self.start_frame]),
                                        omp::model::fmt_sci(times[self.end_frame]),
                                    ))
                                    .small()
                                    .weak(),
                                );
                            }
                        }
                        RangeMode::Duration => {
                            let speed = ((t1 - t0) / 200.0).max(1e-12);
                            fn parse_time(s: &str) -> Option<f64> {
                                omp::model::parse_sci(s.trim().trim_end_matches('s').trim())
                            }
                            ui.horizontal(|ui| {
                                ui.label("start");
                                if crate::app::numfield::bounded_drag(ui, &mut self.start_time, t0, t1, |dv| {
                                    dv.speed(speed).suffix(" s").custom_formatter(|v, _| omp::model::fmt_sci(v)).custom_parser(parse_time)
                                })
                                .changed()
                                {
                                    if self.start_time > self.end_time {
                                        self.end_time = self.start_time;
                                    }
                                    self.sync_frames_from_times(times);
                                }
                                ui.label("end");
                                if crate::app::numfield::bounded_drag(ui, &mut self.end_time, t0, t1, |dv| {
                                    dv.speed(speed).suffix(" s").custom_formatter(|v, _| omp::model::fmt_sci(v)).custom_parser(parse_time)
                                })
                                .changed()
                                {
                                    if self.end_time < self.start_time {
                                        self.start_time = self.end_time;
                                    }
                                    self.sync_frames_from_times(times);
                                }
                            });
                            ui.label(
                                egui::RichText::new(format!("frames {}..={} of {last}", self.start_frame, self.end_frame))
                                    .small()
                                    .weak(),
                            );
                        }
                    }
                    let range_n = self.end_frame.saturating_sub(self.start_frame) + 1;
                    if self.every == 0 {
                        self.every = range_n.div_ceil(150).max(1);
                    }
                    self.every = self.every.clamp(1, range_n.max(1));
                    ui.horizontal(|ui| {
                        ui.label("every");
                        crate::app::numfield::bounded_drag(ui, &mut self.every, (1) as f64, (range_n.max(1)) as f64, |dv| dv.speed(0.2));
                        ui.label(format!("frame(s) → {} images", range_n.div_ceil(self.every)));
                    });
                }
                if self.fmt != Fmt::Png {
                    ui.horizontal(|ui| {
                        ui.label("speed");
                        crate::app::numfield::bounded_drag(ui, &mut self.fps, (1.0) as f64, (60.0) as f64, |dv| dv.suffix(" frames/s"));
                    });
                }
                if self.view_3d {
                    ui.checkbox(&mut self.full_quality, "Full render quality per frame").on_hover_text(
                        "Wait for each frame to finish refining at full resolution (up to max samples/px in Render settings) before capturing it. Applies to Enhanced and Path traced modes; Raster already renders at full quality in one pass.",
                    );
                }
                ui.label(egui::RichText::new("keep the window size and the animation tab unchanged while exporting").small().weak());
                if ui.button("Start…").clicked() {
                    ui.close();
                    self.start(n, frame, playing);
                }
            });
            if let Ok(mut s) = self.status.lock() {
                if s.busy {
                    ui.spinner();
                    ui.label(egui::RichText::new(s.text.clone()).small().weak());
                } else if !s.text.is_empty() {
                    ui.label(egui::RichText::new(s.text.clone()).small().weak());
                    if ui.small_button("✕").clicked() {
                        s.text.clear();
                    }
                }
            }
            back
        }
    }

    fn run_ffmpeg(ffmpeg: &Path, dir: &Path, fps: f32, dest: &Path, cancel: &AtomicBool) -> Result<bool, String> {
        let input = dir.join("frame_%05d.png");
        let mut last = String::new();
        // H.264 from libx264 or, without it, the hardware / OS encoder of the platform (VideoToolbox, Media
        // Foundation), OpenH264, and last the encoder ffmpeg picks for .mp4 (MPEG-4 part 2, built into every build)
        const CODECS: [&[&str]; 5] = [
            &["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18"],
            &["-c:v", "h264_videotoolbox", "-pix_fmt", "yuv420p", "-q:v", "70"],
            &["-c:v", "h264_mf", "-pix_fmt", "yuv420p", "-b:v", "8M"],
            &["-c:v", "libopenh264", "-pix_fmt", "yuv420p", "-b:v", "8M"],
            &["-pix_fmt", "yuv420p", "-q:v", "3"],
        ];
        for codec in CODECS {
            if cancel.load(Ordering::Relaxed) {
                return Ok(false);
            }
            let mut c = std::process::Command::new(ffmpeg);
            c.args(["-y", "-loglevel", "error", "-framerate", &format!("{fps}"), "-i"]).arg(&input).args(codec).arg(dest).stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::piped());
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
            }
            let mut child = match c.spawn() {
                Ok(ch) => ch,
                Err(e) => return Err(format!("could not start {}: {e}", ffmpeg.display())),
            };
            let status = loop {
                if cancel.load(Ordering::Relaxed) {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Ok(false);
                }
                match child.try_wait() {
                    Ok(Some(st)) => break st,
                    Ok(None) => std::thread::sleep(std::time::Duration::from_millis(50)),
                    Err(e) => return Err(format!("ffmpeg wait failed: {e}")),
                }
            };
            if status.success() {
                return Ok(true);
            }
            let mut err = String::new();
            if let Some(mut se) = child.stderr.take() {
                use std::io::Read;
                let _ = se.read_to_string(&mut err);
            }
            last = err.lines().last().unwrap_or("ffmpeg failed").to_string();
        }
        Err(format!("ffmpeg failed: {last}"))
    }

    // ---------------------------------------------------------------------------------- GIF

    /// Writes the frame files `frame_00000.png ...` of `dir` as an animated GIF ([`omp::render::gif::write_gif`]).
    fn write_gif(dir: &Path, n: usize, fps: f32, dest: &Path, cancel: &AtomicBool) -> Result<bool, String> {
        let frames: Vec<std::path::PathBuf> = (0..n).map(|i| dir.join(format!("frame_{i:05}.png"))).collect();
        omp::render::gif::write_gif(&frames, fps, dest, &mut || !cancel.load(Ordering::Relaxed))
    }
}

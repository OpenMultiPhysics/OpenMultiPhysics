//! Pure results viewer state, channel/metric caches, contour math, and availability helpers.

use super::anim_export;
use crate::app::view3d::{Field, View3D};
use crate::app::viewkit;
use eframe::egui;
use omp::model::{CaseParam, CaseSetup, StudyKind};
use omp::post::{CombinationRule, LoadCombinationResult, StressLinearizationResult};
use omp::run::{CaseResult, Snapshot, StoreKey};
use std::collections::{BTreeSet, HashMap};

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
    pub const ALL: [ContourStat; 5] =
        [ContourStat::Final, ContourStat::Max, ContourStat::Min, ContourStat::Mean, ContourStat::Rms];

    pub fn name(self) -> &'static str {
        match self {
            Self::Final => "Final",
            Self::Max => "Max",
            Self::Min => "Min",
            Self::Mean => "Mean",
            Self::Rms => "RMS",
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

pub(super) struct ContourSample {
    pub(super) x: f64,
    pub(super) y: f64,
    pub(super) z: f64,
    pub(super) case_idx: usize,
    pub(super) case_name: String,
}

pub(super) struct ContourLevel {
    pub(super) value: f64,
    pub(super) t: f32,
    /// Segments in normalized `(u, v) in [0, 1]^2` plot coordinates (`v = 0` bottom, `v = 1` top).
    pub(super) segs: Vec<([f32; 2], [f32; 2])>,
    pub(super) label_pos: Option<[f32; 2]>,
}

pub(super) struct ContourCache {
    pub(super) key: u64,
    pub(super) tex: egui::TextureHandle,
    pub(super) gx: usize,
    pub(super) gy: usize,
    /// Row-major `iy * gx + ix` (`iy = 0` is `y_min`, `iy = gy - 1` is `y_max`).
    pub(super) grid: Vec<f64>,
    pub(super) samples: Vec<ContourSample>,
    pub(super) x_range: (f64, f64),
    pub(super) y_range: (f64, f64),
    pub(super) z_range: (f64, f64),
    pub(super) z_unit: String,
    pub(super) is_tensor_grid: bool,
    pub(super) levels: Vec<ContourLevel>,
}

/// State of the 2D operating-point contour / carpet plot in `RTab::Plots`.
pub struct Contour2dState {
    pub x_param: usize,
    pub y_param: usize,
    pub z_sel: Option<ContourZ>,
    pub stat: ContourStat,
    pub cmap: omp::colormap::Colormap,
    pub n_levels: usize,
    pub show_markers: bool,
    pub show_labels: bool,
    pub(super) pan: [f64; 2],
    pub(super) zoom: f64,
    pub(super) selected_case: Option<usize>,
    pub(super) z_search: String,
    pub(super) cache: Option<ContourCache>,
}

impl Default for Contour2dState {
    fn default() -> Self {
        Self {
            x_param: 0,
            y_param: 1,
            z_sel: None,
            stat: ContourStat::Final,
            cmap: omp::colormap::Colormap::Viridis,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    Rf,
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
    pub(in crate::app) open: bool,
    // ASME Sec. VIII Div. 2 Stress Classification Line (SCL)
    pub(super) scl_start: [f64; 3],
    pub(super) scl_end: [f64; 3],
    pub(super) scl_samples: usize,
    pub(super) scl_mem_mpa: f64,
    pub(super) scl_bend_mpa: f64,
    pub(super) scl_peak_mpa: f64,
    /// When true (or when no 3D FEA stress tensors exist), linearizes the manually entered `σ_m / σ_b / σ_F` profile.
    pub(super) scl_manual_mode: bool,
    pub(super) scl_result: Option<Result<StressLinearizationResult, String>>,
    // Multi-case load combination
    pub(super) comb_rule: CombinationRule,
    pub(super) comb_factors: Vec<f64>,
    pub(super) comb_result: Option<Result<LoadCombinationResult, String>>,
    // MAC matrix comparison
    pub(super) mac_case_a: usize,
    pub(super) mac_case_b: usize,
    pub(super) mac_matrix: Option<(String, String, Vec<f64>, Vec<f64>, Vec<Vec<f64>>)>,
    /// Status banner for CSV export/copy inside the Structural Post window.
    pub(super) export_status: Option<(bool, String)>,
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
            scl_manual_mode: false,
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
    pub(super) fn reset(&mut self) {
        self.scl_result = None;
        self.comb_factors.clear();
        self.comb_result = None;
        self.mac_matrix = None;
        self.export_status = None;
    }
}

pub struct ResultsView {
    pub selected: BTreeSet<(String, String)>,
    /// hand-made checks and trace colors, shared with the viewers' selectors
    pub(super) shared: std::rc::Rc<std::cell::RefCell<viewkit::SharedSel>>,
    pub case_on: Vec<bool>,
    pub tab: RTab,
    /// set by the "reset views" button: the plots of the Plots tab return to their automatic bounds
    pub(super) reset_plots: bool,
    pub frame: usize,
    pub playing: bool,
    /// wrap to the first frame when playback reaches the last one (default on)
    pub loop_play: bool,
    pub speed: f32,
    /// Canonical physical playhead timestamp [s] synchronized across all result viewers.
    pub play_time: f64,
    pub(super) play_t: f64,
    /// Last `(case_idx, play_time)` pushed externally into sub-viewers with independent internal cursors.
    pub(super) last_pushed_plc: Option<(usize, f64)>,
    pub(super) last_pushed_sensor: Option<(usize, f64)>,
    pub(super) last_pushed_timing: Option<(usize, f64)>,
    pub mode: usize,
    pub(super) mode_phase: f64,
    pub anim_case: usize,
    pub view: View3D,
    pub filter: String,
    /// plot channels as amplitude spectra (FFT) instead of time histories
    pub fft: bool,
    /// force / moment vectors in the animation
    pub forces: ForceOpts,
    /// 3D field viewer (lazy-boxed on first open)
    pub(super) fields: Option<Box<crate::app::fields::FieldView>>,
    /// harmonic animation of frequency-domain results (lazy-boxed on first open)
    pub(super) harm: Option<Box<crate::app::harmonic::HarmonicView>>,
    /// gas network flow view (lazy-boxed on first open)
    pub(super) flow: Option<Box<crate::app::flow::FlowView>>,
    /// combustion engine cylinders: p–V diagram, indicators over the crank angle, table (lazy-boxed)
    pub(super) engine: Option<Box<crate::app::engine_view::EngineView>>,
    /// flow fields of the CFD domains (lazy-boxed on first open)
    pub(super) cfd: Option<Box<crate::app::cfd_view::CfdView>>,
    /// CFD domains, their objects and flow planes in the Animation tab (lazy-boxed)
    pub(crate) cfd3: Option<Box<crate::app::cfd3d::Cfd3d>>,
    /// 2D / 3D rocket nozzle fields: the Nozzle tab and the nozzle in the Animation (lazy-boxed)
    pub(super) nozzle: Option<Box<crate::app::nozzle_view::NozzleView>>,
    /// 2D finite-element PDE node fields (`pde_field_2d`): the PDE tab (lazy-boxed)
    pub(super) pde: Option<Box<crate::app::pde_view::PdeView>>,
    /// RF / microwave / antenna viewer (Smith chart, polar radiation/RCS, S-parameters; lazy-boxed)
    pub(super) rf: Option<Box<crate::app::rf_view::RfView>>,
    /// arc-length static: Plots use the load factor λ as x axis (else the path point)
    pub arc_lambda_x: bool,
    /// 2D/axi magnetic fields and hysteresis loops (lazy-boxed on first open)
    pub(super) mag: Option<Box<crate::app::mag_view::MagView>>,
    /// magnetics overlays in the 3D Animation (2D planar, 2D axisymmetric, 3D coils/probes, actuators; lazy-boxed)
    pub(super) mag3: Option<Box<crate::app::mag3d::MagOverlay3d>>,
    /// complex fields (cut planes, boundary surfaces, slices) drawn in the 3D scene (lazy-boxed)
    pub(super) fields3: Option<Box<crate::app::fields3d::Fields3d>>,
    /// digital timing / logic analyzer view (lazy-boxed on first open)
    pub(super) timing: Option<Box<crate::app::timing_view::TimingView>>,
    /// IEC 61131-3 PLC Ladder / SFC / I/O monitor (lazy-boxed on first open)
    pub(super) plc: Option<Box<crate::app::plc_view::PlcView>>,
    /// electrical schematic, electric machines and mechanical power-flow views (lazy-boxed)
    pub(super) circuit: Option<Box<crate::app::circuit_view::CircuitView>>,
    pub(super) motor: Option<Box<crate::app::motor_view::MotorView>>,
    pub(super) mechanics: Option<Box<crate::app::mech_view::MechView>>,
    /// heat network and coolant loops on the model map (lazy-boxed)
    pub(super) thermal: Option<Box<crate::app::thermal_view::ThermView>>,
    /// vehicles by subsystem: plan view, dashboard and quantities (lazy-boxed)
    pub(super) vehicle: Option<Box<crate::app::vehicle_view::VehicleView>>,
    /// raw camera RGBA/depth frames and LiDAR point clouds (`CaseResult::sensor_raw`; lazy-boxed)
    pub(super) sensor: Option<Box<crate::app::sensor_view::SensorView>>,
    /// frame of the Animation tab with the deformable terrain accumulated up to it: ((case, store_key, frame, frames), snapshot)
    pub(super) soil_snap: Option<((usize, StoreKey, usize, usize), Snapshot)>,
    /// deformable terrain accumulated up to the frame shown last (stepped forward frame by frame)
    pub(super) soil_acc: omp::run::SoilAccum,
    /// temperature range of the shown run: ((store_key, frame count), range)
    pub(super) t_range_cache: std::cell::Cell<Option<((StoreKey, usize), (f32, f32))>>,
    /// largest force / moment / contact vectors of the shown run: (key of run and settings, maxima)
    pub(super) arrow_max: std::cell::Cell<Option<(u64, (f64, f64, f64))>>,
    /// audio clips of acoustic results (boxed off `ResultsView` stack frame)
    pub audio: Box<crate::app::audio::AudioView>,
    /// spectra shown in the Spectra tab: (component, name)
    pub spec_sel: BTreeSet<(String, String)>,
    /// amplitude spectra, or Bode / Nyquist plots of amplitude + phase pairs
    pub spec_mode: SpecMode,
    /// reference of the transfer functions of the Bode / Nyquist plots: (component, base name)
    pub(super) spec_ref: Option<(String, String)>,
    /// RMS / ripple / THD read-outs below the plots
    pub ee_on: bool,
    pub(super) ee: viewkit::EeCache,
    /// x–y curves of chemistry studies (Curves tab; lazy-boxed)
    pub(super) curves: Option<Box<crate::app::curves::CurveView>>,
    /// chemistry results: species histories, composition, sweeps (Chemistry tab; lazy-boxed)
    pub(super) chem: Option<Box<crate::app::chem_view::ChemView>>,
    /// optimization / DOE / Monte Carlo design-space post-processor (boxed off `ResultsView` stack frame)
    pub opt_view: Box<crate::app::opt_view::DesignSpaceView>,
    /// the Design Space summary sidebar is shown (clicking the open Design Space tab toggles it)
    pub(super) ds_tree: bool,
    /// live log of the run in progress: (case name, time-stamped line)
    pub live: Vec<(String, String)>,
    /// case tab selected in the log (None: all cases) and the cached (line count, (warnings, errors) per case)
    pub(super) log_tab: Option<String>,
    pub(super) log_counts: (usize, Vec<(u32, u32)>),
    /// progress of the run in progress: (case name, fraction done)
    pub live_progress: Vec<(String, f32)>,
    /// a run is in progress: the results shown are partial (previews of the running cases)
    pub(super) running: bool,
    /// channel tree grouped by quantity type (position, velocity, force, ...), else by component
    pub by_type: bool,
    /// view mode inside `RTab::Plots` (Time / Sweep vs 2D Contour / Carpet Map)
    pub plot_mode: PlotMode,
    /// settings and cached grid/texture for the 2D Operating-Point Contour / Carpet Map
    pub contour: Contour2dState,
    /// snapshot of project numeric case parameters for 2D contour axis selection
    pub(super) case_params: Vec<CaseParam>,
    /// snapshot of project case names for index fallback
    pub(super) case_names: Vec<String>,
    /// Lightweight snapshot containing `ctl_plc` components for rendering Ladder/SFC diagrams in `RTab::Plc`.
    pub(super) plc_project: Option<omp::model::Project>,
    /// True when host chrome displays only the Results ribbon tab header, requesting a compact wrapping pill strip.
    pub(super) ribbon_tabs_only: bool,
    /// FEA deformation amplification controls for Static/Transient 3D views.
    pub(super) deform_auto: bool,
    pub(super) deform_scale: f32,
    /// screen capture (video / GIF) of the animations (see [`playback`](ResultsView::playback))
    pub(super) export: anim_export::State,
    /// dialog of the render export (headless renderer) of the 3D animation tab
    pub(super) render_export: crate::app::render_export::RenderExport,
    /// compact structural post-processing utility (ASME / load comb / MAC)
    pub(in crate::app) struct_post: StructPostState,
    /// robotics TCP trajectory & live continuum/contact HUD overlay state
    pub(super) robotics_ov: crate::app::robotics_viz::RoboticsOverlayState,
    /// Per-tab isolated search filters (self.filter serves Plots channel tree)
    pub(super) filter_parts: String,
    pub(super) filter_spectra: String,
    pub(super) filter_contour: String,
    pub(super) filter_summary: String,
    pub(super) filter_log: String,
    pub(super) spec_ref_search: String,
    /// Component hovered in the Animation parts tree (highlighted in Raster mode)
    pub(super) hover_part_comp: Option<u32>,
    /// Deferred camera focus request from the Animation parts tree context menu
    pub(super) pending_focus_part: Option<crate::app::view3d::PartKey>,
    /// Plot enhancements: X-vs-Y channel plotting, subplot splitting, log-Y axis, dual A/B cursors
    pub(super) xy_mode: bool,
    pub(super) xy_x_chan: Option<(String, String)>,
    pub(super) split_subplots: bool,
    pub(super) log_y: bool,
    pub(super) cursors_on: bool,
    pub(super) cursor_a: Option<f64>,
    pub(super) cursor_b: Option<f64>,
    pub(super) cursor_drag: Option<u8>,
    /// Summary table sorting (0=Component, 1=Name, 2=Unit, 3=First case value)
    pub(super) summary_sort_col: usize,
    pub(super) summary_sort_asc: bool,
    /// Log severity filter: 0 = all, 1 = warnings & errors, 2 = errors only
    pub(super) log_sev_filter: u8,
    /// CSV export mode & last I/O status banner `(is_ok, message)`
    pub(super) csv_single_table: bool,
    pub(super) io_status: Option<(bool, String)>,
    /// Optimization results shown by the last frame, for the candidate tables of the Export sheet.
    pub(super) export_opt: Vec<std::sync::Arc<omp::opt::schema::OptimizationResult>>,
    /// Cached FFT spectra keyed by `(case_idx, channel_idx, store_key, sample_len)` with hard byte cap.
    pub(super) fft_cache: ByteLruCache<(usize, usize, StoreKey, usize), Vec<[f64; 2]>>,
    /// Cached downsampled plot curve buffers keyed by `(StoreKey, channel, mode, units, x_range, width_px)`.
    pub(super) plot_curve_cache: ByteLruCache<PlotCurveKey, CachedPlotCurve>,
    /// Last rendered `(x_min, x_max, width_px)` per subplot index for adaptive zoom downsampling.
    pub(super) plot_last_view: HashMap<usize, (f64, f64, u32)>,
    /// Cached dominant fundamental frequency for `orders_controls`
    pub(super) fundamental_cache: Option<((String, String, StoreKey, usize), Option<f64>)>,
    /// True after the user explicitly cleared all selected channels (suppresses auto-reselection until next run)
    pub(super) user_cleared_selected: bool,
    /// Pending ribbon filter focus key (`"slices"`, `"iso"`, `"streamlines"`, `"vectors"`, `"particles"`, `"section"`, `"deform"`, `"probe"`)
    pub(super) pending_filter_focus: Option<String>,
}

/// Hard byte budget for cached FFT spectra (64 MiB).
const FFT_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;
/// Hard byte budget for cached downsampled plot curves (32 MiB).
const PLOT_CURVE_CACHE_MAX_BYTES: usize = 32 * 1024 * 1024;

pub(super) use crate::app::viewkit::ByteLruCache;

/// Cache key for a downsampled 2D plot curve buffer.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct PlotCurveKey {
    pub(super) store_key: StoreKey,
    pub(super) case_idx: usize,
    pub(super) channel_idx: usize,
    /// `0` = time series, `1` = FFT amplitude spectrum, `2` = arc-length load factor
    pub(super) mode: u8,
    pub(super) log_y: bool,
    pub(super) x_a_bits: u64,
    pub(super) x_b_bits: u64,
    pub(super) y_a_bits: u64,
    pub(super) y_b_bits: u64,
    pub(super) x_min_bits: u64,
    pub(super) x_max_bits: u64,
    pub(super) width_px: u32,
}

/// Cached downsampled plot points and global displayed X bounds.
#[derive(Clone)]
pub(super) struct CachedPlotCurve {
    pub(super) pts: Vec<[f64; 2]>,
    pub(super) x_bounds: Option<(f64, f64)>,
}

/// Judges a (time-stamped) log line: 2 = error, 1 = warning, 3 = progress / time-step line (dimmed),
/// 4 = section header (a phase that starts, the study header), 5 = a step that finished, 0 = plain.
pub fn log_kind(l: &str) -> u8 {
    let t = l.split_once("] ").map(|x| x.1).unwrap_or(l).trim_start();
    let low = t.to_lowercase();
    if low.starts_with("error")
        || low.contains(": error")
        || low.contains("failed")
        || low.starts_with("cancelled")
        || low.contains("cancelled at")
    {
        2
    } else if low.starts_with("warning") || low.contains(": warning") || low.contains("warning(s)") {
        1
    } else if low.contains(" %")
        || low.contains("% ")
        || low.starts_with("frequency ") && low.contains("post-processed")
        || (low.contains("step") && low.contains(" of ") && low.contains("t ="))
        || low.contains("frames stored") && low.contains("time stepping")
    {
        3
    } else if low.contains("study of '") || low.starts_with("outputs (") || low.ends_with(" …") || low.ends_with("...")
    {
        4
    } else if low.contains("passed")
        || low.contains(" done")
        || low.contains("finished")
        || low.contains("reached")
        || low.contains("initialized in")
        || low.contains("modes found")
        || low.contains("analysis done")
    {
        5
    } else {
        0
    }
}

/// Wall-clock part of a line's stamp ("HH:MM:SS.mmm"; empty without one), the sort key that interleaves
/// the logs of parallel cases.
pub(super) fn wall_stamp(l: &str) -> &str {
    match l.strip_prefix('[').and_then(|r| r.split_once([' ', ']'])) {
        Some((w, _)) if w.len() == 12 => w,
        _ => "",
    }
}

/// `l` with the case name after its time stamp: "[stamp] case: text".
pub(super) fn tag_case(l: &str, case: &str) -> String {
    match l.split_once("] ") {
        Some((a, b)) if a.starts_with('[') => format!("{a}] {case}: {b}"),
        _ => format!("{case}: {l}"),
    }
}

/// Human-readable study kind name (avoids raw `Debug` formatting in headers).
pub(super) fn study_kind_label(kind: StudyKind) -> &'static str {
    match kind {
        StudyKind::Transient => "Transient",
        StudyKind::Static => "Static",
        StudyKind::Modal => "Modal",
        StudyKind::Buckling => "Buckling",
        StudyKind::Frequency => "Frequency response",
        StudyKind::RandomVibration => "Random Vibration (PSD)",
        StudyKind::DcSweep => "DC Sweep",
    }
}

/// True when any structural post-processing tool applies (FEA stress, multi-case load combination, or 2+ modal cases).
pub(super) fn has_structural_post(results: &[CaseResult]) -> bool {
    let has_stress = results.iter().any(|r| {
        if r.frames.is_empty()
            && let Some(st) = r.store_stats()
        {
            st.has_stress && st.stress_range.is_some_and(|(lo, hi)| lo != 0.0 || hi != 0.0)
        } else {
            r.frames.iter().any(|f| f.stress.iter().any(|s| s.iter().any(|x| x.is_finite() && *x != 0.0)))
        }
    });
    let modal_count = results.iter().filter(|r| !r.modes.is_empty()).count();
    has_stress || results.len() >= 2 || modal_count >= 2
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
        ForceOpts {
            forces: false,
            moments: false,
            contacts: false,
            auto: true,
            factor: 1.0,
            manual: 1e-3,
            component: 0,
            hidden: BTreeSet::new(),
        }
    }
}

impl Default for ResultsView {
    fn default() -> Self {
        ResultsView {
            selected: BTreeSet::new(),
            shared: Default::default(),
            case_on: vec![],
            tab: RTab::Plots,
            reset_plots: false,
            frame: 0,
            playing: false,
            loop_play: true,
            speed: 1.0,
            play_time: 0.0,
            play_t: 0.0,
            last_pushed_plc: None,
            last_pushed_sensor: None,
            last_pushed_timing: None,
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
            rf: None,
            arc_lambda_x: true,
            mag: None,
            mag3: None,
            fields3: None,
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
            plc_project: None,
            ribbon_tabs_only: false,
            deform_auto: false,
            deform_scale: 1.0,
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
            export_opt: Vec::new(),
            fft_cache: ByteLruCache::new(FFT_CACHE_MAX_BYTES),
            plot_curve_cache: ByteLruCache::new(PLOT_CURVE_CACHE_MAX_BYTES),
            plot_last_view: HashMap::new(),
            fundamental_cache: None,
            user_cleared_selected: false,
            pending_filter_focus: None,
        }
    }
}

/// Channels about the solver itself, never shown by default.
pub(super) fn is_solver_diagnostic(comp: &str) -> bool {
    comp.starts_with("Solver")
}

/// A channel name without a unit suffix: `speed (rpm)` shows the same quantity as `speed`.
fn base_quantity(name: &str) -> &str {
    ["rpm", "bar", "°C", "km/h", "deg"]
        .iter()
        .find_map(|u| name.strip_suffix(')')?.strip_suffix(u)?.strip_suffix(" ("))
        .unwrap_or(name)
}

/// The default plot quantities, at most 4, from `(index, component, name, unit)` entries in order of
/// preference: varying state quantities of different units and components first; the other kinds
/// (temperature, pressure, derived) only while fewer than two were found, the constant ones last.
fn pick_defaults(
    varying: &[(usize, &str, &str, &str)],
    fallback: &[(usize, &str, &str, &str)],
) -> Vec<(String, String)> {
    const MAX_AUTO: usize = 4;
    let mut chosen: Vec<(usize, &str, &str, &str)> = Vec::with_capacity(MAX_AUTO);
    let state = |e: &(usize, &str, &str, &str)| crate::app::mech_view::kind_rank(e.2) <= 4;
    for (pass, pool) in [(0, varying), (1, varying), (2, varying), (3, varying), (4, fallback)] {
        for e in pool {
            let limit = if pass >= 3 { 2 } else { MAX_AUTO };
            if chosen.len() >= limit {
                break;
            }
            let wanted = match pass {
                0 => state(e) && !chosen.iter().any(|c| c.3 == e.3 || c.1 == e.1),
                1 => state(e) && !chosen.iter().any(|c| c.1 == e.1),
                2 => state(e),
                _ => true,
            };
            // one quantity is not shown twice: not for the same component, nor in a second unit
            let repeat = |c: &(usize, &str, &str, &str)| (c.1 == e.1 || c.3 != e.3) && base_quantity(c.2) == base_quantity(e.2);
            if wanted && !chosen.iter().any(repeat) {
                chosen.push(*e);
            }
        }
    }
    chosen.iter().map(|c| (c.1.to_string(), c.2.to_string())).collect()
}

/// Search match: every word of `filter` (case-insensitive) occurs in one of `parts`.
pub(super) fn matches_filter(filter: &str, parts: &[&str]) -> bool {
    let f = filter.to_lowercase();
    f.split_whitespace().all(|w| parts.iter().any(|p| p.to_lowercase().contains(w)))
}

impl ResultsView {
    // ---- Lazy-boxed domain sub-view accessors ----

    pub(super) fn flow_for_mut(&mut self, r: &CaseResult) -> &mut crate::app::flow::FlowView {
        self.flow.get_or_insert_with(|| {
            let mut v = Box::new(crate::app::flow::FlowView::default());
            v.reset_sel(r);
            v
        })
    }

    pub(super) fn engine_for_mut(&mut self, r: &CaseResult) -> &mut crate::app::engine_view::EngineView {
        self.engine.get_or_insert_with(|| {
            let mut v = Box::new(crate::app::engine_view::EngineView::default());
            v.reset(r);
            v
        })
    }

    pub(super) fn cfd_mut(&mut self) -> &mut crate::app::cfd_view::CfdView {
        self.cfd.get_or_insert_with(Default::default)
    }

    pub(super) fn cfd3_mut(&mut self) -> &mut crate::app::cfd3d::Cfd3d {
        self.cfd3.get_or_insert_with(Default::default)
    }

    pub(super) fn nozzle_mut(&mut self) -> &mut crate::app::nozzle_view::NozzleView {
        self.nozzle.get_or_insert_with(Default::default)
    }

    pub(super) fn pde_mut(&mut self) -> &mut crate::app::pde_view::PdeView {
        self.pde.get_or_insert_with(Default::default)
    }

    pub(super) fn rf_mut(&mut self) -> &mut crate::app::rf_view::RfView {
        self.rf.get_or_insert_with(Default::default)
    }

    pub(super) fn mag_mut(&mut self) -> &mut crate::app::mag_view::MagView {
        self.mag.get_or_insert_with(Default::default)
    }

    pub(super) fn timing_for_mut(&mut self, results: &[CaseResult]) -> &mut crate::app::timing_view::TimingView {
        self.timing.get_or_insert_with(|| {
            let mut v = Box::new(crate::app::timing_view::TimingView::default());
            v.reset(results);
            v
        })
    }

    pub(super) fn plc_mut(&mut self) -> &mut crate::app::plc_view::PlcView {
        self.plc.get_or_insert_with(Default::default)
    }

    pub(super) fn circuit_mut(&mut self) -> &mut crate::app::circuit_view::CircuitView {
        self.circuit.get_or_insert_with(Default::default)
    }

    pub(super) fn motor_mut(&mut self) -> &mut crate::app::motor_view::MotorView {
        self.motor.get_or_insert_with(Default::default)
    }

    pub(super) fn mechanics_mut(&mut self) -> &mut crate::app::mech_view::MechView {
        self.mechanics.get_or_insert_with(Default::default)
    }

    pub(super) fn thermal_mut(&mut self) -> &mut crate::app::thermal_view::ThermView {
        self.thermal.get_or_insert_with(Default::default)
    }

    pub(super) fn vehicle_mut(&mut self) -> &mut crate::app::vehicle_view::VehicleView {
        self.vehicle.get_or_insert_with(Default::default)
    }

    pub(super) fn sensor_mut(&mut self) -> &mut crate::app::sensor_view::SensorView {
        self.sensor.get_or_insert_with(Default::default)
    }

    pub(super) fn ensure_curves<'a>(
        slot: &'a mut Option<Box<crate::app::curves::CurveView>>,
        results: &[CaseResult],
    ) -> &'a mut crate::app::curves::CurveView {
        slot.get_or_insert_with(|| {
            let mut v = Box::new(crate::app::curves::CurveView::default());
            v.reset(results);
            v
        })
    }

    pub(super) fn ensure_chem<'a>(
        slot: &'a mut Option<Box<crate::app::chem_view::ChemView>>,
        results: &[CaseResult],
    ) -> &'a mut crate::app::chem_view::ChemView {
        slot.get_or_insert_with(|| {
            let mut v = Box::new(crate::app::chem_view::ChemView::default());
            v.reset(results);
            v
        })
    }

    /// Supplies per-frame host context (lightweight PLC metadata snapshot + ribbon strip mode).
    /// Call right before [`ResultsView::show`].
    pub fn set_frame_context(&mut self, project: Option<&omp::model::Project>, ribbon_tabs_only: bool) {
        self.ribbon_tabs_only = ribbon_tabs_only;
        let Some(p) = project else {
            self.plc_project = None;
            return;
        };
        let plc_comps: Vec<&omp::model::Component> =
            p.components.iter().filter(|c| c.kind == "ctl_plc").collect();
        if plc_comps.is_empty() {
            self.plc_project = None;
            return;
        }
        let unchanged = self.plc_project.as_ref().is_some_and(|cached| {
            cached.components.len() == plc_comps.len()
                && cached
                    .components
                    .iter()
                    .zip(&plc_comps)
                    .all(|(a, b)| a.id == b.id && a.name == b.name && a.params == b.params)
        });
        if !unchanged {
            let mut snap = omp::model::Project::default();
            snap.components = plc_comps.into_iter().cloned().collect();
            self.plc_project = Some(snap);
        }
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
        if self.selected.is_empty() && !self.user_cleared_selected {
            self.auto_select_channels(results);
        }
        if matches!(r.kind, StudyKind::Frequency | StudyKind::RandomVibration)
            && self.spec_sel.is_empty()
            && results.iter().any(|r| !r.spectra.is_empty())
        {
            self.pick_spectra(results);
            self.spec_mode = if !freq_groups(r).is_empty() { SpecMode::Bode } else { SpecMode::Amplitude };
            self.tab = RTab::Spectra;
        }
        if r.kind == StudyKind::Frequency && !r.harmonics.is_empty() {
            let h = self.harm.get_or_insert_with(Default::default);
            h.freq = h.freq.min(r.harmonics.len().saturating_sub(1));
            h.sync_cmap(&mut self.view);
        } else if let Some(h) = &mut self.harm {
            h.freq = h.freq.min(r.harmonics.len().saturating_sub(1));
        }
    }

    /// Takes over what was checked or unchecked in a viewer, and keeps a color slot for every shown quantity.
    pub(super) fn sync_selection(&mut self, results: &[CaseResult]) {
        viewkit::use_shared_sel(&self.shared);
        let mut shared = self.shared.borrow_mut();
        for (key, on) in shared.choices() {
            if !on {
                self.selected.remove(key);
            } else if !self.selected.contains(key)
                && results.iter().any(|r| r.channels.iter().any(|c| c.comp == key.0 && c.name == key.1))
            {
                self.selected.insert(key.clone());
                self.user_cleared_selected = false;
            }
        }
        shared.release_unused(&self.selected);
        for key in &self.selected {
            shared.slot(key);
        }
    }

    /// Records what the user changed in the Plots selection since it was `before`.
    pub(super) fn record_selection(&mut self, before: &BTreeSet<(String, String)>) {
        if *before == self.selected {
            return;
        }
        let mut shared = self.shared.borrow_mut();
        for key in before.difference(&self.selected) {
            shared.decide(key, false);
        }
        for key in self.selected.difference(before) {
            shared.decide(key, true);
        }
    }

    /// Selects up to 4 informative primary channels when `self.selected` is empty so `Results → Plots`
    /// always opens populated. Prefers non-constant channels across distinct units and components.
    pub(super) fn auto_select_channels(&mut self, results: &[CaseResult]) {
        if !self.selected.is_empty() {
            return;
        }
        let Some(r) = results
            .iter()
            .enumerate()
            .filter(|(ci, _)| self.case_on.get(*ci).copied().unwrap_or(true))
            .map(|(_, r)| r)
            .find(|r| !r.channels.is_empty())
            .or_else(|| results.iter().find(|r| !r.channels.is_empty()))
        else {
            return;
        };

        let mut varying: Vec<(usize, &str, &str, &str)> = Vec::new();
        let mut fallback: Vec<(usize, &str, &str, &str)> = Vec::new();
        let mut zeros: Vec<(usize, &str, &str, &str)> = Vec::new();
        for (k, ch) in r.channels.iter().enumerate() {
            if is_solver_diagnostic(&ch.comp) || ch.name.starts_with("quaternion") {
                continue;
            }
            let zero = match r.channel_summary(k) {
                Some(cs) if cs.finite_count > 0 => is_near_zero_range(cs.min, cs.max),
                _ => false,
            };
            let is_varying = match r.channel_summary(k) {
                Some(cs) if cs.finite_count > 1 => (cs.max - cs.min).abs() > 1e-12 * cs.max.abs().max(cs.min.abs()).max(1.0),
                Some(cs) if cs.finite_count <= 1 => false,
                _ => {
                    let n = r.channel_len(k);
                    if n >= 2 {
                        let a = r.channel_at(k, 0).unwrap_or(0.0);
                        let b = r.channel_at(k, n / 2).unwrap_or(a);
                        let c = r.channel_at(k, n - 1).unwrap_or(a);
                        let lo = a.min(b).min(c);
                        let hi = a.max(b).max(c);
                        (hi - lo).abs() > 1e-12 * hi.abs().max(lo.abs()).max(1.0)
                    } else {
                        false
                    }
                }
            };
            let entry = (k, ch.comp.as_str(), ch.name.as_str(), ch.unit.as_str());
            if zero {
                zeros.push(entry);
            } else if is_varying {
                varying.push(entry);
            } else {
                fallback.push(entry);
            }
        }

        // state quantities first (position, speed, force, voltage, current), derived ones (power, energy)
        // last; the sort keeps the channel order
        let rank = |e: &(usize, &str, &str, &str)| (unit_rank(e.3), crate::app::mech_view::kind_rank(e.2));
        varying.sort_by_key(rank);
        fallback.sort_by_key(rank);
        // only when every channel is zero is there nothing better to show — unless the case holds
        // frequency-domain, curve, or RF results, where Plots should show a redirect CTA instead of zeros
        if varying.is_empty() && fallback.is_empty() {
            let has_alt_results = !r.spectra.is_empty()
                || !r.curves.is_empty()
                || crate::app::rf_view::has_data(r);
            if has_alt_results {
                return;
            }
            fallback = zeros;
        }

        self.selected.extend(pick_defaults(&varying, &fallback));
    }

    /// Opens the 3D scene for a field key of [`viewkit::in_3d_row`]: Modes for `modes`, otherwise the
    /// animation with the field as Color by when the shown case has it. Flow, nozzle and acoustic
    /// fields are overlays of the scene and need no field choice.
    pub(super) fn open_scene3d(&mut self, key: &str, results: &[CaseResult], has_opt_mc: bool) {
        let tab = if key == "modes" { RTab::Modes } else { RTab::Animation };
        if !tab_available_full(tab, results, has_opt_mc) {
            return;
        }
        self.tab = tab;
        // open the filter card that shows this result, when it has one
        let focus = match key {
            "flow" => Some("slices"),
            "nozzle" => Some("nozzle"),
            "acoustic" => Some("fields"),
            "magnetic" => Some("magnetics"),
            _ => None,
        };
        if let Some(f) = focus {
            self.pending_filter_focus = Some(f.to_string());
        }
        // the 3D fields start at the field, frequency and quantity shown in the Fields tab
        if key == "acoustic"
            && let Some(fv) = &self.fields
        {
            let (fi, fr, q) = fv.selection();
            self.fields3.get_or_insert_with(|| crate::app::fields3d::Fields3d::boxed(true)).sync_from(fi, fr, q);
        }
        let field = match key {
            "displacement" => Field::Displacement,
            "stress" => Field::Stress,
            "temperature" => Field::Temperature,
            "scalar" => Field::Scalar,
            "plastic" => Field::Plastic,
            "efield" => Field::EField,
            "magnetic" => Field::MagB,
            _ => return,
        };
        let c = self.anim_case.min(results.len().saturating_sub(1));
        if results.get(c).is_some_and(|r| r_fields(r).iter().any(|(f, _)| *f == field)) {
            self.view.field = field;
        }
    }

    /// Switches the active single-case viewer index and resets per-case view caches.
    pub(super) fn select_anim_case(&mut self, i: usize, results: &[CaseResult]) {
        let Some(r) = results.get(i) else { return };
        self.anim_case = i;
        self.last_pushed_plc = None;
        self.last_pushed_sensor = None;
        self.last_pushed_timing = None;
        self.mode = self.mode.min(r.modes.len().saturating_sub(1));
        self.view.fitted = false;
        // the viewers' caches are keyed by case, so their checked quantities stay
        if let Some(v) = &mut self.flow {
            v.fitted = false;
        }
        if let Some(v) = &mut self.cfd3 {
            v.reset();
        }
        if let Some(v) = &mut self.nozzle {
            v.reset();
        }
        if let Some(v) = &mut self.pde {
            v.reset();
        }
        if let Some(v) = &mut self.rf {
            v.reset();
        }
        self.audio.reset();
        if let Some(v) = &mut self.timing {
            v.refit();
        }
        if let Some(v) = &mut self.sensor {
            v.reset();
        }
        if let Some(v) = &mut self.circuit {
            v.reset_views();
        }
        if let Some(v) = &mut self.motor {
            v.reset_views();
        }
        if let Some(v) = &mut self.mechanics {
            v.reset_views();
        }
        if let Some(v) = &mut self.thermal {
            v.reset_views();
        }
        if let Some(v) = &mut self.vehicle {
            v.reset_views();
        }
    }

    /// Spectra shown in the Spectra tab: the ones still there, otherwise the spectra of the selected
    /// channels and the acoustic results.
    pub(super) fn pick_spectra(&mut self, results: &[CaseResult]) {
        self.spec_sel.retain(|(c, n)| results.iter().any(|r| r.spectra.iter().any(|s| &s.comp == c && &s.name == n)));
        if self.spec_sel.is_empty() {
            let all: Vec<&omp::wbm_link::Spectrum> = results.iter().flat_map(|r| r.spectra.iter()).collect();
            let mut pick: Vec<(String, String)> = vec![];
            for s in &all {
                let key = (s.comp.clone(), s.name.clone());
                if s.name.ends_with(" phase") || pick.contains(&key) {
                    continue;
                }
                if s.unit == "dB"
                    || self.selected.iter().any(|(c, n)| c == &s.comp && s.name == format!("{n} amplitude"))
                {
                    pick.push(key);
                }
            }
            if pick.is_empty() {
                pick = all
                    .iter()
                    .filter(|s| !s.name.ends_with(" phase"))
                    .map(|s| (s.comp.clone(), s.name.clone()))
                    .take(4)
                    .collect();
            }
            pick.truncate(8);
            self.spec_sel.extend(pick);
        }
    }

    /// Called when a new set of results arrives.
    pub fn reset(&mut self, results: &[CaseResult]) {
        self.case_on = vec![true; results.len()];
        self.struct_post.reset();
        self.frame = results
            .first()
            .filter(|r| r.kind == StudyKind::Static)
            .map(|r| r.sample_count().saturating_sub(1))
            .unwrap_or(0);
        self.ee.clear();
        self.spec_ref = None;
        self.play_time = 0.0;
        self.play_t = 0.0;
        self.last_pushed_plc = None;
        self.last_pushed_sensor = None;
        self.last_pushed_timing = None;
        self.deform_auto = false;
        self.deform_scale = 1.0;
        self.mode = 0;
        self.anim_case = 0;
        self.view.fitted = false;
        // Release all lazy-boxed domain sub-views so unused viewers occupy zero heap memory.
        self.fields = None;
        self.fields3 = None;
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
            r.visuals.iter().any(|v| crate::app::view3d::part_key(v) == *k)
                || r.cfd.as_ref().is_some_and(|c| {
                    c.domains.iter().any(|d| {
                        d.shapes
                            .iter()
                            .any(|s| *k == crate::app::view3d::PartKey::Named { comp: s.id, name: s.comp.clone() })
                            || d.probes3
                                .iter()
                                .any(|p| *k == crate::app::view3d::PartKey::Named { comp: p.id, name: p.comp.clone() })
                    })
                })
        });
        self.hover_part_comp = None;
        self.pending_focus_part = None;
        self.user_cleared_selected = false;
        self.view.colormap_manual = false;
        self.view.set_colormap(omp::colormap::Colormap::Viridis);

        // Automatically pick up to 4 informative primary channels when nothing is selected yet
        // so Results → Plots opens populated immediately.
        self.auto_select_channels(results);
        self.pick_spectra(results);
        if r.kind == StudyKind::Frequency && !r.harmonics.is_empty() {
            let h = self.harm.get_or_insert_with(Default::default);
            h.freq = h.freq.min(r.harmonics.len().saturating_sub(1));
            h.sync_cmap(&mut self.view);
            let hf = crate::app::harmonic::fields(r);
            if !hf.iter().any(|x| x.0 == h.field) {
                h.field = hf.first().map(|x| x.0).unwrap_or(crate::app::harmonic::HField::None);
            }
        }
        // follow the model when it travels far (vehicles)
        let nf = r.frame_count();
        if nf > 0
            && let (Some(a), Some(b)) = (r.frame_at(0), r.frame_at(nf - 1))
        {
            let (l0, h0) = crate::app::view3d::bbox(&r.visuals, &a);
            let (l1, h1) = crate::app::view3d::bbox(&r.visuals, &b);
            let d = (0..3).map(|k| ((l1[k] + h1[k]) - (l0[k] + h0[k])).powi(2) * 0.25).sum::<f64>().sqrt();
            self.view.follow = d > 2.0 * r.size;
            self.view.track = None;
        }
        let avail: Vec<Field> = r_fields(r).into_iter().map(|x| x.0).collect();
        self.view.field = [Field::Scalar, Field::EField, Field::MagB, Field::Temperature, Field::Stress, Field::Displacement]
            .into_iter()
            .find(|f| avail.contains(f))
            .unwrap_or(Field::None);
        self.playing = r.kind == StudyKind::Modal;
        // schematic views of results without 3D geometry, in the order of preference
        let schematic = |r: &CaseResult| -> Option<RTab> {
            if crate::app::flow::has_data(r) {
                Some(RTab::Flow)
            } else if crate::app::mag_view::has_data(r) && r.mag.as_ref().is_some_and(|m| !m.domains.is_empty()) {
                Some(RTab::Magnetics)
            } else if crate::app::thermal_view::has_loop(r) {
                Some(RTab::Thermal)
            } else if crate::app::circuit_view::has_data(r) {
                Some(RTab::Circuit)
            } else if omp::mag::viz::has_primary_mag(&r.mag, &r.mag_3d) {
                Some(RTab::Magnetics)
            } else if crate::app::mech_view::has_data(r) {
                Some(RTab::Mechanics)
            } else if crate::app::thermal_view::has_data(r) {
                Some(RTab::Thermal)
            } else if crate::app::motor_view::has_data(r) {
                Some(RTab::Motor)
            } else if crate::app::engine_view::has_data(r) {
                Some(RTab::Engine)
            } else if crate::app::nozzle_view::has_data(r) {
                Some(RTab::Nozzle)
            } else if crate::app::vehicle_view::has_data(r) {
                Some(RTab::Vehicle)
            } else {
                None
            }
        };
        // valvetrain visuals alone do not make an animation-first run
        let has_vis = r.visuals.iter().any(|v| !matches!(v, omp::assemble::Visual::Valvetrain { .. }));
        self.tab = match r.kind {
            StudyKind::Modal | StudyKind::Buckling => {
                if !r.modes.is_empty() && (has_vis || !crate::app::mech_view::has_data(r)) {
                    RTab::Modes
                } else if !has_vis && crate::app::pde_view::has_data(r) {
                    RTab::PdeField
                } else if crate::app::cfd_view::has_data(r) {
                    RTab::Cfd
                } else if !r.spectra.is_empty() {
                    RTab::Spectra
                } else if has_animation(r) {
                    RTab::Animation
                } else if let Some(t) = schematic(r) {
                    t
                } else if !r.modes.is_empty() {
                    RTab::Modes
                } else if r.sample_count() < 2 {
                    RTab::Table
                } else {
                    fallback_tab(results)
                }
            }
            StudyKind::Frequency => {
                if !r.spectra.is_empty() {
                    RTab::Spectra
                } else if crate::app::mag_view::has_data(r)
                    && r.mag.as_ref().is_some_and(|m| !m.domains.is_empty())
                    && r.circ.is_none()
                {
                    RTab::Magnetics
                } else if crate::app::circuit_view::has_data(r) {
                    RTab::Circuit
                } else if !has_vis {
                    if crate::app::pde_view::has_data(r) {
                        RTab::PdeField
                    } else if crate::app::cfd_view::has_data(r) {
                        RTab::Cfd
                    } else {
                        schematic(r).unwrap_or_else(|| fallback_tab(results))
                    }
                } else if has_animation(r) {
                    RTab::Animation
                } else {
                    RTab::Spectra
                }
            }
            StudyKind::RandomVibration => {
                if !r.spectra.is_empty() {
                    RTab::Spectra
                } else if !r.modes.is_empty() {
                    RTab::Modes
                } else {
                    RTab::Table
                }
            }
            StudyKind::Static => {
                if has_animation(r) {
                    RTab::Animation
                } else if !has_vis && crate::app::pde_view::has_data(r) {
                    RTab::PdeField
                } else if crate::app::cfd_view::has_data(r) {
                    RTab::Cfd
                } else if !r.spectra.is_empty() {
                    RTab::Spectra
                } else if !has_vis {
                    schematic(r).unwrap_or(RTab::Table)
                } else {
                    RTab::Table
                }
            }
            StudyKind::Transient => {
                let has_3d_fea_or_mbd = has_vis && has_animation(r);
                if has_3d_fea_or_mbd || crate::app::cfd3d::has_data(r) {
                    RTab::Animation
                } else if crate::app::cfd_view::has_data(r) {
                    RTab::Cfd
                } else if crate::app::pde_view::has_data(r) {
                    RTab::PdeField
                } else if crate::app::motor_view::has_data(r) {
                    RTab::Motor
                } else if crate::app::nozzle_view::has_data(r) {
                    RTab::Nozzle
                } else if crate::app::mag_view::has_data(r) && r.mag.as_ref().is_some_and(|m| !m.domains.is_empty())
                {
                    RTab::Magnetics
                } else if crate::app::engine_view::has_data(r) {
                    RTab::Engine
                } else if crate::app::flow::has_data(r) {
                    RTab::Flow
                } else if crate::app::thermal_view::has_loop(r) {
                    RTab::Thermal
                } else if crate::app::circuit_view::has_data(r) {
                    RTab::Circuit
                } else if omp::mag::viz::has_primary_mag(&r.mag, &r.mag_3d) {
                    RTab::Magnetics
                } else if crate::app::mech_view::has_data(r) {
                    RTab::Mechanics
                } else if crate::app::thermal_view::has_data(r) {
                    RTab::Thermal
                } else if has_animation(r) {
                    RTab::Animation
                } else if !r.spectra.is_empty() && r.sample_count() < 2 {
                    RTab::Spectra
                } else {
                    RTab::Plots
                }
            }
            StudyKind::DcSweep => {
                if crate::app::circuit_view::has_data(r) {
                    RTab::Circuit
                } else if crate::app::curves::has_curves(results) {
                    RTab::Curves
                } else {
                    RTab::Table
                }
            }
        };
        if self.tab == RTab::Plots && crate::app::vehicle_view::has_data(r) {
            self.tab = RTab::Vehicle;
        }
        // 2D PDE components: the field first (their Modal / Frequency studies have no mode shapes or spectra tab content)
        if !has_vis
            && crate::app::pde_view::has_data(r)
            && matches!(self.tab, RTab::Plots | RTab::Modes | RTab::Spectra | RTab::Table)
        {
            self.tab = RTab::PdeField;
        }
        // Auto-open rich visual/field/spectral tabs when no multi-sample time channels exist.
        if self.tab == RTab::Plots && r.sample_count() < 2 {
            if crate::app::pde_view::has_data(r) {
                self.tab = RTab::PdeField;
            } else if crate::app::cfd_view::has_data(r) {
                self.tab = RTab::Cfd;
            } else if !r.spectra.is_empty() {
                self.tab = RTab::Spectra;
            } else if has_animation(r) {
                self.tab = RTab::Animation;
            }
        }
        // views of the schematic data need it
        if (self.tab == RTab::Circuit && !crate::app::circuit_view::has_data(r))
            || (self.tab == RTab::Flow && !crate::app::flow::has_data(r))
            || (self.tab == RTab::Timing && !crate::app::timing_view::has_data(r))
            || (self.tab == RTab::Plc && !crate::app::plc_view::has_data(r))
            || (self.tab == RTab::Magnetics && !crate::app::mag_view::has_data(r))
            || (self.tab == RTab::Motor && !crate::app::motor_view::has_data(r))
            || (self.tab == RTab::Mechanics && !crate::app::mech_view::has_data(r))
            || (self.tab == RTab::Thermal && !crate::app::thermal_view::has_data(r))
            || (self.tab == RTab::Vehicle && !crate::app::vehicle_view::has_data(r))
            || (self.tab == RTab::Sensors && !crate::app::sensor_view::has_data(r))
        {
            self.tab = fallback_tab(results);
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
        self.plot_curve_cache.clear();
        self.plot_last_view.clear();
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
                RTab::Flow
                    | RTab::Magnetics
                    | RTab::Circuit
                    | RTab::Mechanics
                    | RTab::Thermal
                    | RTab::Cfd
                    | RTab::Nozzle
                    | RTab::PdeField
                    | RTab::Engine
                    | RTab::Motor
                    | RTab::Vehicle
                    | RTab::Chemistry
            )
        {
            self.tab = RTab::Spectra;
        }
        // Bode plots for amplitude / phase pairs of a frequency study
        self.spec_mode = if r.kind == StudyKind::Frequency && !freq_groups(r).is_empty() {
            SpecMode::Bode
        } else {
            SpecMode::Amplitude
        };
        if crate::app::curves::has_curves(results)
            && r.channels.is_empty()
            && !matches!(
                self.tab,
                RTab::Flow
                    | RTab::Circuit
                    | RTab::Thermal
                    | RTab::Nozzle
                    | RTab::PdeField
                    | RTab::Magnetics
                    | RTab::Mechanics
                    | RTab::Engine
                    | RTab::Motor
                    | RTab::Vehicle
                    | RTab::Cfd
            )
        {
            self.tab = RTab::Curves;
        }
        // chemistry studies and stirred reactors: the dedicated viewer first (unless a flow / CFD / circuit / 3D view applies)
        if crate::app::chem_view::has_data(results)
            && r.flow.is_none()
            && r.visuals.is_empty()
            && !crate::app::cfd_view::has_data(r)
            && !crate::app::circuit_view::has_data(r)
        {
            self.tab = RTab::Chemistry;
        }
        // RF / microwave / antenna results: prefer dedicated RF viewer over 3D/Plots unless primary mechanical motion exists
        let has_mech_motion = has_vis
            && has_animation(r)
            && r.kind == StudyKind::Transient
            && r.frame_count() > 2
            && r.channels.iter().any(|ch| {
                let n = ch.name.to_lowercase();
                n.contains("velocity") || n.contains("position") || n.contains("displacement") || n.contains("angle")
            });
        if crate::app::rf_view::has_data(r)
            && !matches!(r.kind, StudyKind::Modal | StudyKind::Buckling)
            && !has_mech_motion
        {
            self.tab = RTab::Rf;
        }
        // topology optimization studies: open straight to the Topology Morph inspector
        if let Some((ti, study)) = results.iter().enumerate().find_map(|(i, c)| c.topopt.as_ref().map(|t| (i, t))) {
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

    /// Cached dominant fundamental frequency of the first selected channel (avoids per-frame recompute).
    pub(super) fn cached_fundamental(&mut self, results: &[CaseResult]) -> Option<f64> {
        let (c, n) = self.selected.first()?.clone();
        let (r, k) = results
            .iter()
            .find_map(|r| r.channels.iter().position(|ch| ch.comp == c && ch.name == n).map(|k| (r, k)))?;
        let key = (c, n, r.store_key(), r.channel_len(k));
        if let Some((ref ck, val)) = self.fundamental_cache
            && *ck == key
        {
            return val;
        }
        let t = r.time_cow();
        let y = r.channel_cow(k);
        let val = viewkit::fundamental(&t, &y);
        self.fundamental_cache = Some((key, val));
        val
    }

    /// True when the Animation tab shows the harmonic response of a frequency-domain study.
    pub(super) fn harmonic_mode(&self, r: &CaseResult) -> bool {
        self.tab == RTab::Animation
            && r.kind == StudyKind::Frequency
            && !r.harmonics.is_empty()
            && !r.visuals.is_empty()
    }

    /// Collapsible Parts tree in the Animation sidebar allowing users to toggle visibility of

    /// Ordered tab list used for compact ribbon-tabs-only pill strip and `Alt+[` / `Alt+]` cycling.
    pub(super) const ALL_TABS: [RTab; 25] = [
        RTab::Animation,
        RTab::Modes,
        RTab::Plots,
        RTab::Spectra,
        RTab::Curves,
        RTab::Rf,
        RTab::Chemistry,
        RTab::Fields,
        RTab::Flow,
        RTab::Engine,
        RTab::Cfd,
        RTab::Nozzle,
        RTab::PdeField,
        RTab::Magnetics,
        RTab::Timing,
        RTab::Plc,
        RTab::Circuit,
        RTab::Motor,
        RTab::Mechanics,
        RTab::Thermal,
        RTab::Vehicle,
        RTab::Sensors,
        RTab::Audio,
        RTab::DesignSpace,
        RTab::Table,
    ];

    pub(super) fn tab_label(t: RTab) -> &'static str {
        match t {
            RTab::Plots => "Plots",
            RTab::Animation => "3D view",
            RTab::Modes => "Modes",
            RTab::Spectra => "Spectra",
            RTab::Curves => "Curves",
            RTab::Chemistry => "Chemistry",
            RTab::Fields => "Fields",
            RTab::Flow => "Flow",
            RTab::Engine => "Engine",
            RTab::Cfd => "CFD",
            RTab::Nozzle => "Nozzle",
            RTab::PdeField => "PDE field",
            RTab::Rf => "RF",
            RTab::Magnetics => "Magnetics",
            RTab::Timing => "Timing",
            RTab::Plc => "PLC",
            RTab::Circuit => "Circuit",
            RTab::Motor => "Motor",
            RTab::Mechanics => "Mechanics",
            RTab::Thermal => "Thermal",
            RTab::Vehicle => "Vehicle",
            RTab::Sensors => "Sensors",
            RTab::Audio => "Audio",
            RTab::Table => "Summary",
            RTab::Log => "Log",
            RTab::DesignSpace => "Design space",
        }
    }

    /// Maps a canonical physical timestamp `t` [s] to the nearest frame index via `partition_point`.
    pub(super) fn frame_for_time(times: &[f64], t: f64) -> usize {
        if times.is_empty() {
            return 0;
        }
        let i = times.partition_point(|&x| x < t);
        if i == 0 {
            0
        } else if i >= times.len() {
            times.len() - 1
        } else if (times[i] - t).abs() < (t - times[i - 1]).abs() {
            i
        } else {
            i - 1
        }
    }

    /// Syncs `self.frame` from canonical physical `self.play_time` only when `times` spans a
    /// positive physical interval; index-only timelines (`span <= 0`) keep `self.frame` clamped.
    pub(super) fn sync_frame_from_play_time(&mut self, times: &[f64]) {
        if times.len() > 1 && times[times.len() - 1] > times[0] {
            self.frame = Self::frame_for_time(times, self.play_time);
        } else if !times.is_empty() {
            self.frame = self.frame.min(times.len() - 1);
        }
    }

    pub(super) fn cursor_time(&self, results: &[CaseResult]) -> Option<f64> {
        if results.is_empty() {
            return None;
        }
        if self.play_time.is_finite() {
            return Some(self.play_time);
        }
        results.get(self.anim_case).and_then(|r| r.time_at(self.frame))
    }

    /// Cached single-sided amplitude spectrum via radix-2 Cooley-Tukey FFT (byte-budgeted LRU).
    pub(super) fn cached_fft(
        &mut self,
        ci: usize,
        ch_idx: usize,
        store_key: StoreKey,
        t: &[f64],
        y: &[f64],
    ) -> Vec<[f64; 2]> {
        let key = (ci, ch_idx, store_key, y.len());
        if let Some(hit) = self.fft_cache.get_touch(&key) {
            return hit.clone();
        }
        let spec = amplitude_spectrum(t, y);
        let bytes = spec.len() * std::mem::size_of::<[f64; 2]>() + 64;
        self.fft_cache.insert(key, spec.clone(), bytes);
        spec
    }

    /// Collects all unique channels and scalar metrics across enabled cases, sorted predictably.
    pub(super) fn contour_z_options(&self, results: &[CaseResult]) -> Vec<(ContourZ, String, bool)> {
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
                    && let Some(cs) = r.channel_summary(k)
                    && cs.finite_count > 0
                    && cs.min.abs().max(cs.max.abs()) > viewkit::NEAR_ZERO_TOL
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
    pub(super) fn ensure_contour_z(&mut self, z_opts: &[(ContourZ, String, bool)]) {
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
        self.contour.z_sel = z_opts.iter().find(|(_, _, nz)| *nz).or_else(|| z_opts.first()).map(|(z, _, _)| z.clone());
    }

    /// Temperature range of the multiphysics nodes over the whole run (computed once per run).
    pub(super) fn t_range(&self, r: &CaseResult) -> (f32, f32) {
        let key = (r.store_key(), r.frame_count());
        if let Some((k, v)) = self.t_range_cache.get()
            && k == key
        {
            return v;
        }
        let v = Self::t_range_of(r);
        self.t_range_cache.set(Some((key, v)));
        v
    }

    pub(super) fn t_range_of(r: &CaseResult) -> (f32, f32) {
        if r.frames.is_empty()
            && let Some(st) = r.store_stats()
        {
            return match st.temp_range {
                Some((lo, hi)) if lo.is_finite() && hi > lo => (lo, hi),
                Some((lo, _)) => (lo.min(0.0), lo.max(0.0) + 1.0),
                None => (0.0, 1.0),
            };
        }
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
            "rf" | "smith" | "sparams" => RTab::Rf,
            "magnetics" | "mag" => RTab::Magnetics,
            "timing" => RTab::Timing,
            "plc" | "logic" => RTab::Plc,
            "sensors" | "sensor" => RTab::Sensors,
            "table" | "summary" => RTab::Table,
            "log" => RTab::Log,
            "design_space" | "designspace" | "opt" => RTab::DesignSpace,
            _ => self.tab,
        };
    }
}

/// Evaluates a `gx × gy` scalar grid over `(x_range, y_range)` from `samples`.
/// Uses exact bilinear interpolation if `samples` forms a complete regular tensor-product grid,
/// otherwise falls back to normalized Shepard inverse-distance weighting (IDW, p = 2).
/// Returns `(grid, is_tensor_grid)` with `grid` stored row-major (`iy * gx + ix`, `iy = 0` at `y_min`).
pub(super) fn eval_contour_grid(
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
            let ix = ux
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| (s.x - **a).abs().total_cmp(&(s.x - **b).abs()))
                .map(|(i, _)| i);
            let iy = uy
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| (s.y - **a).abs().total_cmp(&(s.y - **b).abs()))
                .map(|(i, _)| i);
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
        let norm_pts: Vec<(f64, f64, f64)> =
            samples.iter().map(|s| ((s.x - x_range.0) / x_span, (s.y - y_range.0) / y_span, s.z)).collect();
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
pub(super) fn sample_bilinear_grid(grid: &[f64], gx: usize, gy: usize, u: f64, v: f64) -> f64 {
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
pub(super) fn build_marching_squares(
    grid: &[f64],
    gx: usize,
    gy: usize,
    z_range: (f64, f64),
    n_levels: usize,
) -> Vec<ContourLevel> {
    let (z_lo, z_hi) = z_range;
    let z_span = z_hi - z_lo;
    if gx < 2 || gy < 2 || n_levels == 0 || !z_span.is_finite() || z_span <= 1e-12 * z_hi.abs().max(z_lo.abs()).max(1.0)
    {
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
            .or_else(|| segs.get(segs.len() / 2).map(|(a, b)| [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])]));
        levels.push(ContourLevel { value: lv, t: frac as f32, segs, label_pos });
    }
    levels
}

/// Computes nicely spaced axis ticks inside `[lo, hi]` with approximately `target` intervals.
pub(super) fn contour_nice_ticks(lo: f64, hi: f64, target: usize) -> (Vec<f64>, f64) {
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
    "Position",
    "Angle",
    "Velocity",
    "Angular velocity",
    "Acceleration",
    "Force",
    "Torque",
    "Pressure",
    "Stress / strain",
    "Mass / density",
    "Time",
    "Voltage",
    "Current",
    "Charge",
    "Power",
    "Energy",
    "Temperature",
    "Heat flow",
    "Transport",
    "Flow rate",
    "Frequency",
    "Resistance / impedance",
    "Flux",
    "RF / S-parameters",
    "Acoustic",
    "Ratio / efficiency",
    "Solver convergence",
    "Other",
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
        "Pa" | "kPa" | "MPa" | "GPa" | "bar" | "mbar" | "psi" | "atm" => {
            return if has(&["stress", "strain", "von mises"]) { "Stress / strain" } else { "Pressure" };
        }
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
        "Ω" | "kΩ" | "MΩ" | "mΩ" | "Ohm" | "S" | "S/m" | "H" | "mH" | "µH" | "uH" | "nH" | "1/H" | "F" | "µF"
        | "uF" | "mF" | "nF" | "pF" | "K/W" => {
            return "Resistance / impedance";
        }
        "Wb" | "mWb" | "Wb/m" | "Wb/(2π)" | "T" | "mT" | "Vs" | "A/m" | "A·turns" => return "Flux",
        "dBi" | "dBsm" | "dB/m" | "dBΩ" | "dBm" => return "RF / S-parameters",
        "dB" | "dB(A)" => {
            return if crate::app::rf_view::is_rf_label(name, unit) { "RF / S-parameters" } else { "Acoustic" };
        }
        "%" | "-" | "" | "1" => {}
        _ => {}
    }
    if crate::app::rf_view::is_rf_label(name, unit) {
        return "RF / S-parameters";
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
    } else if has(&[
        "efficiency",
        "cop",
        "ratio",
        "fraction",
        "slip",
        "factor",
        "duty",
        "soc",
        "charge",
        "lambda",
        "mach",
        "humidity",
        "quality",
    ]) {
        "Ratio / efficiency"
    } else {
        "Other"
    }
}

/// Load factor of each path point of an arc-length (Riks) static run (channel "study / load factor",
/// one value per result frame); `None` for any other result.
pub fn arc_load_factor(r: &CaseResult) -> Option<std::borrow::Cow<'_, [f64]>> {
    if r.kind != StudyKind::Static {
        return None;
    }
    let k = r.channels.iter().position(|c| c.comp == "study" && c.name == "load factor")?;
    let vals = r.channel_cow(k);
    (vals.len() > 1).then_some(vals)
}

/// Caption of frame `k` of a static result: initial / equilibrium state, or the load factor and path
/// point of an arc-length run.
pub fn static_caption(r: &CaseResult, k: usize) -> String {
    match arc_load_factor(r).and_then(|l| l.get(k).copied()) {
        Some(l) => format!("λ = {} (path point {k})", viewkit::fmt2(l)),
        None if k == 0 => "initial state".into(),
        None => "static equilibrium".into(),
    }
}

/// True when the case has 3D geometry and frames to show / animate (the Animation tab): Chrono visuals,
/// CFD / rocket-nozzle domains, or 2D / axisymmetric / 3D magnetics overlays.
pub fn has_animation(r: &CaseResult) -> bool {
    (r.frame_count() > 0
        && (!r.visuals.is_empty() || crate::app::cfd3d::has_data(r) || crate::app::nozzle_view::has_data(r)))
        || omp::mag::viz::has_mag_3d_overlay(&r.mag, &r.mag_3d)
        || crate::app::fields3d::has_data(r)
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
        RTab::Modes => any(&|r| !r.modes.is_empty()),
        RTab::Spectra => any(&|r| !r.spectra.is_empty()),
        RTab::Curves => crate::app::curves::has_curves(results),
        RTab::Rf => any(&crate::app::rf_view::has_data),
        RTab::Chemistry => crate::app::chem_view::has_data(results),
        RTab::Fields => any(&|r| !r.fields.is_empty()),
        RTab::Flow => any(&crate::app::flow::has_data),
        RTab::Engine => any(&crate::app::engine_view::has_data),
        RTab::Cfd => any(&crate::app::cfd_view::has_data),
        RTab::Nozzle => any(&crate::app::nozzle_view::has_data),
        RTab::PdeField => any(&crate::app::pde_view::has_data),
        RTab::Magnetics => any(&crate::app::mag_view::has_data),
        RTab::Timing => any(&crate::app::timing_view::has_data),
        RTab::Plc => any(&crate::app::plc_view::has_data),
        RTab::Circuit => any(&crate::app::circuit_view::has_data),
        RTab::Motor => any(&crate::app::motor_view::has_data),
        RTab::Mechanics => any(&crate::app::mech_view::has_data),
        RTab::Thermal => any(&crate::app::thermal_view::has_data),
        RTab::Vehicle => any(&crate::app::vehicle_view::has_data),
        RTab::Sensors => any(&crate::app::sensor_view::has_data),
        RTab::Audio => any(&crate::app::audio::has_audio),
    }
}

/// Tab to show when the current one is not available: Plots, or for results without channels the
/// first tab with data.
pub(super) fn fallback_tab(results: &[CaseResult]) -> RTab {
    fallback_tab_full(results, false)
}

pub(super) fn fallback_tab_full(results: &[CaseResult], has_opt_mc: bool) -> RTab {
    if results.is_empty() && has_opt_mc {
        return RTab::DesignSpace;
    }
    if results.iter().any(|r| !r.channels.is_empty()) {
        return RTab::Plots;
    }
    [
        RTab::Chemistry,
        RTab::Cfd,
        RTab::Nozzle,
        RTab::PdeField,
        RTab::Animation,
        RTab::Modes,
        RTab::Engine,
        RTab::Vehicle,
        RTab::Circuit,
        RTab::Motor,
        RTab::Mechanics,
        RTab::Thermal,
        RTab::Rf,
        RTab::Spectra,
        RTab::Curves,
        RTab::Magnetics,
        RTab::Timing,
        RTab::Plc,
        RTab::Fields,
        RTab::Flow,
        RTab::Sensors,
        RTab::Audio,
        RTab::Table,
        RTab::DesignSpace,
    ]
    .into_iter()
    .find(|t| tab_available_full(*t, results, has_opt_mc))
    .unwrap_or(RTab::Table)
}

/// Whether a channel with this range is zero throughout (numerical noise included).
pub(super) fn is_near_zero_range(min: f64, max: f64) -> bool {
    min.abs().max(max.abs()) <= crate::app::viewkit::NEAR_ZERO_TOL
}

/// Order of preference of a unit for the default plots: state quantities of a model, then others,
/// then power and energy.
fn unit_rank(unit: &str) -> u8 {
    match unit {
        "m" | "m/s" | "rad" | "rad/s" | "rpm" | "N" | "N·m" | "V" | "A" | "K" | "°C" | "degC" | "Pa" | "bar"
        | "kg/s" => 0,
        "W" | "kW" | "J" | "kJ" => 2,
        _ => 1,
    }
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
pub(super) fn r_fields(r: &CaseResult) -> Vec<(Field, String)> {
    let mut v = vec![];
    let thermal_mp: Vec<usize> = r
        .visuals
        .iter()
        .filter_map(|vis| match vis {
            omp::assemble::Visual::Mesh { src: omp::assemble::NodeSrc::Mp(m), scalar: false, .. } => Some(*m),
            _ => None,
        })
        .collect();
    if r.frames.is_empty()
        && let Some(st) = r.store_stats()
    {
        if r.frame_at(0)
            .is_some_and(|f| !f.nodes.is_empty() || !f.mp.is_empty() || f.particles.iter().any(|p| !p.is_empty()))
        {
            v.push((Field::Displacement, "displacement |u|".to_string()));
        }
        if st.has_stress && st.stress_range.is_some_and(|(lo, hi)| lo != 0.0 || hi != 0.0) {
            v.push((Field::Stress, "von Mises stress".to_string()));
        }
        if !thermal_mp.is_empty() && st.temp_range.is_some_and(|(lo, hi)| lo.is_finite() && (hi - lo) > 1e-5) {
            v.push((Field::Temperature, "temperature".to_string()));
        }
        if st.field_range.is_some()
            || r.visuals.iter().any(|vis| {
                matches!(vis, omp::assemble::Visual::Mesh { src: omp::assemble::NodeSrc::Mp(_), scalar: true, .. })
            })
        {
            v.push((
                Field::Scalar,
                if r.field_name.is_empty() { "scalar field".to_string() } else { r.field_name.clone() },
            ));
        }
        if st.plastic_range.is_some_and(|(_, hi)| hi > 0.0) {
            v.push((Field::Plastic, "equivalent plastic strain".to_string()));
        }
        if st.efield_range.is_some() {
            v.push((Field::EField, "electric field |E|".to_string()));
        }
        if omp::mag::viz::has_mag3d_frames(&r.mag_3d) {
            v.push((Field::MagB, "|B| (3D magnetics)".to_string()));
        }
        return v;
    }
    if r.frames.iter().any(|f| !f.nodes.is_empty() || !f.mp.is_empty() || f.particles.iter().any(|p| !p.is_empty())) {
        v.push((Field::Displacement, "displacement |u|".to_string()));
    }
    if r.frames.iter().any(|f| f.stress.iter().any(|s| s.iter().any(|x| *x != 0.0))) {
        v.push((Field::Stress, "von Mises stress".to_string()));
    }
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
        || r.visuals.iter().any(|vis| {
            matches!(vis, omp::assemble::Visual::Mesh { src: omp::assemble::NodeSrc::Mp(_), scalar: true, .. })
        })
    {
        v.push((
            Field::Scalar,
            if r.field_name.is_empty() { "scalar field".to_string() } else { r.field_name.clone() },
        ));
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
pub(super) fn spec_base(name: &str) -> Option<(String, u8)> {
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

#[cfg(test)]
mod default_plot_tests {
    #[test]
    fn defaults_are_state_quantities_listed_once() {
        let v = [
            (0, "Vin", "voltage", "V"),
            (1, "M", "speed", "rad/s"),
            (2, "M", "speed (rpm)", "rpm"),
            (3, "D1", "junction temperature", "°C"),
        ];
        let picked = super::pick_defaults(&v, &[]);
        assert_eq!(picked.len(), 2);
        assert_eq!(picked[1], ("M".to_string(), "speed".to_string()));
    }

    use super::{is_near_zero_range, unit_rank};

    #[test]
    fn states_rank_before_power_and_zero_channels_are_skipped() {
        assert!(unit_rank("V") < unit_rank("-"));
        assert!(unit_rank("-") < unit_rank("W"));
        assert!(is_near_zero_range(-3e-10, 3e-10));
        assert!(!is_near_zero_range(0.0, 1e-3));
    }
}

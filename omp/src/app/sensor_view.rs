//! Sensors results viewer (`RTab::Sensors`) and 3D Animation sensor overlays.
//!
//! Displays raw captures stored in `CaseResult::sensor_raw` when `store_raw = true` is enabled on
//! `sens_camera` or `sens_lidar` components:
//! * **Camera RGBA8 (`SensorRawData::CameraRgba`)**: aspect-preserving RGB viewer with cached GPU
//!   texture, pixel hover readout, brightness statistics, frame scrubber, and PNG export.
//! * **Camera Depth (`SensorRawData::CameraDepth`)**: false-color metric depth map (viridis by
//!   default), colorbar legend (`m`), min/median/max statistics, pixel depth hover
//!   readout, and PNG export.
//! * **LiDAR XYZI (`SensorRawData::Lidar`)**: interactive 3D orbit / Top XY / Side XZ point-cloud
//!   canvas with ground grid, tri-axis orientation indicator, point-size control, and coloring by
//!   height `Z`, range, or intensity.
//! * **Animation Viewer integration**: 3D LiDAR point-cloud overlay (`DrawOpts::dots`, `bounds`,
//!   `legend`) and translucent bottom-right camera Picture-in-Picture (PiP) thumbnail synced to the
//!   current animation timestamp `t_now`.

use super::icons;
use super::viewer_layout;
use super::waterfall::{self, WaterfallStyle};
use super::theme;
use super::viewkit::{self, ColorScaleCfg, Hover, LiveNumFormat, PlaybackState, Severity, Trace, UnitSel, fmt_unit, fmt2};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2,
};
use egui_plot::LineStyle;
use omp::run::{CaseResult, Snapshot};
use omp::sensors::{
    CameraDepthFrame, CameraRgbaFrame, LidarPointCloud, RadarScanFrame, SensorRawCapture, SensorRawData,
    VisionOverlayFrame,
};
use wbm::render::Colormap;
use omp_core::math::{qmul as q_mul, v3_add as v_add};

/// Colorbar legend tuple `(label, min, max)`, matching `super::view3d::DrawOpts::legend`.
pub type Legend = (String, f32, f32);

/// Maximum LiDAR points pushed into `View3D::DrawOpts::dots` per animation frame.
const ANIM_LIDAR_MAX_PTS: usize = 25_000;
/// Maximum LiDAR points painted per frame in the 2D/3D egui canvas to keep interaction smooth.
const CANVAS_LIDAR_MAX_PTS: usize = 45_000;
/// Pixel fill for non-finite / invalid depth samples (`[R, G, B]`).
const INVALID_DEPTH_RGB: [u8; 3] = [30, 34, 42];

/// True when `r` contains raw sensor captures OR channels from sensor/probe components.
pub fn has_data(r: &CaseResult) -> bool {
    if !r.sensor_raw.is_empty() {
        return true;
    }
    r.channels.iter().any(|ch| is_sensor_or_probe_channel(&ch.comp, &ch.name))
}

fn is_sensor_or_probe_channel(comp: &str, name: &str) -> bool {
    let lc = comp.to_ascii_lowercase();
    let ln = name.to_ascii_lowercase();
    lc.starts_with("sens_")
        || lc.starts_with("sensor_")
        || lc.contains("imu")
        || lc.contains("gps")
        || lc.contains("sens")
        || lc.contains("lidar")
        || lc.contains("radar")
        || lc.contains("camera")
        || lc.contains("vision")
        || lc.contains("probe")
        || lc.contains("voltmeter")
        || lc.contains("ammeter")
        || lc.contains("mic")
        || lc.contains("thermocouple")
        || lc.contains("tach")
        || lc.contains("encoder")
        || lc.contains("gauge")
        || lc.contains("torque_cell")
        || lc.contains("load_cell")
        || ln.contains("accelerometer")
        || ln.contains("gyroscope")
        || ln.contains("acceleration x")
        || ln.contains("acceleration y")
        || ln.contains("acceleration z")
        || ln.contains("angular velocity x")
        || ln.contains("angular velocity y")
        || ln.contains("angular velocity z")
        || ln.contains("measured_length")
        || ln.contains("measured_width")
        || ln.contains("blob_count")
        || ln.contains("gap_count")
        || ln.contains("area_mm2")
        || ln.contains("point_count")
        || ln.contains("mean_range")
        || ln.contains("min_range")
        || ln.contains("mean range")
        || ln.contains("nearest range")
        || ln.contains("farthest range")
        || ln.contains("mean depth")
        || ln.contains("nearest depth")
        || ln.contains("farthest depth")
        || ln.contains("valid pixel fraction")
        || ln.contains("mean intensity")
        || ln.contains("mean relative speed")
        || ln.contains("mean amplitude")
        || ln.contains("illuminance")
        || ln.contains("mean_luma")
        || ln.contains("darkest luminance")
        || ln.contains("brightest luminance")
        || ln.contains("n_contacts")
        || matches!(
            ln.as_str(),
            "ax" | "ay"
                | "az"
                | "wx"
                | "wy"
                | "wz"
                | "lat"
                | "lon"
                | "alt"
                | "latitude"
                | "longitude"
                | "altitude"
                | "east"
                | "north"
                | "up"
                | "fn"
                | "ft"
                | "fx"
                | "fy"
                | "fz"
                | "tx"
                | "ty"
                | "tz"
                | "returns"
                | "detections"
                | "tach"
                | "measured torque"
                | "shaft torque"
        )
}

/// Projection mode for the dedicated LiDAR point-cloud canvas.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum LidarViewMode {
    #[default]
    Orbit3D,
    TopXY,
    SideXZ,
}

impl LidarViewMode {
    pub fn label(self) -> &'static str {
        match self {
            LidarViewMode::Orbit3D => "Orbit 3D",
            LidarViewMode::TopXY => "Top XY",
            LidarViewMode::SideXZ => "Side XZ",
        }
    }
}

/// Scalar attribute used to color LiDAR returns.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum LidarColorMode {
    #[default]
    HeightZ,
    Range,
    Intensity,
}

impl LidarColorMode {
    pub fn label(self) -> &'static str {
        match self {
            LidarColorMode::HeightZ => "Height Z",
            LidarColorMode::Range => "Range",
            LidarColorMode::Intensity => "Intensity",
        }
    }

    fn legend_label(self, prefix: &str) -> String {
        match self {
            LidarColorMode::HeightZ => format!("{prefix}height Z [m]"),
            LidarColorMode::Range => format!("{prefix}range [m]"),
            LidarColorMode::Intensity => format!("{prefix}intensity [-]"),
        }
    }

    #[inline]
    fn eval(self, p: &[f32; 4]) -> f32 {
        match self {
            LidarColorMode::HeightZ => p[2],
            LidarColorMode::Range => (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt(),
            LidarColorMode::Intensity => p[3],
        }
    }
}

/// Telemetry strip display mode inside `SensorView`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
pub enum TelemetryMode {
    #[default]
    Time,
    Fft,
    Spectrogram,
}

/// Geometry, badges, and legend contributed by sensors/captures to `View3D::DrawOpts`.
#[derive(Default)]
pub struct SensorAnimOverlay {
    /// Colored 3D points `(world xyz, color, diameter px)` for `DrawOpts::dots`.
    pub dots: Vec<([f64; 3], Color32, f32)>,
    /// 3D wireframe lines (camera frustums, radar scan rays, IMU RGB triads) for `DrawOpts::lines3d`.
    pub lines3d: Vec<([f64; 3], [f64; 3], Color32)>,
    /// 3D trajectory ribbons (GPS path, sensor tracks) for `DrawOpts::polylines`.
    pub polylines: Vec<(Vec<[f64; 3]>, Color32, f32)>,
    /// Toggleable live 3D sensor readout callout badges for `DrawOpts::tags`.
    pub tags: Vec<(Option<u32>, String, Color32)>,
    /// Bounding box `(min, max)` of active sensor points for `DrawOpts::bounds`.
    pub bounds: Option<([f64; 3], [f64; 3])>,
    /// Colormap legend `(label, min, max)` for `DrawOpts::legend` / `DrawOpts::legends`.
    pub legend: Option<Legend>,
}

/// Texture cache key: `(case_idx, sensor_idx, frame_idx, kind, raw_slice_ptr)`.
/// `kind`: `0 = CameraRgba`, `1 = CameraDepth`.
type TexKey = (usize, usize, usize, u8, usize);
/// Per-frame stats cache key: `(case_idx, sensor_idx, frame_idx, raw_slice_ptr)`.
type StatsKey = (usize, usize, usize, usize);

#[derive(Clone, Copy)]
struct RgbaStats {
    mean_r: f64,
    mean_g: f64,
    mean_b: f64,
    mean_luma: f64,
    min_luma: f64,
    max_luma: f64,
}

#[derive(Clone, Copy)]
struct DepthStats {
    min: f32,
    median: f32,
    max: f32,
    valid: usize,
    total: usize,
}

#[derive(Clone, Copy)]
struct LidarStats {
    count: usize,
    min_xyz: [f32; 3],
    max_xyz: [f32; 3],
    min_range: f32,
    max_range: f32,
    min_intensity: f32,
    max_intensity: f32,
    center: [f32; 3],
    radius: f32,
}

/// Corner placement for the Animation Viewer camera PiP thumbnail.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum PipCorner {
    #[default]
    BottomRight,
    BottomLeft,
    TopRight,
    TopLeft,
}

impl PipCorner {
    pub fn label(self) -> &'static str {
        match self {
            PipCorner::BottomRight => "Bottom-right",
            PipCorner::BottomLeft => "Bottom-left",
            PipCorner::TopRight => "Top-right",
            PipCorner::TopLeft => "Top-left",
        }
    }
}

/// Interactive viewer for `CaseResult::sensor_raw` plus Animation Viewer 3D/PiP helpers.
pub struct SensorView {
    /// Index of the selected capture in `CaseResult::sensor_raw`.
    pub sensor_idx: usize,
    /// Active frame/scan index inside the selected capture.
    pub frame_idx: usize,
    /// When enabled and an animation timestamp is available, follow the nearest frame in time.
    pub sync_to_anim: bool,
    /// Playback state for the dedicated Sensors tab scrubber.
    playing: bool,
    looping: bool,
    play_speed: f32,
    play_accum: f32,
    /// Physical-seconds playhead accumulator for bidirectional sync with `ResultsView::play_time`.
    play_time: f64,
    dirty_time: Option<f64>,
    /// Telemetry chart mode (`Time`, `FFT Spectrum`, `Spectrogram`).
    pub telemetry_mode: TelemetryMode,
    /// Render Telemetry Spectrogram as a 3D stacked-ridge waterfall instead of a 2D heatmap.
    pub spectrogram_3d: bool,
    /// Show toggleable live 3D sensor readout callout badges in Animation.
    pub show_3d_tags: bool,
    /// Draw camera viewing frustums, radar beams, IMU triads & GPS trajectories in 3D Animation.
    pub show_3d_gizmos: bool,
    /// Projection mode of the dedicated LiDAR scatter canvas.
    pub lidar_mode: LidarViewMode,
    /// Color channel for the dedicated LiDAR scatter canvas.
    pub lidar_color: LidarColorMode,
    /// Point diameter [px] in the dedicated LiDAR canvas.
    pub lidar_point_size: f32,
    /// Maximum point budget drawn per frame in the dedicated LiDAR canvas.
    lidar_budget: usize,
    /// Color-scale configuration for depth and LiDAR maps.
    depth_scale: ColorScaleCfg,
    lidar_scale: ColorScaleCfg,
    /// Orbit yaw [rad] about +Z for the LiDAR 3D view.
    pub yaw: f32,
    /// Orbit elevation pitch [rad] for the LiDAR 3D view.
    pub pitch: f32,
    /// Zoom factor for the LiDAR canvas (`1.0` = auto-fit).
    pub zoom: f32,
    /// Screen-space pan offset [px] for the LiDAR canvas.
    pan: Vec2,
    /// Camera RGBA/Depth interactive zoom (`1.0` = fit) and pan offset [px].
    img_zoom: f32,
    img_pan: Vec2,
    /// When both Camera RGBA and Camera Depth captures exist, prefer Depth inside the Camera card.
    cam_prefer_depth: bool,
    /// Show the nearest-in-time LiDAR point cloud inside the 3D Animation viewer.
    pub show_lidar_in_3d: bool,
    /// Show a Picture-in-Picture camera preview inside the 3D Animation viewer.
    pub show_camera_pip: bool,
    /// Corner and scale factor of the Animation PiP overlay.
    pip_corner: PipCorner,
    pip_scale: f32,
    /// Color channel used for the 3D Animation LiDAR overlay.
    pub anim_lidar_color: LidarColorMode,
    /// Dot diameter [px] used for the 3D Animation LiDAR overlay.
    pub anim_lidar_dot_size: f32,
    /// Optional explicit camera index in `CaseResult::sensor_raw` for the Animation PiP overlay.
    pub pip_sensor_idx: Option<usize>,
    /// Cached texture for the main Sensors tab viewer.
    tex: Option<(TexKey, egui::TextureHandle)>,
    /// Last depth texture color-scale config so changing colormap/range invalidates texture cache.
    tex_depth_cfg: Option<ColorScaleCfg>,
    /// Cached texture for the Animation Viewer camera PiP overlay.
    pip_tex: Option<(TexKey, egui::TextureHandle)>,
    /// Cached per-frame summary statistics (recomputed only when frame key changes).
    rgba_stats: Option<(StatsKey, RgbaStats)>,
    depth_stats: Option<(StatsKey, DepthStats)>,
    lidar_stats: Option<(StatsKey, LidarStats)>,
    /// Last animation timestamp observed from `sync_anim_time` / `anim_overlay` / `draw_camera_pip`.
    last_anim_time: Option<f64>,
    /// Export feedback banner: `(ok, message)`.
    status_msg: Option<(bool, String)>,
}

impl Default for SensorView {
    fn default() -> Self {
        Self {
            sensor_idx: 0,
            frame_idx: 0,
            sync_to_anim: true,
            playing: false,
            looping: true,
            play_speed: 1.0,
            play_accum: 0.0,
            play_time: 0.0,
            dirty_time: None,
            telemetry_mode: TelemetryMode::Time,
            spectrogram_3d: false,
            show_3d_tags: true,
            show_3d_gizmos: true,
            lidar_mode: LidarViewMode::Orbit3D,
            lidar_color: LidarColorMode::HeightZ,
            lidar_point_size: 2.8,
            lidar_budget: CANVAS_LIDAR_MAX_PTS,
            depth_scale: ColorScaleCfg { cmap: Colormap::Viridis, auto_cmap: true, ..ColorScaleCfg::default() },
            lidar_scale: ColorScaleCfg { cmap: Colormap::Viridis, auto_cmap: true, ..ColorScaleCfg::default() },
            yaw: -0.85,
            pitch: 0.42,
            zoom: 1.0,
            pan: Vec2::ZERO,
            img_zoom: 1.0,
            img_pan: Vec2::ZERO,
            cam_prefer_depth: false,
            show_lidar_in_3d: true,
            show_camera_pip: true,
            pip_corner: PipCorner::BottomRight,
            pip_scale: 1.0,
            anim_lidar_color: LidarColorMode::HeightZ,
            anim_lidar_dot_size: 3.0,
            pip_sensor_idx: None,
            tex: None,
            tex_depth_cfg: None,
            pip_tex: None,
            rgba_stats: None,
            depth_stats: None,
            lidar_stats: None,
            last_anim_time: None,
            status_msg: None,
        }
    }
}

impl SensorView {
    /// Clears cached textures, statistics, and transient state (call when results or case change).
    pub fn reset(&mut self) {
        self.sensor_idx = 0;
        self.frame_idx = 0;
        self.playing = false;
        self.play_accum = 0.0;
        self.pip_sensor_idx = None;
        self.tex = None;
        self.tex_depth_cfg = None;
        self.pip_tex = None;
        self.rgba_stats = None;
        self.depth_stats = None;
        self.lidar_stats = None;
        self.last_anim_time = None;
        self.dirty_time = None;
        self.play_time = 0.0;
        self.status_msg = None;
        self.reset_lidar_cam();
        self.reset_img_cam();
    }

    /// Resets the LiDAR canvas orbit, zoom, and pan back to auto-fit defaults.
    pub fn reset_lidar_cam(&mut self) {
        self.yaw = -0.85;
        self.pitch = 0.42;
        self.zoom = 1.0;
        self.pan = Vec2::ZERO;
    }

    /// Resets the Camera RGBA/Depth pan and zoom back to fit.
    fn reset_img_cam(&mut self) {
        self.img_zoom = 1.0;
        self.img_pan = Vec2::ZERO;
    }

    /// Fits the camera image and the LiDAR canvas again (selection and settings stay).
    pub fn reset_views(&mut self) {
        self.reset_lidar_cam();
        self.reset_img_cam();
    }

    /// Updates the reference animation time used when `sync_to_anim` is enabled.
    pub fn sync_anim_time(&mut self, t: f64) {
        if t.is_finite() {
            self.last_anim_time = Some(t);
            if !self.playing {
                self.play_time = t;
            }
        }
    }

    /// Returns a newly scrubbed/played physical timestamp [s] to sync back to `ResultsView::play_time`.
    pub fn take_time_update(&mut self) -> Option<f64> {
        self.dirty_time.take()
    }

    /// Selects a raw sensor capture matching `comp_name` (used when clicking a 3D sensor marker).
    pub fn select_by_comp(&mut self, r: &CaseResult, comp_name: &str) -> bool {
        if let Some(i) = r.sensor_raw.iter().position(|c| c.comp == comp_name) {
            self.sensor_idx = i;
            self.frame_idx = 0;
            self.reset_img_cam();
            return true;
        }
        false
    }

    /// Left-sidebar sensor selector rendered inside `ResultsView::tree` when `RTab::Sensors` is open.
    pub fn tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        viewkit::section_header(ui, "Raw sensors", None);
        if r.sensor_raw.is_empty() {
            ui.label(
                RichText::new("No raw sensor buffers stored. Enable 'Store raw frames' / 'Store raw point clouds' on a camera or LiDAR.")
                    .small()
                    .weak(),
            );
            return;
        }
        let dark = ui.visuals().dark_mode;
        let order = sorted_capture_indices(r);
        if self.sensor_idx >= r.sensor_raw.len() {
            self.sensor_idx = order[0];
            self.frame_idx = 0;
        }
        for idx in order {
            let cap = &r.sensor_raw[idx];
            let selected = self.sensor_idx == idx;
            let (badge, badge_col) = capture_badge(&cap.data, dark);
            let unit = match cap.data {
                SensorRawData::Lidar(_) | SensorRawData::Radar(_) => "scans",
                SensorRawData::CameraRgba(_) | SensorRawData::CameraDepth(_) => "frames",
            };
            ui.horizontal_wrapped(|ui| {
                if ui.selectable_label(selected, &cap.comp).clicked() && !selected {
                    self.sensor_idx = idx;
                    self.frame_idx = 0;
                    self.playing = false;
                    self.status_msg = None;
                    self.reset_img_cam();
                    match &cap.data {
                        SensorRawData::CameraDepth(_) => self.cam_prefer_depth = true,
                        SensorRawData::CameraRgba(_) => self.cam_prefer_depth = false,
                        SensorRawData::Lidar(_) | SensorRawData::Radar(_) => {}
                    }
                }
                ui.label(RichText::new(badge).small().color(badge_col));
                ui.label(RichText::new(format!("({} {unit})", cap.len())).small().weak());
            });
        }
        ui.separator();
        if ui
            .checkbox(&mut self.sync_to_anim, "Sync frame to animation")
            .on_hover_text("Automatically track the frame closest in time to the Animation tab")
            .changed()
            && self.sync_to_anim
        {
            self.playing = false;
        }
        ui.add_space(4.0);
        ui.label(
            RichText::new("Use the canvas toolbar and Display… popover for view mode, colormap, range clamp, point size, and export.")
                .small()
                .weak(),
        );
    }

    /// Renders the dedicated Sensors dashboard for `results[case_idx]`.
    pub fn show(&mut self, ui: &mut egui::Ui, results: &[CaseResult], case_idx: usize) {
        let Some(r) = results.get(case_idx) else {
            viewkit::empty_state(
                ui,
                icons::ui::EYE,
                "No result case selected",
                "Select a completed simulation case to inspect sensors and probes.",
            );
            return;
        };
        if !has_data(r) {
            viewkit::empty_state(
                ui,
                icons::ui::EYE,
                "No sensor or probe data",
                "Add IMU, GPS, contact, camera, LiDAR, radar, or probe components before running to inspect live instrument readouts here.",
            );
            return;
        }

        let dark = ui.visuals().dark_mode;
        let order = sorted_capture_indices(r);
        let has_raw = !r.sensor_raw.is_empty();
        if has_raw && self.sensor_idx >= r.sensor_raw.len() {
            self.sensor_idx = order[0];
            self.frame_idx = 0;
        }

        // Physical timeline derived from active raw capture or CaseResult::time
        let mut t_now = 0.0;
        let mut n_frames = r.sample_count();
        if has_raw {
            let cap = &r.sensor_raw[self.sensor_idx];
            if !cap.is_empty() {
                n_frames = cap.len();
                if self.sync_to_anim
                    && !self.playing
                    && let Some(t_anim) = self.last_anim_time
                    && let Some(near) = nearest_capture_frame(cap, t_anim)
                {
                    self.frame_idx = near;
                }
                self.frame_idx = self.frame_idx.min(n_frames - 1);
                let (tc, t_total) = capture_time_bounds(cap, self.frame_idx);
                self.bottom_transport_raw(ui, cap, n_frames, t_cur_fallback(tc), t_total);
                let (tn, _) = capture_time_bounds(cap, self.frame_idx.min(n_frames - 1));
                t_now = tn;
            }
        } else if n_frames > 0 {
            if self.sync_to_anim
                && !self.playing
                && let Some(t_anim) = self.last_anim_time
            {
                let times = r.time_cow();
                self.frame_idx = nearest_by_time(&times, t_anim, |&x| x).unwrap_or(0);
            }
            self.frame_idx = self.frame_idx.min(n_frames - 1);
            if n_frames > 1 {
                let times = r.time_cow();
                self.bottom_transport_times(ui, &times);
                t_now = times.get(self.frame_idx.min(n_frames - 1)).copied().unwrap_or(0.0);
            } else {
                t_now = r.time_at(0).unwrap_or(0.0);
            }
        }

        let fi_primary = self.frame_idx;
        let raw_ptr = if has_raw { r.sensor_raw.as_ptr() as usize } else { 0 };
        let lidar_indices: Vec<usize> = order
            .iter()
            .copied()
            .filter(|&i| matches!(&r.sensor_raw[i].data, SensorRawData::Lidar(s) if !s.is_empty()))
            .collect();
        let cam_indices: Vec<usize> = order
            .iter()
            .copied()
            .filter(|&i| {
                matches!(&r.sensor_raw[i].data, SensorRawData::CameraRgba(v) if !v.is_empty())
                    || matches!(&r.sensor_raw[i].data, SensorRawData::CameraDepth(v) if !v.is_empty())
            })
            .collect();
        let radar_indices: Vec<usize> = order
            .iter()
            .copied()
            .filter(|&i| matches!(&r.sensor_raw[i].data, SensorRawData::Radar(s) if !s.is_empty()))
            .collect();
        let groups = collect_sensor_trace_groups(r, dark);
        let has_telemetry = !groups.is_empty();

        let ctx_vl = ui.ctx().clone();
        let vis_inst = viewer_layout::is_visible(&ctx_vl, "sensors", "instruments", true);
        let vis_cam = viewer_layout::is_visible(&ctx_vl, "sensors", "cameras", true);
        let vis_lidar = viewer_layout::is_visible(&ctx_vl, "sensors", "lidar", true);
        let vis_tel = viewer_layout::is_visible(&ctx_vl, "sensors", "telemetry", true);
        let page_h = ui.available_height();
        let base_card_h = (page_h * 0.56).clamp(240.0, 440.0);
        let card_h = viewer_layout::scaled_height(&ctx_vl, "sensors", "media", base_card_h, 160.0, 820.0);
        egui::Frame::new()
            .fill(theme::page_fill(dark))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                let outer_w = ui.available_width().max(260.0);
                egui::ScrollArea::vertical()
                    .id_salt("sensor_dash_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let avail_w = ui.available_width().min(outer_w).max(260.0);
                        ui.set_max_width(avail_w);
                        self.draw_status_banner(ui);

                        let gap = 10.0;

                    // 1. Live instrument readout cards (IMU, GPS 2D ENU map, Contact wrench, V/I RMS, Thermal/Mic)
                    if vis_inst {
                        draw_instrument_cards(ui, r, t_now, avail_w, dark);
                    }

                    // 2. Multi-card raw camera grid (all active cameras side-by-side)
                    if vis_cam && !cam_indices.is_empty() {
                        let cols = viewer_layout::grid_columns(&ctx_vl, "sensors", cam_indices.len(), avail_w, 860.0);
                        let cw = ((avail_w - gap * (cols as f32 - 1.0)) / cols as f32).max(260.0);
                        for row in cam_indices.chunks(cols) {
                            ui.horizontal_top(|ui| {
                                ui.spacing_mut().item_spacing.x = gap;
                                for &cidx in row {
                                    let ccap = &r.sensor_raw[cidx];
                                    let (sub, cfi) = match &ccap.data {
                                        SensorRawData::CameraRgba(frames) => {
                                            let fi = if has_raw && cidx == self.sensor_idx {
                                                fi_primary.min(frames.len() - 1)
                                            } else {
                                                nearest_rgba_frame(frames, t_now).unwrap_or(0)
                                            };
                                            let fr = &frames[fi];
                                            let tf_cam = viewkit::TimeFormat::for_span(
                                                frames.first().map_or(0.0, |x| x.t),
                                                frames.last().map_or(0.0, |x| x.t),
                                                frames.len(),
                                            );
                                            let exp = if !ccap.exposure_label.is_empty() {
                                                format!(" · {}", ccap.exposure_label)
                                            } else {
                                                String::new()
                                            };
                                            (
                                                format!(
                                                    "{} × {} · t = {}{exp}",
                                                    fr.width,
                                                    fr.height,
                                                    tf_cam.fmt_with_unit(fr.t)
                                                ),
                                                fi,
                                            )
                                        }
                                        SensorRawData::CameraDepth(frames) => {
                                            let fi = if has_raw && cidx == self.sensor_idx {
                                                fi_primary.min(frames.len() - 1)
                                            } else {
                                                nearest_depth_frame(frames, t_now).unwrap_or(0)
                                            };
                                            let fr = &frames[fi];
                                            let tf_cam = viewkit::TimeFormat::for_span(
                                                frames.first().map_or(0.0, |x| x.t),
                                                frames.last().map_or(0.0, |x| x.t),
                                                frames.len(),
                                            );
                                            (
                                                format!(
                                                    "{} × {} depth · t = {}",
                                                    fr.width,
                                                    fr.height,
                                                    tf_cam.fmt_with_unit(fr.t)
                                                ),
                                                fi,
                                            )
                                        }
                                        SensorRawData::Lidar(_) | SensorRawData::Radar(_) => continue,
                                    };
                                    let title = format!("Camera · {}", ccap.comp);
                                    ui.allocate_ui(Vec2::new(cw, 0.0), |ui| {
                                        viewkit::viz_card(
                                            ui,
                                            &title,
                                            Some(&sub),
                                            |ui| {
                                                let (badge, badge_col) = capture_badge(&ccap.data, dark);
                                                ui.label(RichText::new(badge).small().color(badge_col));
                                            },
                                            |ui| {
                                                let canvas_h = (card_h - 68.0).max(180.0);
                                                match &ccap.data {
                                                    SensorRawData::CameraRgba(frames) => {
                                                        let ov = nearest_vision_overlay(&ccap.vision_overlays, frames[cfi].t);
                                                        self.show_camera_rgba(
                                                            ui,
                                                            case_idx,
                                                            cidx,
                                                            raw_ptr,
                                                            &ccap.comp,
                                                            frames,
                                                            cfi,
                                                            ov,
                                                            canvas_h,
                                                        );
                                                    }
                                                    SensorRawData::CameraDepth(frames) => {
                                                        self.show_camera_depth(
                                                            ui, case_idx, cidx, raw_ptr, &ccap.comp, frames, cfi,
                                                            canvas_h,
                                                        );
                                                    }
                                                    SensorRawData::Lidar(_) | SensorRawData::Radar(_) => {}
                                                }
                                            },
                                        );
                                    });
                                }
                            });
                            ui.add_space(gap);
                        }
                        viewer_layout::resize_height_handle(ui, "sensors", "media", card_h, base_card_h, 160.0, 820.0);
                    }

                    // 3. Multi-card LiDAR & Radar grid
                    if vis_lidar && !lidar_indices.is_empty() {
                        let cols = viewer_layout::grid_columns(&ctx_vl, "sensors", lidar_indices.len(), avail_w, 860.0);
                        let lw = ((avail_w - gap * (cols as f32 - 1.0)) / cols as f32).max(260.0);
                        for row in lidar_indices.chunks(cols) {
                            ui.horizontal_top(|ui| {
                                ui.spacing_mut().item_spacing.x = gap;
                                for &lidx in row {
                                    let lcap = &r.sensor_raw[lidx];
                                    let SensorRawData::Lidar(scans) = &lcap.data else { continue };
                                    let lfi = if has_raw && lidx == self.sensor_idx {
                                        fi_primary.min(scans.len() - 1)
                                    } else {
                                        nearest_lidar_scan(scans, t_now).unwrap_or(0)
                                    };
                                    let scan = &scans[lfi];
                                    let tf_lidar = viewkit::TimeFormat::for_span(
                                        scans.first().map_or(0.0, |s| s.t),
                                        scans.last().map_or(0.0, |s| s.t),
                                        scans.len(),
                                    );
                                    let sub = format!(
                                        "{} points · {} · t = {}",
                                        scan.points.len(),
                                        self.lidar_color.label(),
                                        tf_lidar.fmt_with_unit(scan.t)
                                    );
                                    let title = format!("LiDAR · {}", lcap.comp);
                                    let mut next_color = this_color(self.lidar_color);
                                    ui.allocate_ui(Vec2::new(lw, 0.0), |ui| {
                                        viewkit::viz_card(
                                            ui,
                                            &title,
                                            Some(&sub),
                                            |ui| {
                                                ui.spacing_mut().item_spacing.x = 4.0;
                                                ui.selectable_value(&mut next_color, LidarColorMode::Range, "Range");
                                                ui.selectable_value(
                                                    &mut next_color,
                                                    LidarColorMode::Intensity,
                                                    "Intensity",
                                                );
                                                ui.selectable_value(&mut next_color, LidarColorMode::HeightZ, "Height");
                                            },
                                            |ui| {
                                                let canvas_h = (card_h - 68.0).max(220.0);
                                                self.show_lidar(
                                                    ui, case_idx, lidx, raw_ptr, &lcap.comp, scans, lfi, canvas_h,
                                                );
                                            },
                                        );
                                    });
                                    self.lidar_color = next_color;
                                }
                            });
                            ui.add_space(gap);
                        }
                        viewer_layout::resize_height_handle(ui, "sensors", "media", card_h, base_card_h, 160.0, 820.0);
                    }

                    if vis_lidar {
                    for &ridx in &radar_indices {
                        let rcap = &r.sensor_raw[ridx];
                        let SensorRawData::Radar(scans) = &rcap.data else { continue };
                        let rfi = nearest_radar_scan(scans, t_now).unwrap_or(0);
                        let scan = &scans[rfi];
                        let tf_radar = viewkit::TimeFormat::for_span(
                            scans.first().map_or(0.0, |s| s.t),
                            scans.last().map_or(0.0, |s| s.t),
                            scans.len(),
                        );
                        draw_radar_card(ui, &rcap.comp, scan, &tf_radar, avail_w, dark);
                        ui.add_space(gap);
                    }
                    }

                    // 4. Stacked/grid unit-grouped Sensor Telemetry strip with inline Time | FFT Spectrum | Spectrogram toggle
                    if vis_tel && has_telemetry {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(theme::semibold("Sensor telemetry").size(12.5).color(theme::ink_primary(dark)));
                            if !has_raw {
                                ui.label(
                                    RichText::new("(channel telemetry — no raw 2D camera/LiDAR/radar captures stored)")
                                        .small()
                                        .weak(),
                                );
                            }
                            ui.separator();
                            ui.selectable_value(&mut self.telemetry_mode, TelemetryMode::Time, "Time");
                            ui.selectable_value(&mut self.telemetry_mode, TelemetryMode::Fft, "FFT Spectrum");
                            ui.selectable_value(&mut self.telemetry_mode, TelemetryMode::Spectrogram, "Spectrogram");
                            if self.telemetry_mode == TelemetryMode::Spectrogram {
                                ui.separator();
                                viewkit::segmented(
                                    ui,
                                    &mut self.spectrogram_3d,
                                    &[(false, "2D Map"), (true, "3D Waterfall")],
                                );
                            }
                        });
                        ui.add_space(4.0);
                        let ctx = ui.ctx().clone();
                        let xs = UnitSel::get(&ctx, "s");
                        let base_tel_h = if self.telemetry_mode == TelemetryMode::Spectrogram && self.spectrogram_3d {
                            280.0_f32
                        } else {
                            185.0_f32
                        };
                        let plot_h = viewer_layout::scaled_height(&ctx, "sensors", "telemetry", base_tel_h, 120.0, 680.0);
                        let axis_link = egui::Id::unique(("sensor_tel_axis", &xs.shown, self.telemetry_mode));
                        let tel_cols = viewer_layout::grid_columns(&ctx, "sensors", groups.len(), avail_w, 860.0);
                        let tel_w = ((avail_w - gap * (tel_cols.saturating_sub(1) as f32)) / tel_cols as f32).max(240.0);
                        for row in groups.chunks(tel_cols) {
                            let rw = if row.len() == 1 && tel_cols > 1 { avail_w } else { tel_w };
                            ui.horizontal_top(|ui| {
                                ui.spacing_mut().item_spacing.x = gap;
                                for grp in row {
                                    let ys = UnitSel::get(&ctx, &grp.unit);
                                    let sub = if ys.shown.is_empty() { None } else { Some(ys.shown.as_str()) };
                                    ui.allocate_ui(Vec2::new(rw, 0.0), |ui| {
                                        viewkit::chart_card(ui, &grp.title, sub, |_| {}, |ui| {
                                            let pw = ui.available_width().min(rw).max(180.0);
                                            match self.telemetry_mode {
                                                TelemetryMode::Time => {
                                                    let resp = viewkit::with_legend(
                                                        ui,
                                                        viewkit::plot(("sensor_tel_t", &grp.title, &grp.unit, &xs.shown, &ys.shown))
                                                            .height(plot_h)
                                                            .link_axis(axis_link, [true, false]),
                                                    )
                                                    .show(ui, |pu| {
                                                        let mut hv = Hover::begin(pu, Some(axis_link));
                                                        for tr in &grp.traces {
                                                            let col = theme::adapt_for_theme(tr.color, dark);
                                                            hv.line(
                                                                pu,
                                                                tr.label.clone(),
                                                                col,
                                                                1.7,
                                                                LineStyle::Solid,
                                                                &ys.shown,
                                                                ys.xy(
                                                                    &xs,
                                                                    tr.pts.iter().filter(|p| p[1].is_finite()).map(|p| (p[0], p[1])),
                                                                ),
                                                            );
                                                        }
                                                        hv
                                                    });
                                                    viewkit::now_line(ui, &resp.transform, xs.v(t_now), theme::cursor_now(dark));
                                                    resp.inner.paint(ui, &resp.transform, "time", &xs.shown);
                                                    viewkit::axis_chips(
                                                        ui,
                                                        &resp.response,
                                                        &resp.transform,
                                                        Some(("time", "s")),
                                                        Some(("", grp.unit.as_str())),
                                                    );
                                                }
                                                TelemetryMode::Fft => {
                                                    let fs = UnitSel::get(&ctx, "Hz");
                                                    let resp = viewkit::with_legend(
                                                        ui,
                                                        viewkit::plot(("sensor_tel_fft", &grp.title, &grp.unit, &fs.shown))
                                                            .height(plot_h),
                                                    )
                                                    .show(ui, |pu| {
                                                        let mut hv = Hover::begin(pu, None);
                                                        for tr in &grp.traces {
                                                            let spec = compute_simple_fft(&tr.pts);
                                                            if !spec.is_empty() {
                                                                let col = theme::adapt_for_theme(tr.color, dark);
                                                                let pts: Vec<[f64; 2]> =
                                                                    spec.into_iter().map(|p| [fs.v(p[0]), ys.v(p[1])]).collect();
                                                                hv.line(pu, tr.label.clone(), col, 1.6, LineStyle::Solid, &ys.shown, pts);
                                                            }
                                                        }
                                                        hv
                                                    });
                                                    resp.inner.paint(ui, &resp.transform, "frequency", &fs.shown);
                                                }
                                                TelemetryMode::Spectrogram => {
                                                    if let Some(tr) = grp.traces.first() {
                                                        if self.spectrogram_3d {
                                                            let ts: Vec<f64> = tr.pts.iter().map(|p| p[0]).collect();
                                                            let vs: Vec<f64> = tr.pts.iter().map(|p| p[1]).collect();
                                                            if let Some(wf) = waterfall::from_signal_stft(
                                                                &ts,
                                                                &vs,
                                                                &tr.label,
                                                                &grp.unit,
                                                                None,
                                                                None,
                                                            ) {
                                                                waterfall::show_waterfall(
                                                                    ui,
                                                                    ("sensor_wf", &grp.title, &tr.label),
                                                                    &wf,
                                                                    plot_h,
                                                                    WaterfallStyle::Ridge3d,
                                                                );
                                                            } else {
                                                                draw_inline_spectrogram(ui, tr, pw, plot_h, dark);
                                                            }
                                                        } else {
                                                            draw_inline_spectrogram(ui, tr, pw, plot_h, dark);
                                                        }
                                                    }
                                                }
                                            }
                                        });
                                    });
                                }
                            });
                            ui.add_space(gap);
                        }
                        viewer_layout::resize_height_handle(ui, "sensors", "telemetry", plot_h, base_tel_h, 120.0, 680.0);
                    } else if !vis_inst && !(vis_cam && !cam_indices.is_empty()) && !(vis_lidar && (!lidar_indices.is_empty() || !radar_indices.is_empty())) {
                        ui.label(RichText::new("All sensor panels are hidden — use Layout ▾ to restore.").small().weak());
                    }
                });
            });
    }

    fn bottom_transport_raw(
        &mut self,
        ui: &mut egui::Ui,
        cap: &SensorRawCapture,
        n_frames: usize,
        t: f64,
        t_total: Option<f64>,
    ) {
        let (t0, t1) = (capture_time_bounds(cap, 0).0, t_total.unwrap_or(t));
        if self.playing && n_frames > 1 && t1 > t0 {
            let dt = ui.input(|i| i.stable_dt).min(0.1) as f64;
            self.play_time += dt * self.play_speed.max(0.05) as f64;
            if self.play_time > t1 {
                if self.looping {
                    self.play_time = t0 + ((self.play_time - t0) % (t1 - t0).max(1e-9));
                } else {
                    self.play_time = t1;
                    self.playing = false;
                }
            }
            if let Some(fi) = nearest_capture_frame(cap, self.play_time) {
                self.frame_idx = fi;
            }
            self.dirty_time = Some(self.play_time);
            ui.ctx().request_repaint();
        } else if self.playing && n_frames > 1 {
            let dt = ui.input(|i| i.stable_dt).min(0.1);
            let fps = 12.0 * self.play_speed.max(0.05);
            self.play_accum += dt * fps;
            let steps = self.play_accum.floor() as usize;
            if steps > 0 {
                self.play_accum -= steps as f32;
                let last = n_frames - 1;
                if self.frame_idx + steps <= last {
                    self.frame_idx += steps;
                } else if self.looping {
                    self.frame_idx = (self.frame_idx + steps) % n_frames;
                } else {
                    self.frame_idx = last;
                    self.playing = false;
                }
                self.dirty_time = Some(capture_time_bounds(cap, self.frame_idx).0);
            }
            ui.ctx().request_repaint();
        }
        let mut st = PlaybackState {
            playing: &mut self.playing,
            looping: &mut self.looping,
            frame: &mut self.frame_idx,
            n_frames,
            speed: &mut self.play_speed,
            time_s: Some(t),
            total_s: t_total,
        };
        if viewkit::bottom_transport_bar(ui, "sensor_transport", &mut st) {
            self.sync_to_anim = false;
            let nt = capture_time_bounds(cap, self.frame_idx.min(n_frames.saturating_sub(1))).0;
            self.play_time = nt;
            self.dirty_time = Some(nt);
        }
    }

    fn bottom_transport_times(&mut self, ui: &mut egui::Ui, times: &[f64]) {
        let n = times.len();
        if n == 0 {
            return;
        }
        let (t0, t1) = (times[0], times[n - 1]);
        if self.playing && n > 1 && t1 > t0 {
            let dt = ui.input(|i| i.stable_dt).min(0.1) as f64;
            self.play_time += dt * self.play_speed.max(0.05) as f64;
            if self.play_time > t1 {
                if self.looping {
                    self.play_time = t0 + ((self.play_time - t0) % (t1 - t0).max(1e-9));
                } else {
                    self.play_time = t1;
                    self.playing = false;
                }
            }
            self.frame_idx = nearest_by_time(times, self.play_time, |&x| x).unwrap_or(0);
            self.dirty_time = Some(self.play_time);
            ui.ctx().request_repaint();
        }
        let t_cur = times.get(self.frame_idx.min(n - 1)).copied().unwrap_or(0.0);
        let mut st = PlaybackState {
            playing: &mut self.playing,
            looping: &mut self.looping,
            frame: &mut self.frame_idx,
            n_frames: n,
            speed: &mut self.play_speed,
            time_s: Some(t_cur),
            total_s: Some(t1),
        };
        if viewkit::bottom_transport_bar(ui, "sensor_transport", &mut st) {
            self.sync_to_anim = false;
            let nt = times.get(self.frame_idx.min(n - 1)).copied().unwrap_or(0.0);
            self.play_time = nt;
            self.dirty_time = Some(nt);
        }
    }

    fn draw_status_banner(&mut self, ui: &mut egui::Ui) {
        let mut clear = false;
        if let Some((ok, msg)) = &self.status_msg {
            let sev = if *ok { Severity::Success } else { Severity::Error };
            ui.horizontal(|ui| {
                ui.allocate_ui(Vec2::new((ui.available_width() - 32.0).max(80.0), 0.0), |ui| {
                    viewkit::status_banner(ui, sev, msg);
                });
                if icons::tool_button(ui, icons::ui::CLOSE, 13.0, "Dismiss").clicked() {
                    clear = true;
                }
            });
        }
        if clear {
            self.status_msg = None;
        }
    }

    fn handle_img_zoom_pan(&mut self, ui: &egui::Ui, resp: &egui::Response, base_rect: Rect) -> Rect {
        if resp.double_clicked() {
            self.reset_img_cam();
        }
        if resp.dragged() {
            self.img_pan += resp.drag_delta();
        }
        if resp.hovered() {
            let (scroll, zd) = ui.input(|i| (i.smooth_scroll_delta, i.zoom_delta()));
            let factor = if (zd - 1.0).abs() > 1e-4 { zd } else { (scroll.y * 0.003).exp() };
            if (factor - 1.0).abs() > 1e-4
                && let Some(hp) = resp.hover_pos()
            {
                let old_z = self.img_zoom;
                let new_z = (old_z * factor).clamp(1.0, 20.0);
                if (new_z - old_z).abs() > 1e-5 {
                    let c = base_rect.center() + self.img_pan;
                    let rel = hp - c;
                    self.img_pan += rel * (1.0 - new_z / old_z);
                    self.img_zoom = new_z;
                    if self.img_zoom <= 1.001 {
                        self.img_pan = Vec2::ZERO;
                    }
                }
            }
        }
        let max_pan = base_rect.size() * (self.img_zoom - 1.0).max(0.0) * 0.65;
        self.img_pan.x = self.img_pan.x.clamp(-max_pan.x, max_pan.x);
        self.img_pan.y = self.img_pan.y.clamp(-max_pan.y, max_pan.y);
        Rect::from_center_size(base_rect.center() + self.img_pan, base_rect.size() * self.img_zoom)
    }

    #[allow(clippy::too_many_arguments)]
    fn show_camera_rgba(
        &mut self,
        ui: &mut egui::Ui,
        case_idx: usize,
        sensor_idx: usize,
        raw_ptr: usize,
        comp: &str,
        frames: &[CameraRgbaFrame],
        fi: usize,
        vision_ov: Option<&VisionOverlayFrame>,
        canvas_h: f32,
    ) {
        let fi = fi.min(frames.len() - 1);
        let frame = &frames[fi];
        let w = frame.width as usize;
        let h = frame.height as usize;

        let stats_key = (case_idx, sensor_idx, fi, raw_ptr);
        let stats = match self.rgba_stats {
            Some((k, s)) if k == stats_key => s,
            _ => {
                let s = compute_rgba_stats(frame);
                self.rgba_stats = Some((stats_key, s));
                s
            }
        };

        let expected = w.saturating_mul(h).saturating_mul(4);
        let valid_buf = w > 0 && h > 0 && frame.rgba.len() == expected;

        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(format!("{w} × {h} px")).monospace().small());
            ui.separator();
            let px_fmt = LiveNumFormat::for_scale(255.0, false);
            ui.label(
                RichText::new(format!(
                    "mean Y = {} (range {}–{}) · RGB ({}, {}, {})",
                    px_fmt.fmt(stats.mean_luma),
                    px_fmt.fmt(stats.min_luma),
                    px_fmt.fmt(stats.max_luma),
                    px_fmt.fmt(stats.mean_r),
                    px_fmt.fmt(stats.mean_g),
                    px_fmt.fmt(stats.mean_b),
                ))
                .monospace()
                .small()
                .weak(),
            );
            ui.separator();
            if self.img_zoom > 1.01
                && ui
                    .add(icons::button(icons::ui::FIT, "Fit"))
                    .on_hover_text("Reset image zoom & pan (or double-click)")
                    .clicked()
            {
                self.reset_img_cam();
            }
            card_menu(ui, |ui| {
                if ui.add_enabled(valid_buf, egui::Button::new("Save PNG…")).on_hover_text("Save the current RGBA8 camera frame as a PNG image").clicked() {
                    self.save_rgba_png(comp, fi, frame.width, frame.height, &frame.rgba);
                    ui.close();
                }
            });
        });

        if !valid_buf {
            viewkit::empty_state(
                ui,
                icons::ui::WARNING,
                "Invalid RGBA buffer",
                &format!("Received {} bytes for {} × {} px.", frame.rgba.len(), w, h),
            );
            return;
        }

        let tex_key: TexKey = (case_idx, sensor_idx, fi, 0, raw_ptr);
        let tex_id = self.ensure_rgba_texture(ui.ctx(), tex_key, frame, false);

        let dark = ui.visuals().dark_mode;
        let (bg, tc, wall) = viewkit::theme(dark);
        let avail = Vec2::new(ui.available_width().max(160.0), canvas_h.max(140.0));
        let (rect, resp) = ui.allocate_exact_size(avail, Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, CornerRadius::same(theme::R_SM), bg);

        // Start img_area at rect.top() + 26.0 so top-left title never overlaps image
        let img_area = Rect::from_min_max(
            Pos2::new(rect.left() + 12.0, rect.top() + 26.0),
            Pos2::new((rect.right() - 12.0).max(rect.left() + 40.0), (rect.bottom() - 12.0).max(rect.top() + 40.0)),
        );
        let base_rect = fit_aspect_rect(img_area, w as f32, h as f32);
        let img_rect = self.handle_img_zoom_pan(ui, &resp, base_rect);
        let img_painter = painter.with_clip_rect(img_area);
        img_painter.image(tex_id, img_rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        img_painter.rect_stroke(img_rect, 0.0, Stroke::new(1.0, wall.gamma_multiply(0.7)), StrokeKind::Outside);
        // Vision metrology overlay (ROI, PCA oriented bounding box, length x width mm, IN TOL/OUT OF TOL badge)
        if let Some(ov) = vision_ov {
            let uv_to_px = |u: f32, v: f32| -> Pos2 {
                Pos2::new(img_rect.left() + u * img_rect.width(), img_rect.top() + v * img_rect.height())
            };
            let px_to_sc = |x: f32, y: f32| -> Pos2 {
                uv_to_px(x / w.max(1) as f32, y / h.max(1) as f32)
            };
            let roi_r = Rect::from_two_pos(
                uv_to_px(ov.roi_norm[0], ov.roi_norm[1]),
                uv_to_px(ov.roi_norm[2], ov.roi_norm[3]),
            );
            img_painter.rect_stroke(
                roi_r,
                0.0,
                Stroke::new(1.2, theme::warn(dark).gamma_multiply(0.85)),
                StrokeKind::Inside,
            );
            let box_col = if ov.pass { theme::success(dark) } else { theme::error(dark) };
            for i in 0..4 {
                let a = px_to_sc(ov.obb_corners_px[i][0], ov.obb_corners_px[i][1]);
                let b = px_to_sc(ov.obb_corners_px[(i + 1) % 4][0], ov.obb_corners_px[(i + 1) % 4][1]);
                img_painter.line_segment([a, b], Stroke::new(1.8, box_col));
            }
            let cen = px_to_sc(ov.centroid_px[0], ov.centroid_px[1]);
            img_painter.circle_filled(cen, 3.0, box_col);
            let status_txt = if ov.pass { "IN TOL" } else { "OUT OF TOL" };
            let badge_txt = format!(
                "{status_txt} · {:.1} × {:.1} mm · {} blobs / {} gaps",
                ov.length_mm, ov.width_mm, ov.blob_count, ov.gap_count
            );
            let g = painter.layout_no_wrap(badge_txt, FontId::monospace(super::theme::FONT_MIN), box_col);
            let br = Rect::from_min_size(Pos2::new(img_rect.left() + 6.0, img_rect.bottom() - g.size().y - 10.0), g.size() + Vec2::new(10.0, 4.0));
            img_painter.rect_filled(br, CornerRadius::same(theme::R_SM), theme::scrim_fill(dark));
            img_painter.rect_stroke(br, CornerRadius::same(theme::R_SM), Stroke::new(1.0, box_col), StrokeKind::Inside);
            img_painter.galley(br.min + Vec2::new(5.0, 2.0), g, box_col);
        }
        let zoom_note =
            if self.img_zoom > 1.01 { format!(" · {}×", fmt2(self.img_zoom as f64)) } else { String::new() };
        let tf_rgba = viewkit::TimeFormat::for_span(
            frames.first().map_or(0.0, |x| x.t),
            frames.last().map_or(0.0, |x| x.t),
            frames.len(),
        );
        painter.text(
            rect.left_top() + Vec2::new(10.0, 6.0),
            Align2::LEFT_TOP,
            format!("{comp} · {w}×{h} · t = {}{zoom_note}", tf_rgba.fmt_with_unit(frame.t)),
            FontId::monospace(12.0),
            tc.gamma_multiply(0.85),
        );

        if let Some(hp) = resp.hover_pos()
            && img_area.contains(hp)
            && img_rect.contains(hp)
        {
            let px =
                (((hp.x - img_rect.left()) / img_rect.width()) * w as f32).floor().clamp(0.0, (w - 1) as f32) as usize;
            let py =
                (((hp.y - img_rect.top()) / img_rect.height()) * h as f32).floor().clamp(0.0, (h - 1) as f32) as usize;
            let off = (py * w + px) * 4;
            let r8 = frame.rgba[off];
            let g8 = frame.rgba[off + 1];
            let b8 = frame.rgba[off + 2];
            let a8 = frame.rgba[off + 3];
            let luma = 0.2126 * r8 as f64 + 0.7152 * g8 as f64 + 0.0722 * b8 as f64;
            let text = format!("px ({px}, {py})\nRGBA ({r8}, {g8}, {b8}, {a8})\nY = {}", fmt2(luma));
            viewkit::tip(&painter, rect, hp, &text, dark);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn show_camera_depth(
        &mut self,
        ui: &mut egui::Ui,
        case_idx: usize,
        sensor_idx: usize,
        raw_ptr: usize,
        comp: &str,
        frames: &[CameraDepthFrame],
        fi: usize,
        canvas_h: f32,
    ) {
        let fi = fi.min(frames.len() - 1);
        let frame = &frames[fi];
        let w = frame.width as usize;
        let h = frame.height as usize;

        let stats_key = (case_idx, sensor_idx, fi, raw_ptr);
        let stats = match self.depth_stats {
            Some((k, s)) if k == stats_key => s,
            _ => {
                let s = compute_depth_stats(frame);
                self.depth_stats = Some((stats_key, s));
                s
            }
        };

        let expected = w.saturating_mul(h);
        let valid_buf = w > 0 && h > 0 && frame.depth.len() == expected;
        let ctx = ui.ctx().clone();
        let u_m = UnitSel::get(&ctx, "m");

        let (d_lo, d_hi) = if self.depth_scale.manual
            && self.depth_scale.min < self.depth_scale.max
            && self.depth_scale.min.is_finite()
            && self.depth_scale.max.is_finite()
        {
            (self.depth_scale.min as f32, self.depth_scale.max as f32)
        } else {
            safe_range(stats.min, stats.max)
        };
        let depth_cfg = self.depth_scale;

        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(format!("{w} × {h} px")).monospace().small());
            ui.separator();
            if stats.valid > 0 {
                let pct = 100.0 * stats.valid as f64 / stats.total.max(1) as f64;
                let d_fmt = LiveNumFormat::for_scale(u_m.v(d_hi as f64).abs().max(1.0), false);
                ui.label(
                    RichText::new(format!(
                        "min {} · median {} · max {} · valid {pct:5.1}%",
                        d_fmt.fmt_with_unit(u_m.v(stats.min as f64), &u_m.shown),
                        d_fmt.fmt_with_unit(u_m.v(stats.median as f64), &u_m.shown),
                        d_fmt.fmt_with_unit(u_m.v(stats.max as f64), &u_m.shown),
                    ))
                    .monospace()
                    .small()
                    .weak(),
                );
            } else {
                ui.label(RichText::new("no finite depth pixels").small().weak());
            }
            ui.separator();
            let disp_btn = ui
                .add(icons::button(icons::ui::SLIDERS, "Display…"))
                .on_hover_text("Depth colormap, manual range clamp, and scale");
            egui::Popup::from_toggle_button_response(&disp_btn)
                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                .show(|ui| {
                    ui.set_min_width(220.0);
                    ui.label(theme::semibold("Depth display"));
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.label("Colormap:");
                        viewkit::scale_cmap_combo(ui, "depth_cmap_pop", None, "Viridis (default)", &mut self.depth_scale);
                    });
                    ui.checkbox(&mut self.depth_scale.manual, "Manual depth clamp [m]");
                    if self.depth_scale.manual {
                        if !(self.depth_scale.min < self.depth_scale.max
                            && self.depth_scale.min.is_finite()
                            && self.depth_scale.max.is_finite())
                        {
                            self.depth_scale.min = stats.min as f64;
                            self.depth_scale.max = stats.max.max(stats.min + 0.1) as f64;
                        }
                        super::numfield::bounded_range_pair(
                            ui,
                            &mut self.depth_scale.min,
                            &mut self.depth_scale.max,
                            0.0,
                            1e6,
                            0.05,
                        );
                    }
                    ui.checkbox(&mut self.depth_scale.log_scale, "Log depth scale");
                });
            if self.img_zoom > 1.01
                && ui
                    .add(icons::button(icons::ui::FIT, "Fit"))
                    .on_hover_text("Reset image zoom & pan (or double-click)")
                    .clicked()
            {
                self.reset_img_cam();
            }
            card_menu(ui, |ui| {
                if ui.add_enabled(valid_buf, egui::Button::new("Save PNG…")).on_hover_text("Save the false-color metric depth image as a PNG").clicked() {
                    let rgba = build_depth_rgba_cfg(frame, d_lo, d_hi, depth_cfg);
                    self.save_rgba_png(comp, fi, frame.width, frame.height, &rgba);
                    ui.close();
                }
            });
        });

        if !valid_buf {
            viewkit::empty_state(
                ui,
                icons::ui::WARNING,
                "Invalid depth buffer",
                &format!("Received {} samples for {} × {} px.", frame.depth.len(), w, h),
            );
            return;
        }

        let tex_key: TexKey = (case_idx, sensor_idx, fi, 1, raw_ptr);
        let tex_id = self.ensure_depth_texture_cfg(ui.ctx(), tex_key, frame, d_lo, d_hi, self.depth_scale, false);

        let dark = ui.visuals().dark_mode;
        let (bg, tc, wall) = viewkit::theme(dark);
        let avail = Vec2::new(ui.available_width().max(180.0), canvas_h.max(140.0));
        let (rect, resp) = ui.allocate_exact_size(avail, Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, CornerRadius::same(theme::R_SM), bg);

        let legend_reserve = if rect.width() > 260.0 { 104.0 } else { 0.0 };
        let img_area = Rect::from_min_max(
            Pos2::new(rect.left() + 12.0, rect.top() + 26.0),
            Pos2::new(
                (rect.right() - 12.0 - legend_reserve).max(rect.left() + 40.0),
                (rect.bottom() - 12.0).max(rect.top() + 40.0),
            ),
        );
        let base_rect = fit_aspect_rect(img_area, w as f32, h as f32);
        let img_rect = self.handle_img_zoom_pan(ui, &resp, base_rect);
        let img_painter = painter.with_clip_rect(img_area);
        img_painter.image(tex_id, img_rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        img_painter.rect_stroke(img_rect, 0.0, Stroke::new(1.0, wall.gamma_multiply(0.7)), StrokeKind::Outside);
        let zoom_note =
            if self.img_zoom > 1.01 { format!(" · {}×", fmt2(self.img_zoom as f64)) } else { String::new() };
        let tf_depth = viewkit::TimeFormat::for_span(
            frames.first().map_or(0.0, |x| x.t),
            frames.last().map_or(0.0, |x| x.t),
            frames.len(),
        );
        painter.text(
            rect.left_top() + Vec2::new(10.0, 6.0),
            Align2::LEFT_TOP,
            format!("{comp} · depth · {w}×{h} · t = {}{zoom_note}", tf_depth.fmt_with_unit(frame.t)),
            FontId::monospace(12.0),
            tc.gamma_multiply(0.85),
        );

        if legend_reserve > 0.0 && stats.valid > 0 {
            let lo_disp = u_m.v(d_lo as f64) as f32;
            let hi_disp = u_m.v(d_hi as f64) as f32;
            let cfg_snap = self.depth_scale;
            let title = format!("depth [{}]", u_m.shown);
            viewkit::legend_interactive(
                ui,
                &painter,
                rect,
                ui.make_persistent_id(("sens_depth_leg", case_idx, sensor_idx)),
                &title,
                lo_disp,
                hi_disp,
                &mut self.depth_scale,
                &|vd| {
                    let raw = if u_m.a.abs() > 1e-18 { ((vd as f64 - u_m.b) / u_m.a) as f32 } else { vd };
                    eval_sensor_color(raw, d_lo, d_hi, cfg_snap)
                },
            );
        }

        if let Some(hp) = resp.hover_pos()
            && img_area.contains(hp)
            && img_rect.contains(hp)
        {
            let px =
                (((hp.x - img_rect.left()) / img_rect.width()) * w as f32).floor().clamp(0.0, (w - 1) as f32) as usize;
            let py =
                (((hp.y - img_rect.top()) / img_rect.height()) * h as f32).floor().clamp(0.0, (h - 1) as f32) as usize;
            let d = frame.depth[py * w + px];
            let text = if d.is_finite() && d >= 0.0 {
                format!("px ({px}, {py})\ndepth = {}", fmt_unit(u_m.v(d as f64), &u_m.shown))
            } else {
                format!("px ({px}, {py})\ndepth = invalid")
            };
            viewkit::tip(&painter, rect, hp, &text, dark);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn show_lidar(
        &mut self,
        ui: &mut egui::Ui,
        case_idx: usize,
        sensor_idx: usize,
        raw_ptr: usize,
        comp: &str,
        scans: &[LidarPointCloud],
        fi: usize,
        canvas_h: f32,
    ) {
        let fi = fi.min(scans.len() - 1);
        let scan = &scans[fi];

        let stats_key = (case_idx, sensor_idx, fi, raw_ptr);
        let stats = match self.lidar_stats {
            Some((k, s)) if k == stats_key => s,
            _ => {
                let s = compute_lidar_stats(scan);
                self.lidar_stats = Some((stats_key, s));
                s
            }
        };

        let ctx = ui.ctx().clone();
        let u_m = UnitSel::get(&ctx, "m");

        // Single unified LiDAR toolbar + Display… popover + CSV/PLY export
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("View:").small().weak());
            for m in [LidarViewMode::Orbit3D, LidarViewMode::TopXY, LidarViewMode::SideXZ] {
                if ui.selectable_value(&mut self.lidar_mode, m, m.label()).changed() {
                    self.pan = Vec2::ZERO;
                }
            }
            ui.separator();
            let disp_btn = ui
                .add(icons::button(icons::ui::SLIDERS, "Display…"))
                .on_hover_text("Color attribute, point size, point budget, and color scale");
            egui::Popup::from_toggle_button_response(&disp_btn)
                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                .show(|ui| {
                    ui.set_min_width(225.0);
                    ui.label(theme::semibold("LiDAR display"));
                    ui.separator();
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Color:");
                        for c in [LidarColorMode::HeightZ, LidarColorMode::Range, LidarColorMode::Intensity] {
                            ui.selectable_value(&mut self.lidar_color, c, c.label());
                        }
                    });
                    ui.add(egui::Slider::new(&mut self.lidar_point_size, 1.0..=8.0).text("pt px").max_decimals(1));
                    let mut budget_k = (self.lidar_budget / 1000).clamp(5, 100);
                    if ui.add(egui::Slider::new(&mut budget_k, 5..=100).suffix("k pts").text("budget")).changed() {
                        self.lidar_budget = budget_k * 1000;
                    }
                    ui.checkbox(&mut self.lidar_scale.log_scale, "Log color scale");
                });
            if ui
                .add(icons::button(icons::ui::FIT, "Fit"))
                .on_hover_text("Fit the LiDAR view (or double-click)")
                .clicked()
            {
                self.reset_lidar_cam();
            }
            ui.separator();
            card_menu(ui, |ui| {
                if ui.add_enabled(stats.count > 0, egui::Button::new("Save CSV…")).on_hover_text("Export current LiDAR scan as CSV (x,y,z,range,intensity)").clicked() {
                    self.save_lidar_csv(comp, fi, scan);
                    ui.close();
                }
                if ui.add_enabled(stats.count > 0, egui::Button::new("Save PLY…")).on_hover_text("Export current LiDAR scan as ASCII PLY point cloud").clicked() {
                    self.save_lidar_ply(comp, fi, scan);
                    ui.close();
                }
            });
        });

        ui.horizontal_wrapped(|ui| {
            if stats.count > 0 {
                let r_fmt = LiveNumFormat::for_scale(u_m.v(stats.max_range as f64).abs().max(10.0), false);
                let z_peak = u_m.v(stats.min_xyz[2].abs().max(stats.max_xyz[2].abs()) as f64).abs().max(1.0);
                let z_fmt = LiveNumFormat::for_scale(z_peak, true);
                let i_fmt = LiveNumFormat::for_scale((stats.max_intensity.abs() as f64).max(1.0), false);
                ui.label(
                    RichText::new(format!(
                        "{} pts · range {}–{} · Z {}–{} · intensity {}–{}",
                        stats.count,
                        r_fmt.fmt(u_m.v(stats.min_range as f64)),
                        r_fmt.fmt_with_unit(u_m.v(stats.max_range as f64), &u_m.shown),
                        z_fmt.fmt(u_m.v(stats.min_xyz[2] as f64)),
                        z_fmt.fmt_with_unit(u_m.v(stats.max_xyz[2] as f64), &u_m.shown),
                        i_fmt.fmt(stats.min_intensity as f64),
                        i_fmt.fmt(stats.max_intensity as f64),
                    ))
                    .monospace()
                    .small()
                    .weak(),
                );
            } else {
                ui.label(RichText::new("0 returns in this scan").small().weak());
            }
        });

        let dark = ui.visuals().dark_mode;
        let weak = theme::ink_muted(dark);
        let (_bg, tc, wall) = viewkit::theme(dark);
        let avail = Vec2::new(ui.available_width().max(200.0), canvas_h.max(180.0));
        let (rect, resp) = ui.allocate_exact_size(avail, Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        viewkit::paint_viewport_backdrop(&painter, rect, dark);
        painter.rect_stroke(
            rect,
            CornerRadius::same(theme::r_sm()),
            Stroke::new(1.0, wall.gamma_multiply(0.45)),
            StrokeKind::Inside,
        );

        // Orbit / pan / zoom input handling.
        if resp.double_clicked() {
            self.reset_lidar_cam();
        }
        let shift = ui.input(|i| i.modifiers.shift);
        if resp.dragged_by(egui::PointerButton::Primary) {
            let d = resp.drag_delta();
            if self.lidar_mode == LidarViewMode::Orbit3D && !shift {
                self.yaw -= d.x * 0.008;
                self.pitch = (self.pitch + d.y * 0.008).clamp(-1.52, 1.52);
            } else {
                self.pan += d;
            }
        } else if resp.dragged_by(egui::PointerButton::Secondary) || resp.dragged_by(egui::PointerButton::Middle) {
            self.pan += resp.drag_delta();
        }
        if resp.hovered() {
            let (scroll, zd) = ui.input(|i| (i.smooth_scroll_delta, i.zoom_delta()));
            let factor = if (zd - 1.0).abs() > 1e-4 { zd } else { (scroll.y * 0.003).exp() };
            if (factor - 1.0).abs() > 1e-4 {
                self.zoom = (self.zoom * factor).clamp(0.1, 40.0);
            }
        }

        let legend_reserve = if rect.width() > 260.0 { 104.0 } else { 0.0 };
        let plot_center =
            Pos2::new(rect.left() + (rect.width() - legend_reserve) * 0.5 + self.pan.x, rect.center().y + self.pan.y);
        let radius = stats.radius.max(0.5);
        let fit_px = ((rect.width() - legend_reserve - 48.0).min(rect.height() - 48.0)).max(60.0);
        let base_scale = (fit_px * 0.42) / radius;
        let proj = LidarProj::new(
            self.lidar_mode,
            self.yaw,
            self.pitch,
            self.zoom,
            stats.center,
            radius,
            base_scale,
            plot_center,
        );

        // Draw ground grid (Z = 0 plane in Orbit3D / TopXY, XZ grid in SideXZ).
        draw_lidar_grid(&painter, &proj, stats.center, radius, dark);

        // Draw sensor origin marker (+X forward ray stub).
        if let Some(o) = proj.project([0.0, 0.0, 0.0]) {
            let accent = theme::accent(dark);
            painter.circle_stroke(o, 4.5, Stroke::new(1.5, accent));
            if let Some(fx) = proj.project([(radius * 0.15).clamp(0.25, 2.0), 0.0, 0.0]) {
                painter.line_segment([o, fx], Stroke::new(1.5, accent.gamma_multiply(0.8)));
            }
        }

        // Paint point cloud with deterministic striding & hover point probing
        let auto_range = match self.lidar_color {
            LidarColorMode::HeightZ => safe_range(stats.min_xyz[2], stats.max_xyz[2]),
            LidarColorMode::Range => safe_range(stats.min_range, stats.max_range),
            LidarColorMode::Intensity => safe_range(stats.min_intensity, stats.max_intensity),
        };
        let (c_lo, c_hi) = if self.lidar_scale.manual
            && self.lidar_scale.min < self.lidar_scale.max
            && self.lidar_scale.min.is_finite()
            && self.lidar_scale.max.is_finite()
        {
            (self.lidar_scale.min as f32, self.lidar_scale.max as f32)
        } else {
            auto_range
        };
        let cfg_snap = self.lidar_scale;
        let n_pts = scan.points.len();
        let draw_n = n_pts.min(self.lidar_budget.max(1_000));
        let pt_r = (self.lidar_point_size * 0.5).max(0.75);
        let use_rects = draw_n > 12_000 && pt_r <= 1.6;
        let hover_pos = resp.hover_pos().filter(|hp| rect.contains(*hp));
        let mut best_hover: Option<(f32, Pos2, [f32; 4])> = None;

        for i in 0..draw_n {
            let idx = if draw_n == n_pts { i } else { (i * n_pts) / draw_n };
            let p = &scan.points[idx];
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                continue;
            }
            let Some(sp) = proj.project([p[0], p[1], p[2]]) else {
                continue;
            };
            if !rect.contains(sp) {
                continue;
            }
            let val = self.lidar_color.eval(p);
            let col = eval_sensor_color(val, c_lo, c_hi, cfg_snap);
            if use_rects {
                let r = Rect::from_center_size(sp, Vec2::splat(pt_r * 2.0));
                painter.rect_filled(r, 0.0, col);
            } else {
                painter.circle_filled(sp, pt_r, col);
            }
            if let Some(hp) = hover_pos {
                let d2 = (sp - hp).length_sq();
                if d2 < 100.0 && best_hover.is_none_or(|(bd2, _, _)| d2 < bd2) {
                    best_hover = Some((d2, sp, *p));
                }
            }
        }

        // Corner tri-axis orientation gizmo moved up to bottom - 66 so it never collides with hint pill
        draw_axes_triad(&painter, Pos2::new(rect.left() + 42.0, rect.bottom() - 66.0), &proj, dark);

        // Interactive colorbar legend on right edge.
        if legend_reserve > 0.0 && stats.count > 0 {
            let is_len = matches!(self.lidar_color, LidarColorMode::HeightZ | LidarColorMode::Range);
            let (lo_disp, hi_disp, label) = if is_len {
                let lbl = match self.lidar_color {
                    LidarColorMode::HeightZ => format!("height Z [{}]", u_m.shown),
                    _ => format!("range [{}]", u_m.shown),
                };
                (u_m.v(c_lo as f64) as f32, u_m.v(c_hi as f64) as f32, lbl)
            } else {
                (c_lo, c_hi, "intensity [-]".to_string())
            };
            viewkit::legend_interactive(
                ui,
                &painter,
                rect,
                ui.make_persistent_id(("sens_lidar_leg", case_idx, sensor_idx)),
                &label,
                lo_disp,
                hi_disp,
                &mut self.lidar_scale,
                &|vd| {
                    let raw = if is_len && u_m.a.abs() > 1e-18 { ((vd as f64 - u_m.b) / u_m.a) as f32 } else { vd };
                    eval_sensor_color(raw, c_lo, c_hi, cfg_snap)
                },
            );
        }

        // Top-left title & bottom-left scrim hint pill.
        let shown_note = if draw_n < n_pts { format!(" (showing {draw_n}/{n_pts})") } else { String::new() };
        let tf_lidar = viewkit::TimeFormat::for_span(
            scans.first().map_or(0.0, |x| x.t),
            scans.last().map_or(0.0, |x| x.t),
            scans.len(),
        );
        painter.text(
            rect.left_top() + Vec2::new(10.0, 8.0),
            Align2::LEFT_TOP,
            format!("{comp} · {} · t = {}{shown_note}", self.lidar_mode.label(), tf_lidar.fmt_with_unit(scan.t)),
            FontId::monospace(12.0),
            tc.gamma_multiply(0.85),
        );
        let hint = if self.lidar_mode == LidarViewMode::Orbit3D {
            "drag: orbit · shift/right-drag: pan · scroll: zoom · double-click: reset"
        } else {
            "drag: pan · scroll: zoom · double-click: reset"
        };
        let hint_g = painter.layout_no_wrap(hint.to_string(), FontId::proportional(theme::FONT_MIN), weak);
        let hint_pill = Rect::from_min_size(
            Pos2::new(rect.left() + 8.0, rect.bottom() - hint_g.size().y - 10.0),
            hint_g.size() + Vec2::new(10.0, 4.0),
        );
        painter.rect_filled(hint_pill, CornerRadius::same(theme::R_SM), theme::scrim_fill(dark));
        painter.rect_stroke(
            hint_pill,
            CornerRadius::same(theme::R_SM),
            Stroke::new(1.0, theme::popover_stroke(dark)),
            StrokeKind::Inside,
        );
        painter.galley(hint_pill.min + Vec2::new(5.0, 2.0), hint_g, weak);

        // LiDAR hover point readout
        if let (Some(hp), Some((_, sp, p))) = (hover_pos, best_hover) {
            let range = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() as f64;
            painter.circle_stroke(sp, (pt_r + 3.5).max(5.0), Stroke::new(1.5, theme::vp_select(dark)));
            let tip_txt = format!(
                "x = {}, y = {}, z = {}\nrange = {} · intensity = {}",
                fmt_unit(u_m.v(p[0] as f64), &u_m.shown),
                fmt_unit(u_m.v(p[1] as f64), &u_m.shown),
                fmt_unit(u_m.v(p[2] as f64), &u_m.shown),
                fmt_unit(u_m.v(range), &u_m.shown),
                fmt2(p[3] as f64),
            );
            viewkit::tip(&painter, rect, hp, &tip_txt, dark);
        }
    }

    // ------------------------------------------------------------------ Animation Viewer helpers

    /// Compact sidebar controls rendered in the Animation Viewer whenever `has_data(r)` is true.
    pub fn anim_controls(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        if !has_data(r) {
            return;
        }
        let has_lidar = r.sensor_raw.iter().any(|c| matches!(c.data, SensorRawData::Lidar(ref s) if !s.is_empty()));
        let cameras: Vec<(usize, &str)> = sorted_capture_indices(r)
            .into_iter()
            .filter_map(|i| {
                let c = &r.sensor_raw[i];
                let ok = matches!(
                    &c.data,
                    SensorRawData::CameraRgba(v) if !v.is_empty()
                ) || matches!(
                    &c.data,
                    SensorRawData::CameraDepth(v) if !v.is_empty()
                );
                ok.then_some((i, c.comp.as_str()))
            })
            .collect();

        if !has_lidar && cameras.is_empty() && !has_data(r) {
            return;
        }
        ui.separator();
        egui::CollapsingHeader::new(RichText::new("Sensors").strong())
            .id_salt("anim_sec_sensors")
            .default_open(false)
            .show(ui, |ui| {
                ui.checkbox(&mut self.show_3d_tags, "3D readout callout badges")
                    .on_hover_text("Display live numeric sensor badges anchored in the 3D scene");
                ui.checkbox(&mut self.show_3d_gizmos, "3D frustums, beams & triads")
                    .on_hover_text("Show camera viewing frustums, radar beams/blips, IMU RGB triads & GPS trajectories");
                if has_lidar {
                    ui.checkbox(&mut self.show_lidar_in_3d, "LiDAR point cloud in 3D")
                        .on_hover_text("Overlay nearest-in-time raw LiDAR XYZI returns as colored 3D dots");
                    if self.show_lidar_in_3d {
                        ui.horizontal_wrapped(|ui| {
                            ui.label("Color");
                            for c in [LidarColorMode::HeightZ, LidarColorMode::Range, LidarColorMode::Intensity] {
                                ui.selectable_value(&mut self.anim_lidar_color, c, c.label());
                            }
                        });
                        ui.add(
                            egui::Slider::new(&mut self.anim_lidar_dot_size, 1.0..=6.0).text("dot px").max_decimals(1),
                        );
                    }
                }

                if !cameras.is_empty() {
                    ui.horizontal_wrapped(|ui| {
                        ui.checkbox(&mut self.show_camera_pip, "Camera PiP preview")
                            .on_hover_text("Show a picture-in-picture preview of the active raw camera");
                        if self.show_camera_pip {
                            let pip_btn = ui
                                .add(icons::button(icons::ui::SLIDERS, "PiP…"))
                                .on_hover_text("Configure PiP corner placement and size");
                            egui::Popup::from_toggle_button_response(&pip_btn)
                                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                                .show(|ui| {
                                    ui.set_min_width(190.0);
                                    ui.label(RichText::new("Camera PiP").strong());
                                    ui.separator();
                                    ui.horizontal(|ui| {
                                        ui.label("Corner:");
                                        egui::ComboBox::from_id_salt("anim_pip_corner")
                                            .selected_text(self.pip_corner.label())
                                            .show_ui(ui, |ui| {
                                                for c in [
                                                    PipCorner::BottomRight,
                                                    PipCorner::BottomLeft,
                                                    PipCorner::TopRight,
                                                    PipCorner::TopLeft,
                                                ] {
                                                    ui.selectable_value(&mut self.pip_corner, c, c.label());
                                                }
                                            });
                                    });
                                    ui.add(
                                        egui::Slider::new(&mut self.pip_scale, 0.6..=1.5).text("size").max_decimals(2),
                                    );
                                });
                        }
                    });
                    if self.show_camera_pip && cameras.len() > 1 {
                        let cur_idx = self
                            .pip_sensor_idx
                            .filter(|i| cameras.iter().any(|(ci, _)| ci == i))
                            .unwrap_or(cameras[0].0);
                        let cur_name = r.sensor_raw.get(cur_idx).map(|c| c.comp.as_str()).unwrap_or("Camera");
                        ui.horizontal_wrapped(|ui| {
                            ui.label("PiP");
                            egui::ComboBox::from_id_salt("anim_sensor_pip")
                                .selected_text(cur_name)
                                .width(120.0)
                                .show_ui(ui, |ui| {
                                    for &(ci, name) in &cameras {
                                        if ui.selectable_label(cur_idx == ci, name).clicked() {
                                            self.pip_sensor_idx = Some(ci);
                                        }
                                    }
                                });
                        });
                    }
                }
            });
    }

    /// Produces colored 3D LiDAR world-space points, Radar target blips/rays, camera viewing
    /// frustums, IMU RGB triads, GPS trajectory ribbons, and toggleable live readout callout badges.
    pub fn anim_overlay(
        &mut self,
        r: &CaseResult,
        snap: &Snapshot,
        t_now: f64,
        cm: &dyn Fn(f32) -> Color32,
    ) -> SensorAnimOverlay {
        self.sync_anim_time(t_now);
        let mut out = SensorAnimOverlay::default();
        let mut b_lo = [f64::INFINITY; 3];
        let mut b_hi = [f64::NEG_INFINITY; 3];
        let mut expand_bounds = |pos: [f64; 3]| {
            if pos.iter().all(|x| x.is_finite()) {
                for k in 0..3 {
                    b_lo[k] = b_lo[k].min(pos[k]);
                    b_hi[k] = b_hi[k].max(pos[k]);
                }
            }
        };

        // Helper: resolve sensor world pose from explicit scan pose or fallback to host body + mount transform
        let body_mount_pose = |cap: &SensorRawCapture| -> Option<([f64; 3], [f64; 4])> {
            if cap.body_idx >= 0
                && let Some(b) = snap.bodies.get(cap.body_idx as usize)
            {
                let bp = [b[0] as f64, b[1] as f64, b[2] as f64];
                let bq = [b[3] as f64, b[4] as f64, b[5] as f64, b[6] as f64];
                let wp = v_add(bp, q_rot(bq, cap.mount_offset));
                let wq = q_mul(bq, cap.mount_quat);
                Some((wp, wq))
            } else {
                None
            }
        };

        // 1. LiDAR world-transformed point clouds
        if self.show_lidar_in_3d && !r.sensor_raw.is_empty() {
            let mut active_scans: Vec<(&SensorRawCapture, &LidarPointCloud)> = Vec::new();
            let mut total_pts = 0usize;
            for cap in &r.sensor_raw {
                if let SensorRawData::Lidar(scans) = &cap.data
                    && let Some(fi) = nearest_lidar_scan(scans, t_now)
                    && !scans[fi].points.is_empty()
                {
                    total_pts += scans[fi].points.len();
                    active_scans.push((cap, &scans[fi]));
                }
            }
            if total_pts > 0 {
                let target_n = total_pts.min(ANIM_LIDAR_MAX_PTS);
                let color_mode = self.anim_lidar_color;
                let mut sampled: Vec<([f64; 3], f32)> = Vec::with_capacity(target_n);
                let mut v_min = f32::INFINITY;
                let mut v_max = f32::NEG_INFINITY;
                let mut global_cursor = 0usize;
                let mut next_emit = 0usize;
                let mut emitted = 0usize;
                for (cap, scan) in &active_scans {
                    let has_scan_pose = scan.sensor_pos.iter().any(|&x| x.abs() > 1e-12)
                        || (scan.sensor_quat[0] - 1.0).abs() > 1e-6
                        || scan.sensor_quat[1..4].iter().any(|&x| x.abs() > 1e-6);
                    let (spos, squat) = if has_scan_pose {
                        (scan.sensor_pos, scan.sensor_quat)
                    } else {
                        body_mount_pose(cap).unwrap_or(([0.0; 3], [1.0, 0.0, 0.0, 0.0]))
                    };
                    if self.show_3d_gizmos {
                        out.dots.push((spos, Color32::from_rgb(34, 197, 94), 6.0));
                        expand_bounds(spos);
                    }
                    for p in &scan.points {
                        let take = if target_n == total_pts {
                            true
                        } else if emitted < target_n && global_cursor == next_emit {
                            emitted += 1;
                            next_emit = (emitted * total_pts) / target_n;
                            true
                        } else {
                            false
                        };
                        global_cursor += 1;
                        if !take || !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                            continue;
                        }
                        let local = [p[0] as f64, p[1] as f64, p[2] as f64];
                        let world = v_add(spos, q_rot(squat, local));
                        let val = color_mode.eval(p);
                        if val.is_finite() {
                            v_min = v_min.min(val);
                            v_max = v_max.max(val);
                        }
                        expand_bounds(world);
                        sampled.push((world, val));
                    }
                }
                if !sampled.is_empty() {
                    let (lo, hi) = safe_range(v_min, v_max);
                    let span = hi - lo;
                    let dot_size = self.anim_lidar_dot_size.clamp(1.0, 8.0);
                    out.dots.extend(sampled.into_iter().map(|(pos, val)| {
                        let t = if val.is_finite() { ((val - lo) / span).clamp(0.0, 1.0) } else { 0.0 };
                        (pos, cm(t), dot_size)
                    }));
                    out.legend = Some((color_mode.legend_label("LiDAR "), lo, hi));
                }
            }
        }

        // 2. Radar target blips & subtle scan rays / FOV fan + camera wireframe viewing frustums
        if self.show_3d_gizmos {
            for cap in &r.sensor_raw {
                match &cap.data {
                    SensorRawData::Radar(scans) => {
                        if let Some(fi) = nearest_radar_scan(scans, t_now) {
                            let scan = &scans[fi];
                            let (spos, squat) = if scan.sensor_pos.iter().any(|&x| x.abs() > 1e-12) {
                                (scan.sensor_pos, scan.sensor_quat)
                            } else {
                                body_mount_pose(cap).unwrap_or(([0.0; 3], [1.0, 0.0, 0.0, 0.0]))
                            };
                            let range_len = if cap.max_range > 0.0 { (cap.max_range * 0.25).min(8.0) } else { 3.0 };
                            let half_fov = (cap.fov_deg.max(20.0) * 0.5).to_radians();
                            let l_ray = v_add(spos, q_rot(squat, [range_len * half_fov.cos(), range_len * half_fov.sin(), 0.0]));
                            let r_ray = v_add(spos, q_rot(squat, [range_len * half_fov.cos(), -range_len * half_fov.sin(), 0.0]));
                            let fan_col = Color32::from_rgba_unmultiplied(245, 158, 11, 140);
                            out.lines3d.push((spos, l_ray, fan_col));
                            out.lines3d.push((spos, r_ray, fan_col));
                            out.lines3d.push((l_ray, r_ray, fan_col));
                            for tgt in &scan.targets {
                                let wp = [tgt.world_pos[0] as f64, tgt.world_pos[1] as f64, tgt.world_pos[2] as f64];
                                let col = if tgt.radial_speed_m_s < -0.5 {
                                    Color32::from_rgb(239, 68, 68)
                                } else {
                                    Color32::from_rgb(245, 158, 11)
                                };
                                out.dots.push((wp, col, 6.5));
                                out.lines3d.push((spos, wp, col.gamma_multiply(0.35)));
                                expand_bounds(wp);
                            }
                        }
                    }
                    SensorRawData::CameraRgba(_) | SensorRawData::CameraDepth(_) => {
                        if let Some((spos, squat)) = body_mount_pose(cap) {
                            let d = (r.size.max(0.5) * 0.22).clamp(0.18, 1.8);
                            let aspect = if cap.aspect > 0.1 { cap.aspect } else { 4.0 / 3.0 };
                            let hw = d * (cap.fov_deg.clamp(15.0, 140.0) * 0.5).to_radians().tan();
                            let hh = hw / aspect;
                            let corners = [
                                v_add(spos, q_rot(squat, [d, hw, hh])),
                                v_add(spos, q_rot(squat, [d, -hw, hh])),
                                v_add(spos, q_rot(squat, [d, -hw, -hh])),
                                v_add(spos, q_rot(squat, [d, hw, -hh])),
                            ];
                            let col = Color32::from_rgba_unmultiplied(56, 189, 248, 210);
                            for i in 0..4 {
                                out.lines3d.push((spos, corners[i], col));
                                out.lines3d.push((corners[i], corners[(i + 1) % 4], col));
                            }
                            expand_bounds(spos);
                        }
                    }
                    SensorRawData::Lidar(_) => {}
                }
            }

            // IMU body-mounted RGB triads & GPS 3D trajectory ribbon from channels
            if let Some(b0) = snap.bodies.first() {
                let bp = [b0[0] as f64, b0[1] as f64, b0[2] as f64];
                let bq = [b0[3] as f64, b0[4] as f64, b0[5] as f64, b0[6] as f64];
                let has_imu = r.channels.iter().any(|c| {
                    let lc = c.comp.to_ascii_lowercase();
                    lc.contains("imu") || matches!(c.name.as_str(), "acceleration x" | "ax")
                });
                if has_imu {
                    let len = (r.size.max(0.4) * 0.18).clamp(0.12, 1.2);
                    out.lines3d.push((bp, v_add(bp, q_rot(bq, [len, 0.0, 0.0])), Color32::from_rgb(239, 68, 68)));
                    out.lines3d.push((bp, v_add(bp, q_rot(bq, [0.0, len, 0.0])), Color32::from_rgb(34, 197, 94)));
                    out.lines3d.push((bp, v_add(bp, q_rot(bq, [0.0, 0.0, len])), Color32::from_rgb(59, 130, 246)));
                }
            }
            if let (Some(ie), Some(in_), Some(iu)) = (
                r.channels.iter().position(|c| c.name == "east"),
                r.channels.iter().position(|c| c.name == "north"),
                r.channels.iter().position(|c| c.name == "up"),
            ) {
                let e = r.channel_cow(ie);
                let n = r.channel_cow(in_);
                let u = r.channel_cow(iu);
                let len = e.len().min(n.len()).min(u.len());
                if len >= 2 {
                    let step = (len / 200).max(1);
                    let mut pts = Vec::with_capacity(len / step + 1);
                    for k in (0..len).step_by(step) {
                        let p = [e[k], n[k], u[k]];
                        if p.iter().all(|x| x.is_finite()) {
                            pts.push(p);
                            expand_bounds(p);
                        }
                    }
                    if pts.len() >= 2 {
                        out.polylines.push((pts, Color32::from_rgb(16, 185, 129), 2.2));
                    }
                }
            }
        }

        // 3. Toggleable live 3D sensor readout callout badges (at most 1 concise badge per sensor component).
        if self.show_3d_tags {
            let t_arr = r.time_cow();
            let k = nearest_by_time(&t_arr, t_now, |&x| x).unwrap_or(0);
            let mut seen_comps: Vec<&str> = Vec::new();
            for (ci, ch) in r.channels.iter().enumerate() {
                if seen_comps.len() >= 5 {
                    break;
                }
                if !is_sensor_or_probe_channel(&ch.comp, &ch.name) {
                    continue;
                }
                if seen_comps.contains(&ch.comp.as_str()) {
                    continue;
                }
                // Skip auxiliary sample timestamps when showing live readout badges.
                if ch.name.contains("sample time") || ch.unit == "s" {
                    continue;
                }
                let val = r.channel_at(ci, k).unwrap_or(f64::NAN);
                if !val.is_finite() {
                    continue;
                }
                let is_lin_accel = (ch.name.contains("accel") || ch.name == "ax")
                    && matches!(ch.unit.as_str(), "m/s²" | "m/s^2");
                let peak = channel_peak_abs(r, ci);
                let short_lbl = if is_lin_accel {
                    let g_fmt = LiveNumFormat::for_scale((peak / 9.80665).max(1.0), true);
                    format!("{} · {}: {} g", ch.comp, ch.name, g_fmt.fmt(val / 9.80665))
                } else {
                    let v_fmt = LiveNumFormat::for_scale(peak.max(1e-2), true);
                    format!("{} · {}: {} {}", ch.comp, ch.name, v_fmt.fmt(val), ch.unit)
                };
                seen_comps.push(ch.comp.as_str());
                out.tags.push((None, short_lbl, Color32::from_rgb(56, 189, 248)));
            }
        }

        if b_lo[0].is_finite() {
            out.bounds = Some((b_lo, b_hi));
        }
        out
    }

    /// Draws a translucent bottom-right Picture-in-Picture camera thumbnail inside `rect` in the
    /// Animation Viewer when `show_camera_pip` is enabled.
    pub fn draw_camera_pip(&mut self, ui: &mut egui::Ui, rect: Rect, r: &CaseResult, case_idx: usize, t_now: f64) {
        self.sync_anim_time(t_now);
        if !self.show_camera_pip || rect.width() < 180.0 || rect.height() < 140.0 {
            return;
        }
        let Some(cap_idx) = self.pick_pip_camera(r) else {
            return;
        };
        let cap = &r.sensor_raw[cap_idx];
        let raw_ptr = r.sensor_raw.as_ptr() as usize;

        let (tex_id, w, h, frame_t, tag) = match &cap.data {
            SensorRawData::CameraRgba(frames) => {
                let Some(fi) = nearest_rgba_frame(frames, t_now) else {
                    return;
                };
                let fr = &frames[fi];
                let (w, h) = (fr.width as usize, fr.height as usize);
                if w == 0 || h == 0 || fr.rgba.len() != w.saturating_mul(h).saturating_mul(4) {
                    return;
                }
                let key: TexKey = (case_idx, cap_idx, fi, 0, raw_ptr);
                let id = self.ensure_rgba_texture(ui.ctx(), key, fr, true);
                (id, w, h, fr.t, "RGBA")
            }
            SensorRawData::CameraDepth(frames) => {
                let Some(fi) = nearest_depth_frame(frames, t_now) else {
                    return;
                };
                let fr = &frames[fi];
                let (w, h) = (fr.width as usize, fr.height as usize);
                if w == 0 || h == 0 || fr.depth.len() != w.saturating_mul(h) {
                    return;
                }
                let (d_lo, d_hi) = depth_min_max(&fr.depth);
                let key: TexKey = (case_idx, cap_idx, fi, 1, raw_ptr);
                let id = self.ensure_depth_texture(ui.ctx(), key, fr, d_lo, d_hi, true);
                (id, w, h, fr.t, "Depth")
            }
            SensorRawData::Lidar(_) | SensorRawData::Radar(_) => return,
        };

        let dark = ui.visuals().dark_mode;
        let pad = 6.0;
        let hdr_h = 18.0;
        let sc = self.pip_scale.clamp(0.6, 1.5);
        let max_img_w = (rect.width() * 0.27 * sc).clamp(110.0, (rect.width() * 0.48).max(120.0));
        let max_img_h = (rect.height() * 0.32 * sc).clamp(68.0, (rect.height() * 0.48).max(80.0));
        let aspect = (w as f32 / h as f32).clamp(0.25, 4.0);
        let (img_w, img_h) = if max_img_w / aspect <= max_img_h {
            (max_img_w, max_img_w / aspect)
        } else {
            (max_img_h * aspect, max_img_h)
        };
        let box_w = img_w + 2.0 * pad;
        let box_h = img_h + hdr_h + 2.0 * pad;
        let margin_x = 12.0;
        let margin_b = 26.0;
        let margin_t = 32.0;
        let card_min = match self.pip_corner {
            PipCorner::BottomRight => Pos2::new(rect.right() - margin_x - box_w, rect.bottom() - margin_b - box_h),
            PipCorner::BottomLeft => Pos2::new(rect.left() + margin_x, rect.bottom() - margin_b - box_h),
            PipCorner::TopRight => Pos2::new(rect.right() - margin_x - box_w, rect.top() + margin_t),
            PipCorner::TopLeft => Pos2::new(rect.left() + margin_x, rect.top() + margin_t),
        };
        let card = Rect::from_min_size(card_min, Vec2::new(box_w, box_h));
        if !rect.contains_rect(card) {
            return;
        }

        let painter = ui.painter().with_clip_rect(rect);
        let (_, fg, _) = viewkit::theme(dark);
        let border = theme::popover_stroke(dark);
        painter.rect_filled(card, CornerRadius::same(theme::R_MD), theme::scrim_fill(dark));
        painter.rect_stroke(card, CornerRadius::same(theme::R_MD), Stroke::new(1.0, border), StrokeKind::Inside);

        let hdr_rect = Rect::from_min_size(
            Pos2::new(card.left() + pad, card.top() + pad),
            Vec2::new((box_w - 2.0 * pad).max(16.0), hdr_h),
        );
        let hdr_painter = painter.with_clip_rect(hdr_rect);
        let title_font = FontId::monospace(theme::FONT_MIN);
        let pip_n = r.sample_count().max(2);
        let pip_tf = viewkit::TimeFormat::for_span(
            r.time_at(0).unwrap_or(0.0),
            r.time_at(pip_n.saturating_sub(1)).unwrap_or(frame_t).max(frame_t),
            pip_n,
        );
        let mut title = format!("{} · {tag} · {}", cap.comp, pip_tf.fmt_with_unit(frame_t));
        let mut g = hdr_painter.layout_no_wrap(title.clone(), title_font.clone(), fg);
        if g.size().x > hdr_rect.width() {
            while !title.is_empty() {
                title.pop();
                let cand = hdr_painter.layout_no_wrap(format!("{title}…"), title_font.clone(), fg);
                if cand.size().x <= hdr_rect.width() || title.len() <= 3 {
                    g = cand;
                    break;
                }
            }
        }
        hdr_painter.galley(Pos2::new(hdr_rect.left(), hdr_rect.center().y - 0.5 * g.size().y), g, fg);

        let img_rect =
            Rect::from_min_size(Pos2::new(card.left() + pad, card.top() + pad + hdr_h), Vec2::new(img_w, img_h));
        painter.image(tex_id, img_rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        painter.rect_stroke(
            img_rect,
            CornerRadius::same(2),
            Stroke::new(0.75, border.gamma_multiply(0.7)),
            StrokeKind::Outside,
        );
    }

    // ------------------------------------------------------------------ internal helpers

    fn pick_pip_camera(&self, r: &CaseResult) -> Option<usize> {
        let is_nonempty_cam = |idx: usize| -> bool {
            r.sensor_raw.get(idx).is_some_and(|c| match &c.data {
                SensorRawData::CameraRgba(v) => !v.is_empty(),
                SensorRawData::CameraDepth(v) => !v.is_empty(),
                SensorRawData::Lidar(_) | SensorRawData::Radar(_) => false,
            })
        };
        if let Some(i) = self.pip_sensor_idx
            && is_nonempty_cam(i)
        {
            return Some(i);
        }
        sorted_capture_indices(r).into_iter().find(|&i| is_nonempty_cam(i))
    }

    fn ensure_rgba_texture(
        &mut self,
        ctx: &egui::Context,
        key: TexKey,
        frame: &CameraRgbaFrame,
        pip: bool,
    ) -> egui::TextureId {
        let slot = if pip { &mut self.pip_tex } else { &mut self.tex };
        if let Some((k, h)) = slot
            && *k == key
        {
            return h.id();
        }
        let w = frame.width as usize;
        let h = frame.height as usize;
        let img = egui::ColorImage::from_rgba_unmultiplied([w, h], &frame.rgba);
        let opts =
            if !pip && w <= 128 && h <= 128 { egui::TextureOptions::NEAREST } else { egui::TextureOptions::LINEAR };
        let name = if pip { "omp_sensor_camera_pip" } else { "omp_sensor_camera_main" };
        let handle = ctx.load_texture(name, img, opts);
        let id = handle.id();
        *slot = Some((key, handle));
        id
    }

    fn ensure_depth_texture_cfg(
        &mut self,
        ctx: &egui::Context,
        key: TexKey,
        frame: &CameraDepthFrame,
        d_min: f32,
        d_max: f32,
        cfg: ColorScaleCfg,
        pip: bool,
    ) -> egui::TextureId {
        if !pip {
            if let Some((k, h)) = &self.tex
                && *k == key
                && self.tex_depth_cfg == Some(cfg)
            {
                return h.id();
            }
            let w = frame.width as usize;
            let h = frame.height as usize;
            let rgba = build_depth_rgba_cfg(frame, d_min, d_max, cfg);
            let img = egui::ColorImage::from_rgba_unmultiplied([w, h], &rgba);
            let opts = if w <= 128 && h <= 128 { egui::TextureOptions::NEAREST } else { egui::TextureOptions::LINEAR };
            let handle = ctx.load_texture("omp_sensor_depth_main", img, opts);
            let id = handle.id();
            self.tex = Some((key, handle));
            self.tex_depth_cfg = Some(cfg);
            return id;
        }
        self.ensure_depth_texture(ctx, key, frame, d_min, d_max, true)
    }

    fn ensure_depth_texture(
        &mut self,
        ctx: &egui::Context,
        key: TexKey,
        frame: &CameraDepthFrame,
        d_min: f32,
        d_max: f32,
        pip: bool,
    ) -> egui::TextureId {
        let slot = if pip { &mut self.pip_tex } else { &mut self.tex };
        if let Some((k, h)) = slot
            && *k == key
        {
            return h.id();
        }
        let w = frame.width as usize;
        let h = frame.height as usize;
        let rgba = build_depth_rgba(frame, d_min, d_max);
        let img = egui::ColorImage::from_rgba_unmultiplied([w, h], &rgba);
        let opts =
            if !pip && w <= 128 && h <= 128 { egui::TextureOptions::NEAREST } else { egui::TextureOptions::LINEAR };
        let name = if pip { "omp_sensor_depth_pip" } else { "omp_sensor_depth_main" };
        let handle = ctx.load_texture(name, img, opts);
        let id = handle.id();
        *slot = Some((key, handle));
        id
    }

    fn save_rgba_png(&mut self, comp: &str, frame_idx: usize, width: u32, height: u32, rgba: &[u8]) {
        let safe_name: String =
            comp.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect();
        let default_file = format!("{safe_name}_frame_{frame_idx:04}.png");
        let Some(path) =
            viewkit::save_dialog("PNG image", &["png"], &default_file)
        else {
            return;
        };
        match image::save_buffer(&path, rgba, width, height, image::ExtendedColorType::Rgba8) {
            Ok(()) => {
                self.status_msg = Some((true, format!("Saved {}", path.display())));
            }
            Err(e) => {
                self.status_msg = Some((false, format!("Failed to save PNG: {e}")));
            }
        }
    }

    fn save_lidar_csv(&mut self, comp: &str, scan_idx: usize, scan: &LidarPointCloud) {
        let safe_name: String =
            comp.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect();
        let default_file = format!("{safe_name}_scan_{scan_idx:04}.csv");
        let Some(path) =
            viewkit::save_dialog("CSV point cloud", &["csv"], &default_file)
        else {
            return;
        };
        let mut out = String::from("x_m,y_m,z_m,range_m,intensity\n");
        for p in &scan.points {
            if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
                let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                let inten = if p[3].is_finite() { p[3] } else { 0.0 };
                out.push_str(&format!("{},{},{},{},{}\n", p[0], p[1], p[2], r, inten));
            }
        }
        match std::fs::write(&path, out) {
            Ok(()) => self.status_msg = Some((true, format!("Saved {}", path.display()))),
            Err(e) => self.status_msg = Some((false, format!("Failed to save CSV: {e}"))),
        }
    }

    fn save_lidar_ply(&mut self, comp: &str, scan_idx: usize, scan: &LidarPointCloud) {
        let safe_name: String =
            comp.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect();
        let default_file = format!("{safe_name}_scan_{scan_idx:04}.ply");
        let Some(path) =
            viewkit::save_dialog("PLY point cloud", &["ply"], &default_file)
        else {
            return;
        };
        let valid: Vec<&[f32; 4]> =
            scan.points.iter().filter(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite()).collect();
        let mut out = format!(
            "ply\nformat ascii 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty float intensity\nend_header\n",
            valid.len()
        );
        for p in valid {
            let inten = if p[3].is_finite() { p[3] } else { 0.0 };
            out.push_str(&format!("{} {} {} {}\n", p[0], p[1], p[2], inten));
        }
        match std::fs::write(&path, out) {
            Ok(()) => self.status_msg = Some((true, format!("Saved {}", path.display()))),
            Err(e) => self.status_msg = Some((false, format!("Failed to save PLY: {e}"))),
        }
    }
}

// ------------------------------------------------------------------ pure data & math helpers

fn sorted_capture_indices(r: &CaseResult) -> Vec<usize> {
    let mut order: Vec<usize> = (0..r.sensor_raw.len()).collect();
    order.sort_by(|&a, &b| r.sensor_raw[a].comp.cmp(&r.sensor_raw[b].comp).then_with(|| a.cmp(&b)));
    order
}

fn capture_badge(data: &SensorRawData, dark: bool) -> (&'static str, Color32) {
    match data {
        SensorRawData::CameraRgba(_) => ("Camera RGBA", theme::info(dark)),
        SensorRawData::CameraDepth(_) => ("Camera depth", theme::subassembly(dark)),
        SensorRawData::Lidar(_) => ("LiDAR XYZI", theme::success(dark)),
        SensorRawData::Radar(_) => ("Radar doppler", theme::warn(dark)),
    }
}

fn safe_range(lo: f32, hi: f32) -> (f32, f32) {
    if !lo.is_finite() || !hi.is_finite() {
        return (0.0, 1.0);
    }
    if (hi - lo).abs() < 1e-6 * hi.abs().max(1.0) {
        let pad = 0.5_f32.max(hi.abs() * 0.05);
        (lo - pad, hi + pad)
    } else {
        (lo, hi)
    }
}

fn fit_aspect_rect(bounds: Rect, w: f32, h: f32) -> Rect {
    if bounds.width() <= 0.0 || bounds.height() <= 0.0 || w <= 0.0 || h <= 0.0 {
        return bounds;
    }
    let scale = (bounds.width() / w).min(bounds.height() / h);
    let size = Vec2::new(w * scale, h * scale);
    Rect::from_center_size(bounds.center(), size)
}

fn nearest_by_time<T>(slice: &[T], t_now: f64, get_t: impl Fn(&T) -> f64) -> Option<usize> {
    if slice.is_empty() {
        return None;
    }
    // Captures are chronological; partition_point gives O(log N) lookup.
    let idx = slice.partition_point(|x| get_t(x) < t_now);
    if idx == 0 {
        return Some(0);
    }
    if idx >= slice.len() {
        return Some(slice.len() - 1);
    }
    let d_prev = (t_now - get_t(&slice[idx - 1])).abs();
    let d_next = (get_t(&slice[idx]) - t_now).abs();
    Some(if d_prev <= d_next { idx - 1 } else { idx })
}

fn nearest_rgba_frame(frames: &[CameraRgbaFrame], t_now: f64) -> Option<usize> {
    nearest_by_time(frames, t_now, |f| f.t)
}

fn nearest_depth_frame(frames: &[CameraDepthFrame], t_now: f64) -> Option<usize> {
    nearest_by_time(frames, t_now, |f| f.t)
}

fn nearest_lidar_scan(scans: &[LidarPointCloud], t_now: f64) -> Option<usize> {
    nearest_by_time(scans, t_now, |s| s.t)
}

fn nearest_capture_frame(cap: &SensorRawCapture, t_now: f64) -> Option<usize> {
    match &cap.data {
        SensorRawData::CameraRgba(v) => nearest_rgba_frame(v, t_now),
        SensorRawData::CameraDepth(v) => nearest_depth_frame(v, t_now),
        SensorRawData::Lidar(v) => nearest_lidar_scan(v, t_now),
        SensorRawData::Radar(v) => nearest_radar_scan(v, t_now),
    }
}

fn nearest_radar_scan(scans: &[RadarScanFrame], t_now: f64) -> Option<usize> {
    nearest_by_time(scans, t_now, |s| s.t)
}

fn nearest_vision_overlay<'a>(overlays: &'a [VisionOverlayFrame], t_now: f64) -> Option<&'a VisionOverlayFrame> {
    let idx = nearest_by_time(overlays, t_now, |o| o.t)?;
    overlays.get(idx)
}

fn compute_rgba_stats(frame: &CameraRgbaFrame) -> RgbaStats {
    let n = frame.rgba.len() / 4;
    if n == 0 {
        return RgbaStats { mean_r: 0.0, mean_g: 0.0, mean_b: 0.0, mean_luma: 0.0, min_luma: 0.0, max_luma: 0.0 };
    }
    let (mut sr, mut sg, mut sb, mut sy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut lo_y, mut hi_y) = (f64::INFINITY, f64::NEG_INFINITY);
    for px in frame.rgba.chunks_exact(4) {
        let (r, g, b) = (px[0] as f64, px[1] as f64, px[2] as f64);
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        sr += r;
        sg += g;
        sb += b;
        sy += y;
        lo_y = lo_y.min(y);
        hi_y = hi_y.max(y);
    }
    let nf = n as f64;
    RgbaStats {
        mean_r: sr / nf,
        mean_g: sg / nf,
        mean_b: sb / nf,
        mean_luma: sy / nf,
        min_luma: if lo_y.is_finite() { lo_y } else { 0.0 },
        max_luma: if hi_y.is_finite() { hi_y } else { 0.0 },
    }
}

fn depth_min_max(depth: &[f32]) -> (f32, f32) {
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for &d in depth {
        if d.is_finite() && d >= 0.0 {
            lo = lo.min(d);
            hi = hi.max(d);
        }
    }
    if lo.is_finite() { (lo, hi) } else { (0.0, 1.0) }
}

fn compute_depth_stats(frame: &CameraDepthFrame) -> DepthStats {
    let total = frame.depth.len();
    let mut finite: Vec<f32> = frame.depth.iter().copied().filter(|d| d.is_finite() && *d >= 0.0).collect();
    let valid = finite.len();
    if valid == 0 {
        return DepthStats { min: 0.0, median: 0.0, max: 1.0, valid: 0, total };
    }
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for &d in &finite {
        lo = lo.min(d);
        hi = hi.max(d);
    }
    let mid = valid / 2;
    let (_, med_ref, _) = finite.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let median = *med_ref;
    DepthStats { min: lo, median, max: hi, valid, total }
}

fn eval_sensor_color(val: f32, lo: f32, hi: f32, cfg: ColorScaleCfg) -> Color32 {
    let t = if !val.is_finite() {
        0.0
    } else if cfg.log_scale {
        let lo_p = lo.max(1e-6).ln();
        let hi_p = hi.max(lo.max(1e-6) * 1.05).ln();
        ((val.max(1e-6).ln() - lo_p) / (hi_p - lo_p).max(1e-6)).clamp(0.0, 1.0)
    } else {
        ((val - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0)
    };
    let cmap = if cfg.auto_cmap { Colormap::Viridis } else { cfg.cmap };
    let c = cmap.eval(t as f64);
    Color32::from_rgb(c[0], c[1], c[2])
}

fn build_depth_rgba_cfg(frame: &CameraDepthFrame, d_min: f32, d_max: f32, cfg: ColorScaleCfg) -> Vec<u8> {
    let (lo, hi) = safe_range(d_min, d_max);
    let mut out = Vec::with_capacity(frame.depth.len().saturating_mul(4));
    for &d in &frame.depth {
        if d.is_finite() && d >= 0.0 {
            let c = eval_sensor_color(d, lo, hi, cfg);
            out.extend_from_slice(&[c.r(), c.g(), c.b(), 255]);
        } else {
            out.extend_from_slice(&[INVALID_DEPTH_RGB[0], INVALID_DEPTH_RGB[1], INVALID_DEPTH_RGB[2], 255]);
        }
    }
    out
}

fn build_depth_rgba(frame: &CameraDepthFrame, d_min: f32, d_max: f32) -> Vec<u8> {
    build_depth_rgba_cfg(frame, d_min, d_max, ColorScaleCfg { auto_cmap: true, ..ColorScaleCfg::default() })
}

fn compute_lidar_stats(scan: &LidarPointCloud) -> LidarStats {
    let mut count = 0usize;
    let mut min_xyz = [f32::INFINITY; 3];
    let mut max_xyz = [f32::NEG_INFINITY; 3];
    let mut min_range = f32::INFINITY;
    let mut max_range = f32::NEG_INFINITY;
    let mut min_intensity = f32::INFINITY;
    let mut max_intensity = f32::NEG_INFINITY;

    for p in &scan.points {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            continue;
        }
        count += 1;
        for k in 0..3 {
            min_xyz[k] = min_xyz[k].min(p[k]);
            max_xyz[k] = max_xyz[k].max(p[k]);
        }
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        min_range = min_range.min(r);
        max_range = max_range.max(r);
        if p[3].is_finite() {
            min_intensity = min_intensity.min(p[3]);
            max_intensity = max_intensity.max(p[3]);
        }
    }
    if count == 0 {
        return LidarStats {
            count: 0,
            min_xyz: [0.0; 3],
            max_xyz: [0.0; 3],
            min_range: 0.0,
            max_range: 1.0,
            min_intensity: 0.0,
            max_intensity: 1.0,
            center: [0.0; 3],
            radius: 5.0,
        };
    }
    let center = [0.5 * (min_xyz[0] + max_xyz[0]), 0.5 * (min_xyz[1] + max_xyz[1]), 0.5 * (min_xyz[2] + max_xyz[2])];
    let dx = 0.5 * (max_xyz[0] - min_xyz[0]);
    let dy = 0.5 * (max_xyz[1] - min_xyz[1]);
    let dz = 0.5 * (max_xyz[2] - min_xyz[2]);
    let radius = (dx * dx + dy * dy + dz * dz).sqrt().max(0.5);
    LidarStats {
        count,
        min_xyz,
        max_xyz,
        min_range,
        max_range,
        min_intensity: if min_intensity.is_finite() { min_intensity } else { 0.0 },
        max_intensity: if max_intensity.is_finite() { max_intensity } else { 1.0 },
        center,
        radius,
    }
}

// ------------------------------------------------------------------ LiDAR projection & canvas

struct LidarProj {
    mode: LidarViewMode,
    inner: viewkit::OrbitProjection,
}

impl LidarProj {
    fn new(
        mode: LidarViewMode,
        yaw: f32,
        pitch: f32,
        zoom: f32,
        center: [f32; 3],
        radius: f32,
        base_scale: f32,
        screen_center: Pos2,
    ) -> Self {
        let scale = base_scale * zoom;
        let inner = match mode {
            LidarViewMode::Orbit3D => {
                let cam_dist = (radius * 3.4).max(1.5);
                viewkit::OrbitProjection::perspective(yaw, pitch, center, 1.0, cam_dist, scale, screen_center)
            }
            LidarViewMode::TopXY => viewkit::OrbitProjection::ortho(
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                center,
                scale,
                screen_center,
            ),
            LidarViewMode::SideXZ => viewkit::OrbitProjection::ortho(
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, -1.0, 0.0],
                center,
                scale,
                screen_center,
            ),
        };
        Self { mode, inner }
    }

    #[inline]
    fn project(&self, p: [f32; 3]) -> Option<Pos2> {
        self.inner.project_checked(p, self.inner.cam_dist * 0.06)
    }

    #[inline]
    fn project_dir(&self, v: [f32; 3]) -> Vec2 {
        self.inner.project_dir(v)
    }
}

fn nice_grid_step(radius: f32) -> f32 {
    let raw = (radius / 4.0).max(0.05);
    let exp = 10.0_f32.powf(raw.log10().floor());
    let f = raw / exp;
    let m = if f <= 1.5 {
        1.0
    } else if f <= 3.5 {
        2.0
    } else if f <= 7.5 {
        5.0
    } else {
        10.0
    };
    m * exp
}

/// The "⋯" menu of a sensor card: its file exports.
fn card_menu(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    let button = egui::Button::new(icons::atom_sized(icons::ui::MORE, 13.0))
        .frame_when_inactive(false)
        .min_size(Vec2::new(20.0, 18.0));
    egui::containers::menu::MenuButton::from_button(button).ui(ui, add).0.on_hover_text("Export");
}

fn draw_lidar_grid(painter: &egui::Painter, proj: &LidarProj, center: [f32; 3], radius: f32, dark: bool) {
    let step = nice_grid_step(radius);
    let half = 6_i32;
    let grid_col = theme::vp_grid_minor(dark);
    let axis_col = theme::vp_grid_major(dark);

    let cx = (center[0] / step).round() * step;
    let cy = (center[1] / step).round() * step;
    let cz = (center[2] / step).round() * step;
    let extent = half as f32 * step;

    match proj.mode {
        LidarViewMode::Orbit3D | LidarViewMode::TopXY => {
            for i in -half..=half {
                let x = cx + i as f32 * step;
                let y = cy + i as f32 * step;
                let stroke_x = Stroke::new(1.0, if x.abs() < step * 0.25 { axis_col } else { grid_col });
                let stroke_y = Stroke::new(1.0, if y.abs() < step * 0.25 { axis_col } else { grid_col });
                if let (Some(a), Some(b)) = (proj.project([x, cy - extent, 0.0]), proj.project([x, cy + extent, 0.0])) {
                    painter.line_segment([a, b], stroke_x);
                }
                if let (Some(a), Some(b)) = (proj.project([cx - extent, y, 0.0]), proj.project([cx + extent, y, 0.0])) {
                    painter.line_segment([a, b], stroke_y);
                }
            }
        }
        LidarViewMode::SideXZ => {
            for i in -half..=half {
                let x = cx + i as f32 * step;
                let z = cz + i as f32 * step;
                let stroke_x = Stroke::new(1.0, if x.abs() < step * 0.25 { axis_col } else { grid_col });
                let stroke_z = Stroke::new(1.0, if z.abs() < step * 0.25 { axis_col } else { grid_col });
                if let (Some(a), Some(b)) = (proj.project([x, 0.0, cz - extent]), proj.project([x, 0.0, cz + extent])) {
                    painter.line_segment([a, b], stroke_x);
                }
                if let (Some(a), Some(b)) = (proj.project([cx - extent, 0.0, z]), proj.project([cx + extent, 0.0, z])) {
                    painter.line_segment([a, b], stroke_z);
                }
            }
        }
    }
}

fn draw_axes_triad(painter: &egui::Painter, origin: Pos2, proj: &LidarProj, dark: bool) {
    let len = 24.0_f32;
    let axes = [
        ([1.0, 0.0, 0.0], "X", theme::vp_axis(0, dark)),
        ([0.0, 1.0, 0.0], "Y", theme::vp_axis(1, dark)),
        ([0.0, 0.0, 1.0], "Z", theme::vp_axis(2, dark)),
    ];
    for (dir, label, col) in axes {
        let v = proj.project_dir(dir) * len;
        if v.length() < 2.0 {
            continue;
        }
        let tip = origin + v;
        painter.line_segment([origin, tip], Stroke::new(1.8, col));
        painter.text(tip + v.normalized() * 8.0, Align2::CENTER_CENTER, label, FontId::monospace(theme::FONT_MIN), col);
    }
    painter.circle_filled(origin, 2.0, theme::ink_primary(dark));
}

fn capture_time_bounds(cap: &SensorRawCapture, fi: usize) -> (f64, Option<f64>) {
    match &cap.data {
        SensorRawData::CameraRgba(v) => {
            let t = v.get(fi.min(v.len().saturating_sub(1))).map_or(0.0, |f| f.t);
            (t, v.last().map(|f| f.t))
        }
        SensorRawData::CameraDepth(v) => {
            let t = v.get(fi.min(v.len().saturating_sub(1))).map_or(0.0, |f| f.t);
            (t, v.last().map(|f| f.t))
        }
        SensorRawData::Lidar(v) => {
            let t = v.get(fi.min(v.len().saturating_sub(1))).map_or(0.0, |s| s.t);
            (t, v.last().map(|s| s.t))
        }
        SensorRawData::Radar(v) => {
            let t = v.get(fi.min(v.len().saturating_sub(1))).map_or(0.0, |s| s.t);
            (t, v.last().map(|s| s.t))
        }
    }
}

#[inline]
fn t_cur_fallback(t: f64) -> f64 {
    if t.is_finite() { t } else { 0.0 }
}

#[inline]
fn this_color(c: LidarColorMode) -> LidarColorMode {
    c
}

#[inline]
fn q_rot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if !n.is_finite() || n < 1e-12 {
        return v;
    }
    let (w, x, y, z) = (q[0] / n, q[1] / n, q[2] / n, q[3] / n);
    let tx = 2.0 * (y * v[2] - z * v[1]);
    let ty = 2.0 * (z * v[0] - x * v[2]);
    let tz = 2.0 * (x * v[1] - y * v[0]);
    [
        v[0] + w * tx + (y * tz - z * ty),
        v[1] + w * ty + (z * tx - x * tz),
        v[2] + w * tz + (x * ty - y * tx),
    ]
}

struct SensorTelemetryGroup {
    title: String,
    unit: String,
    traces: Vec<Trace>,
}

/// Groups all non-zero sensor/probe telemetry traces by physical unit (no single-unit filter or 4-trace cap).
fn collect_sensor_trace_groups(r: &CaseResult, dark: bool) -> Vec<SensorTelemetryGroup> {
    if r.sample_count() < 2 {
        return Vec::new();
    }
    let time = r.time_cow();
    let mut picked: Vec<usize> = Vec::new();
    let mut fallback: Vec<usize> = Vec::new();
    for (ci, ch) in r.channels.iter().enumerate() {
        if ch.comp.eq_ignore_ascii_case("Solver convergence") {
            continue;
        }
        let non_zero = if let Some(cs) = r.channel_summary(ci) {
            cs.finite_count > 0 && (cs.min.abs() > viewkit::NEAR_ZERO_TOL || cs.max.abs() > viewkit::NEAR_ZERO_TOL)
        } else {
            let v = r.channel_cow(ci);
            !v.is_empty() && !viewkit::is_near_zero_slice(&v)
        };
        if !non_zero {
            continue;
        }
        if is_sensor_or_probe_channel(&ch.comp, &ch.name) {
            picked.push(ci);
        } else if matches!(ch.unit.as_str(), "m/s²" | "rad/s" | "deg/s" | "m/s" | "m" | "N" | "N·m") {
            fallback.push(ci);
        }
    }
    let indices = if !picked.is_empty() { picked } else { fallback };
    let mut groups: Vec<SensorTelemetryGroup> = Vec::new();
    for ci in indices {
        let ch = &r.channels[ci];
        let vals = r.channel_cow(ci);
        if vals.is_empty() {
            continue;
        }
        let pts: Vec<[f64; 2]> = time.iter().zip(vals.iter()).map(|(&t, &y)| [t, y]).collect();
        let g = match groups.iter_mut().find(|g| g.unit == ch.unit) {
            Some(g) => g,
            None => {
                let title = match ch.unit.as_str() {
                    "m/s²" => "Acceleration",
                    "rad/s" | "deg/s" => "Angular rate",
                    "rpm" => "Tachometer speed",
                    "deg" => "Position (lat/lon)",
                    "m" => "Position / range",
                    "mm" => "Vision metrology length",
                    "mm²" => "Vision metrology area",
                    "N" => "Contact / reaction force",
                    "N·m" => "Contact / reaction torque",
                    "V" => "Voltage",
                    "A" => "Current",
                    "K" | "°C" => "Temperature",
                    "Pa" | "bar" | "kPa" => "Pressure",
                    _ => "Sensor telemetry",
                };
                groups.push(SensorTelemetryGroup { title: title.to_string(), unit: ch.unit.clone(), traces: Vec::new() });
                groups.last_mut().unwrap()
            }
        };
        let col = viewkit::pal_for(g.traces.len(), dark);
        g.traces.push(Trace { label: format!("{}: {}", ch.comp, ch.name), unit: ch.unit.clone(), pts, color: col });
    }
    groups
}

/// Full-run peak absolute value of channel `ci` (0.0 if empty or non-finite).
fn channel_peak_abs(r: &CaseResult, ci: usize) -> f64 {
    r.channel_summary(ci)
        .filter(|cs| cs.finite_count > 0)
        .map(|cs| cs.min.abs().max(cs.max.abs()))
        .filter(|p| p.is_finite())
        .unwrap_or(0.0)
}

/// Compact bordered instrument card for side-by-side wrapping inside `horizontal_wrapped`.
/// Unlike `viewkit::card`, it sizes to its content instead of stretching to full row width and
/// always uses a vertical inner layout so titles and readouts stack cleanly without inflating height.
fn instrument_card(
    ui: &mut egui::Ui,
    title: &str,
    subtitle: Option<&str>,
    dark: bool,
    add_contents: impl FnOnce(&mut egui::Ui),
) {
    let pad = (theme::pad() + 2.0).round() as i8;
    egui::Frame::new()
        .fill(theme::panel_fill(dark))
        .stroke(Stroke::new(1.0, theme::border_default(dark)))
        .corner_radius(theme::r_lg())
        .inner_margin(egui::Margin::same(pad))
        .show(ui, |ui| {
            ui.vertical(|ui| {
                if !title.is_empty() {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        ui.label(theme::semibold(title).size(14.0).color(theme::ink_primary(dark)));
                        if let Some(sub) = subtitle {
                            ui.label(RichText::new(sub).size(11.5).color(theme::ink_muted(dark)));
                        }
                    });
                    ui.add_space(theme::gap());
                }
                add_contents(ui);
            });
        });
}

/// Live instrument readout cards (IMU, GPS 2D ENU map, Contact 6-axis wrench bars, Voltmeter/Ammeter RMS, Thermal/Mic).
fn draw_instrument_cards(ui: &mut egui::Ui, r: &CaseResult, t_now: f64, avail_w: f32, dark: bool) {
    let time = r.time_cow();
    let k = nearest_by_time(&time, t_now, |&x| x).unwrap_or(0);
    let get = |pred: &dyn Fn(&str, &str) -> bool| -> (Option<usize>, Option<f64>) {
        match r.channels.iter().position(|c| pred(&c.comp, &c.name)) {
            Some(ci) => (Some(ci), r.channel_at(ci, k)),
            None => (None, None),
        }
    };
    let peak_of_group = |items: &[(Option<usize>, Option<f64>)], floor: f64| -> f64 {
        items
            .iter()
            .filter_map(|(ci, _)| *ci)
            .map(|ci| channel_peak_abs(r, ci))
            .fold(floor, f64::max)
    };

    // Detect instrument groups present
    let imu_a = [
        get(&|_, n| n == "acceleration x" || n == "ax"),
        get(&|_, n| n == "acceleration y" || n == "ay"),
        get(&|_, n| n == "acceleration z" || n == "az"),
    ];
    let has_imu = imu_a.iter().any(|(_, v)| v.is_some());
    let east_ci = r.channels.iter().position(|c| c.name == "east");
    let north_ci = r.channels.iter().position(|c| c.name == "north");
    let has_gps = east_ci.is_some() && north_ci.is_some();
    let contact_f = [
        get(&|_, n| n == "fx"),
        get(&|_, n| n == "fy"),
        get(&|_, n| n == "fz"),
        get(&|_, n| n == "tx"),
        get(&|_, n| n == "ty"),
        get(&|_, n| n == "tz"),
    ];
    let has_contact = contact_f.iter().any(|(_, v)| v.is_some());
    let has_vm = r.channels.iter().any(|c| c.comp.to_ascii_lowercase().contains("voltmeter") || c.comp.to_ascii_lowercase().contains("ammeter"));
    let has_tach_torque = r.channels.iter().any(|c| {
        let lc = c.comp.to_ascii_lowercase();
        let ln = c.name.to_ascii_lowercase();
        lc.contains("tach")
            || lc.contains("encoder")
            || (lc.contains("torque") && (lc.contains("sens") || lc.contains("cell")))
            || matches!(ln.as_str(), "tach" | "measured torque" | "shaft torque")
    });
    let has_vision_meas = r.channels.iter().any(|c| {
        matches!(
            c.name.as_str(),
            "measured_length_mm" | "measured_width_mm" | "blob_count" | "gap_count" | "area_mm2"
        )
    });
    let has_misc = r.channels.iter().any(|c| {
        let lc = c.comp.to_ascii_lowercase();
        lc.contains("thermocouple") || lc.contains("pressure") || lc.contains("mic")
    });
    if !has_imu && !has_gps && !has_contact && !has_vm && !has_tach_torque && !has_vision_meas && !has_misc {
        return;
    }

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(8.0, 8.0);
        if has_imu {
            let (ax, ay, az) = (imu_a[0].1.unwrap_or(0.0), imu_a[1].1.unwrap_or(0.0), imu_a[2].1.unwrap_or(0.0));
            let a_peak = peak_of_group(&imu_a, 1.0);
            let a_fmt = LiveNumFormat::for_scale(a_peak, true);
            let g_fmt = LiveNumFormat::for_scale((a_peak / 9.80665).max(1.0), false);
            let mag_g = (ax * ax + ay * ay + az * az).sqrt() / 9.80665;
            instrument_card(ui, "IMU", Some(&g_fmt.fmt_with_unit(mag_g, "g")), dark, |ui| {
                ui.set_min_width(180.0);
                ui.label(
                    RichText::new(format!(
                        "a = ({}, {}, {}) m/s²",
                        a_fmt.fmt(ax),
                        a_fmt.fmt(ay),
                        a_fmt.fmt(az)
                    ))
                    .monospace()
                    .small(),
                );
                let imu_w = [
                    get(&|_, n| n == "angular velocity x" || n == "wx"),
                    get(&|_, n| n == "angular velocity y" || n == "wy"),
                    get(&|_, n| n == "angular velocity z" || n == "wz"),
                ];
                if let (Some(wx), Some(wy), Some(wz)) = (imu_w[0].1, imu_w[1].1, imu_w[2].1) {
                    let w_peak = peak_of_group(&imu_w, 0.1);
                    let w_fmt = LiveNumFormat::for_scale(w_peak, true);
                    ui.label(
                        RichText::new(format!(
                            "ω = ({}, {}, {}) rad/s",
                            w_fmt.fmt(wx),
                            w_fmt.fmt(wy),
                            w_fmt.fmt(wz)
                        ))
                        .monospace()
                        .small(),
                    );
                }
            });
        }
        if has_gps
            && let (Some(ei), Some(ni)) = (east_ci, north_ci)
        {
            let e = r.channel_cow(ei);
            let n = r.channel_cow(ni);
            let len = e.len().min(n.len());
            if len >= 2 {
                instrument_card(ui, "GPS 2D ENU", Some("E vs N [m]"), dark, |ui| {
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(170.0, 100.0), Sense::hover());
                    let p = ui.painter_at(rect);
                    let (bg, _, wall) = viewkit::theme(dark);
                    p.rect_filled(rect, CornerRadius::same(theme::R_SM), bg);
                    p.rect_stroke(rect, CornerRadius::same(theme::R_SM), Stroke::new(1.0, wall), StrokeKind::Inside);
                    let (mut elo, mut ehi) = (f64::INFINITY, f64::NEG_INFINITY);
                    let (mut nlo, mut nhi) = (f64::INFINITY, f64::NEG_INFINITY);
                    for i in 0..len {
                        elo = elo.min(e[i]);
                        ehi = ehi.max(e[i]);
                        nlo = nlo.min(n[i]);
                        nhi = nhi.max(n[i]);
                    }
                    let span = (ehi - elo).max(nhi - nlo).max(1e-3);
                    let map = |ev: f64, nv: f64| -> Pos2 {
                        let u = ((ev - elo) / span) as f32;
                        let v = ((nv - nlo) / span) as f32;
                        Pos2::new(rect.left() + 10.0 + u * (rect.width() - 20.0), rect.bottom() - 10.0 - v * (rect.height() - 20.0))
                    };
                    let step = (len / 120).max(1);
                    let pts: Vec<Pos2> = (0..len).step_by(step).map(|i| map(e[i], n[i])).collect();
                    if pts.len() >= 2 {
                        p.add(egui::Shape::line(pts, Stroke::new(1.6, theme::success(dark))));
                    }
                    let cur = map(e[k.min(len - 1)], n[k.min(len - 1)]);
                    p.circle_filled(cur, 4.0, theme::accent(dark));
                });
            }
        }
        if has_contact {
            instrument_card(ui, "Contact wrench", Some("6-axis"), dark, |ui| {
                ui.set_min_width(210.0);
                let labels = ["Fx [N]", "Fy [N]", "Fz [N]", "Tx [N·m]", "Ty [N·m]", "Tz [N·m]"];
                let peak_f = peak_of_group(&contact_f[..3], 1.0);
                let peak_t = peak_of_group(&contact_f[3..], 1.0);
                let force_fmt = LiveNumFormat::for_scale(peak_f, true);
                let torque_fmt = LiveNumFormat::for_scale(peak_t, true);
                for (idx, (lbl, (_, vo))) in labels.iter().zip(&contact_f).enumerate() {
                    if let Some(v) = vo {
                        let (peak, nfmt) = if idx < 3 { (peak_f, &force_fmt) } else { (peak_t, &torque_fmt) };
                        let frac = (v.abs() / peak).clamp(0.0, 1.0) as f32;
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(*lbl).small().monospace());
                            ui.add(egui::ProgressBar::new(frac).desired_width(110.0).text(nfmt.fmt(*v)));
                        });
                    }
                }
            });
        }
        if has_vm {
            instrument_card(ui, "Electrical RMS", None, dark, |ui| {
                ui.set_min_width(170.0);
                for (ci, ch) in r.channels.iter().enumerate() {
                    let lc = ch.comp.to_ascii_lowercase();
                    if !lc.contains("voltmeter") && !lc.contains("ammeter") {
                        continue;
                    }
                    let s = r.channel_cow(ci);
                    if s.is_empty() {
                        continue;
                    }
                    let rms = (s.iter().map(|v| v * v).sum::<f64>() / s.len() as f64).sqrt();
                    let rms_fmt = LiveNumFormat::for_scale(rms.abs().max(1e-3), false);
                    ui.label(
                        RichText::new(format!("{}: {} RMS", ch.comp, rms_fmt.fmt_with_unit(rms, &ch.unit)))
                            .monospace()
                            .small(),
                    );
                }
            });
        }
        if has_tach_torque {
            instrument_card(ui, "Tachometer / Torque", None, dark, |ui| {
                ui.set_min_width(180.0);
                for (ci, ch) in r.channels.iter().enumerate().take(64) {
                    let lc = ch.comp.to_ascii_lowercase();
                    let ln = ch.name.to_ascii_lowercase();
                    if !(lc.contains("tach")
                        || lc.contains("encoder")
                        || (lc.contains("torque") && (lc.contains("sens") || lc.contains("cell")))
                        || matches!(ln.as_str(), "tach" | "measured torque" | "shaft torque"))
                    {
                        continue;
                    }
                    if let Some(v) = r.channel_at(ci, k) {
                        let v_fmt = LiveNumFormat::for_scale(channel_peak_abs(r, ci).max(1e-2), true);
                        ui.label(
                            RichText::new(format!("{}.{}: {}", ch.comp, ch.name, v_fmt.fmt_with_unit(v, &ch.unit)))
                                .monospace()
                                .small(),
                        );
                    }
                }
            });
        }
        if has_vision_meas {
            instrument_card(ui, "Vision metrology", Some("ctl_vision_measure"), dark, |ui| {
                ui.set_min_width(200.0);
                for (ci, ch) in r.channels.iter().enumerate() {
                    if !matches!(
                        ch.name.as_str(),
                        "measured_length_mm" | "measured_width_mm" | "blob_count" | "gap_count" | "area_mm2" | "pass"
                    ) {
                        continue;
                    }
                    if let Some(v) = r.channel_at(ci, k) {
                        let txt = if ch.name == "pass" {
                            if v >= 0.5 { "meets criterion".to_string() } else { "below criterion".to_string() }
                        } else {
                            let v_fmt = LiveNumFormat::for_scale(channel_peak_abs(r, ci).max(1e-2), false);
                            v_fmt.fmt_with_unit(v, &ch.unit)
                        };
                        ui.label(RichText::new(format!("{}: {txt}", ch.name)).monospace().small());
                    }
                }
            });
        }
        if has_misc {
            instrument_card(ui, "Probes (T / P / Mic)", None, dark, |ui| {
                ui.set_min_width((avail_w * 0.25).clamp(160.0, 260.0));
                for (ci, ch) in r.channels.iter().enumerate().take(48) {
                    let lc = ch.comp.to_ascii_lowercase();
                    if !lc.contains("thermocouple") && !lc.contains("pressure") && !lc.contains("mic") {
                        continue;
                    }
                    if let Some(v) = r.channel_at(ci, k) {
                        let v_fmt = LiveNumFormat::for_scale(channel_peak_abs(r, ci).max(1e-2), true);
                        ui.label(
                            RichText::new(format!("{}: {}", ch.comp, v_fmt.fmt_with_unit(v, &ch.unit)))
                                .monospace()
                                .small(),
                        );
                    }
                }
            });
        }
    });
    ui.add_space(10.0);
}

fn draw_radar_card(
    ui: &mut egui::Ui,
    comp: &str,
    scan: &RadarScanFrame,
    tf: &viewkit::TimeFormat,
    avail_w: f32,
    dark: bool,
) {
    let sub = format!("{} detections · t = {}", scan.targets.len(), tf.fmt_with_unit(scan.t));
    viewkit::viz_card(ui, &format!("Radar · {comp}"), Some(&sub), |_| {}, |ui| {
        let w = (avail_w - 24.0).clamp(240.0, 560.0);
        let h = 210.0;
        let (rect, _) = ui.allocate_exact_size(Vec2::new(w, h), Sense::hover());
        let p = ui.painter_at(rect);
        let (bg, tc, wall) = viewkit::theme(dark);
        p.rect_filled(rect, CornerRadius::same(theme::R_SM), bg);
        p.rect_stroke(rect, CornerRadius::same(theme::R_SM), Stroke::new(1.0, wall), StrokeKind::Inside);
        let max_r = scan.targets.iter().map(|t| t.range_m).fold(10.0f32, f32::max).max(1.0);
        let origin = Pos2::new(rect.center().x, rect.bottom() - 16.0);
        let scale = (h - 32.0) / max_r;
        for frac in [0.33, 0.66, 1.0] {
            p.circle_stroke(origin, (h - 32.0) * frac, Stroke::new(0.8, wall.gamma_multiply(0.45)));
        }
        for tgt in &scan.targets {
            let az = tgt.azimuth_deg.to_radians();
            let px = origin.x + tgt.range_m * az.sin() * scale;
            let py = origin.y - tgt.range_m * az.cos() * scale;
            let col = if tgt.radial_speed_m_s < -0.5 { theme::error(dark) } else { theme::warn(dark) };
            p.circle_filled(Pos2::new(px, py), 4.0, col);
        }
        p.text(rect.left_top() + Vec2::new(8.0, 6.0), Align2::LEFT_TOP, format!("max R = {:.1} m", max_r), FontId::monospace(super::theme::FONT_MIN), tc.gamma_multiply(0.8));
    });
}

fn compute_simple_fft(pts: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let n_in = pts.len();
    if n_in < 8 {
        return Vec::new();
    }
    let dt = (pts[n_in - 1][0] - pts[0][0]) / (n_in - 1) as f64;
    if !(dt > 0.0 && dt.is_finite()) {
        return Vec::new();
    }
    let mut n = 1usize;
    while n * 2 <= n_in && n < 1024 {
        n *= 2;
    }
    let mean = pts.iter().take(n).map(|p| p[1]).sum::<f64>() / n as f64;
    let half = n / 2;
    let mut out = Vec::with_capacity(half);
    for k in 1..half {
        let mut re = 0.0;
        let mut im = 0.0;
        for j in 0..n {
            let ang = -std::f64::consts::TAU * (k * j) as f64 / n as f64;
            let y = pts[j][1] - mean;
            re += y * ang.cos();
            im += y * ang.sin();
        }
        out.push([k as f64 / (n as f64 * dt), 2.0 * re.hypot(im) / n as f64]);
    }
    out
}

fn draw_inline_spectrogram(ui: &mut egui::Ui, tr: &Trace, w: f32, h: f32, dark: bool) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, h), Sense::hover());
    let p = ui.painter_at(rect);
    let (bg, tc, wall) = viewkit::theme(dark);
    p.rect_filled(rect, CornerRadius::same(theme::R_SM), bg);
    p.rect_stroke(rect, CornerRadius::same(theme::R_SM), Stroke::new(1.0, wall), StrokeKind::Inside);
    let n_tot = tr.pts.len();
    if n_tot < 16 {
        p.text(rect.center(), Align2::CENTER_CENTER, "Need ≥ 16 samples for spectrogram", FontId::proportional(11.5), tc.gamma_multiply(0.7));
        return;
    }
    let win = (n_tot / 8).clamp(8, 64);
    let cols = ((n_tot - win) / (win / 2).max(1)).clamp(1, 48);
    let rows = (win / 2).clamp(4, 24);
    let step = ((n_tot - win) / cols).max(1);
    let mut mags = vec![0.0f32; cols * rows];
    let mut vmax = 1e-12f32;
    for c in 0..cols {
        let start = c * step;
        let slice = &tr.pts[start..(start + win).min(n_tot)];
        let m = slice.len();
        let mean = slice.iter().map(|q| q[1]).sum::<f64>() / m as f64;
        for r in 0..rows {
            let k = r + 1;
            let (mut re, mut im) = (0.0, 0.0);
            for (j, q) in slice.iter().enumerate() {
                let w_h = 0.5 * (1.0 - (std::f64::consts::TAU * j as f64 / m as f64).cos());
                let ang = -std::f64::consts::TAU * (k * j) as f64 / m as f64;
                let y = (q[1] - mean) * w_h;
                re += y * ang.cos();
                im += y * ang.sin();
            }
            let mag = (re.hypot(im) / m as f64) as f32;
            mags[c * rows + r] = mag;
            vmax = vmax.max(mag);
        }
    }
    let cw = rect.width() / cols as f32;
    let rh = rect.height() / rows as f32;
    for c in 0..cols {
        for r in 0..rows {
            let t = (mags[c * rows + r] / vmax).sqrt().clamp(0.0, 1.0);
            let [cr, cg, cb] = Colormap::Viridis.eval(t as f64);
            let col = Color32::from_rgb(cr, cg, cb);
            let cell = Rect::from_min_size(
                Pos2::new(rect.left() + c as f32 * cw, rect.bottom() - (r + 1) as f32 * rh),
                Vec2::new(cw + 0.5, rh + 0.5),
            );
            p.rect_filled(cell, 0.0, col);
        }
    }
    p.text(rect.left_top() + Vec2::new(6.0, 4.0), Align2::LEFT_TOP, format!("STFT · {}", tr.label), FontId::monospace(super::theme::FONT_MIN), Color32::WHITE);
}

#[allow(dead_code)]
struct SensorTelemetry {
    title: &'static str,
    unit: String,
    traces: Vec<Trace>,
}

#[allow(dead_code)]
fn collect_sensor_traces(r: &CaseResult, dark: bool) -> SensorTelemetry {
    if r.sample_count() < 2 {
        return SensorTelemetry { title: "Sensor telemetry", unit: String::new(), traces: Vec::new() };
    }
    let time = r.time_cow();
    let is_imu_or_gps = |comp: &str, name: &str| -> bool {
        let lc = comp.to_ascii_lowercase();
        let ln = name.to_ascii_lowercase();
        lc.contains("imu")
            || lc.contains("gps")
            || lc.contains("sens")
            || lc.contains("lidar")
            || lc.contains("radar")
            || lc.contains("camera")
            || ln.contains("accel")
            || ln.contains("gyro")
            || ln.starts_with("a_")
            || ln.starts_with("w_")
            || matches!(ln.as_str(), "ax" | "ay" | "az" | "wx" | "wy" | "wz" | "yaw_rate" | "lat" | "lon")
    };

    let mut pri: Vec<usize> = Vec::new();
    let mut fallback: Vec<usize> = Vec::new();
    for (ci, ch) in r.channels.iter().enumerate() {
        let non_zero = if let Some(cs) = r.channel_summary(ci) {
            cs.finite_count > 0 && (cs.min.abs() > viewkit::NEAR_ZERO_TOL || cs.max.abs() > viewkit::NEAR_ZERO_TOL)
        } else {
            let v = r.channel_cow(ci);
            !v.is_empty() && !viewkit::is_near_zero_slice(&v)
        };
        if !non_zero {
            continue;
        }
        if is_imu_or_gps(&ch.comp, &ch.name) {
            pri.push(ci);
        } else if matches!(ch.unit.as_str(), "m/s²" | "rad/s" | "deg/s" | "m/s" | "m") {
            fallback.push(ci);
        }
    }
    let picked = if !pri.is_empty() { pri } else { fallback };
    let Some(&first_ci) = picked.first() else {
        return SensorTelemetry { title: "Sensor telemetry", unit: String::new(), traces: Vec::new() };
    };
    let unit = r.channels[first_ci].unit.clone();
    let mut traces = Vec::new();
    for ci in picked {
        if r.channels[ci].unit != unit {
            continue;
        }
        let vals = r.channel_cow(ci);
        if vals.is_empty() {
            continue;
        }
        let pts: Vec<[f64; 2]> = time.iter().zip(vals.iter()).map(|(&t, &y)| [t, y]).collect();
        let ch = &r.channels[ci];
        let col = viewkit::pal_for(traces.len(), dark);
        traces.push(Trace { label: format!("{}: {}", ch.comp, ch.name), unit: ch.unit.clone(), pts, color: col });
        if traces.len() >= 4 {
            break;
        }
    }
    let is_imu = traces.iter().any(|t| {
        let l = t.label.to_ascii_lowercase();
        l.contains("imu") || l.contains("accel") || l.contains("gyro") || l.contains("a_x") || l.contains("a_y")
    });
    let title = if is_imu {
        "IMU"
    } else if unit == "m/s²" {
        "Acceleration"
    } else if matches!(unit.as_str(), "rad/s" | "deg/s") {
        "Angular rate"
    } else {
        "Sensor telemetry"
    };
    SensorTelemetry { title, unit, traces }
}

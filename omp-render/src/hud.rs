//! Pure-Rust RGBA8 synchronized telemetry PiP & multi-panel HUD compositor for rendered frames.
//!
//! Overlays simulation-synchronized engineering panels onto any 8-bit RGBA framebuffer without
//! external font or image dependencies:
//! - **Title / timestamp bar**: scenario name and live simulation time `t = XX.XX s`.
//! - **Time-series curve panel**: full time history with red vertical playhead cursor at `frame_t`,
//!   current numeric readout, min/max Y-axis labels, and optional horizontal reference threshold
//!   (such as melting temperature $T_{\mathrm{melt}}$).
//! - **PLC Ladder / I/O status panel**: live energized/de-energized `|--[ ]--( )--|` ladder rungs
//!   and digital/analog tag badges in green, amber, and gray read from `CaseResult` at `frame_t`.
//! - **LiDAR / AMR map-match panel**: top-down factory floorplan boundary, planned reference route,
//!   actual & estimated trajectories up to `frame_t`, optional live LiDAR returns, and
//!   `"pos error: X.X mm"` badge.
//! - **Camera inspection PiP inset**: embeds the nearest [`CameraRgbaFrame`] from
//!   `CaseResult::sensor_raw` at `frame_t` with a crisp `PASS` / `FAIL` status banner and measured
//!   feature readout (e.g., weld length).

use omp_core::run::CaseResult;
use omp_core::sensors::{CameraRgbaFrame, LidarPointCloud, SensorRawData};
use serde::{Deserialize, Serialize};

// ------------------------------------------------------------------------------------ configuration

/// Corner anchor for placing a HUD panel inside the rendered viewport.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HudAnchor {
    #[default]
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

fn default_true() -> bool {
    true
}
fn default_opacity() -> f32 {
    0.84
}
fn default_trace_color() -> [u8; 3] {
    [255, 172, 48]
}
fn default_top_left() -> HudAnchor {
    HudAnchor::TopLeft
}
fn default_top_right() -> HudAnchor {
    HudAnchor::TopRight
}
fn default_bottom_left() -> HudAnchor {
    HudAnchor::BottomLeft
}
fn default_bottom_right() -> HudAnchor {
    HudAnchor::BottomRight
}

/// Synchronized time-series curve overlay panel.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TimeSeriesPanel {
    /// Panel title (e.g., `"Weld Pool Temp"`).
    pub title: String,
    /// Component name in `CaseResult::channels` (empty matches any component with `channel`).
    #[serde(default)]
    pub comp: String,
    /// Channel name in `CaseResult::channels`.
    pub channel: String,
    /// Optional unit override (uses `ChannelMeta::unit` when empty).
    #[serde(default)]
    pub unit: String,
    /// Optional horizontal threshold line `(value, label)` (e.g., `(1720.0, "T_melt")`).
    #[serde(default)]
    pub threshold: Option<(f64, String)>,
    /// Optional fixed Y-axis limits `(y_min, y_max)`; auto-scaled when `None`.
    #[serde(default)]
    pub y_range: Option<(f64, f64)>,
    /// Trace curve RGB color.
    #[serde(default = "default_trace_color")]
    pub color: [u8; 3],
    /// Corner placement anchor.
    #[serde(default = "default_bottom_left")]
    pub anchor: HudAnchor,
}

/// One PLC ladder rung rendered as `|--[ ]--( )--|` inside [`PlcPanel`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlcRungSpec {
    /// Short rung identifier (e.g., `"R01"` or `"ARC"`).
    pub label: String,
    /// Input contacts `(comp, channel, tag, normally_closed)`.
    #[serde(default)]
    pub contacts: Vec<(String, String, String, bool)>,
    /// Output coil `(comp, channel, tag)`.
    pub coil: (String, String, String),
}

/// Live PLC Ladder / I/O status overlay panel.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlcPanel {
    /// Panel title (e.g., `"PLC Ladder / I/O"`).
    pub title: String,
    /// Explicit ladder rungs; if empty, PLC / logic channels are auto-discovered from `CaseResult`.
    #[serde(default)]
    pub rungs: Vec<PlcRungSpec>,
    /// Extra status tag badges `(comp, channel, label)` colored green (HIGH), amber (analog/warn), or gray (LOW).
    #[serde(default)]
    pub tags: Vec<(String, String, String)>,
    /// Corner placement anchor.
    #[serde(default = "default_top_right")]
    pub anchor: HudAnchor,
}

/// Top-down LiDAR / AMR map-match overlay panel.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LidarMapPanel {
    /// Panel title (e.g., `"AMR Map Match"`).
    pub title: String,
    /// Factory floorplan bounds `[x_min, y_min, x_max, y_max]` [m] (auto-fitted when `None`).
    #[serde(default)]
    pub floorplan_m: Option<[f64; 4]>,
    /// Planned reference route waypoints `[[x_m, y_m], ...]` [m].
    #[serde(default)]
    pub planned_path: Vec<[f64; 2]>,
    /// Actual AMR position channels `(comp, x_channel, y_channel)` [m].
    #[serde(default)]
    pub actual_xy: Option<(String, String, String)>,
    /// Optional estimated/localized position channels `(comp, x_channel, y_channel)` [m].
    #[serde(default)]
    pub estimated_xy: Option<(String, String, String)>,
    /// Optional LiDAR component name in `CaseResult::sensor_raw` for live scan overlay.
    #[serde(default)]
    pub lidar_comp: Option<String>,
    /// Corner placement anchor.
    #[serde(default = "default_bottom_right")]
    pub anchor: HudAnchor,
}

/// Synchronized camera inspection picture-in-picture inset panel.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CameraInsetPanel {
    /// Panel title (e.g., `"Vision Inspection"`).
    pub title: String,
    /// Component name in `CaseResult::sensor_raw` (empty picks the first RGBA camera capture).
    #[serde(default)]
    pub camera_comp: String,
    /// Optional scalar measurement channel `(comp, channel, label, unit)` (e.g., weld length [mm]).
    #[serde(default)]
    pub metric: Option<(String, String, String, String)>,
    /// Optional acceptable range `(min_ok, max_ok)` for `metric` determining `PASS` vs `FAIL`.
    #[serde(default)]
    pub pass_range: Option<(f64, f64)>,
    /// Optional explicit boolean status channel `(comp, channel)` (`> 0.5` => `PASS`, else `FAIL`).
    #[serde(default)]
    pub pass_channel: Option<(String, String)>,
    /// Optional static weld length readout [mm] used when no dynamic `metric` channel is supplied.
    #[serde(default)]
    pub weld_length_mm: Option<f64>,
    /// Optional static status override (`Some(true)` => `PASS`, `Some(false)` => `FAIL`).
    #[serde(default)]
    pub status_pass: Option<bool>,
    /// Corner placement anchor.
    #[serde(default = "default_top_left")]
    pub anchor: HudAnchor,
}

/// Compact camera exposure pill badge (e.g., `"f/8 | 1/250 s | ISO 100"`) rendered in physical sensor exports.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CameraExposureBadge {
    /// Pre-formatted exposure readout text (e.g. from `PhysicalCameraSettings::hud_label`).
    pub label: String,
    /// Corner placement anchor (default: bottom-right).
    #[serde(default = "default_bottom_right")]
    pub anchor: HudAnchor,
}

/// Complete configuration for the synchronized telemetry HUD compositor ([`composite_hud_rgba`]).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HudConfig {
    /// Scenario or model title displayed in the top bar.
    #[serde(default)]
    pub title: String,
    /// Draw the top title / timestamp bar (`<title>   t = XX.XX s`).
    #[serde(default = "default_true")]
    pub show_title_bar: bool,
    /// Synchronized time-series panels.
    #[serde(default)]
    pub time_series: Vec<TimeSeriesPanel>,
    /// Optional live PLC ladder / I/O status panel.
    #[serde(default)]
    pub plc: Option<PlcPanel>,
    /// Optional top-down LiDAR / AMR map-match panel.
    #[serde(default)]
    pub lidar_map: Option<LidarMapPanel>,
    /// Optional camera inspection PiP inset panel.
    #[serde(default)]
    pub camera_inset: Option<CameraInsetPanel>,
    /// Optional physical camera exposure badge pill (`"f/8 | 1/250 s | ISO 100"`).
    #[serde(default)]
    pub exposure_badge: Option<CameraExposureBadge>,
    /// Panel backdrop opacity in `[0.0, 1.0]` (default: `0.84`).
    #[serde(default = "default_opacity")]
    pub opacity: f32,
}

impl Default for HudConfig {
    fn default() -> Self {
        Self {
            title: String::new(),
            show_title_bar: true,
            time_series: Vec::new(),
            plc: None,
            lidar_map: None,
            camera_inset: None,
            exposure_badge: None,
            opacity: default_opacity(),
        }
    }
}

// ------------------------------------------------------------------------------------ public entry point

/// Composites synchronized telemetry HUD panels onto an 8-bit RGBA framebuffer in place.
///
/// Safe for any frame dimensions (including tiny or empty buffers): out-of-bounds pixels and
/// panels that cannot fit within the frame are skipped without panicking.
pub fn composite_hud_rgba(rgba: &mut [u8], width: u32, height: u32, frame_t: f64, cfg: &HudConfig, res: &CaseResult) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba.len() < w.saturating_mul(h).saturating_mul(4) {
        return;
    }
    let scale = if w >= 1400 && h >= 760 { 2 } else { 1 };
    let margin = (10 * scale).min((w / 24).max(2));
    let bg_alpha = (cfg.opacity.clamp(0.15, 1.0) * 255.0).round() as u8;

    let mut canvas = Canvas { rgba, w, h };

    // 1. Top title / timestamp bar.
    let top_offset = if cfg.show_title_bar && h >= 32 && w >= 64 {
        let bar_h = ((18 * scale).min(h / 4)).max(14);
        draw_title_bar(&mut canvas, bar_h, scale, bg_alpha, &cfg.title, frame_t);
        bar_h + margin
    } else {
        margin
    };

    // Per-corner stacking cursors so multiple panels on the same corner never overlap.
    let mut layout = CornerLayout::new(w, h, margin, top_offset);

    // Panel sizing scaled to viewport dimensions.
    let base_pw = ((w * 28) / 100).clamp(120, 440).min(w.saturating_sub(2 * margin));
    let base_ph = ((h * 27) / 100).clamp(80, 260).min(h.saturating_sub(top_offset + margin));
    if base_pw < 84 || base_ph < 56 {
        return;
    }

    // 2. Camera inspection PiP inset.
    if let Some(cam) = &cfg.camera_inset {
        let pw = base_pw;
        let ph = ((base_ph * 105) / 100).min(h.saturating_sub(top_offset + margin));
        if let Some(rect) = layout.alloc(cam.anchor, pw, ph) {
            draw_camera_inset(&mut canvas, rect, scale, bg_alpha, frame_t, cam, res);
        }
    }

    // 3. PLC Ladder / I/O status panel.
    if let Some(plc) = &cfg.plc {
        if let Some(rect) = layout.alloc(plc.anchor, base_pw, base_ph) {
            draw_plc_panel(&mut canvas, rect, scale, bg_alpha, frame_t, plc, res);
        }
    }

    // 4. Time-series curve panel(s).
    for ts in &cfg.time_series {
        if let Some(rect) = layout.alloc(ts.anchor, base_pw, base_ph) {
            draw_time_series_panel(&mut canvas, rect, scale, bg_alpha, frame_t, ts, res);
        }
    }

    // 5. LiDAR / AMR map-match panel.
    if let Some(lidar) = &cfg.lidar_map {
        let ph = ((base_ph * 108) / 100).min(h.saturating_sub(top_offset + margin));
        if let Some(rect) = layout.alloc(lidar.anchor, base_pw, ph) {
            draw_lidar_map_panel(&mut canvas, rect, scale, bg_alpha, frame_t, lidar, res);
        }
    }

    // 6. Physical camera exposure badge pill (e.g. "f/8 | 1/250 s | ISO 100").
    if let Some(badge) = &cfg.exposure_badge {
        draw_exposure_badge_impl(&mut canvas, scale, bg_alpha, margin, badge);
    }
}

/// Stamps a standalone camera exposure badge pill directly onto an RGBA8 framebuffer
/// (used by physical-sensor still/video exports without requiring a full `CaseResult`).
pub fn draw_exposure_badge(rgba: &mut [u8], width: u32, height: u32, label: &str, anchor: HudAnchor) {
    let w = width as usize;
    let h = height as usize;
    if w < 80 || h < 28 || rgba.len() < w.saturating_mul(h).saturating_mul(4) || label.is_empty() {
        return;
    }
    let scale = if w >= 1400 && h >= 760 { 2 } else { 1 };
    let margin = (10 * scale).min((w / 24).max(4));
    let mut canvas = Canvas { rgba, w, h };
    let badge = CameraExposureBadge { label: label.to_string(), anchor };
    draw_exposure_badge_impl(&mut canvas, scale, 208, margin, &badge);
}

fn draw_exposure_badge_impl(canvas: &mut Canvas, scale: usize, bg_alpha: u8, margin: usize, badge: &CameraExposureBadge) {
    if badge.label.is_empty() {
        return;
    }
    let pad_x = 8 * scale;
    let pad_y = 4 * scale;
    let tw = text_width(&badge.label, scale).max(0) as usize;
    let th = 7 * scale;
    let pw = tw + 2 * pad_x;
    let ph = th + 2 * pad_y;
    if pw + 2 * margin > canvas.w || ph + 2 * margin > canvas.h {
        return;
    }
    let (x, y) = match badge.anchor {
        HudAnchor::TopLeft => (margin as i32, margin as i32),
        HudAnchor::TopRight => ((canvas.w - margin - pw) as i32, margin as i32),
        HudAnchor::BottomLeft => (margin as i32, (canvas.h - margin - ph) as i32),
        HudAnchor::BottomRight => ((canvas.w - margin - pw) as i32, (canvas.h - margin - ph) as i32),
    };
    let rect = Rect { x, y, w: pw as i32, h: ph as i32 };
    canvas.fill_rect(rect.x, rect.y, rect.w, rect.h, [14, 18, 24, bg_alpha]);
    canvas.stroke_rect(rect.x, rect.y, rect.w, rect.h, [110, 145, 190, 210]);
    canvas.draw_text_clipped(
        &badge.label,
        x + pad_x as i32,
        y + pad_y as i32,
        scale,
        [235, 240, 248, 255],
        rect.right() - pad_x as i32 + 1,
    );
}

// ------------------------------------------------------------------------------------ layout

#[derive(Clone, Copy, Debug)]
struct Rect {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
}

impl Rect {
    fn right(self) -> i32 {
        self.x + self.w
    }
    fn bottom(self) -> i32 {
        self.y + self.h
    }
}

struct CornerLayout {
    w: usize,
    h: usize,
    margin: usize,
    tl_y: usize,
    tr_y: usize,
    bl_y: usize,
    br_y: usize,
}

impl CornerLayout {
    fn new(w: usize, h: usize, margin: usize, top_offset: usize) -> Self {
        Self {
            w,
            h,
            margin,
            tl_y: top_offset,
            tr_y: top_offset,
            bl_y: h.saturating_sub(margin),
            br_y: h.saturating_sub(margin),
        }
    }

    fn alloc(&mut self, anchor: HudAnchor, pw: usize, ph: usize) -> Option<Rect> {
        let gap = (self.margin / 2).max(4);
        match anchor {
            HudAnchor::TopLeft => {
                if self.tl_y + ph > self.h.saturating_sub(self.margin) {
                    return None;
                }
                let r = Rect { x: self.margin as i32, y: self.tl_y as i32, w: pw as i32, h: ph as i32 };
                self.tl_y += ph + gap;
                Some(r)
            }
            HudAnchor::TopRight => {
                if self.tr_y + ph > self.h.saturating_sub(self.margin) {
                    return None;
                }
                let x = self.w.saturating_sub(self.margin + pw);
                let r = Rect { x: x as i32, y: self.tr_y as i32, w: pw as i32, h: ph as i32 };
                self.tr_y += ph + gap;
                Some(r)
            }
            HudAnchor::BottomLeft => {
                if self.bl_y < ph + self.margin {
                    return None;
                }
                let y = self.bl_y - ph;
                self.bl_y = y.saturating_sub(gap);
                Some(Rect { x: self.margin as i32, y: y as i32, w: pw as i32, h: ph as i32 })
            }
            HudAnchor::BottomRight => {
                if self.br_y < ph + self.margin {
                    return None;
                }
                let x = self.w.saturating_sub(self.margin + pw);
                let y = self.br_y - ph;
                self.br_y = y.saturating_sub(gap);
                Some(Rect { x: x as i32, y: y as i32, w: pw as i32, h: ph as i32 })
            }
        }
    }
}

// ------------------------------------------------------------------------------------ data queries

fn find_channel<'a>(res: &'a CaseResult, comp: &str, channel: &str) -> Option<(usize, std::borrow::Cow<'a, [f64]>, &'a str)> {
    let exact = res
        .channels
        .iter()
        .position(|c| (comp.is_empty() || c.comp.eq_ignore_ascii_case(comp)) && c.name.eq_ignore_ascii_case(channel));
    let idx = exact.or_else(|| {
        res.channels.iter().position(|c| {
            (comp.is_empty() || c.comp.to_ascii_lowercase().contains(&comp.to_ascii_lowercase()))
                && c.name.to_ascii_lowercase().contains(&channel.to_ascii_lowercase())
        })
    })?;
    let data = res.channel_cow(idx);
    if data.is_empty() {
        return None;
    }
    Some((idx, data, res.channels[idx].unit.as_str()))
}

fn sample_at(time: &[f64], vals: &[f64], t: f64) -> Option<f64> {
    let n = time.len().min(vals.len());
    if n == 0 {
        return None;
    }
    if n == 1 || t <= time[0] {
        return vals[0].is_finite().then_some(vals[0]);
    }
    if t >= time[n - 1] {
        return vals[n - 1].is_finite().then_some(vals[n - 1]);
    }
    let k = time[..n].partition_point(|&tk| tk < t).clamp(1, n - 1);
    let dt = time[k] - time[k - 1];
    let w = if dt > 1e-15 { ((t - time[k - 1]) / dt).clamp(0.0, 1.0) } else { 0.0 };
    let v0 = vals[k - 1];
    let v1 = vals[k];
    if v0.is_finite() && v1.is_finite() {
        Some(v0 + w * (v1 - v0))
    } else if v0.is_finite() {
        Some(v0)
    } else if v1.is_finite() {
        Some(v1)
    } else {
        None
    }
}

fn nearest_camera_frame<'a>(res: &'a CaseResult, comp: &str, frame_t: f64) -> Option<&'a CameraRgbaFrame> {
    let mut best: Option<&CameraRgbaFrame> = None;
    let mut best_dt = f64::INFINITY;
    for cap in &res.sensor_raw {
        if !comp.is_empty() && !cap.comp.eq_ignore_ascii_case(comp) {
            continue;
        }
        if let SensorRawData::CameraRgba(frames) = &cap.data {
            for f in frames {
                let dt = (f.t - frame_t).abs();
                if dt < best_dt {
                    best_dt = dt;
                    best = Some(f);
                }
            }
            if best.is_some() {
                break;
            }
        }
    }
    best
}

fn nearest_lidar_scan<'a>(res: &'a CaseResult, comp: Option<&str>, frame_t: f64) -> Option<&'a LidarPointCloud> {
    let mut best: Option<&LidarPointCloud> = None;
    let mut best_dt = f64::INFINITY;
    for cap in &res.sensor_raw {
        if let Some(want) = comp
            && !want.is_empty()
            && !cap.comp.eq_ignore_ascii_case(want)
        {
            continue;
        }
        if let SensorRawData::Lidar(scans) = &cap.data {
            for s in scans {
                let dt = (s.t - frame_t).abs();
                if dt < best_dt {
                    best_dt = dt;
                    best = Some(s);
                }
            }
            if best.is_some() {
                break;
            }
        }
    }
    best
}

fn point_to_polyline_dist(p: [f64; 2], poly: &[[f64; 2]]) -> f64 {
    if poly.is_empty() {
        return 0.0;
    }
    if poly.len() == 1 {
        return ((p[0] - poly[0][0]).powi(2) + (p[1] - poly[0][1]).powi(2)).sqrt();
    }
    let mut best = f64::INFINITY;
    for seg in poly.windows(2) {
        let (a, b) = (seg[0], seg[1]);
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len2 = dx * dx + dy * dy;
        let t = if len2 > 1e-18 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0) } else { 0.0 };
        let qx = a[0] + t * dx;
        let qy = a[1] + t * dy;
        let d = ((p[0] - qx).powi(2) + (p[1] - qy).powi(2)).sqrt();
        if d < best {
            best = d;
        }
    }
    best
}

// ------------------------------------------------------------------------------------ panel renderers

fn draw_panel_frame(c: &mut Canvas<'_>, r: Rect, scale: usize, bg_alpha: u8, title: &str, right_text: &str) -> i32 {
    let header_h = (13 * scale as i32).min(r.h / 3).max(11);
    c.fill_rect(r.x, r.y, r.w, r.h, [14, 20, 30, bg_alpha]);
    c.fill_rect(r.x, r.y, r.w, header_h, [22, 33, 50, bg_alpha.saturating_add(24)]);
    c.stroke_rect(r.x, r.y, r.w, r.h, [74, 118, 168, 220]);
    c.fill_rect(r.x, r.y + header_h, r.w, 1, [62, 98, 140, 200]);

    let ty = r.y + ((header_h - 7 * scale as i32) / 2).max(1);
    let pad = 5 * scale as i32;
    let right_w = if right_text.is_empty() { 0 } else { text_width(right_text, scale) + pad };
    c.draw_text_clipped(title, r.x + pad, ty, scale, [226, 238, 252, 255], r.right() - right_w - pad);
    if !right_text.is_empty() {
        let rx = (r.right() - pad - text_width(right_text, scale)).max(r.x + pad);
        c.draw_text_clipped(right_text, rx, ty, scale, [120, 224, 255, 255], r.right() - 2);
    }
    r.y + header_h + 2
}

fn draw_title_bar(c: &mut Canvas<'_>, bar_h: usize, scale: usize, bg_alpha: u8, title: &str, frame_t: f64) {
    let w = c.w as i32;
    let h = bar_h as i32;
    c.fill_rect(0, 0, w, h, [12, 18, 28, bg_alpha.saturating_add(18)]);
    c.fill_rect(0, h - 1, w, 1, [76, 130, 190, 220]);
    let ty = ((h - 7 * scale as i32) / 2).max(1);
    let pad = 8 * scale as i32;
    let t_str = format!("t = {frame_t:.2} s");
    let tw = text_width(&t_str, scale);
    let tx = (w - pad - tw).max(pad);
    if !title.is_empty() {
        c.draw_text_clipped(title, pad, ty, scale, [238, 245, 255, 255], tx - pad);
    }
    c.draw_text_clipped(&t_str, tx, ty, scale, [120, 232, 255, 255], w - 2);
}

fn draw_time_series_panel(
    c: &mut Canvas<'_>,
    r: Rect,
    scale: usize,
    bg_alpha: u8,
    frame_t: f64,
    cfg: &TimeSeriesPanel,
    res: &CaseResult,
) {
    let time = res.time_cow();
    let found = find_channel(res, &cfg.comp, &cfg.channel);
    let unit = if !cfg.unit.is_empty() { cfg.unit.as_str() } else { found.as_ref().map(|(_, _, u)| *u).unwrap_or("") };
    let cur_val = found.as_ref().and_then(|(_, data, _)| sample_at(&time, data, frame_t));
    let readout = match cur_val {
        Some(v) if unit.is_empty() => format!("{v:.1}"),
        Some(v) => format!("{v:.1} {unit}"),
        None => "--".to_string(),
    };
    let body_top = draw_panel_frame(c, r, scale, bg_alpha, &cfg.title, &readout);

    let pad = 6 * scale as i32;
    let axis_w = 34 * scale as i32;
    let px0 = r.x + axis_w;
    let py0 = body_top + 4;
    let px1 = r.right() - pad;
    let py1 = r.bottom() - (11 * scale as i32);
    if px1 - px0 < 20 || py1 - py0 < 16 {
        return;
    }

    // Plot area backdrop & subtle grid.
    c.fill_rect(px0, py0, px1 - px0, py1 - py0, [8, 12, 20, 190]);
    for g in 1..4 {
        let gy = py0 + (py1 - py0) * g / 4;
        c.fill_rect(px0, gy, px1 - px0, 1, [36, 48, 66, 150]);
    }
    c.stroke_rect(px0, py0, px1 - px0, py1 - py0, [58, 78, 108, 190]);

    let Some((_, vals, _)) = found else {
        c.draw_text_clipped("NO DATA", px0 + 6, (py0 + py1) / 2 - 4, scale, [150, 165, 185, 230], px1 - 2);
        return;
    };
    let n = time.len().min(vals.len());
    if n < 2 {
        c.draw_text_clipped("NO SAMPLES", px0 + 6, (py0 + py1) / 2 - 4, scale, [150, 165, 185, 230], px1 - 2);
        return;
    }
    let t0 = time[0];
    let t1 = time[n - 1].max(t0 + 1e-9);

    let (y_lo, mut y_hi) = match cfg.y_range {
        Some((lo, hi)) if hi > lo => (lo, hi),
        _ => {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for &v in &vals[..n] {
                if v.is_finite() {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
            if let Some((th, _)) = &cfg.threshold {
                lo = lo.min(*th);
                hi = hi.max(*th);
            }
            if !lo.is_finite() || !hi.is_finite() {
                (0.0, 1.0)
            } else if (hi - lo).abs() < 1e-9 {
                (lo - 1.0, hi + 1.0)
            } else {
                let pad_y = 0.08 * (hi - lo);
                (lo - pad_y, hi + pad_y)
            }
        }
    };
    if y_hi <= y_lo {
        y_hi = y_lo + 1.0;
    }

    let map_x = |t: f64| -> f64 { px0 as f64 + ((t - t0) / (t1 - t0)).clamp(0.0, 1.0) * (px1 - px0 - 1) as f64 };
    let map_y =
        |v: f64| -> f64 { py1 as f64 - 1.0 - ((v - y_lo) / (y_hi - y_lo)).clamp(0.0, 1.0) * (py1 - py0 - 2) as f64 };

    // Axis min/max labels.
    let fmt_axis = |v: f64| -> String {
        if v.abs() >= 1000.0 {
            format!("{v:.0}")
        } else if v.abs() >= 10.0 {
            format!("{v:.1}")
        } else {
            format!("{v:.2}")
        }
    };
    c.draw_text_clipped(&fmt_axis(y_hi), r.x + 3, py0, scale, [175, 192, 214, 240], px0 - 2);
    c.draw_text_clipped(
        &fmt_axis(y_lo),
        r.x + 3,
        (py1 - 7 * scale as i32).max(py0),
        scale,
        [175, 192, 214, 240],
        px0 - 2,
    );
    c.draw_text_clipped(&format!("{t0:.1}s"), px0, py1 + 2, scale, [155, 170, 192, 230], (px0 + px1) / 2);
    let t1_lbl = format!("{t1:.1}s");
    c.draw_text_clipped(
        &t1_lbl,
        (px1 - text_width(&t1_lbl, scale)).max(px0),
        py1 + 2,
        scale,
        [155, 170, 192, 230],
        px1,
    );

    // Optional threshold line (e.g. T_melt).
    if let Some((th, label)) = &cfg.threshold
        && *th >= y_lo
        && *th <= y_hi
    {
        let ty = map_y(*th).round() as i32;
        c.draw_dashed_hline(px0 + 1, px1 - 1, ty, 4, 3, [255, 105, 95, 225]);
        if !label.is_empty() {
            let ly = (ty - 8 * scale as i32).max(py0 + 1);
            c.draw_text_clipped(label, px0 + 4, ly, scale, [255, 130, 120, 250], px1 - 3);
        }
    }

    // Plot curve (downsample stride when series has many samples).
    let max_segs = ((px1 - px0) as usize * 2).max(64);
    let step = (n / max_segs).max(1);
    let col = [cfg.color[0], cfg.color[1], cfg.color[2], 255];
    let mut prev: Option<(f64, f64)> = None;
    let mut i = 0usize;
    while i < n {
        let v = vals[i];
        if v.is_finite() {
            let pt = (map_x(time[i]), map_y(v));
            if let Some(p0) = prev {
                c.draw_line_aa(p0.0, p0.1, pt.0, pt.1, 1.5, col);
            }
            prev = Some(pt);
        } else {
            prev = None;
        }
        if i + step >= n && i != n - 1 {
            i = n - 1;
        } else {
            i += step;
        }
    }

    // Red vertical playhead cursor at frame_t and current sample marker.
    let cx = map_x(frame_t).round() as i32;
    c.fill_rect(cx, py0 + 1, (scale as i32).min(2), py1 - py0 - 2, [242, 62, 62, 235]);
    if let Some(v) = cur_val {
        let cy = map_y(v);
        c.fill_circle_aa(cx as f64, cy, (2.5 * scale as f64).min(4.5), [255, 90, 90, 255]);
        c.fill_circle_aa(cx as f64, cy, (1.2 * scale as f64).min(2.2), [255, 255, 255, 255]);
    }
}

fn draw_plc_panel(
    c: &mut Canvas<'_>,
    r: Rect,
    scale: usize,
    bg_alpha: u8,
    frame_t: f64,
    cfg: &PlcPanel,
    res: &CaseResult,
) {
    let body_top = draw_panel_frame(c, r, scale, bg_alpha, &cfg.title, "RUN");
    let pad = 6 * scale as i32;
    let line_h = (14 * scale as i32).max(12);

    let time = res.time_cow();
    // Build rungs either from explicit config or auto-discovered PLC/digital channels.
    let mut rungs: Vec<(String, Vec<(String, bool, bool)>, (String, bool))> = Vec::new();
    for spec in &cfg.rungs {
        let contacts = spec
            .contacts
            .iter()
            .map(|(comp, ch, tag, nc)| {
                let raw =
                    find_channel(res, comp, ch).and_then(|(_, d, _)| sample_at(&time, &d, frame_t)).unwrap_or(0.0);
                let active = if *nc { raw <= 0.5 } else { raw > 0.5 };
                (tag.clone(), *nc, active)
            })
            .collect();
        let coil_val = find_channel(res, &spec.coil.0, &spec.coil.1)
            .and_then(|(_, d, _)| sample_at(&time, &d, frame_t))
            .unwrap_or(0.0)
            > 0.5;
        rungs.push((spec.label.clone(), contacts, (spec.coil.2.clone(), coil_val)));
    }

    let mut tags: Vec<(String, f64, bool)> = Vec::new();
    for (comp, ch, lbl) in &cfg.tags {
        let val = find_channel(res, comp, ch).and_then(|(_, d, _)| sample_at(&time, &d, frame_t)).unwrap_or(0.0);
        let is_warn = lbl.to_ascii_lowercase().contains("fault") || lbl.to_ascii_lowercase().contains("estop");
        tags.push((lbl.clone(), val, is_warn));
    }

    if rungs.is_empty() && tags.is_empty() {
        // Auto-discover PLC / logic / coil / contact channels.
        for (idx, ch) in res.channels.iter().enumerate() {
            let cl = ch.comp.to_ascii_lowercase();
            let nl = ch.name.to_ascii_lowercase();
            let is_plc = cl.contains("plc")
                || cl.contains("ladder")
                || cl.contains("ctl")
                || nl.starts_with("rung")
                || nl.starts_with("coil")
                || nl.starts_with("q0")
                || nl.starts_with("i0")
                || nl.contains("clamp")
                || nl.contains("weld")
                || nl.contains("estop")
                || nl.contains("fault");
            if !is_plc {
                continue;
            }
            let d = res.channel_cow(idx);
            let val = sample_at(&time, &d, frame_t).unwrap_or(0.0);
            if rungs.len() < 4 {
                let active = val > 0.5;
                let short = ch.name.chars().take(8).collect::<String>();
                rungs.push((format!("R{}", rungs.len() + 1), vec![(short.clone(), false, active)], (short, active)));
            } else if tags.len() < 4 {
                let is_warn = nl.contains("fault") || nl.contains("estop");
                tags.push((ch.name.chars().take(10).collect(), val, is_warn));
            }
        }
    }

    // Power rails (left energized rail in green, right neutral rail in steel gray).
    let rail_l = r.x + pad;
    let rail_r = r.right() - pad;
    let tags_h = if tags.is_empty() { 0 } else { 14 * scale as i32 + 4 };
    let ladder_bottom = (r.bottom() - tags_h - 4).max(body_top + line_h);
    c.fill_rect(rail_l, body_top + 2, 2, (ladder_bottom - body_top - 4).max(0), [68, 224, 118, 240]);
    c.fill_rect(rail_r - 2, body_top + 2, 2, (ladder_bottom - body_top - 4).max(0), [120, 138, 162, 220]);

    let mut y = body_top + 4;
    for (label, contacts, (coil_tag, coil_on)) in &rungs {
        if y + 10 * scale as i32 > ladder_bottom {
            break;
        }
        let all_on = contacts.iter().all(|(_, _, a)| *a);
        let rung_on = *coil_on || (!contacts.is_empty() && all_on);
        let wire_col = if rung_on { [64, 224, 112, 245] } else { [112, 126, 144, 210] };

        // Build clean ASCII ladder notation `|--[TAG]--(COIL)--|` with colored segments.
        let mut x = rail_l + 4;
        c.draw_text_clipped(label, x, y, scale, [175, 195, 220, 240], rail_r - 6);
        x += text_width(label, scale) + 4 * scale as i32;

        // Horizontal rung connector line.
        let mid_y = y + (3 * scale as i32);
        c.fill_rect(x, mid_y, (rail_r - 4 - x).max(0), 1, wire_col);

        for (tag, nc, active) in contacts.iter().take(2) {
            let sym = if *nc { "[/]" } else { "[ ]" };
            let c_col = if *active { [76, 238, 128, 255] } else { [145, 158, 174, 230] };
            let txt = format!("{sym}{}", tag.chars().take(5).collect::<String>());
            let tw = text_width(&txt, scale);
            if x + tw + 4 < rail_r - 40 * scale as i32 {
                c.fill_rect(x - 1, y - 1, tw + 2, 8 * scale as i32 + 2, [16, 24, 36, 235]);
                c.draw_text_clipped(&txt, x, y, scale, c_col, rail_r - 6);
                x += tw + 6 * scale as i32;
            }
        }

        // Output coil `( )TAG` near right rail.
        let coil_txt = format!("({})", coil_tag.chars().take(6).collect::<String>());
        let cw = text_width(&coil_txt, scale);
        let cx = (rail_r - 6 - cw).max(x);
        let coil_col = if *coil_on { [72, 242, 126, 255] } else { [142, 154, 170, 230] };
        c.fill_rect(cx - 2, y - 1, cw + 4, 8 * scale as i32 + 2, [16, 24, 36, 235]);
        c.draw_text_clipped(&coil_txt, cx, y, scale, coil_col, rail_r - 3);

        y += line_h;
    }

    if rungs.is_empty() && tags.is_empty() {
        c.draw_text_clipped("NO PLC CHANNELS", rail_l + 6, body_top + 10, scale, [150, 166, 188, 230], rail_r - 4);
    }

    // Bottom status tag badges in green / amber / gray.
    if !tags.is_empty() {
        let mut bx = r.x + pad;
        let by = r.bottom() - (13 * scale as i32);
        let bh = 10 * scale as i32;
        for (lbl, val, is_warn) in tags.iter().take(4) {
            let (bg, fg) = if *is_warn && *val > 0.5 {
                ([195, 128, 24, 235], [255, 250, 235, 255])
            } else if *val > 0.5 && (*val - 1.0).abs() < 0.55 {
                ([30, 148, 76, 235], [238, 255, 244, 255])
            } else if *val > 1.5 {
                ([178, 124, 32, 235], [255, 248, 230, 255])
            } else {
                ([62, 72, 86, 220], [200, 210, 222, 240])
            };
            let short = lbl.chars().take(7).collect::<String>();
            let bw = text_width(&short, scale) + 6 * scale as i32;
            if bx + bw > r.right() - pad {
                break;
            }
            c.fill_rect(bx, by, bw, bh, bg);
            c.stroke_rect(bx, by, bw, bh, [190, 210, 230, 140]);
            c.draw_text_clipped(&short, bx + 3 * scale as i32, by + scale as i32 + 1, scale, fg, bx + bw - 1);
            bx += bw + 4 * scale as i32;
        }
    }
}

fn draw_lidar_map_panel(
    c: &mut Canvas<'_>,
    r: Rect,
    scale: usize,
    bg_alpha: u8,
    frame_t: f64,
    cfg: &LidarMapPanel,
    res: &CaseResult,
) {
    // Sample actual & estimated trajectories up to frame_t.
    let actual_pair = cfg.actual_xy.as_ref().and_then(|(comp, xc, yc)| {
        let (_, xd, _) = find_channel(res, comp, xc)?;
        let (_, yd, _) = find_channel(res, comp, yc)?;
        Some((xd, yd))
    });
    let est_pair = cfg.estimated_xy.as_ref().and_then(|(comp, xc, yc)| {
        let (_, xd, _) = find_channel(res, comp, xc)?;
        let (_, yd, _) = find_channel(res, comp, yc)?;
        Some((xd, yd))
    });

    let time = res.time_cow();
    let cur_act = actual_pair
        .as_ref()
        .and_then(|(xd, yd)| Some([sample_at(&time, xd, frame_t)?, sample_at(&time, yd, frame_t)?]));
    let cur_est = est_pair
        .as_ref()
        .and_then(|(xd, yd)| Some([sample_at(&time, xd, frame_t)?, sample_at(&time, yd, frame_t)?]));

    let pos_err_mm = match (cur_act, cur_est) {
        (Some(a), Some(e)) => Some(((a[0] - e[0]).powi(2) + (a[1] - e[1]).powi(2)).sqrt() * 1000.0),
        (Some(a), None) if !cfg.planned_path.is_empty() => Some(point_to_polyline_dist(a, &cfg.planned_path) * 1000.0),
        _ => None,
    };
    let badge = match pos_err_mm {
        Some(mm) => format!("pos error: {mm:.1} mm"),
        None => "pos error: -- mm".to_string(),
    };

    let body_top = draw_panel_frame(c, r, scale, bg_alpha, &cfg.title, "");
    let pad = 6 * scale as i32;
    let badge_h = (12 * scale as i32).max(11);
    let mx0 = r.x + pad;
    let my0 = body_top + 3;
    let mx1 = r.right() - pad;
    let my1 = r.bottom() - badge_h - 4;
    if mx1 - mx0 < 24 || my1 - my0 < 20 {
        return;
    }

    // Floorplan bounding box.
    let [mut xmin, mut ymin, mut xmax, mut ymax] =
        cfg.floorplan_m.unwrap_or([f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY]);
    if cfg.floorplan_m.is_none() {
        for p in &cfg.planned_path {
            xmin = xmin.min(p[0]);
            ymin = ymin.min(p[1]);
            xmax = xmax.max(p[0]);
            ymax = ymax.max(p[1]);
        }
        if let Some((xd, yd)) = actual_pair.as_ref() {
            for (&x, &y) in xd.iter().zip(yd.iter()) {
                if x.is_finite() && y.is_finite() {
                    xmin = xmin.min(x);
                    ymin = ymin.min(y);
                    xmax = xmax.max(x);
                    ymax = ymax.max(y);
                }
            }
        }
        if !xmin.is_finite() || xmax <= xmin {
            xmin = -5.0;
            xmax = 5.0;
        }
        if !ymin.is_finite() || ymax <= ymin {
            ymin = -5.0;
            ymax = 5.0;
        }
        let px = ((xmax - xmin) * 0.12).max(0.5);
        let py = ((ymax - ymin) * 0.12).max(0.5);
        xmin -= px;
        xmax += px;
        ymin -= py;
        ymax += py;
    }
    let span_x = (xmax - xmin).max(1e-6);
    let span_y = (ymax - ymin).max(1e-6);
    let box_w = (mx1 - mx0 - 4) as f64;
    let box_h = (my1 - my0 - 4) as f64;
    let ppm = (box_w / span_x).min(box_h / span_y);
    let ox = mx0 as f64 + 2.0 + 0.5 * (box_w - span_x * ppm);
    let oy = my1 as f64 - 2.0 - 0.5 * (box_h - span_y * ppm);
    let to_px = |wx: f64, wy: f64| -> (f64, f64) { (ox + (wx - xmin) * ppm, oy - (wy - ymin) * ppm) };

    // Map viewport & floorplan walls.
    c.fill_rect(mx0, my0, mx1 - mx0, my1 - my0, [10, 15, 24, 215]);
    let (fx0, fy1) = to_px(xmin, ymin);
    let (fx1, fy0) = to_px(xmax, ymax);
    c.stroke_rect(
        fx0.round() as i32,
        fy0.round() as i32,
        (fx1 - fx0).round().max(2.0) as i32,
        (fy1 - fy0).round().max(2.0) as i32,
        [96, 134, 178, 220],
    );

    // Optional live LiDAR scan returns (in robot/sensor frame centered on actual pose).
    if let Some(scan) = nearest_lidar_scan(res, cfg.lidar_comp.as_deref(), frame_t) {
        let base = cur_act.unwrap_or([0.5 * (xmin + xmax), 0.5 * (ymin + ymax)]);
        let stride = (scan.points.len() / 240).max(1);
        for p in scan.points.iter().step_by(stride) {
            let (px, py) = to_px(base[0] + p[0] as f64, base[1] + p[1] as f64);
            let ix = px.round() as i32;
            let iy = py.round() as i32;
            if ix >= mx0 + 1 && ix < mx1 - 1 && iy >= my0 + 1 && iy < my1 - 1 {
                c.blend_px(ix, iy, [90, 215, 255, 200]);
            }
        }
    }

    // Planned route polyline.
    for seg in cfg.planned_path.windows(2) {
        let p0 = to_px(seg[0][0], seg[0][1]);
        let p1 = to_px(seg[1][0], seg[1][1]);
        c.draw_line_aa(p0.0, p0.1, p1.0, p1.1, 1.3, [140, 165, 195, 210]);
    }

    // Actual trajectory up to frame_t.
    let draw_traj = |c: &mut Canvas<'_>, pair: (&[f64], &[f64]), col: [u8; 4]| {
        let n = time.len().min(pair.0.len()).min(pair.1.len());
        let mut prev: Option<(f64, f64)> = None;
        for k in 0..n {
            if time[k] > frame_t + 1e-9 {
                break;
            }
            let (x, y) = (pair.0[k], pair.1[k]);
            if x.is_finite() && y.is_finite() {
                let pt = to_px(x, y);
                if let Some(p0) = prev {
                    c.draw_line_aa(p0.0, p0.1, pt.0, pt.1, 1.6, col);
                }
                prev = Some(pt);
            }
        }
    };
    if let Some((xd, yd)) = actual_pair.as_ref() {
        draw_traj(c, (xd.as_ref(), yd.as_ref()), [68, 228, 128, 245]);
    }
    if let Some((xd, yd)) = est_pair.as_ref() {
        draw_traj(c, (xd.as_ref(), yd.as_ref()), [255, 190, 64, 235]);
    }
    if let Some(a) = cur_act {
        let (px, py) = to_px(a[0], a[1]);
        c.fill_circle_aa(px, py, (2.6 * scale as f64).min(4.5), [80, 250, 140, 255]);
    }
    if let Some(e) = cur_est {
        let (px, py) = to_px(e[0], e[1]);
        c.fill_circle_aa(px, py, (2.0 * scale as f64).min(3.5), [255, 196, 68, 255]);
    }

    // Bottom position error badge.
    let err_ok = pos_err_mm.is_none_or(|mm| mm < 25.0);
    let badge_bg = if err_ok { [24, 96, 68, 235] } else { [176, 68, 36, 235] };
    let by = my1 + 3;
    c.fill_rect(mx0, by, mx1 - mx0, badge_h, badge_bg);
    c.draw_text_clipped(
        &badge,
        mx0 + 4 * scale as i32,
        by + ((badge_h - 7 * scale as i32) / 2).max(1),
        scale,
        [242, 252, 248, 255],
        mx1 - 2,
    );
}

fn draw_camera_inset(
    c: &mut Canvas<'_>,
    r: Rect,
    scale: usize,
    bg_alpha: u8,
    frame_t: f64,
    cfg: &CameraInsetPanel,
    res: &CaseResult,
) {
    let time = res.time_cow();
    // Evaluate measured metric (e.g. weld length) and PASS/FAIL status.
    let (metric_val, metric_lbl, metric_unit) = if let Some((comp, ch, lbl, unit)) = &cfg.metric {
        let v = find_channel(res, comp, ch).and_then(|(_, d, _)| sample_at(&time, &d, frame_t));
        (v, lbl.as_str(), unit.as_str())
    } else if let Some(wl) = cfg.weld_length_mm {
        (Some(wl), "WELD", "mm")
    } else {
        (None, "WELD", "mm")
    };

    let pass = if let Some((comp, ch)) = &cfg.pass_channel {
        find_channel(res, comp, ch).and_then(|(_, d, _)| sample_at(&time, &d, frame_t)).is_some_and(|v| v > 0.5)
    } else if let (Some(v), Some((lo, hi))) = (metric_val, cfg.pass_range) {
        v >= lo && v <= hi
    } else {
        cfg.status_pass.unwrap_or(true)
    };

    let status_txt = if pass { "PASS" } else { "FAIL" };
    let body_top = draw_panel_frame(c, r, scale, bg_alpha, &cfg.title, status_txt);
    let pad = 5 * scale as i32;
    let banner_h = (13 * scale as i32).max(11);
    let vx0 = r.x + pad;
    let vy0 = body_top + 2;
    let vx1 = r.right() - pad;
    let vy1 = r.bottom() - banner_h - 4;
    if vx1 - vx0 < 20 || vy1 - vy0 < 16 {
        return;
    }

    c.fill_rect(vx0, vy0, vx1 - vx0, vy1 - vy0, [8, 11, 16, 235]);
    if let Some(frame) = nearest_camera_frame(res, &cfg.camera_comp, frame_t) {
        if frame.width > 0 && frame.height > 0 && frame.rgba.len() >= (frame.width as usize * frame.height as usize * 4)
        {
            // Preserve aspect ratio inside viewport.
            let vw = (vx1 - vx0) as f64;
            let vh = (vy1 - vy0) as f64;
            let s = (vw / frame.width as f64).min(vh / frame.height as f64);
            let dw = (frame.width as f64 * s).round().max(1.0) as i32;
            let dh = (frame.height as f64 * s).round().max(1.0) as i32;
            let dx = vx0 + (vx1 - vx0 - dw) / 2;
            let dy = vy0 + (vy1 - vy0 - dh) / 2;
            c.blit_rgba_scaled(frame, dx, dy, dw, dh);
        }
    } else {
        // Clean synthetic inspection grid placeholder when no raw camera frame was captured.
        for gx in (vx0 + 12..vx1).step_by(12) {
            c.fill_rect(gx, vy0, 1, vy1 - vy0, [32, 42, 56, 170]);
        }
        for gy in (vy0 + 12..vy1).step_by(12) {
            c.fill_rect(vx0, gy, vx1 - vx0, 1, [32, 42, 56, 170]);
        }
        c.draw_text_clipped("NO CAM FRAME", vx0 + 4, (vy0 + vy1) / 2 - 4, scale, [155, 170, 192, 220], vx1 - 2);
    }
    c.stroke_rect(vx0, vy0, vx1 - vx0, vy1 - vy0, [74, 100, 134, 210]);

    // Bottom inspection status banner (`PASS` / `FAIL` + measured weld length).
    let by = vy1 + 2;
    let banner_bg = if pass { [28, 152, 76, 242] } else { [202, 46, 46, 242] };
    c.fill_rect(vx0, by, vx1 - vx0, banner_h, banner_bg);
    let ty = by + ((banner_h - 7 * scale as i32) / 2).max(1);
    c.draw_text_clipped(status_txt, vx0 + 4 * scale as i32, ty, scale, [255, 255, 255, 255], vx1 - 4);
    let metric_str = match metric_val {
        Some(v) => format!("{metric_lbl}: {v:.1} {metric_unit}"),
        None => format!("{metric_lbl}: -- {metric_unit}"),
    };
    let mw = text_width(&metric_str, scale);
    let mx = (vx1 - 4 * scale as i32 - mw).max(vx0 + text_width(status_txt, scale) + 8 * scale as i32);
    c.draw_text_clipped(&metric_str, mx, ty, scale, [248, 252, 255, 255], vx1 - 2);
}

// ------------------------------------------------------------------------------------ software raster primitives

struct Canvas<'a> {
    rgba: &'a mut [u8],
    w: usize,
    h: usize,
}

impl<'a> Canvas<'a> {
    #[inline]
    fn blend_px(&mut self, x: i32, y: i32, col: [u8; 4]) {
        if x < 0 || y < 0 || (x as usize) >= self.w || (y as usize) >= self.h || col[3] == 0 {
            return;
        }
        let idx = ((y as usize) * self.w + (x as usize)) * 4;
        let a = col[3] as u32;
        if a == 255 {
            self.rgba[idx] = col[0];
            self.rgba[idx + 1] = col[1];
            self.rgba[idx + 2] = col[2];
            self.rgba[idx + 3] = 255;
            return;
        }
        let inv = 255 - a;
        self.rgba[idx] = ((col[0] as u32 * a + self.rgba[idx] as u32 * inv) / 255) as u8;
        self.rgba[idx + 1] = ((col[1] as u32 * a + self.rgba[idx + 1] as u32 * inv) / 255) as u8;
        self.rgba[idx + 2] = ((col[2] as u32 * a + self.rgba[idx + 2] as u32 * inv) / 255) as u8;
        self.rgba[idx + 3] = 255;
    }

    fn fill_rect(&mut self, x: i32, y: i32, w: i32, h: i32, col: [u8; 4]) {
        if w <= 0 || h <= 0 {
            return;
        }
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + w).min(self.w as i32);
        let y1 = (y + h).min(self.h as i32);
        for py in y0..y1 {
            for px in x0..x1 {
                self.blend_px(px, py, col);
            }
        }
    }

    fn stroke_rect(&mut self, x: i32, y: i32, w: i32, h: i32, col: [u8; 4]) {
        if w <= 0 || h <= 0 {
            return;
        }
        self.fill_rect(x, y, w, 1, col);
        self.fill_rect(x, y + h - 1, w, 1, col);
        self.fill_rect(x, y, 1, h, col);
        self.fill_rect(x + w - 1, y, 1, h, col);
    }

    fn draw_dashed_hline(&mut self, x0: i32, x1: i32, y: i32, dash: i32, gap: i32, col: [u8; 4]) {
        let period = (dash + gap).max(1);
        let mut x = x0;
        while x <= x1 {
            if (x - x0) % period < dash {
                self.blend_px(x, y, col);
            }
            x += 1;
        }
    }

    /// Distance-coverage antialiased line segment with configurable thickness [px].
    fn draw_line_aa(&mut self, x0: f64, y0: f64, x1: f64, y1: f64, width: f64, col: [u8; 4]) {
        let dx = x1 - x0;
        let dy = y1 - y0;
        let len2 = dx * dx + dy * dy;
        let half = (width * 0.5).max(0.5);
        let pad = half + 1.0;
        let min_x = (x0.min(x1) - pad).floor().max(0.0) as i32;
        let max_x = (x0.max(x1) + pad).ceil().min(self.w as f64 - 1.0) as i32;
        let min_y = (y0.min(y1) - pad).floor().max(0.0) as i32;
        let max_y = (y0.max(y1) + pad).ceil().min(self.h as f64 - 1.0) as i32;
        if min_x > max_x || min_y > max_y {
            return;
        }
        for py in min_y..=max_y {
            let fy = py as f64 + 0.5;
            for px in min_x..=max_x {
                let fx = px as f64 + 0.5;
                let t = if len2 > 1e-12 { (((fx - x0) * dx + (fy - y0) * dy) / len2).clamp(0.0, 1.0) } else { 0.0 };
                let qx = x0 + t * dx;
                let qy = y0 + t * dy;
                let d = ((fx - qx).powi(2) + (fy - qy).powi(2)).sqrt();
                let cov = (half + 0.5 - d).clamp(0.0, 1.0);
                if cov > 0.0 {
                    let a = (col[3] as f64 * cov).round() as u8;
                    self.blend_px(px, py, [col[0], col[1], col[2], a]);
                }
            }
        }
    }

    fn fill_circle_aa(&mut self, cx: f64, cy: f64, r: f64, col: [u8; 4]) {
        let min_x = (cx - r - 1.0).floor().max(0.0) as i32;
        let max_x = (cx + r + 1.0).ceil().min(self.w as f64 - 1.0) as i32;
        let min_y = (cy - r - 1.0).floor().max(0.0) as i32;
        let max_y = (cy + r + 1.0).ceil().min(self.h as f64 - 1.0) as i32;
        for py in min_y..=max_y {
            let dy = py as f64 + 0.5 - cy;
            for px in min_x..=max_x {
                let dx = px as f64 + 0.5 - cx;
                let d = (dx * dx + dy * dy).sqrt();
                let cov = (r + 0.5 - d).clamp(0.0, 1.0);
                if cov > 0.0 {
                    let a = (col[3] as f64 * cov).round() as u8;
                    self.blend_px(px, py, [col[0], col[1], col[2], a]);
                }
            }
        }
    }

    fn blit_rgba_scaled(&mut self, src: &CameraRgbaFrame, dx: i32, dy: i32, dw: i32, dh: i32) {
        if dw <= 0 || dh <= 0 || src.width == 0 || src.height == 0 {
            return;
        }
        let sw = src.width as usize;
        let sh = src.height as usize;
        for j in 0..dh {
            let py = dy + j;
            if py < 0 || (py as usize) >= self.h {
                continue;
            }
            let sy = ((j as f64 + 0.5) * sh as f64 / dh as f64 - 0.5).clamp(0.0, (sh - 1) as f64);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let wy = sy - y0 as f64;
            for i in 0..dw {
                let px = dx + i;
                if px < 0 || (px as usize) >= self.w {
                    continue;
                }
                let sx = ((i as f64 + 0.5) * sw as f64 / dw as f64 - 0.5).clamp(0.0, (sw - 1) as f64);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let wx = sx - x0 as f64;

                let p00 = (y0 * sw + x0) * 4;
                let p10 = (y0 * sw + x1) * 4;
                let p01 = (y1 * sw + x0) * 4;
                let p11 = (y1 * sw + x1) * 4;
                let mut col = [0u8; 4];
                for ch in 0..4 {
                    let top = src.rgba[p00 + ch] as f64 * (1.0 - wx) + src.rgba[p10 + ch] as f64 * wx;
                    let bot = src.rgba[p01 + ch] as f64 * (1.0 - wx) + src.rgba[p11 + ch] as f64 * wx;
                    col[ch] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
                }
                col[3] = 255;
                self.blend_px(px, py, col);
            }
        }
    }

    fn draw_text_clipped(&mut self, text: &str, x: i32, y: i32, scale: usize, col: [u8; 4], max_x: i32) {
        let s = scale.max(1) as i32;
        let adv = 6 * s;
        let mut cx = x;
        for ch in text.chars() {
            if cx + 5 * s > max_x {
                break;
            }
            let rows = glyph_5x7(ch);
            for (ry, &bits) in rows.iter().enumerate() {
                for rx in 0..5 {
                    if (bits >> (4 - rx)) & 1 != 0 {
                        for sy in 0..s {
                            for sx in 0..s {
                                self.blend_px(cx + rx * s + sx, y + ry as i32 * s + sy, col);
                            }
                        }
                    }
                }
            }
            cx += adv;
        }
    }
}

fn text_width(text: &str, scale: usize) -> i32 {
    let n = text.chars().count() as i32;
    if n == 0 { 0 } else { (n * 6 - 1) * scale.max(1) as i32 }
}

// ------------------------------------------------------------------------------------ clean-room 5x7 ASCII font

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        ' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '%' => [0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '*' => [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F],
        'b' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E],
        'c' => [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E],
        'd' => [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F],
        'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E],
        'f' => [0x06, 0x08, 0x1C, 0x08, 0x08, 0x08, 0x08],
        'g' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'h' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x11],
        'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E],
        'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C],
        'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
        'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x15, 0x11],
        'n' => [0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x11],
        'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
        'p' => [0x00, 0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10],
        'q' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x01],
        'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
        's' => [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E],
        't' => [0x08, 0x08, 0x1E, 0x08, 0x08, 0x09, 0x06],
        'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D],
        'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A],
        'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11],
        'y' => [0x00, 0x11, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'z' => [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F],
        _ => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
    }
}

// ------------------------------------------------------------------------------------ unit tests

#[cfg(test)]
mod tests {
    use super::*;
    use omp_core::run::{ChannelMeta, empty_result};
    use omp_core::sensors::{CameraRgbaFrame, LidarPointCloud, SensorRawCapture, SensorRawData};

    fn sample_case_result() -> CaseResult {
        let mut res = empty_result(&omp_core::model::Project::default(), 0);
        let n = 41usize;
        res.time = (0..n).map(|i| i as f64 * 0.1).collect();
        // 0: weld temperature
        res.channels.push(ChannelMeta { comp: "weld_pool".into(), name: "temperature".into(), unit: "K".into() });
        res.data.push(res.time.iter().map(|&t| 300.0 + 1600.0 * (-(t - 2.0).powi(2) / 1.2).exp()).collect());
        // 1: PLC clamp contact
        res.channels.push(ChannelMeta { comp: "plc_cell".into(), name: "clamp_ok".into(), unit: "-".into() });
        res.data.push(res.time.iter().map(|&t| if t >= 0.5 { 1.0 } else { 0.0 }).collect());
        // 2: PLC arc coil
        res.channels.push(ChannelMeta { comp: "plc_cell".into(), name: "arc_en".into(), unit: "-".into() });
        res.data.push(res.time.iter().map(|&t| if (1.0..=3.0).contains(&t) { 1.0 } else { 0.0 }).collect());
        // 3,4: AMR actual x, y
        res.channels.push(ChannelMeta { comp: "amr".into(), name: "x".into(), unit: "m".into() });
        res.data.push(res.time.iter().map(|&t| 1.5 * t).collect());
        res.channels.push(ChannelMeta { comp: "amr".into(), name: "y".into(), unit: "m".into() });
        res.data.push(res.time.iter().map(|&t| 0.2 * (t * 0.8).sin()).collect());
        // 5,6: AMR estimated x, y (12 mm offset)
        res.channels.push(ChannelMeta { comp: "amr_est".into(), name: "x".into(), unit: "m".into() });
        res.data.push(res.time.iter().map(|&t| 1.5 * t + 0.012).collect());
        res.channels.push(ChannelMeta { comp: "amr_est".into(), name: "y".into(), unit: "m".into() });
        res.data.push(res.time.iter().map(|&t| 0.2 * (t * 0.8).sin()).collect());

        // Raw inspection camera frame (16x12 warm gradient) + LiDAR scan.
        let mut cam_rgba = vec![0u8; 16 * 12 * 4];
        for y in 0..12 {
            for x in 0..16 {
                let p = (y * 16 + x) * 4;
                cam_rgba[p] = (x * 16) as u8;
                cam_rgba[p + 1] = (y * 20) as u8;
                cam_rgba[p + 2] = 180;
                cam_rgba[p + 3] = 255;
            }
        }
        res.sensor_raw.push(SensorRawCapture {
            comp: "insp_cam".into(),
            kind: "sens_camera".into(),
            data: SensorRawData::CameraRgba(vec![CameraRgbaFrame { t: 2.0, width: 16, height: 12, rgba: cam_rgba }]),
            comp_id: 0,
            body_idx: -1,
            mount_offset: [0.0; 3],
            mount_quat: [1.0, 0.0, 0.0, 0.0],
            fov_deg: 60.0,
            aspect: 16.0 / 12.0,
            max_range: 0.0,
            exposure_label: String::new(),
            vision_overlays: Vec::new(),
        });
        res.sensor_raw.push(SensorRawCapture {
            comp: "amr_lidar".into(),
            kind: "sens_lidar".into(),
            data: SensorRawData::Lidar(vec![LidarPointCloud {
                t: 2.0,
                sensor_pos: [0.0; 3],
                sensor_quat: [1.0, 0.0, 0.0, 0.0],
                points: vec![[1.0, 0.5, 0.0, 0.8], [-1.2, 0.4, 0.0, 0.7], [0.2, -1.0, 0.0, 0.9]],
            }]),
            comp_id: 0,
            body_idx: -1,
            mount_offset: [0.0; 3],
            mount_quat: [1.0, 0.0, 0.0, 0.0],
            fov_deg: 360.0,
            aspect: 1.0,
            max_range: 10.0,
            exposure_label: String::new(),
            vision_overlays: Vec::new(),
        });
        res
    }

    fn full_hud_config() -> HudConfig {
        HudConfig {
            title: "Robotic Weld Cell Telemetry".into(),
            show_title_bar: true,
            time_series: vec![TimeSeriesPanel {
                title: "Weld Pool Temp".into(),
                comp: "weld_pool".into(),
                channel: "temperature".into(),
                unit: "K".into(),
                threshold: Some((1720.0, "T_melt".into())),
                y_range: None,
                color: [255, 165, 40],
                anchor: HudAnchor::BottomLeft,
            }],
            plc: Some(PlcPanel {
                title: "PLC Ladder / I/O".into(),
                rungs: vec![PlcRungSpec {
                    label: "R01".into(),
                    contacts: vec![("plc_cell".into(), "clamp_ok".into(), "CLMP".into(), false)],
                    coil: ("plc_cell".into(), "arc_en".into(), "ARC".into()),
                }],
                tags: vec![("plc_cell".into(), "clamp_ok".into(), "CLAMP".into())],
                anchor: HudAnchor::TopRight,
            }),
            lidar_map: Some(LidarMapPanel {
                title: "AMR Map Match".into(),
                floorplan_m: Some([-1.0, -2.0, 8.0, 2.0]),
                planned_path: vec![[0.0, 0.0], [6.0, 0.0]],
                actual_xy: Some(("amr".into(), "x".into(), "y".into())),
                estimated_xy: Some(("amr_est".into(), "x".into(), "y".into())),
                lidar_comp: Some("amr_lidar".into()),
                anchor: HudAnchor::BottomRight,
            }),
            camera_inset: Some(CameraInsetPanel {
                title: "Vision Inspect".into(),
                camera_comp: "insp_cam".into(),
                metric: None,
                pass_range: None,
                pass_channel: None,
                weld_length_mm: Some(48.5),
                status_pass: Some(true),
                anchor: HudAnchor::TopLeft,
            }),
            exposure_badge: None,
            opacity: 0.85,
        }
    }

    #[test]
    fn hud_composites_nonzero_overlay_on_large_frame() {
        let res = sample_case_result();
        let cfg = full_hud_config();
        let (w, h) = (1280u32, 720u32);
        let base: Vec<u8> = [240u8, 240, 240, 255].repeat((w * h) as usize);
        let mut rgba = base.clone();
        composite_hud_rgba(&mut rgba, w, h, 2.0, &cfg, &res);

        let changed = rgba.chunks_exact(4).zip(base.chunks_exact(4)).filter(|(a, b)| a != b).count();
        assert!(changed > 50_000, "expected substantial HUD overlay pixels, got {changed}");
        // Verify alpha stays opaque on every pixel.
        assert!(rgba.chunks_exact(4).all(|p| p[3] == 255));
    }

    #[test]
    fn hud_handles_small_tiny_and_oversized_frames_safely() {
        let res = sample_case_result();
        let cfg = full_hud_config();

        // Small frame: should overlay cleanly without panicking.
        let (sw, sh) = (320u32, 240u32);
        let mut small = vec![128u8; (sw * sh * 4) as usize];
        composite_hud_rgba(&mut small, sw, sh, 1.5, &cfg, &res);
        assert!(small.iter().any(|&v| v != 128), "small 320x240 frame should still show HUD");

        // Tiny frames and empty/short buffers must never panic.
        for (w, h) in [(0u32, 0u32), (16, 16), (64, 48), (120, 90)] {
            let mut buf = vec![42u8; (w * h * 4) as usize];
            composite_hud_rgba(&mut buf, w, h, 0.5, &cfg, &res);
        }
        let mut short = vec![0u8; 16];
        composite_hud_rgba(&mut short, 100, 100, 0.5, &cfg, &res);

        // Large 1920x1080 frame (triggers 2x bitmap font scaling).
        let (lw, lh) = (1920u32, 1080u32);
        let mut large = vec![200u8; (lw * lh * 4) as usize];
        composite_hud_rgba(&mut large, lw, lh, 2.0, &cfg, &res);
        let changed = large.chunks_exact(4).filter(|p| p[0] != 200 || p[1] != 200 || p[2] != 200).count();
        assert!(changed > 100_000, "1080p frame should render full scaled HUD panels (got {changed})");
    }
}

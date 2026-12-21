//! Calibrated Camera Weld & Quality Vision Inspection (`ctl_vision_measure`).
//!
//! Pure-Rust image-based dimensional metrology and continuity defect inspection operating
//! directly on [`CameraRgbaFrame`] buffers captured by `sens_camera` (including FE/thermal
//! software-composited weld-bead frames stored in `CaseResult::sensor_raw`).
//!
//! # Governing Equations & Metrology Pipeline (SI / mm Units)
//!
//! 1. **Pinhole Camera Pixel-to-Millimetre Calibration:**
//!    When an explicit calibration `mm_per_px > 0` is not given, the object-plane scale at working
//!    distance $d_{\text{cam}}$ (`m`) with horizontal field of view $\theta_h$ (`rad`) and image
//!    width $W$ (`px`) follows the thin-lens / pinhole projection:
//!    $$W_{\text{scene}} = 2\,d_{\text{cam}}\tan\!\left(\frac{\theta_h}{2}\right), \qquad
//!      s_{\text{mm/px}} = \frac{1000\,W_{\text{scene}}}{W}.$$
//!
//! 2. **ROI Detection Modes** (operating on normalized region `[u0, v0, u1, v1]` in $[0, 1]^4$):
//!    - `ThermalHotspot`: separates hot thermal-colormap pixels (yellow/orange/red/incandescent
//!      white) from cool or neutral-gray backgrounds via
//!      $S = \max\!\left(\frac{\max(R - B, 0)}{255},\; \mathbf{1}_{R \ge 235, G \ge 215, R \ge B}\frac{R + G}{510}\right)$.
//!    - `LumaThreshold`: ITU-R BT.709 relative luminance
//!      $Y = (0.2126\,R + 0.7152\,G + 0.0722\,B) / 255$.
//!    - `RedChannel`: normalized red intensity $R / 255$.
//!    - `ColorDelta`: normalized Euclidean sRGB contrast
//!      $\Delta E_{\text{RGB}} = \|\mathbf{c} - \mathbf{c}_{\text{ref}}\|_2 / (255\sqrt{3})$
//!      against an explicit reference color or the ROI perimeter background estimate.
//!
//! 3. **4-Connected Component Labeling & Continuity Gap Detection:**
//!    Thresholded foreground pixels are grouped into 4-connected blobs; speckles smaller than
//!    `min_blob_px` are discarded. The number of significant components $N_b$ yields continuity
//!    break count $N_{\text{gap}} = \max(N_b - 1, 0)$, catching arc-loss splits or cold skips.
//!
//! 4. **Principal-Axis (PCA) Oriented Bounding Length & Width:**
//!    For the largest connected component $\mathcal{B}$ with pixel centers $(x_k + \tfrac{1}{2}, y_k + \tfrac{1}{2})$
//!    and centroid $(\bar{x}, \bar{y})$, the $2 \times 2$ covariance matrix $(C_{xx}, C_{xy}, C_{yy})$
//!    defines the major axis angle $\theta = \tfrac{1}{2}\operatorname{atan2}(2 C_{xy}, C_{xx} - C_{yy})$
//!    and orthonormal frame $\mathbf{e}_1 = [\cos\theta, \sin\theta]^T$,
//!    $\mathbf{e}_2 = [-\sin\theta, \cos\theta]^T$. Projecting all pixel corners
//!    $(x_k \pm \tfrac{1}{2}, y_k \pm \tfrac{1}{2})$ onto $\mathbf{e}_1$ and $\mathbf{e}_2$ yields
//!    exact orientation-invariant extent $(L_{\text{px}}, W_{\text{px}})$, converted to millimetres
//!    via $L_{\text{mm}} = s_{\text{mm/px}} L_{\text{px}}$, $W_{\text{mm}} = s_{\text{mm/px}} W_{\text{px}}$,
//!    and $A_{\text{mm}^2} = |\mathcal{B}|\,s_{\text{mm/px}}^2$.

use super::{CameraRgbaFrame, SensorRawData, VisionOverlayFrame};
use crate::comp_def::{Cat, CompDef, Dim, Domain, Side, interface};
use crate::model::{Project, Value};
use crate::params::P;
use crate::result::ChannelMeta;
use crate::run::CaseResult;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Component kind identifier for the calibrated camera weld & quality vision measurement block.
pub const CTL_VISION_MEASURE: &str = "ctl_vision_measure";

/// Choice labels exposed on `ctl_vision_measure`.
pub const VISION_DETECT_MODES: &[&str] = &["ThermalHotspot", "LumaThreshold", "RedChannel", "ColorDelta"];

/// Foreground segmentation mode applied inside the calibrated ROI.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VisionDetectMode {
    #[default]
    ThermalHotspot,
    LumaThreshold,
    RedChannel,
    ColorDelta,
}

impl VisionDetectMode {
    /// Parse a case-insensitive mode name (`"ThermalHotspot"`, `"LumaThreshold"`, `"RedChannel"`, `"ColorDelta"`).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "thermalhotspot" | "thermal_hotspot" | "thermal" => Ok(Self::ThermalHotspot),
            "lumathreshold" | "luma_threshold" | "luma" => Ok(Self::LumaThreshold),
            "redchannel" | "red_channel" | "red" => Ok(Self::RedChannel),
            "colordelta" | "color_delta" | "delta" => Ok(Self::ColorDelta),
            other => Err(format!(
                "unknown vision detection mode '{other}'; expected ThermalHotspot, LumaThreshold, RedChannel, or ColorDelta"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ThermalHotspot => "ThermalHotspot",
            Self::LumaThreshold => "LumaThreshold",
            Self::RedChannel => "RedChannel",
            Self::ColorDelta => "ColorDelta",
        }
    }
}

/// Configuration for [`measure_camera_frame`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisionMeasureConfig {
    /// Normalized region of interest `[u0, v0, u1, v1]` in `[0, 1]` (`u` horizontal, `v` vertical).
    pub roi: [f64; 4],
    /// Explicit calibrated scale in `mm/px` (set `<= 0.0` to auto-compute from `camera_distance_m`,
    /// `fov_h_deg`, and frame width).
    pub mm_per_px: f64,
    /// Camera-to-target working distance (`m`) used when `mm_per_px <= 0.0`.
    pub camera_distance_m: f64,
    /// Camera horizontal field of view (`deg`) used when `mm_per_px <= 0.0`.
    pub fov_h_deg: f64,
    /// Pixel segmentation mode.
    pub mode: VisionDetectMode,
    /// Detection threshold (normalized `[0, 1]`, or 8-bit `(1, 255]` which is auto-scaled by `/255`).
    pub threshold: f64,
    /// Minimum acceptable continuous feature length (`mm`) for `pass == true`.
    pub min_length_mm: f64,
    /// Maximum acceptable continuous feature length (`mm`) for `pass == true`.
    pub max_length_mm: f64,
    /// Minimum pixel count for a connected blob to count as a significant feature (noise filter).
    #[serde(default = "default_min_blob_px")]
    pub min_blob_px: usize,
    /// Maximum permissible continuity break count (`gap_count = blob_count - 1`) for `pass == true`.
    #[serde(default)]
    pub max_gap_count: usize,
    /// Optional explicit background reference RGB for [`VisionDetectMode::ColorDelta`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_rgb: Option<[u8; 3]>,
}

fn default_min_blob_px() -> usize {
    4
}

impl Default for VisionMeasureConfig {
    fn default() -> Self {
        Self {
            roi: [0.0, 0.0, 1.0, 1.0],
            mm_per_px: 0.0,
            camera_distance_m: 0.50,
            fov_h_deg: 45.0,
            mode: VisionDetectMode::ThermalHotspot,
            threshold: 0.45,
            min_length_mm: 25.0,
            max_length_mm: 40.0,
            min_blob_px: 4,
            max_gap_count: 0,
            ref_rgb: None,
        }
    }
}

impl VisionMeasureConfig {
    /// Resolve the effective `mm/px` scale for an image of `width` pixels.
    pub fn effective_mm_per_px(&self, width: u32) -> f64 {
        if self.mm_per_px > 0.0 && self.mm_per_px.is_finite() {
            return self.mm_per_px;
        }
        let w = (width as f64).max(1.0);
        let d = self.camera_distance_m.max(1e-4);
        let half_fov = (0.5 * self.fov_h_deg.clamp(1.0, 175.0)).to_radians();
        let scene_width_mm = 1000.0 * 2.0 * d * half_fov.tan();
        scene_width_mm / w
    }
}

/// Metrology and pass/fail inspection output from [`measure_camera_frame`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisionMeasureResult {
    /// Principal-axis bounding length of the largest continuous connected blob (`mm`).
    pub measured_length_mm: f64,
    /// Principal-axis bounding width of the largest continuous connected blob (`mm`).
    pub measured_width_mm: f64,
    /// Total principal-axis span across all significant blobs (`mm`).
    pub total_span_mm: f64,
    /// Number of significant 4-connected foreground blobs (`area_px >= min_blob_px`).
    pub blob_count: usize,
    /// Number of continuity gaps between disjoint blobs (`blob_count.saturating_sub(1)`).
    pub gap_count: usize,
    /// Area of the largest continuous blob (`mm^2`).
    pub area_mm2: f64,
    /// Summed area of all significant blobs (`mm^2`).
    pub total_area_mm2: f64,
    /// Sub-pixel centroid `(cx, cy)` of the largest blob in full-image pixel coordinates (`px`).
    pub centroid_px: [f64; 2],
    /// Four ordered corners of the PCA oriented bounding box in full-image pixel coordinates (`px`).
    pub obb_corners_px: [[f64; 2]; 4],
    /// Principal-axis orientation of the largest blob in image coordinates (`deg`, `(-90, 90]`).
    pub orientation_deg: f64,
    /// Effective pixel calibration scale used (`mm/px`).
    pub mm_per_px_used: f64,
    /// Inspection verdict: `true` iff at least one blob is present, `gap_count <= max_gap_count`,
    /// and `min_length_mm <= measured_length_mm <= max_length_mm`.
    pub pass: bool,
}

/// Perform calibrated ROI thresholding, 4-connected blob labeling, continuity gap detection,
/// and PCA-oriented length/width measurement on an RGBA8 camera frame.
pub fn measure_camera_frame(frame: &CameraRgbaFrame, cfg: &VisionMeasureConfig) -> VisionMeasureResult {
    let mm_per_px = cfg.effective_mm_per_px(frame.width);
    let empty = VisionMeasureResult {
        measured_length_mm: 0.0,
        measured_width_mm: 0.0,
        total_span_mm: 0.0,
        blob_count: 0,
        gap_count: 0,
        area_mm2: 0.0,
        total_area_mm2: 0.0,
        centroid_px: [0.0, 0.0],
        obb_corners_px: [[0.0, 0.0]; 4],
        orientation_deg: 0.0,
        mm_per_px_used: mm_per_px,
        pass: false,
    };

    let w = frame.width as usize;
    let h = frame.height as usize;
    if w == 0 || h == 0 || frame.rgba.len() < 4 * w * h {
        return empty;
    }

    // Clamp and convert normalized ROI [u0, v0, u1, v1] into pixel rectangle [x0..x1) x [y0..y1).
    let u0 = cfg.roi[0].min(cfg.roi[2]).clamp(0.0, 1.0);
    let u1 = cfg.roi[0].max(cfg.roi[2]).clamp(0.0, 1.0);
    let v0 = cfg.roi[1].min(cfg.roi[3]).clamp(0.0, 1.0);
    let v1 = cfg.roi[1].max(cfg.roi[3]).clamp(0.0, 1.0);

    let x0 = ((u0 * w as f64).floor() as usize).min(w);
    let x1 = ((u1 * w as f64).ceil() as usize).clamp(x0, w);
    let y0 = ((v0 * h as f64).floor() as usize).min(h);
    let y1 = ((v1 * h as f64).ceil() as usize).clamp(y0, h);
    let rw = x1.saturating_sub(x0);
    let rh = y1.saturating_sub(y0);
    if rw == 0 || rh == 0 {
        return empty;
    }

    // Normalize threshold: accept either [0, 1] or 8-bit (1, 255].
    let thresh =
        if cfg.threshold > 1.0 { (cfg.threshold / 255.0).clamp(0.0, 1.0) } else { cfg.threshold.clamp(0.0, 1.0) };

    // Reference RGB for ColorDelta mode (explicit or ROI border mean).
    let ref_rgb = if cfg.mode == VisionDetectMode::ColorDelta {
        cfg.ref_rgb.unwrap_or_else(|| estimate_roi_border_rgb(frame, x0, y0, x1, y1))
    } else {
        [0, 0, 0]
    };

    // Step 1: Build binary foreground mask inside ROI.
    let mut mask = vec![false; rw * rh];
    for ry in 0..rh {
        let py = y0 + ry;
        for rx in 0..rw {
            let px = x0 + rx;
            let off = 4 * (py * w + px);
            let r = frame.rgba[off];
            let g = frame.rgba[off + 1];
            let b = frame.rgba[off + 2];
            let a = frame.rgba[off + 3];
            if a == 0 {
                continue;
            }
            let score = pixel_score(r, g, b, cfg.mode, ref_rgb);
            if score >= thresh {
                mask[ry * rw + rx] = true;
            }
        }
    }

    // Step 2: 4-connected component labeling (iterative BFS).
    let mut visited = vec![false; rw * rh];
    let mut blobs: Vec<Vec<(u32, u32)>> = Vec::new();
    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
    let min_px = cfg.min_blob_px.max(1);

    for ry in 0..rh {
        for rx in 0..rw {
            let start = ry * rw + rx;
            if !mask[start] || visited[start] {
                continue;
            }
            visited[start] = true;
            queue.clear();
            queue.push_back((rx, ry));
            let mut pixels = Vec::new();

            while let Some((cx, cy)) = queue.pop_front() {
                pixels.push(((x0 + cx) as u32, (y0 + cy) as u32));
                if cx > 0 {
                    let ni = cy * rw + (cx - 1);
                    if mask[ni] && !visited[ni] {
                        visited[ni] = true;
                        queue.push_back((cx - 1, cy));
                    }
                }
                if cx + 1 < rw {
                    let ni = cy * rw + (cx + 1);
                    if mask[ni] && !visited[ni] {
                        visited[ni] = true;
                        queue.push_back((cx + 1, cy));
                    }
                }
                if cy > 0 {
                    let ni = (cy - 1) * rw + cx;
                    if mask[ni] && !visited[ni] {
                        visited[ni] = true;
                        queue.push_back((cx, cy - 1));
                    }
                }
                if cy + 1 < rh {
                    let ni = (cy + 1) * rw + cx;
                    if mask[ni] && !visited[ni] {
                        visited[ni] = true;
                        queue.push_back((cx, cy + 1));
                    }
                }
            }

            if pixels.len() >= min_px {
                blobs.push(pixels);
            }
        }
    }

    if blobs.is_empty() {
        return empty;
    }

    // Sort largest blob first (deterministic tie-break by earliest pixel).
    blobs.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a[0].cmp(&b[0])));

    let blob_count = blobs.len();
    let gap_count = blob_count.saturating_sub(1);
    let primary = &blobs[0];

    let (len_px, wid_px, centroid_px, obb_corners_px, orient_deg) = pca_oriented_extents(primary);
    let measured_length_mm = len_px * mm_per_px;
    let measured_width_mm = wid_px * mm_per_px;
    let area_mm2 = (primary.len() as f64) * mm_per_px * mm_per_px;

    let total_px: usize = blobs.iter().map(Vec::len).sum();
    let total_area_mm2 = (total_px as f64) * mm_per_px * mm_per_px;
    let total_span_mm = if blob_count == 1 {
        measured_length_mm
    } else {
        let mut all_pixels = Vec::with_capacity(total_px);
        for b in &blobs {
            all_pixels.extend_from_slice(b);
        }
        pca_oriented_extents(&all_pixels).0 * mm_per_px
    };

    let pass = blob_count > 0
        && gap_count <= cfg.max_gap_count
        && measured_length_mm >= cfg.min_length_mm
        && measured_length_mm <= cfg.max_length_mm;

    VisionMeasureResult {
        measured_length_mm,
        measured_width_mm,
        total_span_mm,
        blob_count,
        gap_count,
        area_mm2,
        total_area_mm2,
        centroid_px,
        obb_corners_px,
        orientation_deg: orient_deg,
        mm_per_px_used: mm_per_px,
        pass,
    }
}

#[inline]
fn pixel_score(r: u8, g: u8, b: u8, mode: VisionDetectMode, ref_rgb: [u8; 3]) -> f64 {
    match mode {
        VisionDetectMode::ThermalHotspot => {
            // Warm glow dominance (red/orange/yellow in thermal ramps) plus incandescent white.
            let warm = ((r as f64) - (b as f64)).max(0.0) / 255.0;
            let incand = if r >= 235 && g >= 215 && r >= b { (0.5 * r as f64 + 0.5 * g as f64) / 255.0 } else { 0.0 };
            warm.max(incand)
        }
        VisionDetectMode::LumaThreshold => (0.2126 * r as f64 + 0.7152 * g as f64 + 0.0722 * b as f64) / 255.0,
        VisionDetectMode::RedChannel => r as f64 / 255.0,
        VisionDetectMode::ColorDelta => {
            let dr = r as f64 - ref_rgb[0] as f64;
            let dg = g as f64 - ref_rgb[1] as f64;
            let db = b as f64 - ref_rgb[2] as f64;
            (dr * dr + dg * dg + db * db).sqrt() / (255.0 * 3.0_f64.sqrt())
        }
    }
}

fn estimate_roi_border_rgb(frame: &CameraRgbaFrame, x0: usize, y0: usize, x1: usize, y1: usize) -> [u8; 3] {
    let w = frame.width as usize;
    let mut rs = Vec::new();
    let mut gs = Vec::new();
    let mut bs = Vec::new();

    let mut push_px = |px: usize, py: usize| {
        let off = 4 * (py * w + px);
        if frame.rgba[off + 3] > 0 {
            rs.push(frame.rgba[off]);
            gs.push(frame.rgba[off + 1]);
            bs.push(frame.rgba[off + 2]);
        }
    };

    for px in x0..x1 {
        push_px(px, y0);
        if y1 > y0 + 1 {
            push_px(px, y1 - 1);
        }
    }
    for py in (y0 + 1)..y1.saturating_sub(1) {
        push_px(x0, py);
        if x1 > x0 + 1 {
            push_px(x1 - 1, py);
        }
    }
    if rs.is_empty() {
        return [0, 0, 0];
    }
    rs.sort_unstable();
    gs.sort_unstable();
    bs.sort_unstable();
    let mid = rs.len() / 2;
    [rs[mid], gs[mid], bs[mid]]
}

/// Compute PCA major/minor oriented bounding box extents `(length_px, width_px)`, centroid, four
/// ordered OBB corners, and major-axis angle (`deg`) for a non-empty blob using exact pixel corner projection.
fn pca_oriented_extents(pixels: &[(u32, u32)]) -> (f64, f64, [f64; 2], [[f64; 2]; 4], f64) {
    let n = pixels.len() as f64;
    if pixels.is_empty() {
        return (0.0, 0.0, [0.0, 0.0], [[0.0, 0.0]; 4], 0.0);
    }
    let mut sx = 0.0;
    let mut sy = 0.0;
    for &(x, y) in pixels {
        sx += x as f64 + 0.5;
        sy += y as f64 + 0.5;
    }
    let mx = sx / n;
    let my = sy / n;

    let mut cxx = 0.0;
    let mut cxy = 0.0;
    let mut cyy = 0.0;
    for &(x, y) in pixels {
        let dx = x as f64 + 0.5 - mx;
        let dy = y as f64 + 0.5 - my;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
    }

    let theta = if (cxx - cyy).abs() < 1e-12 && cxy.abs() < 1e-12 { 0.0 } else { 0.5 * (2.0 * cxy).atan2(cxx - cyy) };
    let (s, c) = theta.sin_cos();
    let e1 = [c, s];
    let e2 = [-s, c];

    // Half-extent of a unit square pixel projected onto each orthonormal PCA axis.
    let half_e1 = 0.5 * (e1[0].abs() + e1[1].abs());
    let half_e2 = 0.5 * (e2[0].abs() + e2[1].abs());

    let mut min1 = f64::INFINITY;
    let mut max1 = f64::NEG_INFINITY;
    let mut min2 = f64::INFINITY;
    let mut max2 = f64::NEG_INFINITY;
    for &(x, y) in pixels {
        let px = x as f64 + 0.5 - mx;
        let py = y as f64 + 0.5 - my;
        let p1 = px * e1[0] + py * e1[1];
        let p2 = px * e2[0] + py * e2[1];
        min1 = min1.min(p1 - half_e1);
        max1 = max1.max(p1 + half_e1);
        min2 = min2.min(p2 - half_e2);
        max2 = max2.max(p2 + half_e2);
    }

    let corner = |u1: f64, u2: f64| [mx + u1 * e1[0] + u2 * e2[0], my + u1 * e1[1] + u2 * e2[1]];
    let corners = [corner(min1, min2), corner(max1, min2), corner(max1, max2), corner(min1, max2)];

    let ext1 = (max1 - min1).max(0.0);
    let ext2 = (max2 - min2).max(0.0);
    let (length_px, width_px, angle_deg) = if ext1 >= ext2 {
        (ext1, ext2, theta.to_degrees())
    } else {
        let a = theta.to_degrees() + 90.0;
        let norm_a = if a > 90.0 { a - 180.0 } else { a };
        (ext2, ext1, norm_a)
    };
    (length_px, width_px, [mx, my], corners, angle_deg)
}

// =========================================================================
// Component Definition (`ctl_vision_measure`) & CaseResult Hook
// =========================================================================

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_vision_measure`.
    pub struct VisionMeasureParams {
        camera_comp: text("Source camera component", "Source", "")
            .help("Name of the sens_camera component (with store_raw = true) supplying RGBA8 frames. Leave blank to use the first RGBA camera capture."),
        mode: choice("Detection mode", "Segmentation", VISION_DETECT_MODES, VISION_DETECT_MODES[0])
            .help("ThermalHotspot isolates hot thermal-colormap regions; LumaThreshold uses Rec. 709 luminance; RedChannel uses R/255; ColorDelta measures RGB contrast against ROI border background."),
        threshold: num("Threshold", "Segmentation", "-", 0.45)
            .help("Foreground threshold in [0, 1] (values > 1 are interpreted on an 8-bit 0..255 scale)."),
        min_blob_px: int("Min blob pixels", "Segmentation", 4)
            .help("Minimum connected pixel count for a blob to be counted (filters isolated single-pixel noise)."),
        roi_u0: num("ROI left u0", "ROI", "-", 0.0)
            .help("Normalized left edge of the inspection region of interest in [0, 1] (0 = left image edge, 1 = right edge)."),
        roi_v0: num("ROI top v0", "ROI", "-", 0.0)
            .help("Normalized top edge of the inspection region of interest in [0, 1] (0 = top image edge, 1 = bottom edge)."),
        roi_u1: num("ROI right u1", "ROI", "-", 1.0)
            .help("Normalized right edge of the inspection region of interest in [0, 1] (must exceed roi_u0; swapped automatically if reversed)."),
        roi_v1: num("ROI bottom v1", "ROI", "-", 1.0)
            .help("Normalized bottom edge of the inspection region of interest in [0, 1] (must exceed roi_v0; swapped automatically if reversed)."),
        mm_per_px: num("Scale (0 = auto pinhole)", "Calibration", "mm/px", 0.0)
            .help("Explicit object-plane scale [mm/px]. Set 0 to compute automatically from camera_distance_m, fov_h_deg, and image width."),
        camera_distance_m: num("Working distance", "Calibration", "m", 0.50)
            .help("Camera-to-workpiece distance [m] used for pinhole auto-calibration when mm_per_px = 0."),
        fov_h_deg: num("Horizontal FOV", "Calibration", "deg", 45.0)
            .help("Camera horizontal field of view [deg] used for pinhole auto-calibration when mm_per_px = 0."),
        min_length_mm: num("Min pass length", "Tolerance", "mm", 25.0)
            .help("Lower tolerance bound [mm] on the largest continuous feature's principal-axis length for the pass criterion."),
        max_length_mm: num("Max pass length", "Tolerance", "mm", 40.0)
            .help("Upper tolerance bound [mm] on the largest continuous feature's principal-axis length for the pass criterion."),
        max_gap_count: int("Max allowed gaps", "Tolerance", 0)
            .help("Maximum permitted continuity splits (0 = single unbroken feature required to pass)."),
    }
}

/// Library definition for the calibrated Camera Vision Measurement block (`ctl_vision_measure`).
pub fn def() -> CompDef {
    CompDef {
        kind: CTL_VISION_MEASURE,
        name: "Vision Quality Measurement",
        dim: Dim::D3,
        cat: Cat::Analysis,
        also: &[Dim::D0],
        icon: "⊞V",
        chrono: "Sensors: calibrated ROI segmentation, 4-connected blob labeling & PCA dimensional metrology",
        description: "Calibrated pure-Rust camera vision inspection block operating on RGBA8 frames from a sens_camera component (including FE/thermal weld overlays stored in CaseResult::sensor_raw). Segments a normalized ROI using ThermalHotspot, LumaThreshold, RedChannel, or ColorDelta detection, runs 4-connected component labeling with continuity gap detection (catching arc-loss splits), computes PCA-oriented length and width in mm, and evaluates a pass/fail tolerance band [min_length_mm, max_length_mm]. Result channels: measured_length_mm, measured_width_mm, blob_count, gap_count, area_mm2, pass.",
        interfaces: vec![
            interface("length_mm", Domain::Signal, true, Side::Right),
            interface("width_mm", Domain::Signal, true, Side::Right),
            interface("gap_count", Domain::Signal, true, Side::Right),
            interface("pass", Domain::Signal, true, Side::Right),
        ],
        params: VisionMeasureParams::param_defs(),
    }
}

/// Evaluate all `ctl_vision_measure` components in `project` against `res.sensor_raw` RGBA8
/// camera captures, appending time-aligned metrology channels and final-frame scalar metrics to `res`.
pub fn evaluate_vision_blocks(project: &Project, res: &mut CaseResult) {
    for comp in project.components.iter().filter(|c| c.kind == CTL_VISION_MEASURE) {
        let pp = P { comp, project, case: 0 };
        let vp = VisionMeasureParams::read(&pp);
        let cam_name = vp.camera_comp.trim().to_string();
        let cap_idx = if !cam_name.is_empty() {
            res.sensor_raw
                .iter()
                .position(|c| c.comp.eq_ignore_ascii_case(&cam_name) && matches!(c.data, SensorRawData::CameraRgba(_)))
        } else {
            res.sensor_raw.iter().position(|c| matches!(c.data, SensorRawData::CameraRgba(_)))
        };
        let Some(cap_idx) = cap_idx else {
            continue;
        };
        let cap_comp = res.sensor_raw[cap_idx].comp.clone();
        let SensorRawData::CameraRgba(frames) = &res.sensor_raw[cap_idx].data else {
            continue;
        };
        if frames.is_empty() {
            continue;
        }

        // Fall back to source sens_camera's fov parameter if fov_h_deg was left <= 0.
        let mut fov_h_deg = vp.fov_h_deg;
        if fov_h_deg <= 0.0
            && let Some(cam_comp) = project.components.iter().find(|c| c.name.eq_ignore_ascii_case(&cap_comp))
            && let Some(Value::Num(fov)) = cam_comp.params.get("fov")
        {
            fov_h_deg = *fov;
        }

        let cfg = VisionMeasureConfig {
            roi: [vp.roi_u0, vp.roi_v0, vp.roi_u1, vp.roi_v1],
            mm_per_px: vp.mm_per_px,
            camera_distance_m: vp.camera_distance_m,
            fov_h_deg,
            mode: VisionDetectMode::parse(vp.mode.trim()).unwrap_or_default(),
            threshold: vp.threshold,
            min_length_mm: vp.min_length_mm,
            max_length_mm: vp.max_length_mm,
            min_blob_px: vp.min_blob_px.max(1) as usize,
            max_gap_count: vp.max_gap_count.max(0) as usize,
            ref_rgb: None,
        };

        let results: Vec<(f64, VisionMeasureResult)> =
            frames.iter().map(|f| (f.t, measure_camera_frame(f, &cfg))).collect();

        // Populate calibrated ROI/OBB inspection overlays onto the source camera capture.
        let u0 = cfg.roi[0].min(cfg.roi[2]).clamp(0.0, 1.0) as f32;
        let u1 = cfg.roi[0].max(cfg.roi[2]).clamp(0.0, 1.0) as f32;
        let v0 = cfg.roi[1].min(cfg.roi[3]).clamp(0.0, 1.0) as f32;
        let v1 = cfg.roi[1].max(cfg.roi[3]).clamp(0.0, 1.0) as f32;
        let roi_norm = [u0, v0, u1, v1];
        res.sensor_raw[cap_idx].vision_overlays = results
            .iter()
            .map(|(t, r)| VisionOverlayFrame {
                t: *t,
                roi_norm,
                centroid_px: [r.centroid_px[0] as f32, r.centroid_px[1] as f32],
                obb_corners_px: [
                    [r.obb_corners_px[0][0] as f32, r.obb_corners_px[0][1] as f32],
                    [r.obb_corners_px[1][0] as f32, r.obb_corners_px[1][1] as f32],
                    [r.obb_corners_px[2][0] as f32, r.obb_corners_px[2][1] as f32],
                    [r.obb_corners_px[3][0] as f32, r.obb_corners_px[3][1] as f32],
                ],
                length_mm: r.measured_length_mm,
                width_mm: r.measured_width_mm,
                blob_count: r.blob_count,
                gap_count: r.gap_count,
                pass: r.pass,
            })
            .collect();

        if res.time.is_empty() {
            res.time = results.iter().map(|(t, _)| *t).collect();
        }
        let n_t = res.time.len();
        let mut len_s = Vec::with_capacity(n_t);
        let mut wid_s = Vec::with_capacity(n_t);
        let mut blobs_s = Vec::with_capacity(n_t);
        let mut gaps_s = Vec::with_capacity(n_t);
        let mut area_s = Vec::with_capacity(n_t);
        let mut pass_s = Vec::with_capacity(n_t);

        // Sample-and-hold each vision measurement onto res.time so channel lengths match exactly.
        for &t in &res.time {
            let idx = results.partition_point(|(ft, _)| *ft <= t + 1e-9).saturating_sub(1);
            let r = results[idx].1;
            len_s.push(r.measured_length_mm);
            wid_s.push(r.measured_width_mm);
            blobs_s.push(r.blob_count as f64);
            gaps_s.push(r.gap_count as f64);
            area_s.push(r.area_mm2);
            pass_s.push(if r.pass { 1.0 } else { 0.0 });
        }

        for (name, unit, data) in [
            ("measured_length_mm", "mm", len_s),
            ("measured_width_mm", "mm", wid_s),
            ("blob_count", "-", blobs_s),
            ("gap_count", "-", gaps_s),
            ("area_mm2", "mm²", area_s),
            ("pass", "-", pass_s),
        ] {
            res.channels.push(ChannelMeta { comp: comp.name.clone(), name: name.into(), unit: unit.into() });
            res.data.push(data);
        }

        if let Some((_, last)) = results.last() {
            res.metrics.push((comp.name.clone(), "measured_length_mm".into(), last.measured_length_mm, "mm".into()));
            res.metrics.push((comp.name.clone(), "measured_width_mm".into(), last.measured_width_mm, "mm".into()));
            res.metrics.push((comp.name.clone(), "gap_count".into(), last.gap_count as f64, "-".into()));
            res.metrics.push((comp.name.clone(), "pass".into(), if last.pass { 1.0 } else { 0.0 }, "-".into()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sensors::SensorRawCapture;

    fn make_blank_frame(width: u32, height: u32, bg: [u8; 4], t: f64) -> CameraRgbaFrame {
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for _ in 0..(width * height) {
            rgba.extend_from_slice(&bg);
        }
        CameraRgbaFrame { t, width, height, rgba }
    }

    fn paint_rect(frame: &mut CameraRgbaFrame, x0: u32, y0: u32, x1: u32, y1: u32, col: [u8; 4]) {
        let w = frame.width;
        for y in y0.min(frame.height)..y1.min(frame.height) {
            for x in x0.min(w)..x1.min(w) {
                let off = 4 * (y * w + x) as usize;
                frame.rgba[off..off + 4].copy_from_slice(&col);
            }
        }
    }

    #[test]
    fn distinguishes_continuous_31_5mm_pass_from_14_1mm_arc_loss_fail() {
        // Calibration: 0.30 mm/px on a 160x100 thermal inspection frame.
        // Cool metallic plate background (25, 40, 80); hot thermal weld bead (250, 175, 25).
        let bg = [25, 40, 80, 255];
        let hot = [250, 175, 25, 255];

        // 1) Nominal continuous weld bead: 105 px x 10 px => 31.5 mm x 3.0 mm -> PASS.
        let mut pass_frame = make_blank_frame(160, 100, bg, 1.0);
        paint_rect(&mut pass_frame, 25, 45, 130, 55, hot);

        // 2) Arc-loss defect: 11 px cold dropout splits bead into two 47 px segments (14.1 mm each) -> FAIL.
        let mut fail_frame = make_blank_frame(160, 100, bg, 2.0);
        paint_rect(&mut fail_frame, 25, 45, 72, 55, hot); // 47 px = 14.1 mm
        paint_rect(&mut fail_frame, 83, 45, 130, 55, hot); // 47 px = 14.1 mm

        let cfg = VisionMeasureConfig {
            roi: [0.10, 0.20, 0.90, 0.80],
            mm_per_px: 0.30,
            mode: VisionDetectMode::ThermalHotspot,
            threshold: 0.55,
            min_length_mm: 25.0,
            max_length_mm: 36.0,
            min_blob_px: 4,
            max_gap_count: 0,
            ..Default::default()
        };

        let r_pass = measure_camera_frame(&pass_frame, &cfg);
        assert!(r_pass.pass, "continuous 31.5 mm bead should pass: {r_pass:?}");
        assert_eq!(r_pass.blob_count, 1);
        assert_eq!(r_pass.gap_count, 0);
        assert!(
            (r_pass.measured_length_mm - 31.5).abs() < 1e-6,
            "expected 31.5 mm, got {:.4}",
            r_pass.measured_length_mm
        );
        assert!((r_pass.measured_width_mm - 3.0).abs() < 1e-6, "expected 3.0 mm, got {:.4}", r_pass.measured_width_mm);
        assert!((r_pass.area_mm2 - 105.0 * 10.0 * 0.09).abs() < 1e-6);

        let r_fail = measure_camera_frame(&fail_frame, &cfg);
        assert!(!r_fail.pass, "arc-loss split bead must fail: {r_fail:?}");
        assert_eq!(r_fail.blob_count, 2);
        assert_eq!(r_fail.gap_count, 1);
        assert!(
            (r_fail.measured_length_mm - 14.1).abs() < 1e-6,
            "expected 14.1 mm max continuous segment, got {:.4}",
            r_fail.measured_length_mm
        );
        assert!(
            (r_fail.total_span_mm - 31.5).abs() < 1e-6,
            "total span across split pieces should remain 31.5 mm, got {:.4}",
            r_fail.total_span_mm
        );
    }

    #[test]
    fn pinhole_auto_calibration_and_alternate_modes_work() {
        // Width = 200 px, d = 0.25 m, fov_h = 2*atan(0.05/0.25) => scene width = 100 mm => 0.50 mm/px.
        let fov_h_deg = (2.0 * (0.05_f64 / 0.25).atan()).to_degrees();
        let mut frame = make_blank_frame(200, 120, [30, 30, 30, 255], 0.5);
        // Paint a bright white 60 px x 8 px bar => 30.0 mm x 4.0 mm.
        paint_rect(&mut frame, 70, 56, 130, 64, [245, 245, 245, 255]);

        let cfg = VisionMeasureConfig {
            mm_per_px: 0.0,
            camera_distance_m: 0.25,
            fov_h_deg,
            mode: VisionDetectMode::LumaThreshold,
            threshold: 0.70,
            min_length_mm: 28.0,
            max_length_mm: 32.0,
            ..Default::default()
        };
        let res = measure_camera_frame(&frame, &cfg);
        assert!((res.mm_per_px_used - 0.50).abs() < 1e-9);
        assert!((res.measured_length_mm - 30.0).abs() < 1e-6);
        assert!((res.measured_width_mm - 4.0).abs() < 1e-6);
        assert!(res.pass);

        // ColorDelta mode detects a saturated green bead against neutral gray border.
        let mut green_frame = make_blank_frame(100, 80, [110, 110, 110, 255], 0.5);
        paint_rect(&mut green_frame, 20, 35, 70, 45, [20, 220, 30, 255]);
        let cfg_delta = VisionMeasureConfig {
            mm_per_px: 0.5,
            mode: VisionDetectMode::ColorDelta,
            threshold: 0.25,
            min_length_mm: 20.0,
            max_length_mm: 30.0,
            ..Default::default()
        };
        let r_delta = measure_camera_frame(&green_frame, &cfg_delta);
        assert!(r_delta.pass);
        assert!((r_delta.measured_length_mm - 25.0).abs() < 1e-6);
    }

    #[test]
    fn evaluate_vision_blocks_hooks_into_case_result_sensor_raw() {
        let mut proj = Project::default();
        let id = proj.add(CTL_VISION_MEASURE, [0.0, 0.0]);
        let comp = proj.components.iter_mut().find(|c| c.id == id).expect("added component should exist");
        comp.name = "WeldInspector".into();
        comp.params.insert("camera_comp".into(), Value::Text("WeldCam".into()));
        comp.params.insert("mode".into(), Value::Choice("ThermalHotspot".into()));
        comp.params.insert("mm_per_px".into(), Value::Num(0.30));
        comp.params.insert("threshold".into(), Value::Num(0.55));
        comp.params.insert("min_length_mm".into(), Value::Num(25.0));
        comp.params.insert("max_length_mm".into(), Value::Num(36.0));

        let mut f0 = make_blank_frame(160, 100, [20, 30, 70, 255], 0.0);
        paint_rect(&mut f0, 25, 45, 130, 55, [250, 180, 20, 255]); // 31.5 mm pass
        let mut f1 = make_blank_frame(160, 100, [20, 30, 70, 255], 1.0);
        paint_rect(&mut f1, 25, 45, 72, 55, [250, 180, 20, 255]); // 14.1 mm fail
        paint_rect(&mut f1, 83, 45, 130, 55, [250, 180, 20, 255]);

        let mut res = crate::run::empty_result(&proj, 0);
        res.time = vec![0.0, 0.5, 1.0];
        res.sensor_raw.push(SensorRawCapture {
            comp: "WeldCam".into(),
            kind: crate::sensors::CAMERA.into(),
            data: SensorRawData::CameraRgba(vec![f0, f1]),
            comp_id: 2,
            body_idx: 0,
            mount_offset: [0.0; 3],
            mount_quat: [1.0, 0.0, 0.0, 0.0],
            fov_deg: 45.0,
            aspect: 1.6,
            max_range: 100.0,
            exposure_label: String::new(),
            vision_overlays: Vec::new(),
        });

        evaluate_vision_blocks(&proj, &mut res);
        assert_eq!(res.sensor_raw[0].vision_overlays.len(), 2);
        assert!(res.sensor_raw[0].vision_overlays[0].pass);
        assert!(!res.sensor_raw[0].vision_overlays[1].pass);
        assert_eq!(res.channels.len(), 6);
        let len_ch = &res.data[0];
        let pass_ch = &res.data[5];
        assert_eq!(len_ch.len(), 3);
        assert!((len_ch[0] - 31.5).abs() < 1e-6);
        assert!((len_ch[1] - 31.5).abs() < 1e-6);
        assert!((len_ch[2] - 14.1).abs() < 1e-6);
        assert_eq!(pass_ch, &vec![1.0, 1.0, 0.0]);
    }
}

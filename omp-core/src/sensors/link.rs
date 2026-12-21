//! Runtime of the sensor components: creates Chrono::Sensor sensors and contact-wrench sensors at
//! assembly, updates them after every Chrono step, keeps held scalar readings in a shared buffer
//! read by result channels and control blocks, optionally records raw RGBA/depth frames and
//! LiDAR point clouds when `store_raw = true`, and composites active FE/thermal surface meshes
//! onto camera frames via [`composite_fe_surface_onto_camera`] (also serving as a portable
//! software renderer when no Chrono::Sensor ray-tracing backend is available).
//!
//! # Camera pinhole model & coordinate convention
//!
//! Following Chrono::Sensor's camera convention, the camera local frame has:
//! * `+X`: optical forward axis (viewing direction)
//! * `+Y`: image left
//! * `+Z`: image up
//!
//! Given world-space camera pose $(\mathbf{p}_c, \mathbf{q}_c)$, a world point $\mathbf{p}_w$
//! transforms into camera coordinates via
//! $$\mathbf{p}_{\text{cam}} = \mathbf{q}_c^{-1}(\mathbf{p}_w - \mathbf{p}_c) = [z_{\text{fwd}}, -x_{\text{right}}, y_{\text{up}}]^T.$$
//! With horizontal field of view $\theta_h$ [rad] and image dimensions $W \times H$ [px] (square
//! pixels), the focal length is $f = W / (2 \tan(\theta_h / 2))$ and top-left pixel coordinates are
//! $$u = \frac{W}{2} + f \frac{x_{\text{right}}}{z_{\text{fwd}}}, \qquad
//!   v = \frac{H}{2} - f \frac{y_{\text{up}}}{z_{\text{fwd}}}.$$
//! Depth values record the Euclidean ray distance $r = \|\mathbf{p}_{\text{cam}}\|_2$ [m], matching
//! Chrono::Sensor's `ChDepthCamera`.

use super::contact::{ContactSensorItem, ContactSensorParams, resolve_counterpart_body};
use super::{
    CAMERA, CAMERA_MODES, CONTACT, CameraDepthFrame, CameraParams, CameraRgbaFrame, GPS, GpsParams, IMU, ImuParams,
    LIDAR, LidarParams, LidarPointCloud, RADAR, RadarParams, RadarScanFrame, RadarTargetReturn, SensorRawCapture,
    SensorRawData, format_exposure_label,
};
use crate::assemble::{Ctx, Probe, Target, Visual};
use crate::chrono::{FrameRef, Sim};
use crate::colormap::{self, Colormap};
use crate::math::{qmul, qrot};
use crate::model::Project;
use crate::params::P;
use crate::scene::{Anchor, NodeSrc};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Radius of the spherical Earth of Chrono::Sensor [m].
const EARTH_RADIUS: f64 = 6_371_000.0;
const IDENTITY: [f64; 4] = [1.0, 0.0, 0.0, 0.0];
/// Default far-plane depth [m] for software-rendered camera misses.
const SOFTWARE_CAMERA_MAX_DEPTH: f32 = 100.0;
/// Near clipping plane along camera optical axis `+X` [m].
const CAMERA_Z_NEAR: f64 = 1e-4;

// --------------------------------------------------------------------------- Pure-Rust FE/Thermal Camera Overlay

/// World-space camera pose (position [m] and unit quaternion `(w, x, y, z)` with `+X` forward,
/// `+Y` left, `+Z` up).
#[derive(Clone, Copy, Debug)]
pub struct CameraPose {
    pub pos: [f64; 3],
    pub quat: [f64; 4],
}

/// Borrowed world-space FE / thermal / weld-bead triangle mesh passed to
/// [`composite_fe_surface_onto_camera`].
#[derive(Clone, Copy, Debug)]
pub struct FeSurfaceOverlay<'a> {
    /// World-space vertex positions [m].
    pub verts: &'a [[f32; 3]],
    /// Triangle vertex index triplets.
    pub tris: &'a [[u32; 3]],
    /// Optional nodal temperatures [K] mapped via `colormap` over `[t_min_k, t_max_k]`.
    pub temps_k: Option<&'a [f32]>,
    /// Optional per-vertex sRGBA8 colors (used when `temps_k` is `None`, e.g. activated weld beads).
    pub vertex_colors: Option<&'a [[u8; 4]]>,
    /// Fallback solid sRGB color when neither `temps_k` nor `vertex_colors` is provided.
    pub base_color: [u8; 3],
    /// Lower temperature bound [K] for thermal colormapping.
    pub t_min_k: f64,
    /// Upper temperature bound [K] for thermal colormapping.
    pub t_max_k: f64,
    /// Scientific colormap for temperature visualization.
    pub colormap: Colormap,
}

/// Owned FE / thermal / weld-bead surface mesh that external callers (such as weld-inspection
/// simulations) can inject into [`SensorRt::set_extra_fe_surfaces`].
#[derive(Clone, Debug)]
pub struct OwnedFeSurface {
    pub verts: Vec<[f32; 3]>,
    pub tris: Vec<[u32; 3]>,
    pub temps_k: Option<Vec<f32>>,
    pub vertex_colors: Option<Vec<[u8; 4]>>,
    pub base_color: [u8; 3],
    pub colormap: Colormap,
}

impl OwnedFeSurface {
    fn as_overlay(&self, t_min_k: f64, t_max_k: f64) -> FeSurfaceOverlay<'_> {
        FeSurfaceOverlay {
            verts: &self.verts,
            tris: &self.tris,
            temps_k: self.temps_k.as_deref(),
            vertex_colors: self.vertex_colors.as_deref(),
            base_color: self.base_color,
            t_min_k,
            t_max_k,
            colormap: self.colormap,
        }
    }
}

/// Summary statistics computed from a composited camera RGBA and/or depth buffer.
#[derive(Clone, Copy, Debug, Default)]
pub struct CameraOverlayStats {
    pub mean_r: f64,
    pub mean_g: f64,
    pub mean_b: f64,
    pub min_luma: f64,
    pub max_luma: f64,
    pub mean_depth: f64,
    pub nearest_depth: f64,
    pub farthest_depth: f64,
    pub valid_fraction: f64,
    pub fe_pixels_drawn: usize,
}

#[derive(Clone, Copy)]
struct ClipVert {
    /// Camera-space coordinates `(x_right, y_up, z_fwd)` [m]
    x: f64,
    y: f64,
    z: f64,
    /// Temperature [K] (NaN when not thermal)
    temp: f64,
    /// Linear/sRGB float color `(r, g, b)` in `[0, 255]`
    rgb: [f64; 3],
}

fn lerp_clip_vert(a: ClipVert, b: ClipVert, t: f64) -> ClipVert {
    ClipVert {
        x: a.x + (b.x - a.x) * t,
        y: a.y + (b.y - a.y) * t,
        z: a.z + (b.z - a.z) * t,
        temp: if a.temp.is_finite() && b.temp.is_finite() { a.temp + (b.temp - a.temp) * t } else { f64::NAN },
        rgb: [
            a.rgb[0] + (b.rgb[0] - a.rgb[0]) * t,
            a.rgb[1] + (b.rgb[1] - a.rgb[1]) * t,
            a.rgb[2] + (b.rgb[2] - a.rgb[2]) * t,
        ],
    }
}

/// Clips a triangle against the camera near plane `z >= z_near`, yielding 0, 1, or 2 triangles.
fn clip_tri_near(v: [ClipVert; 3], z_near: f64) -> ([Option<[ClipVert; 3]>; 2], usize) {
    let mut poly = [v[0]; 4];
    let mut n = 0usize;
    for i in 0..3 {
        let a = v[i];
        let b = v[(i + 1) % 3];
        let a_in = a.z >= z_near;
        let b_in = b.z >= z_near;
        if a_in {
            poly[n] = a;
            n += 1;
        }
        if a_in != b_in {
            let denom = b.z - a.z;
            if denom.abs() > 1e-15 {
                let t = ((z_near - a.z) / denom).clamp(0.0, 1.0);
                poly[n] = lerp_clip_vert(a, b, t);
                n += 1;
            }
        }
    }
    match n {
        3 => ([Some([poly[0], poly[1], poly[2]]), None], 1),
        4 => ([Some([poly[0], poly[1], poly[2]]), Some([poly[0], poly[2], poly[3]])], 2),
        _ => ([None, None], 0),
    }
}

fn qconj_local(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

/// Depth-buffered pure-Rust software triangle rasterizer that composites active FE / thermal
/// surface meshes (or colored weld-bead meshes) onto a camera RGBA8 and/or depth buffer using
/// exact pinhole intrinsics (`fov_h_rad`, `width`, `height`) and world-space [`CameraPose`].
///
/// Updates both `rgba` and `depth` in place where an FE triangle is closer than the existing
/// depth buffer, and returns recomputed RGB/luminance and depth summary statistics matching
/// `sens_camera` result channels.
pub fn composite_fe_surface_onto_camera(
    mut rgba: Option<&mut CameraRgbaFrame>,
    mut depth: Option<&mut CameraDepthFrame>,
    pose: CameraPose,
    fov_h_rad: f64,
    max_depth: f32,
    surfaces: &[FeSurfaceOverlay<'_>],
) -> CameraOverlayStats {
    let (w, h) = match (&rgba, &depth) {
        (Some(c), _) => (c.width as usize, c.height as usize),
        (None, Some(d)) => (d.width as usize, d.height as usize),
        (None, None) => return CameraOverlayStats::default(),
    };
    if w == 0 || h == 0 || !(fov_h_rad > 1e-4 && fov_h_rad < std::f64::consts::PI - 1e-4) {
        return CameraOverlayStats::default();
    }
    let n_px = w * h;
    let far_thresh = if max_depth > 0.0 && max_depth.is_finite() { max_depth * 0.999 } else { f32::MAX };

    // Initialize depth buffer from existing depth frame (if provided) or +infinity.
    let mut z_buf = vec![f32::INFINITY; n_px];
    if let Some(ref d) = depth
        && d.depth.len() == n_px
    {
        for (dst, &val) in z_buf.iter_mut().zip(&d.depth) {
            if val.is_finite() && val > 0.0 && val < far_thresh {
                *dst = val;
            }
        }
    }

    let fx = (w as f64) / (2.0 * (0.5 * fov_h_rad).tan());
    let fy = fx;
    let cx = 0.5 * (w as f64);
    let cy = 0.5 * (h as f64);
    let q_inv = qconj_local(pose.quat);
    // Light direction in camera `(x_right, y_up, z_fwd)` space: slightly above & behind camera
    let light_dir = {
        let v = [0.25f64, 0.45, -0.857];
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / l, v[1] / l, v[2] / l]
    };

    let mut fe_pixels_drawn = 0usize;

    for surf in surfaces {
        if surf.verts.is_empty() || surf.tris.is_empty() {
            continue;
        }
        let use_temp = surf.temps_k.is_some_and(|t| t.len() >= surf.verts.len());
        let use_vcol = !use_temp && surf.vertex_colors.is_some_and(|c| c.len() >= surf.verts.len());
        let t_lo = surf.t_min_k;
        let t_span = (surf.t_max_k - surf.t_min_k).max(1e-9);

        // Pre-transform all vertices into camera `(x_right, y_up, z_fwd)` space once per surface.
        let cam_verts: Vec<ClipVert> = surf
            .verts
            .iter()
            .enumerate()
            .map(|(vi, p)| {
                let dp = [p[0] as f64 - pose.pos[0], p[1] as f64 - pose.pos[1], p[2] as f64 - pose.pos[2]];
                let pc = qrot(q_inv, dp);
                let temp = if use_temp { surf.temps_k.unwrap()[vi] as f64 } else { f64::NAN };
                let rgb = if use_vcol {
                    let c = surf.vertex_colors.unwrap()[vi];
                    [c[0] as f64, c[1] as f64, c[2] as f64]
                } else {
                    [surf.base_color[0] as f64, surf.base_color[1] as f64, surf.base_color[2] as f64]
                };
                // Camera frame: +X fwd -> z, +Y left -> -x_right, +Z up -> y_up
                ClipVert { x: -pc[1], y: pc[2], z: pc[0], temp, rgb }
            })
            .collect();

        for &[i0, i1, i2] in surf.tris {
            let (Some(&a), Some(&b), Some(&c)) =
                (cam_verts.get(i0 as usize), cam_verts.get(i1 as usize), cam_verts.get(i2 as usize))
            else {
                continue;
            };
            if a.z < CAMERA_Z_NEAR && b.z < CAMERA_Z_NEAR && c.z < CAMERA_Z_NEAR {
                continue;
            }
            // Camera-space face normal for gentle Lambertian shading (two-sided)
            let e1 = [b.x - a.x, b.y - a.y, b.z - a.z];
            let e2 = [c.x - a.x, c.y - a.y, c.z - a.z];
            let nx = e1[1] * e2[2] - e1[2] * e2[1];
            let ny = e1[2] * e2[0] - e1[0] * e2[2];
            let nz = e1[0] * e2[1] - e1[1] * e2[0];
            let nl = (nx * nx + ny * ny + nz * nz).sqrt();
            if !(nl > 1e-18 && nl.is_finite()) {
                continue;
            }
            let n_dot_l = ((nx * light_dir[0] + ny * light_dir[1] + nz * light_dir[2]) / nl).abs();
            // Thermal colormap uses gentler shading so calibrated temperatures remain clear
            let shade = if use_temp { 0.80 + 0.20 * n_dot_l } else { 0.35 + 0.65 * n_dot_l };

            let (clipped, n_tris) = clip_tri_near([a, b, c], CAMERA_Z_NEAR);
            for tri in clipped.into_iter().take(n_tris).flatten() {
                let inv_z = [1.0 / tri[0].z, 1.0 / tri[1].z, 1.0 / tri[2].z];
                let sx = [cx + fx * tri[0].x * inv_z[0], cx + fx * tri[1].x * inv_z[1], cx + fx * tri[2].x * inv_z[2]];
                let sy = [cy - fy * tri[0].y * inv_z[0], cy - fy * tri[1].y * inv_z[1], cy - fy * tri[2].y * inv_z[2]];

                let area = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sy[1] - sy[0]) * (sx[2] - sx[0]);
                if area.abs() < 1e-9 || !area.is_finite() {
                    continue;
                }
                let inv_area = 1.0 / area;

                let min_x = sx[0].min(sx[1]).min(sx[2]).floor().max(0.0) as usize;
                let max_x = sx[0].max(sx[1]).max(sx[2]).ceil().min(w as f64) as usize;
                let min_y = sy[0].min(sy[1]).min(sy[2]).floor().max(0.0) as usize;
                let max_y = sy[0].max(sy[1]).max(sy[2]).ceil().min(h as f64) as usize;
                if min_x >= max_x || min_y >= max_y {
                    continue;
                }

                // Perspective-divided attributes for exact hyperbolic interpolation
                let x_oz = [tri[0].x * inv_z[0], tri[1].x * inv_z[1], tri[2].x * inv_z[2]];
                let y_oz = [tri[0].y * inv_z[0], tri[1].y * inv_z[1], tri[2].y * inv_z[2]];
                let t_oz = [tri[0].temp * inv_z[0], tri[1].temp * inv_z[1], tri[2].temp * inv_z[2]];
                let r_oz = [tri[0].rgb[0] * inv_z[0], tri[1].rgb[0] * inv_z[1], tri[2].rgb[0] * inv_z[2]];
                let g_oz = [tri[0].rgb[1] * inv_z[0], tri[1].rgb[1] * inv_z[1], tri[2].rgb[1] * inv_z[2]];
                let b_oz = [tri[0].rgb[2] * inv_z[0], tri[1].rgb[2] * inv_z[1], tri[2].rgb[2] * inv_z[2]];

                for py in min_y..max_y {
                    let y = py as f64 + 0.5;
                    for px in min_x..max_x {
                        let x = px as f64 + 0.5;
                        let w0 = ((sx[1] - x) * (sy[2] - y) - (sy[1] - y) * (sx[2] - x)) * inv_area;
                        let w1 = ((sx[2] - x) * (sy[0] - y) - (sy[2] - y) * (sx[0] - x)) * inv_area;
                        let w2 = 1.0 - w0 - w1;
                        if w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6 {
                            continue;
                        }
                        let iz = w0 * inv_z[0] + w1 * inv_z[1] + w2 * inv_z[2];
                        if !(iz > 0.0 && iz.is_finite()) {
                            continue;
                        }
                        let z_fwd = 1.0 / iz;
                        let x_r = (w0 * x_oz[0] + w1 * x_oz[1] + w2 * x_oz[2]) * z_fwd;
                        let y_u = (w0 * y_oz[0] + w1 * y_oz[1] + w2 * y_oz[2]) * z_fwd;
                        let ray_d = (x_r * x_r + y_u * y_u + z_fwd * z_fwd).sqrt() as f32;
                        if !(ray_d.is_finite() && ray_d > 0.0 && ray_d < max_depth) {
                            continue;
                        }
                        let idx = py * w + px;
                        if ray_d >= z_buf[idx] {
                            continue;
                        }
                        z_buf[idx] = ray_d;
                        fe_pixels_drawn += 1;

                        if let Some(ref mut d_frame) = depth
                            && idx < d_frame.depth.len()
                        {
                            d_frame.depth[idx] = ray_d;
                        }
                        if let Some(ref mut c_frame) = rgba
                            && idx * 4 + 3 < c_frame.rgba.len()
                        {
                            let [cr, cg, cb] = if use_temp {
                                let temp = (w0 * t_oz[0] + w1 * t_oz[1] + w2 * t_oz[2]) * z_fwd;
                                let u = ((temp - t_lo) / t_span).clamp(0.0, 1.0);
                                let c = colormap::eval_rgb(surf.colormap, u);
                                [c[0] as f64, c[1] as f64, c[2] as f64]
                            } else {
                                [
                                    (w0 * r_oz[0] + w1 * r_oz[1] + w2 * r_oz[2]) * z_fwd,
                                    (w0 * g_oz[0] + w1 * g_oz[1] + w2 * g_oz[2]) * z_fwd,
                                    (w0 * b_oz[0] + w1 * b_oz[1] + w2 * b_oz[2]) * z_fwd,
                                ]
                            };
                            c_frame.rgba[idx * 4] = (cr * shade).clamp(0.0, 255.0).round() as u8;
                            c_frame.rgba[idx * 4 + 1] = (cg * shade).clamp(0.0, 255.0).round() as u8;
                            c_frame.rgba[idx * 4 + 2] = (cb * shade).clamp(0.0, 255.0).round() as u8;
                            c_frame.rgba[idx * 4 + 3] = 255;
                        }
                    }
                }
            }
        }
    }

    let mut stats = CameraOverlayStats { fe_pixels_drawn, ..Default::default() };

    if let Some(ref c_frame) = rgba
        && c_frame.rgba.len() >= n_px * 4
    {
        let (mut sr, mut sg, mut sb) = (0.0f64, 0.0f64, 0.0f64);
        let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
        for px in c_frame.rgba.chunks_exact(4).take(n_px) {
            let (r, g, b) = (px[0] as f64, px[1] as f64, px[2] as f64);
            sr += r;
            sg += g;
            sb += b;
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            lo = lo.min(luma);
            hi = hi.max(luma);
        }
        let nf = n_px.max(1) as f64;
        stats.mean_r = sr / nf;
        stats.mean_g = sg / nf;
        stats.mean_b = sb / nf;
        stats.min_luma = if lo.is_finite() { lo } else { 0.0 };
        stats.max_luma = hi;
    }

    if let Some(ref d_frame) = depth
        && d_frame.depth.len() >= n_px
    {
        let (mut hits, mut sum, mut lo, mut hi) = (0usize, 0.0f64, f64::INFINITY, 0.0f64);
        for &val in d_frame.depth.iter().take(n_px) {
            if val.is_finite() && val > 0.0 && val < far_thresh {
                let d = val as f64;
                hits += 1;
                sum += d;
                lo = lo.min(d);
                hi = hi.max(d);
            }
        }
        stats.mean_depth = if hits > 0 { sum / hits as f64 } else { 0.0 };
        stats.nearest_depth = if hits > 0 { lo } else { 0.0 };
        stats.farthest_depth = hi;
        stats.valid_fraction = hits as f64 / n_px.max(1) as f64;
    }

    stats
}

/// Captures live FE mesh visuals registered during assembly so `sens_camera` with
/// `render_fe_thermal = true` can query deformed nodal coordinates and temperatures from `Sim`.
#[derive(Clone, Debug)]
struct FeMeshTrack {
    src: NodeSrc,
    nodes: Arc<Vec<i32>>,
    tris: Arc<Vec<[u32; 3]>>,
    color: [u8; 3],
    scalar: bool,
}

/// Deterministic normal random numbers (SplitMix64 and the Box-Muller transform).
#[derive(Clone, Debug)]
struct Rng {
    state: u64,
    spare: Option<f64>,
}

impl Rng {
    fn new(seed: i64, comp: u32) -> Self {
        Rng { state: (seed as u64) ^ (comp as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15), spare: None }
    }
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform number in (0, 1).
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    /// Standard normal number.
    fn normal(&mut self) -> f64 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let (u, v) = (self.uniform(), self.uniform());
        let r = (-2.0 * u.ln()).sqrt();
        let a = std::f64::consts::TAU * v;
        self.spare = Some(r * a.sin());
        r * a.cos()
    }
}

#[derive(Clone, Debug)]
enum Kind {
    Imu {
        acc: i32,
        gyro: i32,
        sig_acc: f64,
        sig_gyro: f64,
    },
    Gps {
        id: i32,
        lat0: f64,
        lon0: f64,
        alt0: f64,
        sigma: f64,
    },
    Camera {
        /// Chrono::Sensor camera handle (`-1` when using the pure-Rust software renderer fallback).
        id: i32,
        body: i32,
        offset: [f64; 3],
        mount_q: [f64; 4],
        fov_h: f64,
        rate: f64,
        next_t: f64,
        depth: bool,
        width: usize,
        height: usize,
        raw_idx: Option<usize>,
        render_fe_thermal: bool,
        t_min_k: f64,
        t_max_k: f64,
    },
    Lidar {
        id: i32,
        body: i32,
        offset: [f64; 3],
        mount_q: [f64; 4],
        max_pts: usize,
        max_dist: f64,
        raw_idx: Option<usize>,
    },
    Radar {
        id: i32,
        body: i32,
        offset: [f64; 3],
        mount_q: [f64; 4],
        max_pts: usize,
        raw_idx: Option<usize>,
    },
}

#[derive(Clone, Debug)]
struct Item {
    kind: Kind,
    /// first entry of the sensor in the buffer
    base: usize,
    /// time stamps of the last samples taken (accelerometer / gyroscope or the single sensor)
    stamp: [f64; 2],
    frames: u32,
    rng: Rng,
    /// Chrono::Sensor update rate [Hz] matching the f32 rate passed to Chrono (0.0 for pure-Rust software cameras)
    chrono_rate: f64,
    /// Number of completed Chrono::Sensor launches observed for this item (gates `sim.sensor_update()`)
    chrono_launches: u64,
}

/// Environment variable overriding the cumulative raw camera/depth/LiDAR capture byte budget (MiB; `0` = unlimited).
pub const SENSOR_RAW_MAX_MB_ENV: &str = "OMP_SENSOR_RAW_MAX_MB";
/// Default cumulative raw sensor capture byte budget per case (256 MiB) so long transient runs
/// with `store_raw = true` keep a bounded rolling window instead of exhausting RAM.
pub const DEFAULT_SENSOR_RAW_MAX_MB: usize = 256;

fn sensor_raw_byte_budget() -> Option<usize> {
    let mb = std::env::var(SENSOR_RAW_MAX_MB_ENV)
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_SENSOR_RAW_MAX_MB);
    if mb == 0 { None } else { Some(mb.saturating_mul(1024 * 1024)) }
}

fn raw_capture_bytes(cap: &SensorRawCapture) -> usize {
    match &cap.data {
        SensorRawData::CameraRgba(v) => v.iter().map(|f| f.rgba.len()).sum(),
        SensorRawData::CameraDepth(v) => v.iter().map(|f| f.depth.len() * std::mem::size_of::<f32>()).sum(),
        SensorRawData::Lidar(v) => v.iter().map(|s| s.points.len() * std::mem::size_of::<[f32; 4]>()).sum(),
        SensorRawData::Radar(v) => v.iter().map(|s| s.targets.len() * std::mem::size_of::<RadarTargetReturn>()).sum(),
    }
}

/// Evicts the oldest frame/scan from the sensor holding the largest byte footprint (among sensors
/// with more than one stored item) until total raw capture bytes stay within `max_bytes`. Always
/// retains at least the latest frame per active sensor.
fn enforce_raw_byte_budget(raw: &mut [SensorRawCapture], total_bytes: &mut usize, max_bytes: Option<usize>) {
    let Some(cap) = max_bytes else { return };
    while *total_bytes > cap {
        let victim = raw
            .iter()
            .enumerate()
            .filter(|(_, c)| c.len() > 1)
            .max_by_key(|(_, c)| raw_capture_bytes(c))
            .map(|(i, _)| i);
        let Some(idx) = victim else { break };
        let freed = match &mut raw[idx].data {
            SensorRawData::CameraRgba(v) => v.remove(0).rgba.len(),
            SensorRawData::CameraDepth(v) => v.remove(0).depth.len() * std::mem::size_of::<f32>(),
            SensorRawData::Lidar(v) => v.remove(0).points.len() * std::mem::size_of::<[f32; 4]>(),
            SensorRawData::Radar(v) => v.remove(0).targets.len() * std::mem::size_of::<RadarTargetReturn>(),
        };
        *total_bytes = total_bytes.saturating_sub(freed);
    }
}

fn push_raw_rgba(
    raw: &mut [SensorRawCapture],
    total_bytes: &mut usize,
    max_bytes: Option<usize>,
    ridx: usize,
    frame: CameraRgbaFrame,
    latest_only: bool,
) {
    let add = frame.rgba.len();
    if let SensorRawData::CameraRgba(frames) = &mut raw[ridx].data {
        if latest_only {
            if let Some(prev) = frames.first_mut() {
                *total_bytes = total_bytes.saturating_sub(prev.rgba.len()).saturating_add(add);
                *prev = frame;
            } else {
                frames.push(frame);
                *total_bytes = total_bytes.saturating_add(add);
            }
            return;
        }
        frames.push(frame);
        *total_bytes = total_bytes.saturating_add(add);
    }
    enforce_raw_byte_budget(raw, total_bytes, max_bytes);
}

fn push_raw_depth(
    raw: &mut [SensorRawCapture],
    total_bytes: &mut usize,
    max_bytes: Option<usize>,
    ridx: usize,
    frame: CameraDepthFrame,
    latest_only: bool,
) {
    let add = frame.depth.len() * std::mem::size_of::<f32>();
    if let SensorRawData::CameraDepth(frames) = &mut raw[ridx].data {
        if latest_only {
            if let Some(prev) = frames.first_mut() {
                let prev_b = prev.depth.len() * std::mem::size_of::<f32>();
                *total_bytes = total_bytes.saturating_sub(prev_b).saturating_add(add);
                *prev = frame;
            } else {
                frames.push(frame);
                *total_bytes = total_bytes.saturating_add(add);
            }
            return;
        }
        frames.push(frame);
        *total_bytes = total_bytes.saturating_add(add);
    }
    enforce_raw_byte_budget(raw, total_bytes, max_bytes);
}

fn push_raw_lidar(
    raw: &mut [SensorRawCapture],
    total_bytes: &mut usize,
    max_bytes: Option<usize>,
    ridx: usize,
    scan: LidarPointCloud,
    latest_only: bool,
) {
    let add = scan.points.len() * std::mem::size_of::<[f32; 4]>();
    if let SensorRawData::Lidar(scans) = &mut raw[ridx].data {
        if latest_only {
            if let Some(prev) = scans.first_mut() {
                let prev_b = prev.points.len() * std::mem::size_of::<[f32; 4]>();
                *total_bytes = total_bytes.saturating_sub(prev_b).saturating_add(add);
                *prev = scan;
            } else {
                scans.push(scan);
                *total_bytes = total_bytes.saturating_add(add);
            }
            return;
        }
        scans.push(scan);
        *total_bytes = total_bytes.saturating_add(add);
    }
    enforce_raw_byte_budget(raw, total_bytes, max_bytes);
}

fn push_raw_radar(
    raw: &mut [SensorRawCapture],
    total_bytes: &mut usize,
    max_bytes: Option<usize>,
    ridx: usize,
    scan: RadarScanFrame,
    latest_only: bool,
) {
    let add = scan.targets.len() * std::mem::size_of::<RadarTargetReturn>();
    if let SensorRawData::Radar(scans) = &mut raw[ridx].data {
        if latest_only {
            if let Some(prev) = scans.first_mut() {
                let prev_b = prev.targets.len() * std::mem::size_of::<RadarTargetReturn>();
                *total_bytes = total_bytes.saturating_sub(prev_b).saturating_add(add);
                *prev = scan;
            } else {
                scans.push(scan);
                *total_bytes = total_bytes.saturating_add(add);
            }
            return;
        }
        scans.push(scan);
        *total_bytes = total_bytes.saturating_add(add);
    }
    enforce_raw_byte_budget(raw, total_bytes, max_bytes);
}

fn body_mount_world_pose(sim: &mut Sim, body: i32, offset: [f64; 3], mount_q: [f64; 4]) -> ([f64; 3], [f64; 4]) {
    let st = sim.body_get(body);
    let b_pos = [st[0], st[1], st[2]];
    let b_quat = [st[3], st[4], st[5], st[6]];
    let off_w = qrot(b_quat, offset);
    ([b_pos[0] + off_w[0], b_pos[1] + off_w[1], b_pos[2] + off_w[2]], qmul(b_quat, mount_q))
}

/// The sensors of a model (Chrono::Sensor items, pure-Rust FE/thermal camera overlays, and `sensor_contact` wrenches).
pub struct SensorRt {
    has_chrono_sensor: bool,
    items: Vec<Item>,
    contacts: Vec<ContactSensorItem>,
    /// tracked FE mesh visuals for `sens_camera` (`render_fe_thermal = true`)
    fe_meshes: Vec<FeMeshTrack>,
    /// optional externally injected FE/weld-bead surface meshes for `sens_camera` overlays
    extra_fe_surfaces: Vec<OwnedFeSurface>,
    /// raw frames / point clouds for `sens_camera` / `sens_lidar` components with `store_raw = true`
    raw: Vec<SensorRawCapture>,
    /// cumulative payload bytes currently retained in `raw`
    raw_bytes: usize,
    /// maximum cumulative payload bytes permitted in `raw` (`None` = unlimited)
    raw_max_bytes: Option<usize>,
    /// when `true`, overwrite slot 0 in place instead of appending every captured frame/scan (used by `CoSim` RL rollouts)
    latest_only: bool,
    /// held readings of all sensors (the result channels read it through `Probe::Vt`)
    out: Vec<f64>,
    pub buf: Arc<Mutex<Vec<f64>>>,
    /// reusable scratch buffers for single-pass batched `sensor_contact` queries
    batch_idx: Vec<usize>,
    batch_bodies: Vec<i32>,
    batch_counterparts: Vec<i32>,
    batch_out: Vec<[f64; 9]>,
}

/// Channels of a sensor kind: (name, unit). Cameras take the second list for the depth mode.
pub fn channel_names(kind: &str, depth: bool) -> Vec<(&'static str, &'static str)> {
    match kind {
        IMU => vec![
            ("acceleration x", "m/s²"),
            ("acceleration y", "m/s²"),
            ("acceleration z", "m/s²"),
            ("angular velocity x", "rad/s"),
            ("angular velocity y", "rad/s"),
            ("angular velocity z", "rad/s"),
            ("sample time", "s"),
        ],
        GPS => vec![
            ("latitude", "deg"),
            ("longitude", "deg"),
            ("altitude", "m"),
            ("east", "m"),
            ("north", "m"),
            ("up", "m"),
            ("sample time", "s"),
        ],
        CAMERA if depth => vec![
            ("mean depth", "m"),
            ("nearest depth", "m"),
            ("farthest depth", "m"),
            ("valid pixel fraction", "-"),
            ("frames", "-"),
        ],
        CAMERA => vec![
            ("mean red", "-"),
            ("mean green", "-"),
            ("mean blue", "-"),
            ("darkest luminance", "-"),
            ("brightest luminance", "-"),
            ("frames", "-"),
        ],
        RADAR => vec![
            ("detections", "-"),
            ("mean range", "m"),
            ("nearest range", "m"),
            ("farthest range", "m"),
            ("mean relative speed", "m/s"),
            ("mean amplitude", "-"),
            ("scans", "-"),
        ],
        CONTACT => super::contact::CHANNELS.to_vec(),
        _ => vec![
            ("returns", "-"),
            ("mean range", "m"),
            ("nearest range", "m"),
            ("farthest range", "m"),
            ("mean intensity", "-"),
            ("scans", "-"),
        ],
    }
}

/// Rotation of the view direction: yaw about z, then pitch (down) about y, as a quaternion (w, x, y, z).
fn mount_quat(yaw_deg: f64, pitch_deg: f64) -> [f64; 4] {
    let (hy, hp) = (0.5 * yaw_deg.to_radians(), 0.5 * pitch_deg.to_radians());
    let (qz, qy) = ([hy.cos(), 0.0, 0.0, hy.sin()], [hp.cos(), 0.0, hp.sin(), 0.0]);
    [
        qz[0] * qy[0] - qz[1] * qy[1] - qz[2] * qy[2] - qz[3] * qy[3],
        qz[0] * qy[1] + qz[1] * qy[0] + qz[2] * qy[3] - qz[3] * qy[2],
        qz[0] * qy[2] - qz[1] * qy[3] + qz[2] * qy[0] + qz[3] * qy[1],
        qz[0] * qy[3] + qz[1] * qy[2] - qz[2] * qy[1] + qz[3] * qy[0],
    ]
}

/// Local east, north, up offsets [m] of a GPS reading about the reference (the inverse of Chrono::Sensor's conversion).
pub fn gps_local(lat: f64, lon: f64, alt: f64, lat0: f64, lon0: f64, alt0: f64) -> [f64; 3] {
    let north = (lat - lat0).to_radians() * EARTH_RADIUS;
    let east = (lon - lon0).to_radians() * EARTH_RADIUS * lat.to_radians().cos();
    [east, north, alt - alt0]
}

/// Creates the sensors; None without sensor components.
pub(crate) fn build(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    mech_interfaces: &HashMap<(u32, String), FrameRef>,
    targets: &HashMap<(u32, String), Target>,
) -> Result<Option<SensorRt>, String> {
    let comps: Vec<&crate::model::Component> =
        project.components.iter().filter(|c| super::is_sensor(&c.kind)).collect();
    if comps.is_empty() {
        return Ok(None);
    }
    let avail = crate::chrono::sensor_available();
    let needs_chrono_manager = comps.iter().any(|c| {
        if c.kind == CONTACT {
            return false;
        }
        if c.kind == CAMERA {
            let pp = P { comp: c, project, case };
            if pp.boolean("render_fe_thermal") && avail < 2 {
                return false;
            }
        }
        true
    });
    let has_chrono_sensor = if needs_chrono_manager {
        if avail == 0 {
            let first = comps.iter().find(|c| c.kind != CONTACT).unwrap();
            return Err(format!("{}: {}", first.name, super::UNAVAILABLE));
        }
        cx.sim.sensor_manager_init(0, false)?;
        true
    } else {
        false
    };
    let fe_meshes: Vec<FeMeshTrack> = cx
        .visuals
        .iter()
        .filter_map(|v| match v {
            Visual::Mesh { src, nodes, tris, color, scalar, .. } if !nodes.is_empty() && !tris.is_empty() => {
                Some(FeMeshTrack {
                    src: *src,
                    nodes: nodes.clone(),
                    tris: tris.clone(),
                    color: *color,
                    scalar: *scalar,
                })
            }
            _ => None,
        })
        .collect();
    let mut items = vec![];
    let mut contacts = vec![];
    let mut raw: Vec<SensorRawCapture> = vec![];
    let mut out: Vec<f64> = vec![];
    let mut names: Vec<(String, Vec<(&'static str, &'static str)>, usize)> = vec![];
    for c in &comps {
        let p = P { comp: c, project, case };
        let ctx = |e: String| if e.starts_with(&c.name) { e } else { format!("{}: {e}", c.name) };
        let body = match mech_interfaces.get(&(c.id, "body".to_string())) {
            Some(FrameRef::Body(b)) if *b >= 0 => *b,
            _ => return Err(ctx("wire 'body' to a rigid body".into())),
        };
        if c.kind == CONTACT {
            let cp = ContactSensorParams::try_read(&p).map_err(ctx)?;
            let counterpart = resolve_counterpart_body(cx, project, targets, &cp.counterpart).map_err(ctx)?;
            let rate = cp.rate.max(0.0);
            let chans = channel_names(CONTACT, false);
            let base = out.len();
            out.extend(std::iter::repeat_n(0.0, chans.len()));
            names.push((c.name.clone(), chans, base));
            super::contact::register_visuals(cx, c, body);
            contacts.push(ContactSensorItem { body, counterpart, base, rate, next_t: 0.0 });
            continue;
        }
        let cam_fe_thermal = c.kind == CAMERA && p.boolean("render_fe_thermal");
        if matches!(c.kind.as_str(), CAMERA | LIDAR | RADAR) && avail < 2 && !cam_fe_thermal {
            return Err(ctx(super::NO_RENDER.into()));
        }
        let mut depth = false;
        let (rate, seed, kind) = match c.kind.as_str() {
            IMU => {
                let ip = ImuParams::try_read(&p).map_err(ctx)?;
                let rate = ip.rate.max(1e-6) as f32;
                let acc = cx.sim.sensor_add_imu(0, body, rate, ip.offset, IDENTITY, None, None).map_err(ctx)?;
                let gyro = cx.sim.sensor_add_imu(1, body, rate, ip.offset, IDENTITY, None, None).map_err(ctx)?;
                cx.visuals.push(Visual::Marker {
                    at: Anchor { body, local: ip.offset },
                    comp: c.id,
                    name: c.name.clone(),
                    kind: 'i',
                });
                (
                    rate,
                    ip.seed,
                    Kind::Imu { acc, gyro, sig_acc: ip.acc_noise.max(0.0), sig_gyro: ip.gyro_noise.max(0.0) },
                )
            }
            GPS => {
                let gp = GpsParams::try_read(&p).map_err(ctx)?;
                let rate = gp.rate.max(1e-6) as f32;
                let (lat0, lon0, alt0) = (gp.lat0, gp.lon0, gp.alt0);
                // Chrono::Sensor takes the reference as (longitude, latitude, altitude)
                let id =
                    cx.sim.sensor_add_gps(body, rate, gp.offset, IDENTITY, [lon0, lat0, alt0], None).map_err(ctx)?;
                cx.visuals.push(Visual::Marker {
                    at: Anchor { body, local: gp.offset },
                    comp: c.id,
                    name: c.name.clone(),
                    kind: 'g',
                });
                (rate, gp.seed, Kind::Gps { id, lat0, lon0, alt0, sigma: gp.noise.max(0.0) })
            }
            CAMERA => {
                let cp = CameraParams::try_read(&p).map_err(ctx)?;
                let rate_f64 = cp.rate.max(1e-6);
                let rate = rate_f64 as f32;
                depth = cp.mode == CAMERA_MODES[1];
                let q = mount_quat(cp.yaw, cp.pitch);
                let fov_rad = cp.fov.to_radians();
                let w = (cp.width as i32).max(1);
                let h = (cp.height as i32).max(1);
                let t_min_k = cp.t_min_k;
                let t_max_k = cp.t_max_k.max(t_min_k + 1e-6);
                let id = if avail >= 2 && has_chrono_sensor {
                    cx.sim.sensor_add_point_light(cp.light, [1.0; 3], 500.0).map_err(ctx)?;
                    cx.sim.sensor_add_camera(body, rate, cp.offset, q, w, h, fov_rad as f32, depth).map_err(ctx)?
                } else {
                    -1
                };
                cx.visuals.push(Visual::Marker {
                    at: Anchor { body, local: cp.offset },
                    comp: c.id,
                    name: c.name.clone(),
                    kind: 'c',
                });
                let exposure_label = format_exposure_label(cp.aperture_f_stop, cp.shutter_s, cp.iso, cp.spectral);
                let raw_idx = if cp.store_raw {
                    let idx = raw.len();
                    let data =
                        if depth { SensorRawData::CameraDepth(vec![]) } else { SensorRawData::CameraRgba(vec![]) };
                    raw.push(SensorRawCapture {
                        comp: c.name.clone(),
                        kind: c.kind.clone(),
                        data,
                        comp_id: c.id,
                        body_idx: body,
                        mount_offset: cp.offset,
                        mount_quat: q,
                        fov_deg: cp.fov,
                        aspect: w as f64 / h.max(1) as f64,
                        max_range: SOFTWARE_CAMERA_MAX_DEPTH as f64,
                        exposure_label,
                        vision_overlays: Vec::new(),
                    });
                    Some(idx)
                } else {
                    None
                };
                (
                    rate,
                    1i64,
                    Kind::Camera {
                        id,
                        body,
                        offset: cp.offset,
                        mount_q: q,
                        fov_h: fov_rad,
                        rate: rate_f64,
                        next_t: 0.0,
                        depth,
                        width: w as usize,
                        height: h as usize,
                        raw_idx,
                        render_fe_thermal: cp.render_fe_thermal,
                        t_min_k,
                        t_max_k,
                    },
                )
            }
            RADAR => {
                let rp = RadarParams::try_read(&p).map_err(ctx)?;
                let rate = rp.rate.max(1e-6) as f32;
                let q = mount_quat(rp.yaw, rp.pitch);
                let (hs, vs) = (rp.h_samples as i32, rp.v_samples as i32);
                let max_dist = rp.max_dist.max(0.0);
                let id = cx
                    .sim
                    .sensor_add_radar(
                        body,
                        rate,
                        rp.offset,
                        q,
                        hs,
                        vs,
                        rp.hfov.to_radians() as f32,
                        rp.vfov.to_radians() as f32,
                        max_dist as f32,
                    )
                    .map_err(ctx)?;
                cx.visuals.push(Visual::Marker {
                    at: Anchor { body, local: rp.offset },
                    comp: c.id,
                    name: c.name.clone(),
                    kind: 'r',
                });
                let raw_idx = if rp.store_raw {
                    let idx = raw.len();
                    raw.push(SensorRawCapture {
                        comp: c.name.clone(),
                        kind: c.kind.clone(),
                        data: SensorRawData::Radar(vec![]),
                        comp_id: c.id,
                        body_idx: body,
                        mount_offset: rp.offset,
                        mount_quat: q,
                        fov_deg: rp.hfov,
                        aspect: if rp.vfov > 0.0 { rp.hfov / rp.vfov } else { 0.0 },
                        max_range: max_dist,
                        exposure_label: String::new(),
                        vision_overlays: Vec::new(),
                    });
                    Some(idx)
                } else {
                    None
                };
                (
                    rate,
                    1i64,
                    Kind::Radar {
                        id,
                        body,
                        offset: rp.offset,
                        mount_q: q,
                        max_pts: (hs.max(1) as usize) * (vs.max(1) as usize),
                        raw_idx,
                    },
                )
            }
            _ => {
                let lp = LidarParams::try_read(&p).map_err(ctx)?;
                let rate = lp.rate.max(1e-6) as f32;
                let q = mount_quat(lp.yaw, lp.pitch);
                let (hs, vc) = (lp.h_samples as i32, lp.v_channels as i32);
                let max_dist = lp.max_dist.max(0.0);
                let id = cx
                    .sim
                    .sensor_add_lidar(
                        body,
                        rate,
                        lp.offset,
                        q,
                        hs,
                        vc,
                        lp.hfov.to_radians() as f32,
                        lp.v_max.to_radians() as f32,
                        lp.v_min.to_radians() as f32,
                        max_dist as f32,
                    )
                    .map_err(ctx)?;
                cx.visuals.push(Visual::Marker {
                    at: Anchor { body, local: lp.offset },
                    comp: c.id,
                    name: c.name.clone(),
                    kind: 'l',
                });
                let raw_idx = if lp.store_raw {
                    let idx = raw.len();
                    let vspan = (lp.v_max - lp.v_min).max(0.0);
                    raw.push(SensorRawCapture {
                        comp: c.name.clone(),
                        kind: c.kind.clone(),
                        data: SensorRawData::Lidar(vec![]),
                        comp_id: c.id,
                        body_idx: body,
                        mount_offset: lp.offset,
                        mount_quat: q,
                        fov_deg: lp.hfov,
                        aspect: if vspan > 0.0 { lp.hfov / vspan } else { 0.0 },
                        max_range: max_dist,
                        exposure_label: String::new(),
                        vision_overlays: Vec::new(),
                    });
                    Some(idx)
                } else {
                    None
                };
                (
                    rate,
                    1i64,
                    Kind::Lidar {
                        id,
                        body,
                        offset: lp.offset,
                        mount_q: q,
                        max_pts: (hs.max(1) as usize) * (vc.max(1) as usize),
                        max_dist,
                        raw_idx,
                    },
                )
            }
        };
        let chans = channel_names(&c.kind, depth);
        let base = out.len();
        out.extend(std::iter::repeat_n(0.0, chans.len()));
        // a GPS holds its reference position until the first sample
        if let Kind::Gps { lat0, lon0, alt0, .. } = &kind {
            out[base] = *lat0;
            out[base + 1] = *lon0;
            out[base + 2] = *alt0;
        }
        names.push((c.name.clone(), chans, base));
        let chrono_rate = match &kind {
            Kind::Camera { id, .. } if *id < 0 => 0.0,
            _ => rate as f64,
        };
        items.push(Item {
            kind,
            base,
            stamp: [f64::NAN; 2],
            frames: 0,
            rng: Rng::new(seed, c.id),
            chrono_rate,
            chrono_launches: 0,
        });
    }
    let buf = Arc::new(Mutex::new(out.clone()));
    for (name, chans, base) in names {
        for (i, (n, u)) in chans.iter().enumerate() {
            cx.ch(&name, n, u, Probe::Vt(buf.clone(), base + i));
        }
    }
    let total = items.len() + contacts.len();
    if has_chrono_sensor {
        cx.log.push(format!(
            "sensors: {total} sensor(s) ({} Chrono::Sensor level {avail}, {} contact)",
            items.len(),
            contacts.len()
        ));
    } else {
        cx.log.push(format!("sensors: {} contact force sensor(s)", contacts.len()));
    }
    let n_ct = contacts.len();
    Ok(Some(SensorRt {
        has_chrono_sensor,
        items,
        contacts,
        fe_meshes,
        extra_fe_surfaces: Vec::new(),
        raw,
        raw_bytes: 0,
        raw_max_bytes: sensor_raw_byte_budget(),
        latest_only: false,
        out,
        buf,
        batch_idx: Vec::with_capacity(n_ct),
        batch_bodies: Vec::with_capacity(n_ct),
        batch_counterparts: Vec::with_capacity(n_ct),
        batch_out: Vec::with_capacity(n_ct),
    }))
}

impl SensorRt {
    /// Replaces externally injected FE / weld-bead surface meshes composited onto `sens_camera`
    /// frames whenever `render_fe_thermal = true`.
    pub fn set_extra_fe_surfaces(&mut self, surfaces: Vec<OwnedFeSurface>) {
        self.extra_fe_surfaces = surfaces;
    }

    /// Controls whether raw camera frames and LiDAR scans (`store_raw = true`) overwrite slot 0 in
    /// place (`true`, bounding memory to one frame per sensor during long `CoSim` / RL rollouts) or
    /// accumulate full time history (`false`, default for batch `run.rs` studies).
    pub fn set_latest_only(&mut self, latest_only: bool) {
        self.latest_only = latest_only;
    }

    /// Returns `true` when this runtime has no Chrono::Sensor GPU manager (pure-Rust contact
    /// sensors and/or software FE/thermal cameras only) and can reset cleanly in-place during
    /// `CoSim::reset_in_place`.
    pub fn can_reset_in_place(&self) -> bool {
        !self.has_chrono_sensor
    }

    /// Resets pure-Rust sensor sampling schedules and held outputs back to `t = 0`.
    pub fn reset_state(&mut self) {
        for ct in self.contacts.iter_mut() {
            ct.reset();
        }
        for it in self.items.iter_mut() {
            it.stamp = [f64::NAN; 2];
            it.frames = 0;
            it.chrono_launches = 0;
            if let Kind::Camera { next_t, .. } = &mut it.kind {
                *next_t = 0.0;
            }
        }
        for r in self.raw.iter_mut() {
            match &mut r.data {
                SensorRawData::CameraRgba(v) => v.clear(),
                SensorRawData::CameraDepth(v) => v.clear(),
                SensorRawData::Lidar(v) => v.clear(),
                SensorRawData::Radar(v) => v.clear(),
            }
            r.vision_overlays.clear();
        }
        self.raw_bytes = 0;
        self.out.fill(0.0);
        if let Ok(mut b) = self.buf.lock() {
            b.fill(0.0);
        }
    }
    /// Captured raw camera frames and LiDAR point clouds (empty unless `store_raw = true`).
    pub fn raw_captures(&self) -> &[SensorRawCapture] {
        &self.raw
    }

    /// Moves all captured raw camera frames and LiDAR point clouds out of the runtime (zero-copy hand-off to `CaseResult`).
    pub fn take_raw_captures(&mut self) -> Vec<SensorRawCapture> {
        self.raw_bytes = 0;
        std::mem::take(&mut self.raw)
    }

    /// Latest captured RGBA8 frame for camera component `comp`, if `store_raw = true` and at least one frame arrived.
    pub fn latest_camera_rgba(&self, comp: &str) -> Option<&CameraRgbaFrame> {
        self.raw.iter().find(|r| r.comp == comp).and_then(SensorRawCapture::latest_rgba)
    }

    /// Latest captured depth frame for depth camera component `comp`, if `store_raw = true` and at least one frame arrived.
    pub fn latest_camera_depth(&self, comp: &str) -> Option<&CameraDepthFrame> {
        self.raw.iter().find(|r| r.comp == comp).and_then(SensorRawCapture::latest_depth)
    }

    /// Latest captured LiDAR XYZI point cloud for lidar component `comp`, if `store_raw = true` and at least one scan arrived.
    pub fn latest_lidar(&self, comp: &str) -> Option<&LidarPointCloud> {
        self.raw.iter().find(|r| r.comp == comp).and_then(SensorRawCapture::latest_lidar)
    }

    /// Latest captured radar scan frame for radar component `comp`, if `store_raw = true` and at least one scan arrived.
    pub fn latest_radar(&self, comp: &str) -> Option<&RadarScanFrame> {
        self.raw.iter().find(|r| r.comp == comp).and_then(SensorRawCapture::latest_radar)
    }
}

/// Extracts live deformed FE surface meshes (and nodal temperatures when available) from `sim`.
fn snapshot_fe_surfaces_from(
    fe_meshes: &[FeMeshTrack],
    extra_fe_surfaces: &[OwnedFeSurface],
    sim: &mut Sim,
) -> Vec<OwnedFeSurface> {
    let mut out = Vec::with_capacity(fe_meshes.len() + extra_fe_surfaces.len());
    if !fe_meshes.is_empty() {
        let need_global = fe_meshes.iter().any(|m| matches!(m.src, NodeSrc::Global));
        let need_global_field = fe_meshes.iter().any(|m| matches!(m.src, NodeSrc::Global) && m.scalar);
        let global_pos = if need_global {
            let nc = sim.node_count();
            sim.nodes_pos(0, nc)
        } else {
            Vec::new()
        };
        let global_field = if need_global_field {
            let nc = sim.node_count();
            sim.nodes_field(0, nc)
        } else {
            Vec::new()
        };
        let mut mp_cache: HashMap<usize, Vec<f64>> = HashMap::new();
        for m in fe_meshes {
            let mut verts = Vec::with_capacity(m.nodes.len());
            let mut temps: Option<Vec<f32>> = match m.src {
                NodeSrc::Mp(_) => Some(Vec::with_capacity(m.nodes.len())),
                NodeSrc::Global if m.scalar && !global_field.is_empty() => Some(Vec::with_capacity(m.nodes.len())),
                NodeSrc::Global => None,
            };
            match m.src {
                NodeSrc::Global => {
                    for &nid in m.nodes.iter() {
                        let i = nid.max(0) as usize;
                        let p = if 3 * i + 2 < global_pos.len() {
                            [global_pos[3 * i] as f32, global_pos[3 * i + 1] as f32, global_pos[3 * i + 2] as f32]
                        } else {
                            [0.0; 3]
                        };
                        verts.push(p);
                        if let Some(ref mut tv) = temps {
                            tv.push(global_field.get(i).copied().unwrap_or(300.0) as f32);
                        }
                    }
                }
                NodeSrc::Mp(mp_idx) => {
                    let data = mp_cache.entry(mp_idx).or_insert_with(|| sim.mp_nodes(mp_idx as i32));
                    for &nid in m.nodes.iter() {
                        let i = nid.max(0) as usize;
                        if 4 * i + 3 < data.len() {
                            verts.push([data[4 * i] as f32, data[4 * i + 1] as f32, data[4 * i + 2] as f32]);
                            if let Some(ref mut tv) = temps {
                                tv.push(data[4 * i + 3] as f32);
                            }
                        } else {
                            verts.push([0.0; 3]);
                            if let Some(ref mut tv) = temps {
                                tv.push(300.0);
                            }
                        }
                    }
                }
            }
            out.push(OwnedFeSurface {
                verts,
                tris: (*m.tris).clone(),
                temps_k: temps,
                vertex_colors: None,
                base_color: m.color,
                colormap: Colormap::Turbo,
            });
        }
    }
    out.extend(extra_fe_surfaces.iter().cloned());
    out
}

impl SensorRt {
    /// Updates Chrono::Sensor (if due), software FE/thermal camera overlays (lazily on capture steps),
    /// and all due contact force sensors.
    pub fn update(&mut self, sim: &mut Sim) -> Result<(), String> {
        let t_now = sim.time();
        // Gate `sim.sensor_update()` on Chrono::Sensor next-capture timestamps (matching Chrono's
        // `t > num_launches / rate - 1e-7` schedule with a 1e-6 s guard margin, since all OMP
        // sensors configure lag = 0 and collection_window = 0). Avoids per-step FFI / render-manager
        // overhead between low-rate captures (e.g. 2.5 Hz camera or 10 Hz LiDAR on a 1 kHz step).
        let any_chrono_due = self.has_chrono_sensor
            && self
                .items
                .iter()
                .any(|it| it.chrono_rate > 0.0 && t_now > (it.chrono_launches as f64) / it.chrono_rate - 1e-6);
        if any_chrono_due {
            sim.sensor_update()?;
        }
        let mut fe_cache: Option<Vec<OwnedFeSurface>> = None;
        let has_fe_sources = !self.fe_meshes.is_empty() || !self.extra_fe_surfaces.is_empty();
        let mut any_changed = false;
        let raw_max_bytes = self.raw_max_bytes;
        let latest_only = self.latest_only;

        for it in self.items.iter_mut() {
            if it.chrono_rate > 0.0 && (!any_chrono_due || t_now <= (it.chrono_launches as f64) / it.chrono_rate - 1e-6)
            {
                continue;
            }
            let o = &mut self.out[it.base..];
            match &mut it.kind {
                Kind::Imu { acc, gyro, sig_acc, sig_gyro } => {
                    let (acc, gyro, sig_acc, sig_gyro) = (*acc, *gyro, *sig_acc, *sig_gyro);
                    let mut imu_updated = false;
                    if let Some(r) = sim.sensor_get_imu(acc)?
                        && r[3] != it.stamp[0]
                    {
                        it.stamp[0] = r[3];
                        for a in 0..3 {
                            o[a] = r[a] + sig_acc * it.rng.normal();
                        }
                        o[6] = o[6].max(r[3]);
                        imu_updated = true;
                    }
                    if let Some(r) = sim.sensor_get_imu(gyro)?
                        && r[3] != it.stamp[1]
                    {
                        it.stamp[1] = r[3];
                        for a in 0..3 {
                            o[3 + a] = r[a] + sig_gyro * it.rng.normal();
                        }
                        o[6] = o[6].max(r[3]);
                        imu_updated = true;
                    }
                    if imu_updated {
                        it.chrono_launches += 1;
                        any_changed = true;
                    }
                }
                Kind::Gps { id, lat0, lon0, alt0, sigma } => {
                    let (id, lat0, lon0, alt0, sigma) = (*id, *lat0, *lon0, *alt0, *sigma);
                    if let Some(r) = sim.sensor_get_gps(id)?
                        && r[3] != it.stamp[0]
                    {
                        it.stamp[0] = r[3];
                        it.chrono_launches += 1;
                        any_changed = true;
                        let (mut lat, mut lon, mut alt) = (r[0], r[1], r[2]);
                        if sigma > 0.0 {
                            lat += (sigma * it.rng.normal() / EARTH_RADIUS).to_degrees();
                            lon += (sigma * it.rng.normal() / (EARTH_RADIUS * lat.to_radians().cos())).to_degrees();
                            alt += sigma * it.rng.normal();
                        }
                        let l = gps_local(lat, lon, alt, lat0, lon0, alt0);
                        o[0] = lat;
                        o[1] = lon;
                        o[2] = alt;
                        o[3..6].copy_from_slice(&l);
                        o[6] = r[3];
                    }
                }
                Kind::Camera {
                    id,
                    body,
                    offset,
                    mount_q,
                    fov_h,
                    rate,
                    next_t,
                    depth,
                    width,
                    height,
                    raw_idx,
                    render_fe_thermal,
                    t_min_k,
                    t_max_k,
                } => {
                    let (
                        id,
                        body,
                        offset,
                        mount_q,
                        fov_h,
                        rate,
                        depth,
                        width,
                        height,
                        raw_idx,
                        render_fe_thermal,
                        t_min_k,
                        t_max_k,
                    ) = (
                        *id,
                        *body,
                        *offset,
                        *mount_q,
                        *fov_h,
                        *rate,
                        *depth,
                        *width,
                        *height,
                        *raw_idx,
                        *render_fe_thermal,
                        *t_min_k,
                        *t_max_k,
                    );
                    let camera_world_pose = |sim: &mut Sim| -> CameraPose {
                        let st = sim.body_get(body);
                        let b_pos = [st[0], st[1], st[2]];
                        let b_quat = [st[3], st[4], st[5], st[6]];
                        let off_w = qrot(b_quat, offset);
                        CameraPose {
                            pos: [b_pos[0] + off_w[0], b_pos[1] + off_w[1], b_pos[2] + off_w[2]],
                            quat: qmul(b_quat, mount_q),
                        }
                    };
                    if id < 0 {
                        // Pure-Rust software camera renderer fallback (no Chrono::Sensor ray-tracing backend required)
                        if t_now + 1e-12 >= *next_t {
                            let step = (1.0 / rate.max(1e-6)).max(1e-9);
                            while *next_t <= t_now + 1e-12 {
                                *next_t += step;
                            }
                            it.stamp[0] = t_now;
                            it.frames += 1;
                            any_changed = true;
                            let pose = camera_world_pose(sim);
                            let overlays: Vec<FeSurfaceOverlay<'_>> = if render_fe_thermal && has_fe_sources {
                                let surfs = fe_cache.get_or_insert_with(|| {
                                    snapshot_fe_surfaces_from(&self.fe_meshes, &self.extra_fe_surfaces, sim)
                                });
                                surfs.iter().map(|s| s.as_overlay(t_min_k, t_max_k)).collect()
                            } else {
                                Vec::new()
                            };
                            if depth {
                                let mut frame = CameraDepthFrame {
                                    t: t_now,
                                    width: width as u32,
                                    height: height as u32,
                                    depth: vec![SOFTWARE_CAMERA_MAX_DEPTH; width * height],
                                };
                                let stats = composite_fe_surface_onto_camera(
                                    None,
                                    Some(&mut frame),
                                    pose,
                                    fov_h,
                                    SOFTWARE_CAMERA_MAX_DEPTH,
                                    &overlays,
                                );
                                o[0] = stats.mean_depth;
                                o[1] = stats.nearest_depth;
                                o[2] = stats.farthest_depth;
                                o[3] = stats.valid_fraction;
                                o[4] = it.frames as f64;
                                if let Some(ridx) = raw_idx {
                                    push_raw_depth(&mut self.raw, &mut self.raw_bytes, raw_max_bytes, ridx, frame, latest_only);
                                }
                            } else {
                                let mut rgba_buf = vec![0u8; width * height * 4];
                                for px in rgba_buf.chunks_exact_mut(4) {
                                    px.copy_from_slice(&[18, 22, 28, 255]);
                                }
                                let mut frame = CameraRgbaFrame {
                                    t: t_now,
                                    width: width as u32,
                                    height: height as u32,
                                    rgba: rgba_buf,
                                };
                                let stats = composite_fe_surface_onto_camera(
                                    Some(&mut frame),
                                    None,
                                    pose,
                                    fov_h,
                                    SOFTWARE_CAMERA_MAX_DEPTH,
                                    &overlays,
                                );
                                o[0] = stats.mean_r;
                                o[1] = stats.mean_g;
                                o[2] = stats.mean_b;
                                o[3] = stats.min_luma;
                                o[4] = stats.max_luma;
                                o[5] = it.frames as f64;
                                if let Some(ridx) = raw_idx {
                                    push_raw_rgba(&mut self.raw, &mut self.raw_bytes, raw_max_bytes, ridx, frame, latest_only);
                                }
                            }
                        }
                    } else if let Some(r) = sim.sensor_get_camera_summary(id)?
                        && r[7] != it.stamp[0]
                    {
                        it.stamp[0] = r[7];
                        it.frames += 1;
                        it.chrono_launches += 1;
                        any_changed = true;
                        // colour: width, height, mean R, G, B, min / max luminance, stamp
                        // depth: width, height, mean, nearest, farthest, valid fraction, 0, stamp
                        let m = if depth { 4 } else { 5 };
                        o[..m].copy_from_slice(&r[2..2 + m]);
                        o[m] = it.frames as f64;
                        let need_fe_overlay = render_fe_thermal && has_fe_sources;
                        if raw_idx.is_some() || need_fe_overlay {
                            let pose = if need_fe_overlay { Some(camera_world_pose(sim)) } else { None };
                            let overlays: Vec<FeSurfaceOverlay<'_>> = if need_fe_overlay {
                                let surfs = fe_cache.get_or_insert_with(|| {
                                    snapshot_fe_surfaces_from(&self.fe_meshes, &self.extra_fe_surfaces, sim)
                                });
                                surfs.iter().map(|s| s.as_overlay(t_min_k, t_max_k)).collect()
                            } else {
                                Vec::new()
                            };
                            if depth {
                                if let Some((w, h, ts, buf)) = sim.sensor_get_camera_depth(id, width * height)? {
                                    let mut frame = CameraDepthFrame { t: ts, width: w, height: h, depth: buf };
                                    if let Some(p) = pose
                                        && !overlays.is_empty()
                                    {
                                        let stats = composite_fe_surface_onto_camera(
                                            None,
                                            Some(&mut frame),
                                            p,
                                            fov_h,
                                            SOFTWARE_CAMERA_MAX_DEPTH,
                                            &overlays,
                                        );
                                        if stats.fe_pixels_drawn > 0 {
                                            o[0] = stats.mean_depth;
                                            o[1] = stats.nearest_depth;
                                            o[2] = stats.farthest_depth;
                                            o[3] = stats.valid_fraction;
                                        }
                                    }
                                    if let Some(ridx) = raw_idx {
                                        push_raw_depth(&mut self.raw, &mut self.raw_bytes, raw_max_bytes, ridx, frame, latest_only);
                                    }
                                }
                            } else if let Some((w, h, ts, buf)) = sim.sensor_get_camera_rgba(id, width * height * 4)? {
                                let mut frame = CameraRgbaFrame { t: ts, width: w, height: h, rgba: buf };
                                if let Some(p) = pose
                                    && !overlays.is_empty()
                                {
                                    let stats = composite_fe_surface_onto_camera(
                                        Some(&mut frame),
                                        None,
                                        p,
                                        fov_h,
                                        SOFTWARE_CAMERA_MAX_DEPTH,
                                        &overlays,
                                    );
                                    if stats.fe_pixels_drawn > 0 {
                                        o[0] = stats.mean_r;
                                        o[1] = stats.mean_g;
                                        o[2] = stats.mean_b;
                                        o[3] = stats.min_luma;
                                        o[4] = stats.max_luma;
                                    }
                                }
                                if let Some(ridx) = raw_idx {
                                    push_raw_rgba(&mut self.raw, &mut self.raw_bytes, raw_max_bytes, ridx, frame, latest_only);
                                }
                            }
                        }
                    }
                }
                Kind::Lidar { id, body, offset, mount_q, max_pts, max_dist, raw_idx } => {
                    let (id, body, offset, mount_q, max_pts, max_dist, raw_idx) =
                        (*id, *body, *offset, *mount_q, *max_pts, *max_dist, *raw_idx);
                    let ts_peek = sim.sensor_get_lidar_ts(id)?;
                    // a scan without returns is a valid scan: only a missing buffer has no (finite) time stamp
                    if ts_peek.is_finite() && ts_peek != it.stamp[0] {
                        let (pts, ts) = sim.sensor_get_lidar(id, max_pts)?;
                        if ts.is_finite() && ts != it.stamp[0] {
                            it.stamp[0] = ts;
                            it.frames += 1;
                            it.chrono_launches += 1;
                            any_changed = true;
                            let (mut n, mut sum, mut lo, mut hi, mut isum) = (0usize, 0.0, f64::INFINITY, 0.0f64, 0.0);
                            let mut valid_pts: Vec<[f32; 4]> =
                                if raw_idx.is_some() { Vec::with_capacity(pts.len()) } else { Vec::new() };
                            let r_cap = if max_dist > 0.0 { max_dist * 1.01 } else { 1.0e6 };
                            for q in &pts {
                                let d = ((q[0] as f64).powi(2) + (q[1] as f64).powi(2) + (q[2] as f64).powi(2)).sqrt();
                                if d.is_finite() && d > 1e-3 && d <= r_cap {
                                    n += 1;
                                    sum += d;
                                    lo = lo.min(d);
                                    hi = hi.max(d);
                                    isum += q[3] as f64;
                                    if raw_idx.is_some() {
                                        valid_pts.push(*q);
                                    }
                                }
                            }
                            let nf = n.max(1) as f64;
                            o[0] = n as f64;
                            o[1] = sum / nf;
                            o[2] = if n > 0 { lo } else { 0.0 };
                            o[3] = hi;
                            o[4] = isum / nf;
                            o[5] = it.frames as f64;
                            if let Some(ridx) = raw_idx {
                                let (sensor_pos, sensor_quat) = body_mount_world_pose(sim, body, offset, mount_q);
                                let scan = LidarPointCloud { t: ts, sensor_pos, sensor_quat, points: valid_pts };
                                push_raw_lidar(&mut self.raw, &mut self.raw_bytes, raw_max_bytes, ridx, scan, latest_only);
                            }
                        }
                    }
                }
                Kind::Radar { id, body, offset, mount_q, max_pts, raw_idx } => {
                    let (id, body, offset, mount_q, max_pts, raw_idx) =
                        (*id, *body, *offset, *mount_q, *max_pts, *raw_idx);
                    let (hits, ts) = sim.sensor_get_radar(id, max_pts)?;
                    // a scan without detections is a valid scan: only a missing buffer has no (finite) time stamp
                    if ts.is_finite() && ts != it.stamp[0] {
                        it.stamp[0] = ts;
                        it.frames += 1;
                        it.chrono_launches += 1;
                        any_changed = true;
                        let (sensor_pos, sensor_quat) = if raw_idx.is_some() {
                            body_mount_world_pose(sim, body, offset, mount_q)
                        } else {
                            ([0.0; 3], IDENTITY)
                        };
                        let mut targets: Vec<RadarTargetReturn> =
                            if raw_idx.is_some() { Vec::with_capacity(hits.len()) } else { Vec::new() };
                        let (mut n, mut sum, mut lo, mut hi, mut vsum, mut asum) =
                            (0usize, 0.0, f64::INFINITY, 0.0f64, 0.0, 0.0);
                        for h in &hits {
                            let (hx, hy, hz) = (h[0] as f64, h[1] as f64, h[2] as f64);
                            let d = (hx * hx + hy * hy + hz * hz).sqrt();
                            if d.is_finite() && d > 1e-3 {
                                n += 1;
                                sum += d;
                                lo = lo.min(d);
                                hi = hi.max(d);
                                vsum += ((h[3] as f64).powi(2) + (h[4] as f64).powi(2) + (h[5] as f64).powi(2)).sqrt();
                                asum += h[6] as f64;
                                if raw_idx.is_some() {
                                    let az_deg = hy.atan2(hx).to_degrees() as f32;
                                    let el_deg = hz.atan2(hx.hypot(hy)).to_degrees() as f32;
                                    let vr = (h[3] as f64 * hx + h[4] as f64 * hy + h[5] as f64 * hz) / d;
                                    let pw = qrot(sensor_quat, [hx, hy, hz]);
                                    targets.push(RadarTargetReturn {
                                        range_m: d as f32,
                                        azimuth_deg: az_deg,
                                        elevation_deg: el_deg,
                                        radial_speed_m_s: vr as f32,
                                        amplitude: h[6],
                                        world_pos: [
                                            (sensor_pos[0] + pw[0]) as f32,
                                            (sensor_pos[1] + pw[1]) as f32,
                                            (sensor_pos[2] + pw[2]) as f32,
                                        ],
                                    });
                                }
                            }
                        }
                        let nf = n.max(1) as f64;
                        o[0] = n as f64;
                        o[1] = sum / nf;
                        o[2] = if n > 0 { lo } else { 0.0 };
                        o[3] = hi;
                        o[4] = vsum / nf;
                        o[5] = asum / nf;
                        o[6] = it.frames as f64;
                        if let Some(ridx) = raw_idx {
                            let scan = RadarScanFrame { t: ts, sensor_pos, sensor_quat, targets };
                            push_raw_radar(&mut self.raw, &mut self.raw_bytes, raw_max_bytes, ridx, scan, latest_only);
                        }
                    }
                }
            }
        }
        if !self.contacts.is_empty() {
            self.batch_idx.clear();
            self.batch_bodies.clear();
            self.batch_counterparts.clear();
            for (idx, ct) in self.contacts.iter().enumerate() {
                if ct.is_due(t_now) {
                    self.batch_idx.push(idx);
                    self.batch_bodies.push(ct.body);
                    self.batch_counterparts.push(ct.counterpart);
                }
            }
            if !self.batch_idx.is_empty() {
                any_changed = true;
                self.batch_out.resize(self.batch_idx.len(), [0.0; 9]);
                sim.contact_wrenches_batch(&self.batch_bodies, &self.batch_counterparts, &mut self.batch_out)?;
                for (k, &idx) in self.batch_idx.iter().enumerate() {
                    self.contacts[idx].update_from_wrench(self.batch_out[k], t_now, &mut self.out);
                }
            }
        }
        if any_changed && let Ok(mut b) = self.buf.lock() {
            b.clone_from(&self.out);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fe_thermal_rasterizer_occlusion_colormap_and_depth_stats() {
        let (w, h) = (32u32, 24u32);
        let mut rgba = CameraRgbaFrame { t: 0.0, width: w, height: h, rgba: vec![0u8; (w * h * 4) as usize] };
        let mut depth = CameraDepthFrame { t: 0.0, width: w, height: h, depth: vec![100.0f32; (w * h) as usize] };

        // Camera at origin looking along +X, identity orientation
        let pose = CameraPose { pos: [0.0, 0.0, 0.0], quat: [1.0, 0.0, 0.0, 0.0] };
        let fov = 60.0_f64.to_radians();

        // Farther hot quad at x = 2.0 m (T = 1800 K) covering full FOV
        let hot_verts = [[2.0f32, -2.0, -2.0], [2.0, 2.0, -2.0], [2.0, 2.0, 2.0], [2.0, -2.0, 2.0]];
        let hot_tris = [[0, 1, 2], [0, 2, 3]];
        let hot_temps = [1800.0f32; 4];

        // Closer cool quad at x = 1.0 m (T = 300 K) covering center of image
        let cool_verts = [[1.0f32, -0.2, -0.2], [1.0, 0.2, -0.2], [1.0, 0.2, 0.2], [1.0, -0.2, 0.2]];
        let cool_tris = [[0, 1, 2], [0, 2, 3]];
        let cool_temps = [300.0f32; 4];

        let surfaces = [
            FeSurfaceOverlay {
                verts: &hot_verts,
                tris: &hot_tris,
                temps_k: Some(&hot_temps),
                vertex_colors: None,
                base_color: [180, 180, 180],
                t_min_k: 300.0,
                t_max_k: 1800.0,
                colormap: Colormap::Turbo,
            },
            FeSurfaceOverlay {
                verts: &cool_verts,
                tris: &cool_tris,
                temps_k: Some(&cool_temps),
                vertex_colors: None,
                base_color: [180, 180, 180],
                t_min_k: 300.0,
                t_max_k: 1800.0,
                colormap: Colormap::Turbo,
            },
        ];

        let stats = composite_fe_surface_onto_camera(Some(&mut rgba), Some(&mut depth), pose, fov, 100.0, &surfaces);

        assert!(stats.fe_pixels_drawn > (w * h) as usize);
        assert!((stats.valid_fraction - 1.0).abs() < 1e-6);
        // Center pixel hits closer quad at x = 1.0 m -> ray distance ~ 1.0 m
        let c_idx = (h / 2 * w + w / 2) as usize;
        assert!((depth.depth[c_idx] - 1.0).abs() < 0.05, "center depth got {}", depth.depth[c_idx]);
        // Corner pixel hits farther hot quad at x = 2.0 m
        let corner_d = depth.depth[0];
        assert!(corner_d > 2.0 && corner_d < 3.0, "corner depth got {corner_d}");
        // Cool Turbo at t=0 has B > R; hot Turbo at t=1 has R > B
        let center_px = &rgba.rgba[c_idx * 4..c_idx * 4 + 4];
        let corner_px = &rgba.rgba[0..4];
        assert!(center_px[2] > center_px[0], "center cool pixel should be bluish: {center_px:?}");
        assert!(corner_px[0] > corner_px[2], "corner hot pixel should be reddish: {corner_px:?}");
        assert!(stats.max_luma > stats.min_luma);
    }

    #[test]
    fn fe_rasterizer_near_plane_clips_triangle_crossing_camera() {
        let (w, h) = (16u32, 12u32);
        let mut rgba = CameraRgbaFrame { t: 0.0, width: w, height: h, rgba: vec![0u8; (w * h * 4) as usize] };
        let mut depth = CameraDepthFrame { t: 0.0, width: w, height: h, depth: vec![50.0f32; (w * h) as usize] };
        let pose = CameraPose { pos: [0.0, 0.0, 0.0], quat: [1.0, 0.0, 0.0, 0.0] };
        // Triangle straddling x = 0 (one vertex behind camera at x = -1, two ahead at x = +1,
        // spanning the center of the 16x12 frustum where |z_world/x_world| <= 0.433).
        let verts = [[-1.0f32, 0.0, 0.2], [1.0, -0.6, -0.2], [1.0, 0.6, 0.2]];
        let tris = [[0, 1, 2]];
        let vcols = [[255, 128, 0, 255]; 3];
        let surf = [FeSurfaceOverlay {
            verts: &verts,
            tris: &tris,
            temps_k: None,
            vertex_colors: Some(&vcols),
            base_color: [200, 100, 50],
            t_min_k: 300.0,
            t_max_k: 1800.0,
            colormap: Colormap::Plasma,
        }];
        let stats = composite_fe_surface_onto_camera(
            Some(&mut rgba),
            Some(&mut depth),
            pose,
            60.0_f64.to_radians(),
            50.0,
            &surf,
        );
        assert!(stats.fe_pixels_drawn > 0);
        assert!(depth.depth.iter().all(|d| d.is_finite() && *d > 0.0));
    }

    #[test]
    fn raw_sensor_byte_budget_evicts_oldest_and_retains_latest() {
        let mut raw = vec![
            SensorRawCapture {
                comp: "Cam".into(),
                kind: CAMERA.into(),
                data: SensorRawData::CameraRgba(Vec::new()),
                comp_id: 1,
                body_idx: 0,
                mount_offset: [0.0; 3],
                mount_quat: IDENTITY,
                fov_deg: 60.0,
                aspect: 1.0,
                max_range: 100.0,
                exposure_label: String::new(),
                vision_overlays: Vec::new(),
            },
            SensorRawCapture {
                comp: "Lidar".into(),
                kind: LIDAR.into(),
                data: SensorRawData::Lidar(Vec::new()),
                comp_id: 2,
                body_idx: 0,
                mount_offset: [0.0; 3],
                mount_quat: IDENTITY,
                fov_deg: 360.0,
                aspect: 12.0,
                max_range: 100.0,
                exposure_label: String::new(),
                vision_overlays: Vec::new(),
            },
        ];
        let mut total = 0usize;
        let cap = Some(250usize);
        for i in 0..5 {
            push_raw_rgba(
                &mut raw,
                &mut total,
                cap,
                0,
                CameraRgbaFrame { t: i as f64, width: 5, height: 5, rgba: vec![i as u8; 100] },
                false,
            );
        }
        assert!(total <= 250, "total={total}");
        assert_eq!(raw[0].len(), 2);
        assert_eq!(raw[0].latest_rgba().unwrap().t, 4.0);
        // Push a LiDAR scan (160 B): evicts oldest camera frame so total stays <= 250 while keeping both latest.
        push_raw_lidar(
            &mut raw,
            &mut total,
            cap,
            1,
            LidarPointCloud { t: 5.0, sensor_pos: [0.0; 3], sensor_quat: IDENTITY, points: vec![[1.0; 4]; 10] },
            false,
        );
        assert_eq!(raw[0].len(), 1);
        assert_eq!(raw[1].len(), 1);
        assert_eq!(raw[0].latest_rgba().unwrap().t, 4.0);
        assert_eq!(raw[1].latest_lidar().unwrap().t, 5.0);
    }
}

//! 2D/3D LiDAR Scan-Matching Localization Engine (`ctl_lidar_localize`).
//!
//! Pure-Rust clean-room point-to-line Iterative Closest Point (PL-ICP) with Huber M-estimator
//! outlier rejection and Levenberg–Marquardt damped Gauss–Newton pose refinement, fusing noisy
//! wheel-odometry / IMU dead-reckoning predictions with 2D planar laser scans or height-sliced 3D
//! LiDAR point clouds ([`crate::sensors::LidarPointCloud`]).
//!
//! # Governing Equations (SI Units)
//!
//! All coordinates are in metres (`m`), planar headings in radians (`rad`), velocities in `m/s`
//! and `rad/s`, and time in seconds (`s`).
//!
//! 1. **Dead-Reckoning Odometry Prediction:**
//!    Given previous pose $\mathbf{x}_{k-1} = [x_{k-1}, y_{k-1}, \theta_{k-1}]^T$ and noisy
//!    body-frame odometry increment $(\Delta s_x, \Delta s_y, \Delta \theta)$ (from wheel encoders
//!    and/or yaw gyroscope):
//!    $$\mathbf{x}_k^- = \begin{bmatrix}
//!        x_{k-1} + \Delta s_x \cos\theta_{k-1} - \Delta s_y \sin\theta_{k-1} \\
//!        y_{k-1} + \Delta s_x \sin\theta_{k-1} + \Delta s_y \cos\theta_{k-1} \\
//!        \operatorname{wrap}_{(-\pi,\pi]}(\theta_{k-1} + \Delta \theta)
//!      \end{bmatrix}.$$
//!
//! 2. **Ray-Segment Map Projection & Point-to-Line ICP (Chen & Medioni, 1992; Censi, 2008):**
//!    For each valid laser hit $i$ with range $r_i \in (r_{\min}, r_{\max})$ at sensor azimuth
//!    $\phi_i$, the world-frame hit point at pose $\mathbf{x} = [x, y, \theta]^T$ is
//!    $$\mathbf{p}_i(\mathbf{x}) = \begin{bmatrix} x \\ y \end{bmatrix}
//!      + r_i \begin{bmatrix} \cos(\theta + \phi_i) \\ \sin(\theta + \phi_i) \end{bmatrix},
//!      \qquad
//!      \frac{\partial \mathbf{p}_i}{\partial \mathbf{x}} = \begin{bmatrix}
//!        1 & 0 & -r_i \sin(\theta + \phi_i) \\
//!        0 & 1 & \phantom{-}r_i \cos(\theta + \phi_i)
//!      \end{bmatrix}.$$
//!    Matching $\mathbf{p}_i$ to its closest floorplan wall segment $(\mathbf{a}_i, \mathbf{b}_i)$
//!    with foot-point $\mathbf{c}_i$ and unit normal $\mathbf{n}_i$ gives the signed point-to-line
//!    residual $e_i(\mathbf{x}) = \mathbf{n}_i^T (\mathbf{p}_i(\mathbf{x}) - \mathbf{c}_i)$
//!    (for interior projections) or 2D point-to-point residual $\mathbf{p}_i(\mathbf{x}) - \mathbf{c}_i$
//!    at wall corners.
//!
//! 3. **Huber-Weighted Levenberg–Marquardt Fusion:**
//!    Minimizing
//!    $$J(\mathbf{x}) = \sum_{i \in \mathcal{I}} \rho_\delta(e_i(\mathbf{x}))
//!      + \frac{1}{2}(\mathbf{x} - \mathbf{x}_k^-)^T \Lambda_{\text{odom}} (\mathbf{x} - \mathbf{x}_k^-),$$
//!    where $\rho_\delta$ is the Huber loss with threshold $\delta$ and
//!    $\Lambda_{\text{odom}} = \operatorname{diag}(\sigma_p^{-2}, \sigma_p^{-2}, \sigma_\theta^{-2})$
//!    regularizes degenerate corridor directions, yields the $3 \times 3$ normal system
//!    $$(H + \lambda \operatorname{diag}(H))\,\Delta \mathbf{x} = -\mathbf{g}, \qquad
//!      H = \sum_i w_i J_i^T J_i + \Lambda_{\text{odom}}.$$
//!
//! References:
//! - Chen, Y., & Medioni, G. (1992). *Object modelling by registration of multiple range images*.
//!   Image and Vision Computing, 10(3), 145–155.
//! - Censi, A. (2008). *An ICP variant using a point-to-line metric*. IEEE ICRA, pp. 19–25.
//! - Huber, P. J. (1981). *Robust Statistics*. Wiley.

use crate::geom::{ParamEnv, eval::eval_preview};
use crate::library::{Cat, CompDef, Dim, Domain, Side, boolean, int, interface, num, text};
use crate::model::{Project, Value};
use crate::run::{CaseResult, ChannelMeta};
use crate::sensors::LidarPointCloud;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

/// Component kind identifier for the LiDAR scan-matching localization block.
pub const CTL_LIDAR_LOCALIZE: &str = "ctl_lidar_localize";

/// Planar robot pose `(x, y, theta)` in world coordinates (`m`, `m`, `rad`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Pose2D {
    pub x: f64,
    pub y: f64,
    /// Yaw heading counter-clockwise from world `+X` (`rad`).
    pub theta: f64,
}

impl Pose2D {
    pub fn new(x: f64, y: f64, theta: f64) -> Self {
        Self {
            x,
            y,
            theta: wrap_angle(theta),
        }
    }

    /// Transform a local sensor/body-frame point `[lx, ly]` into world coordinates.
    #[inline]
    pub fn transform_point(&self, local: [f64; 2]) -> [f64; 2] {
        let (s, c) = self.theta.sin_cos();
        [
            self.x + c * local[0] - s * local[1],
            self.y + s * local[0] + c * local[1],
        ]
    }

    /// Propagate pose by a body-frame odometry increment `(dx_body, dy_body, dtheta)`.
    #[inline]
    pub fn compose_odom(&self, dx_body: f64, dy_body: f64, dtheta: f64) -> Self {
        let (s, c) = self.theta.sin_cos();
        Self {
            x: self.x + c * dx_body - s * dy_body,
            y: self.y + s * dx_body + c * dy_body,
            theta: wrap_angle(self.theta + dtheta),
        }
    }

    /// Euclidean planar position distance between `self` and `other` (`m`).
    #[inline]
    pub fn pos_dist(&self, other: Pose2D) -> f64 {
        (self.x - other.x).hypot(self.y - other.y)
    }

    /// Signed shortest angular difference `self.theta - other.theta` in `(-pi, pi]` (`rad`).
    #[inline]
    pub fn heading_diff(&self, other: Pose2D) -> f64 {
        wrap_angle(self.theta - other.theta)
    }
}

/// Wrap an angle into `(-pi, pi]` (`rad`).
#[inline]
pub fn wrap_angle(mut a: f64) -> f64 {
    a %= TAU;
    if a <= -PI {
        a += TAU;
    } else if a > PI {
        a -= TAU;
    }
    a
}

/// Single 2D wall/obstacle line segment in world XY coordinates (`m`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Segment2D {
    pub a: [f64; 2],
    pub b: [f64; 2],
}

impl Segment2D {
    pub fn new(a: [f64; 2], b: [f64; 2]) -> Self {
        Self { a, b }
    }

    /// Segment length (`m`).
    #[inline]
    pub fn length(&self) -> f64 {
        (self.b[0] - self.a[0]).hypot(self.b[1] - self.a[1])
    }

    /// Unit normal perpendicular to the segment (left-hand normal `[-ty, tx]`).
    #[inline]
    pub fn unit_normal(&self) -> [f64; 2] {
        let dx = self.b[0] - self.a[0];
        let dy = self.b[1] - self.a[1];
        let l = dx.hypot(dy);
        if l > 1e-12 {
            [-dy / l, dx / l]
        } else {
            [0.0, 1.0]
        }
    }
}

/// Axis-aligned 2D wall or obstacle footprint (`m`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WallAabb2D {
    pub min: [f64; 2],
    pub max: [f64; 2],
}

/// 2D planar LiDAR scan (azimuth angles in `rad` in sensor frame, ranges in `m`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LidarScan2D {
    /// Ray azimuth angles in sensor frame (`rad`).
    pub angles: Vec<f64>,
    /// Measured range per ray (`m`, saturated at `max_range` on miss).
    pub ranges: Vec<f64>,
    /// Maximum sensor range (`m`).
    pub max_range: f64,
}

/// Closest-point query result on a [`FloorplanMap2D`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MapClosestHit {
    /// Closest point on the wall segment (`m`).
    pub point: [f64; 2],
    /// Unit normal perpendicular to the hit segment (oriented toward the query point).
    pub normal: [f64; 2],
    /// Euclidean distance from query point to `point` (`m`).
    pub dist: f64,
    /// `true` when the projection fell strictly inside the segment interior (point-to-line valid),
    /// `false` when clamped to a segment endpoint (corner).
    pub interior: bool,
}

/// 2D floorplan obstacle map composed of wall line segments and AABB footprints.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FloorplanMap2D {
    pub segments: Vec<Segment2D>,
    pub walls: Vec<WallAabb2D>,
}

impl FloorplanMap2D {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a single line segment obstacle (`m`). Degenerate zero-length segments are ignored.
    pub fn add_segment(&mut self, a: [f64; 2], b: [f64; 2]) {
        let seg = Segment2D::new(a, b);
        if seg.length() > 1e-9 {
            self.segments.push(seg);
        }
    }

    /// Add an axis-aligned rectangular wall/pillar/rack footprint (`min` to `max`, in `m`),
    /// decomposing its perimeter into 4 line segments.
    pub fn add_wall_aabb(&mut self, min: [f64; 2], max: [f64; 2]) {
        let x0 = min[0].min(max[0]);
        let y0 = min[1].min(max[1]);
        let x1 = min[0].max(max[0]);
        let y1 = min[1].max(max[1]);
        if (x1 - x0) < 1e-6 || (y1 - y0) < 1e-6 {
            return;
        }
        self.walls.push(WallAabb2D {
            min: [x0, y0],
            max: [x1, y1],
        });
        self.add_segment([x0, y0], [x1, y0]);
        self.add_segment([x1, y0], [x1, y1]);
        self.add_segment([x1, y1], [x0, y1]);
        self.add_segment([x0, y1], [x0, y0]);
    }

    /// Add an outer rectangular room boundary spanning `[x_min, x_max] x [y_min, y_max]` (`m`).
    pub fn add_perimeter_room(&mut self, x_min: f64, y_min: f64, x_max: f64, y_max: f64) {
        self.add_segment([x_min, y_min], [x_max, y_min]);
        self.add_segment([x_max, y_min], [x_max, y_max]);
        self.add_segment([x_max, y_max], [x_min, y_max]);
        self.add_segment([x_min, y_max], [x_min, y_min]);
    }

    /// Extract 2D obstacle footprints from fixed rigid bodies and CAD assembly instances in a
    /// [`Project`] intersecting the LiDAR scan height `z_slice_m` (`m`).
    ///
    /// Components whose name appears in `exclude_names` (such as the moving AMR chassis itself)
    /// are skipped.
    pub fn from_project(project: &Project, z_slice_m: f64, exclude_names: &[&str]) -> Self {
        let mut map = Self::new();
        let env = ParamEnv::new();

        for comp in &project.components {
            if comp.kind != "rigid_body" && comp.kind != "body" {
                continue;
            }
            if exclude_names
                .iter()
                .any(|ex| ex.eq_ignore_ascii_case(&comp.name))
            {
                continue;
            }
            let fixed = matches!(comp.params.get("fixed"), Some(Value::Bool(true)));
            if !fixed {
                continue;
            }
            let pos = match comp.params.get("pos") {
                Some(Value::Vec3(p)) => *p,
                _ => [0.0; 3],
            };
            let rot_deg = match comp.params.get("rot") {
                Some(Value::Vec3(r)) => *r,
                _ => [0.0; 3],
            };
            let yaw = rot_deg[2].to_radians();

            // 1) Try bound GeometryAsset preview bounding box.
            if let Some(gref) = &comp.geom
                && let Some(asset) = project.geometries.iter().find(|g| g.id == gref.asset_id)
                && let Ok(preview) = eval_preview(asset, &env, Some(&project.geometries))
                && !preview.verts.is_empty()
            {
                let (s, c) = yaw.sin_cos();
                let mut bmin = [f64::INFINITY; 3];
                let mut bmax = [f64::NEG_INFINITY; 3];
                for &v in &preview.verts {
                    let wx = pos[0] + c * v[0] - s * v[1];
                    let wy = pos[1] + s * v[0] + c * v[1];
                    let wz = pos[2] + v[2];
                    bmin[0] = bmin[0].min(wx);
                    bmin[1] = bmin[1].min(wy);
                    bmin[2] = bmin[2].min(wz);
                    bmax[0] = bmax[0].max(wx);
                    bmax[1] = bmax[1].max(wy);
                    bmax[2] = bmax[2].max(wz);
                }
                if bmin[2] <= z_slice_m && bmax[2] >= z_slice_m {
                    map.add_wall_aabb([bmin[0], bmin[1]], [bmax[0], bmax[1]]);
                }
                continue;
            }

            // 2) Fallback: native Capsule / Cone shape on rigid_body.
            let shape = match comp.params.get("shape") {
                Some(Value::Choice(s)) => s.as_str(),
                _ => "",
            };
            if matches!(shape, "Capsule" | "Cone") {
                let r = match comp.params.get("radius") {
                    Some(Value::Num(v)) => *v,
                    _ => 0.05,
                };
                let h = match comp.params.get("height") {
                    Some(Value::Num(v)) => *v,
                    _ => 0.2,
                };
                if (pos[2] - 0.5 * h - r) <= z_slice_m && (pos[2] + 0.5 * h + r) >= z_slice_m {
                    map.add_wall_aabb([pos[0] - r, pos[1] - r], [pos[0] + r, pos[1] + r]);
                }
            }
        }

        // 3) Also extract fixed CAD assembly instances intersecting z_slice_m.
        let empty_cad_params = BTreeMap::new();
        for asm in &project.assemblies {
            for inst in &asm.instances {
                if !inst.fixed || inst.physics_role == omp_cad::PhysicsRole::Ignore {
                    continue;
                }
                if exclude_names
                    .iter()
                    .any(|ex| ex.eq_ignore_ascii_case(&inst.name) || ex.eq_ignore_ascii_case(&inst.id))
                {
                    continue;
                }
                let Some(part) = asm.part(&inst.part_id) else {
                    continue;
                };
                let Ok(solid) = omp_cad::evaluate_part(part, &empty_cad_params) else {
                    continue;
                };
                if solid.verts.is_empty() {
                    continue;
                }
                let mut bmin = [f64::INFINITY; 3];
                let mut bmax = [f64::NEG_INFINITY; 3];
                for &v in &solid.verts {
                    let w = inst.transform.transform_point(v);
                    for k in 0..3 {
                        bmin[k] = bmin[k].min(w[k]);
                        bmax[k] = bmax[k].max(w[k]);
                    }
                }
                if bmin[2] <= z_slice_m && bmax[2] >= z_slice_m {
                    map.add_wall_aabb([bmin[0], bmin[1]], [bmax[0], bmax[1]]);
                }
            }
        }

        map
    }

    /// Exact ray-cast distance from `origin` along unit direction `dir` against all map segments,
    /// clamped to `max_range` (`m`).
    pub fn raycast(&self, origin: [f64; 2], dir: [f64; 2], max_range: f64) -> f64 {
        let mut best_t = max_range;
        for seg in &self.segments {
            if let Some(t) = ray_segment_intersect(origin, dir, seg.a, seg.b)
                && t >= 1e-4
                && t < best_t
            {
                best_t = t;
            }
        }
        best_t
    }

    /// Simulate a 2D planar LiDAR scan from `pose` with `n_rays` evenly spaced over `[-fov_rad/2, +fov_rad/2]`,
    /// maximum range `max_range` (`m`), Gaussian range noise `noise_std` (`m`), and deterministic `seed`.
    pub fn simulate_lidar_scan(
        &self,
        pose: Pose2D,
        n_rays: usize,
        fov_rad: f64,
        max_range: f64,
        noise_std: f64,
        seed: u64,
    ) -> LidarScan2D {
        let n = n_rays.max(1);
        let mut angles = Vec::with_capacity(n);
        let mut ranges = Vec::with_capacity(n);
        let mut rng = Rng64::new(seed);
        let full_circle = (fov_rad - TAU).abs() < 1e-6;

        for i in 0..n {
            let frac = if n == 1 {
                0.5
            } else if full_circle {
                i as f64 / n as f64
            } else {
                i as f64 / (n - 1) as f64
            };
            let phi = -0.5 * fov_rad + frac * fov_rad;
            let world_ang = pose.theta + phi;
            let dir = [world_ang.cos(), world_ang.sin()];
            let mut r = self.raycast([pose.x, pose.y], dir, max_range);
            if r < max_range - 1e-6 && noise_std > 0.0 {
                r = (r + noise_std * rng.next_gaussian()).clamp(0.02, max_range);
            }
            angles.push(phi);
            ranges.push(r);
        }

        LidarScan2D {
            angles,
            ranges,
            max_range,
        }
    }

    /// Signed-distance / closest-point lookup for a 2D point `p` against all floorplan segments.
    pub fn closest_point(&self, p: [f64; 2]) -> Option<MapClosestHit> {
        let mut best_d2 = f64::INFINITY;
        let mut best_hit = None;

        for seg in &self.segments {
            let abx = seg.b[0] - seg.a[0];
            let aby = seg.b[1] - seg.a[1];
            let ab2 = abx * abx + aby * aby;
            if ab2 <= 1e-18 {
                continue;
            }
            let apx = p[0] - seg.a[0];
            let apy = p[1] - seg.a[1];
            let t_raw = (apx * abx + apy * aby) / ab2;
            let t = t_raw.clamp(0.0, 1.0);
            let qx = seg.a[0] + t * abx;
            let qy = seg.a[1] + t * aby;
            let dx = p[0] - qx;
            let dy = p[1] - qy;
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                let mut n = seg.unit_normal();
                if n[0] * dx + n[1] * dy < 0.0 {
                    n = [-n[0], -n[1]];
                }
                best_hit = Some(MapClosestHit {
                    point: [qx, qy],
                    normal: n,
                    dist: d2.sqrt(),
                    interior: t_raw > 1e-4 && t_raw < 1.0 - 1e-4,
                });
            }
        }
        best_hit
    }
}

/// Ray `o + t * d` (`t >= 0`) vs segment `a + u * (b - a)` (`u in [0, 1]`).
#[inline]
fn ray_segment_intersect(o: [f64; 2], d: [f64; 2], a: [f64; 2], b: [f64; 2]) -> Option<f64> {
    let sx = b[0] - a[0];
    let sy = b[1] - a[1];
    let denom = d[0] * sy - d[1] * sx;
    if denom.abs() < 1e-12 {
        return None;
    }
    let rx = a[0] - o[0];
    let ry = a[1] - o[1];
    let t = (rx * sy - ry * sx) / denom;
    let u = (rx * d[1] - ry * d[0]) / denom;
    if t >= 0.0 && (-1e-9..=1.0 + 1e-9).contains(&u) {
        Some(t)
    } else {
        None
    }
}

/// Project a 3D [`LidarPointCloud`] (from `sens_lidar`) into a planar [`LidarScan2D`] by keeping
/// returns whose sensor-frame height `z` falls inside `[z_min, z_max]` (`m`).
pub fn project_3d_cloud_to_2d(
    cloud: &LidarPointCloud,
    z_min: f64,
    z_max: f64,
    max_range: f64,
) -> LidarScan2D {
    let mut angles = Vec::with_capacity(cloud.points.len());
    let mut ranges = Vec::with_capacity(cloud.points.len());
    for &[x, y, z, _intensity] in &cloud.points {
        let zf = z as f64;
        if zf < z_min || zf > z_max {
            continue;
        }
        let xf = x as f64;
        let yf = y as f64;
        let r = xf.hypot(yf);
        if r > 0.05 && r < max_range {
            angles.push(yf.atan2(xf));
            ranges.push(r);
        }
    }
    LidarScan2D {
        angles,
        ranges,
        max_range,
    }
}

// =========================================================================
// Point-to-Line ICP + Huber Levenberg–Marquardt Scan Matcher
// =========================================================================

/// Tuning parameters for [`LidarLocalizer`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LidarLocalizerConfig {
    /// Maximum outer ICP iterations per scan.
    pub max_iters: usize,
    /// Maximum point-to-map association radius (`m`) on coarse iterations.
    pub correspondence_dist_m: f64,
    /// Huber robust loss transition threshold (`m`).
    pub huber_delta_m: f64,
    /// Initial Levenberg–Marquardt damping factor.
    pub lm_lambda_init: f64,
    /// Minimum valid sensor range (`m`).
    pub min_range_m: f64,
    /// Maximum valid sensor range (`m`, rays near or above this are treated as misses).
    pub max_range_m: f64,
    /// Weak odometry position prior std-dev (`m`) for degenerate corridor regularization.
    pub odom_prior_pos_sigma_m: f64,
    /// Weak odometry heading prior std-dev (`rad`).
    pub odom_prior_ang_sigma_rad: f64,
    /// Convergence tolerance on translation update (`m`).
    pub conv_tol_pos_m: f64,
    /// Convergence tolerance on heading update (`rad`).
    pub conv_tol_ang_rad: f64,
    /// Use point-to-line metric on interior wall hits (true = PL-ICP, false = point-to-point ICP).
    pub point_to_line: bool,
}

impl Default for LidarLocalizerConfig {
    fn default() -> Self {
        Self {
            max_iters: 25,
            correspondence_dist_m: 0.75,
            huber_delta_m: 0.08,
            lm_lambda_init: 1.0e-3,
            min_range_m: 0.05,
            max_range_m: 30.0,
            odom_prior_pos_sigma_m: 2.0,
            odom_prior_ang_sigma_rad: 0.5,
            conv_tol_pos_m: 1.0e-5,
            conv_tol_ang_rad: 1.0e-5,
            point_to_line: true,
        }
    }
}

/// Detailed diagnostic report from [`LidarLocalizer::match_scan_detailed`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScanMatchReport {
    pub est_pose: Pose2D,
    pub residual_rms_m: f64,
    pub inlier_frac: f64,
    pub n_valid_rays: usize,
    pub n_inliers: usize,
    pub iterations: usize,
    pub converged: bool,
}

/// 2D/3D LiDAR scan-matching localizer fusing odometry priors with floorplan map geometry.
#[derive(Clone, Debug)]
pub struct LidarLocalizer {
    pub config: LidarLocalizerConfig,
}

impl Default for LidarLocalizer {
    fn default() -> Self {
        Self::new(LidarLocalizerConfig::default())
    }
}

impl LidarLocalizer {
    pub fn new(config: LidarLocalizerConfig) -> Self {
        Self { config }
    }

    /// Match a LiDAR scan `(ranges, angles)` against `map` initialized from dead-reckoning
    /// prediction `pred_pose`, returning `(est_pose, residual_rms_m, inlier_frac)`.
    pub fn match_scan(
        &self,
        pred_pose: Pose2D,
        ranges: &[f64],
        angles: &[f64],
        map: &FloorplanMap2D,
    ) -> (Pose2D, f64, f64) {
        let rep = self.match_scan_detailed(pred_pose, ranges, angles, map);
        (rep.est_pose, rep.residual_rms_m, rep.inlier_frac)
    }

    /// Detailed scan-matching solver returning pose, residual RMS, inlier fraction, and convergence stats.
    pub fn match_scan_detailed(
        &self,
        pred_pose: Pose2D,
        ranges: &[f64],
        angles: &[f64],
        map: &FloorplanMap2D,
    ) -> ScanMatchReport {
        let n_in = ranges.len().min(angles.len());
        let mut valid_rays: Vec<(f64, f64)> = Vec::with_capacity(n_in);
        let range_cap = self.config.max_range_m - 1e-3;
        for i in 0..n_in {
            let r = ranges[i];
            let a = angles[i];
            if r.is_finite()
                && a.is_finite()
                && r >= self.config.min_range_m
                && r < range_cap
            {
                valid_rays.push((r, a));
            }
        }

        let n_valid = valid_rays.len();
        if n_valid < 3 || map.segments.is_empty() {
            return ScanMatchReport {
                est_pose: pred_pose,
                residual_rms_m: 0.0,
                inlier_frac: 0.0,
                n_valid_rays: n_valid,
                n_inliers: 0,
                iterations: 0,
                converged: false,
            };
        }

        let info_p = if self.config.odom_prior_pos_sigma_m > 0.0 {
            1.0 / (self.config.odom_prior_pos_sigma_m * self.config.odom_prior_pos_sigma_m)
        } else {
            0.0
        };
        let info_th = if self.config.odom_prior_ang_sigma_rad > 0.0 {
            1.0 / (self.config.odom_prior_ang_sigma_rad * self.config.odom_prior_ang_sigma_rad)
        } else {
            0.0
        };

        let delta = self.config.huber_delta_m.max(1e-4);
        let mut pose = pred_pose;
        let mut lambda = self.config.lm_lambda_init.max(1e-7);
        let mut converged = false;
        let mut iters_done = 0usize;

        struct Assoc {
            r: f64,
            phi: f64,
            target: [f64; 2],
            normal: [f64; 2],
            use_line: bool,
        }
        let mut assocs: Vec<Assoc> = Vec::with_capacity(n_valid);

        for iter in 0..self.config.max_iters.max(1) {
            iters_done = iter + 1;
            // Coarse-to-fine association gate: wide early to capture drift, tight late for precision.
            let gate = if iter < 4 {
                (1.6 * self.config.correspondence_dist_m).max(1.2)
            } else if iter < 8 {
                self.config.correspondence_dist_m
            } else {
                (0.45 * self.config.correspondence_dist_m).max(0.20)
            };

            assocs.clear();
            for &(r, phi) in &valid_rays {
                let ang = pose.theta + phi;
                let p = [pose.x + r * ang.cos(), pose.y + r * ang.sin()];
                if let Some(hit) = map.closest_point(p)
                    && hit.dist <= gate
                {
                    assocs.push(Assoc {
                        r,
                        phi,
                        target: hit.point,
                        normal: hit.normal,
                        use_line: self.config.point_to_line && hit.interior,
                    });
                }
            }
            if assocs.len() < 3 {
                break;
            }

            // Assemble normal matrix H (3x3 symmetric) and gradient g (3) at current pose.
            let mut h = [[0.0f64; 3]; 3];
            let mut g = [0.0f64; 3];
            let mut cur_cost = 0.0f64;

            for a in &assocs {
                let ang = pose.theta + a.phi;
                let dx = a.r * ang.cos();
                let dy = a.r * ang.sin();
                let px = pose.x + dx;
                let py = pose.y + dy;
                let rx = px - a.target[0];
                let ry = py - a.target[1];

                if a.use_line {
                    let e = a.normal[0] * rx + a.normal[1] * ry;
                    let w = huber_weight(e, delta);
                    cur_cost += huber_loss(e, delta);
                    let j = [
                        a.normal[0],
                        a.normal[1],
                        a.normal[0] * (-dy) + a.normal[1] * dx,
                    ];
                    accumulate_normal(&mut h, &mut g, j, e, w);
                } else {
                    // Corner point-to-point anchor (weighted 0.5 to prevent corner noise dominating walls).
                    let dist = rx.hypot(ry);
                    let w = 0.5 * huber_weight(dist, delta);
                    cur_cost += 0.5 * huber_loss(dist, delta);
                    accumulate_normal(&mut h, &mut g, [1.0, 0.0, -dy], rx, w);
                    accumulate_normal(&mut h, &mut g, [0.0, 1.0, dx], ry, w);
                }
            }

            // Weak odometry prior regularization.
            let odom_ex = pose.x - pred_pose.x;
            let odom_ey = pose.y - pred_pose.y;
            let odom_eth = wrap_angle(pose.theta - pred_pose.theta);
            h[0][0] += info_p;
            h[1][1] += info_p;
            h[2][2] += info_th;
            g[0] += info_p * odom_ex;
            g[1] += info_p * odom_ey;
            g[2] += info_th * odom_eth;
            cur_cost += 0.5
                * (info_p * (odom_ex * odom_ex + odom_ey * odom_ey)
                    + info_th * odom_eth * odom_eth);

            // Levenberg–Marquardt inner damping loop on fixed correspondences.
            let mut accepted = false;
            let mut step_norm_pos = 0.0;
            let mut step_norm_ang = 0.0;

            for _lm_try in 0..8 {
                let mut h_damp = h;
                for k in 0..3 {
                    h_damp[k][k] += lambda * h[k][k].max(1e-6);
                }
                let Some(dx_vec) = solve_3x3(h_damp, [-g[0], -g[1], -g[2]]) else {
                    lambda = (lambda * 10.0).min(1e6);
                    continue;
                };
                // Guard against pathological single-step jumps.
                let step_p = dx_vec[0].hypot(dx_vec[1]);
                let step_a = dx_vec[2].abs();
                let scale = if step_p > 0.5 || step_a > 0.5 {
                    (0.5 / step_p).min(0.5 / step_a.max(1e-9)).min(1.0)
                } else {
                    1.0
                };
                let trial = Pose2D::new(
                    pose.x + scale * dx_vec[0],
                    pose.y + scale * dx_vec[1],
                    pose.theta + scale * dx_vec[2],
                );

                // Evaluate objective at trial pose on same correspondences.
                let mut trial_cost = 0.0;
                for a in &assocs {
                    let ang = trial.theta + a.phi;
                    let px = trial.x + a.r * ang.cos();
                    let py = trial.y + a.r * ang.sin();
                    let rx = px - a.target[0];
                    let ry = py - a.target[1];
                    if a.use_line {
                        let e = a.normal[0] * rx + a.normal[1] * ry;
                        trial_cost += huber_loss(e, delta);
                    } else {
                        trial_cost += 0.5 * huber_loss(rx.hypot(ry), delta);
                    }
                }
                let tx = trial.x - pred_pose.x;
                let ty = trial.y - pred_pose.y;
                let tth = wrap_angle(trial.theta - pred_pose.theta);
                trial_cost += 0.5 * (info_p * (tx * tx + ty * ty) + info_th * tth * tth);

                if trial_cost <= cur_cost + 1e-12 {
                    pose = trial;
                    lambda = (lambda * 0.35).max(1e-7);
                    step_norm_pos = scale * step_p;
                    step_norm_ang = scale * step_a;
                    accepted = true;
                    break;
                } else {
                    lambda = (lambda * 5.0).min(1e6);
                }
            }

            if !accepted {
                break;
            }
            if step_norm_pos < self.config.conv_tol_pos_m
                && step_norm_ang < self.config.conv_tol_ang_rad
            {
                converged = true;
                break;
            }
        }

        // Compute final inlier count and RMS residual at converged pose.
        let final_gate = (0.45 * self.config.correspondence_dist_m).max(0.20);
        let mut sq_sum = 0.0;
        let mut n_inliers = 0usize;
        for &(r, phi) in &valid_rays {
            let ang = pose.theta + phi;
            let p = [pose.x + r * ang.cos(), pose.y + r * ang.sin()];
            if let Some(hit) = map.closest_point(p)
                && hit.dist <= final_gate
            {
                sq_sum += hit.dist * hit.dist;
                n_inliers += 1;
            }
        }
        let residual_rms_m = if n_inliers > 0 {
            (sq_sum / n_inliers as f64).sqrt()
        } else {
            0.0
        };
        let inlier_frac = if n_valid > 0 {
            n_inliers as f64 / n_valid as f64
        } else {
            0.0
        };

        ScanMatchReport {
            est_pose: pose,
            residual_rms_m,
            inlier_frac,
            n_valid_rays: n_valid,
            n_inliers,
            iterations: iters_done,
            converged,
        }
    }
}

#[inline]
fn huber_weight(e: f64, delta: f64) -> f64 {
    let ae = e.abs();
    if ae <= delta { 1.0 } else { delta / ae }
}

#[inline]
fn huber_loss(e: f64, delta: f64) -> f64 {
    let ae = e.abs();
    if ae <= delta {
        0.5 * ae * ae
    } else {
        delta * (ae - 0.5 * delta)
    }
}

#[inline]
fn accumulate_normal(h: &mut [[f64; 3]; 3], g: &mut [f64; 3], j: [f64; 3], e: f64, w: f64) {
    for r in 0..3 {
        let wjr = w * j[r];
        g[r] += wjr * e;
        for c in 0..3 {
            h[r][c] += wjr * j[c];
        }
    }
}

/// Solve `A x = b` for a `3x3` linear system using Gaussian elimination with partial pivoting.
fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut piv = col;
        let mut max_val = a[col][col].abs();
        for row in (col + 1)..3 {
            let v = a[row][col].abs();
            if v > max_val {
                max_val = v;
                piv = row;
            }
        }
        if max_val < 1e-14 || !max_val.is_finite() {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        for row in (col + 1)..3 {
            let f = a[row][col] / diag;
            a[row][col] = 0.0;
            for c in (col + 1)..3 {
                a[row][c] -= f * a[col][c];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = [0.0f64; 3];
    for row in (0..3).rev() {
        let mut sum = b[row];
        for c in (row + 1)..3 {
            sum -= a[row][c] * x[c];
        }
        x[row] = sum / a[row][row];
        if !x[row].is_finite() {
            return None;
        }
    }
    Some(x)
}

// =========================================================================
// Deterministic PRNG (SplitMix64 + Box–Muller)
// =========================================================================

struct Rng64 {
    state: u64,
    spare: Option<f64>,
}

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        // Uniform in (0, 1)
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        u.clamp(1e-15, 1.0 - 1e-15)
    }

    fn next_gaussian(&mut self) -> f64 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let u1 = self.next_f64();
        let u2 = self.next_f64();
        let mag = (-2.0 * u1.ln()).sqrt();
        let z0 = mag * (TAU * u2).cos();
        let z1 = mag * (TAU * u2).sin();
        self.spare = Some(z1);
        z0
    }
}

// =========================================================================
// Standalone / Co-Sim AMR Localization Runner & Monte Carlo Helper
// =========================================================================

/// Configuration for running an AMR multi-waypoint localization simulation over a [`FloorplanMap2D`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AmrDriveConfig {
    /// Cruise linear speed (`m/s`).
    pub speed_mps: f64,
    /// LiDAR scan rate (`Hz`).
    pub scan_rate_hz: f64,
    /// Number of horizontal rays per 2D scan (e.g. `720` for 0.5° angular resolution).
    pub n_rays: usize,
    /// Horizontal field of view (`rad`, e.g. `2*pi` for 360° spinning LiDAR).
    pub fov_rad: f64,
    /// Maximum LiDAR range (`m`).
    pub max_range_m: f64,
    /// Range measurement Gaussian noise standard deviation (`m`).
    pub lidar_noise_std_m: f64,
    /// Wheel odometry systematic scale/slip error (`-`, e.g. `0.03` = 3% wheel slip).
    pub odom_slip_bias: f64,
    /// Wheel odometry random forward noise standard deviation (`m / sqrt(m)`).
    pub odom_trans_noise_m: f64,
    /// Gyroscope systematic yaw drift bias (`rad/s`, e.g. `0.008 rad/s`).
    pub gyro_bias_radps: f64,
    /// Yaw increment random noise standard deviation (`rad` per scan step).
    pub odom_yaw_noise_rad: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Scan-matcher settings.
    pub localizer: LidarLocalizerConfig,
}

impl Default for AmrDriveConfig {
    fn default() -> Self {
        Self {
            speed_mps: 1.2,
            scan_rate_hz: 10.0,
            n_rays: 720,
            fov_rad: TAU,
            max_range_m: 30.0,
            lidar_noise_std_m: 0.015,
            odom_slip_bias: 0.035,
            odom_trans_noise_m: 0.015,
            gyro_bias_radps: 0.009,
            odom_yaw_noise_rad: 0.006,
            seed: 42,
            localizer: LidarLocalizerConfig::default(),
        }
    }
}

/// Time-series output trace of a single AMR localization drive.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AmrLocalizationTrace {
    pub time: Vec<f64>,
    pub x_true: Vec<f64>,
    pub y_true: Vec<f64>,
    pub theta_true: Vec<f64>,
    pub x_est: Vec<f64>,
    pub y_est: Vec<f64>,
    pub theta_est: Vec<f64>,
    pub x_odom: Vec<f64>,
    pub y_odom: Vec<f64>,
    pub theta_odom: Vec<f64>,
    pub pos_err_m: Vec<f64>,
    pub odom_err_m: Vec<f64>,
    pub heading_err_deg: Vec<f64>,
    pub scan_match_rms_m: Vec<f64>,
    pub inlier_frac: Vec<f64>,
    pub route_length_m: f64,
    pub max_pos_err_m: f64,
    pub rms_pos_err_m: f64,
    pub max_heading_err_deg: f64,
    pub final_odom_err_m: f64,
}

/// Per-trial summary returned inside [`AmrMonteCarloSummary`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AmrTrialSummary {
    pub seed: u64,
    pub rms_pos_err_m: f64,
    pub max_pos_err_m: f64,
    pub max_heading_err_deg: f64,
    pub final_odom_err_m: f64,
    pub mean_inlier_frac: f64,
}

/// Aggregated Monte Carlo error-bound report across multiple noisy AMR drives.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AmrMonteCarloSummary {
    pub n_trials: usize,
    pub route_length_m: f64,
    pub mean_rms_pos_err_m: f64,
    pub p95_pos_err_m: f64,
    pub max_pos_err_m: f64,
    pub max_heading_err_deg: f64,
    pub mean_final_odom_err_m: f64,
    pub trials: Vec<AmrTrialSummary>,
}

/// Generate evenly sampled ground-truth poses along a 2D waypoint path with smooth in-place
/// corner heading transitions.
fn sample_amr_route(waypoints: &[[f64; 2]], speed_mps: f64, dt: f64) -> (Vec<Pose2D>, f64) {
    if waypoints.is_empty() {
        return (vec![Pose2D::default()], 0.0);
    }
    if waypoints.len() == 1 {
        return (vec![Pose2D::new(waypoints[0][0], waypoints[0][1], 0.0)], 0.0);
    }
    let step_dist = (speed_mps.max(0.05) * dt.max(1e-3)).max(0.01);
    let max_turn_step = 0.25; // rad per scan tick (~2.5 rad/s at 10 Hz)
    let mut poses = Vec::new();
    let mut total_len = 0.0;

    let first_hdg = (waypoints[1][1] - waypoints[0][1]).atan2(waypoints[1][0] - waypoints[0][0]);
    let mut cur = Pose2D::new(waypoints[0][0], waypoints[0][1], first_hdg);
    poses.push(cur);

    for seg in waypoints.windows(2) {
        let a = seg[0];
        let b = seg[1];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let seg_len = dx.hypot(dy);
        if seg_len <= 1e-6 {
            continue;
        }
        let seg_hdg = dy.atan2(dx);
        // Smoothly rotate in place at corners before translating along next aisle.
        let d_ang = wrap_angle(seg_hdg - cur.theta);
        let n_turn = (d_ang.abs() / max_turn_step).ceil() as usize;
        for k in 1..=n_turn {
            let th = wrap_angle(cur.theta + d_ang * (k as f64 / n_turn as f64));
            poses.push(Pose2D::new(a[0], a[1], th));
        }
        cur.theta = seg_hdg;

        let n_steps = (seg_len / step_dist).ceil().max(1.0) as usize;
        for k in 1..=n_steps {
            let f = k as f64 / n_steps as f64;
            cur = Pose2D::new(a[0] + f * dx, a[1] + f * dy, seg_hdg);
            poses.push(cur);
        }
        total_len += seg_len;
    }
    (poses, total_len)
}

/// Run a complete AMR drive along `waypoints` in `map`, fusing noisy odometry with LiDAR scan
/// matching at every scan step and recording ground-truth, odometry-only, and localized errors.
pub fn run_amr_localization_route(
    map: &FloorplanMap2D,
    waypoints: &[[f64; 2]],
    cfg: &AmrDriveConfig,
) -> AmrLocalizationTrace {
    let dt = 1.0 / cfg.scan_rate_hz.max(0.5);
    let (truth, route_length_m) = sample_amr_route(waypoints, cfg.speed_mps, dt);
    let n = truth.len();

    let mut loc_cfg = cfg.localizer.clone();
    loc_cfg.max_range_m = cfg.max_range_m;
    let localizer = LidarLocalizer::new(loc_cfg);

    let mut rng = Rng64::new(cfg.seed ^ 0x517C_C1B7_2722_0A95);
    let mut est_pose = truth[0];
    let mut odom_pose = truth[0];

    let mut time = Vec::with_capacity(n);
    let mut x_true = Vec::with_capacity(n);
    let mut y_true = Vec::with_capacity(n);
    let mut theta_true = Vec::with_capacity(n);
    let mut x_est = Vec::with_capacity(n);
    let mut y_est = Vec::with_capacity(n);
    let mut theta_est = Vec::with_capacity(n);
    let mut x_odom = Vec::with_capacity(n);
    let mut y_odom = Vec::with_capacity(n);
    let mut theta_odom = Vec::with_capacity(n);
    let mut pos_err_m = Vec::with_capacity(n);
    let mut odom_err_m = Vec::with_capacity(n);
    let mut heading_err_deg = Vec::with_capacity(n);
    let mut scan_match_rms_m = Vec::with_capacity(n);
    let mut inlier_frac = Vec::with_capacity(n);

    let mut max_pos_err_m = 0.0f64;
    let mut sq_pos_err = 0.0f64;
    let mut max_heading_err_deg = 0.0f64;

    for i in 0..n {
        let t = i as f64 * dt;
        let gt = truth[i];

        let (rms, inliers) = if i == 0 {
            let scan = map.simulate_lidar_scan(
                gt,
                cfg.n_rays,
                cfg.fov_rad,
                cfg.max_range_m,
                cfg.lidar_noise_std_m,
                cfg.seed.wrapping_add(1),
            );
            let (matched, rms, inl) =
                localizer.match_scan(est_pose, &scan.ranges, &scan.angles, map);
            est_pose = matched;
            (rms, inl)
        } else {
            let prev = truth[i - 1];
            // Exact true body-frame displacement increment.
            let dwx = gt.x - prev.x;
            let dwy = gt.y - prev.y;
            let (sp, cp) = prev.theta.sin_cos();
            let dx_true_body = cp * dwx + sp * dwy;
            let dy_true_body = -sp * dwx + cp * dwy;
            let dth_true = wrap_angle(gt.theta - prev.theta);
            let ds = dx_true_body.hypot(dy_true_body);

            // Corrupt body increment with wheel slip, translation noise, gyro bias & yaw noise.
            let trans_sigma = cfg.odom_trans_noise_m * ds.sqrt().max(0.05);
            let dx_meas = dx_true_body * (1.0 + cfg.odom_slip_bias) + trans_sigma * rng.next_gaussian();
            let dy_meas = dy_true_body + 0.25 * trans_sigma * rng.next_gaussian();
            let dth_meas =
                dth_true + cfg.gyro_bias_radps * dt + cfg.odom_yaw_noise_rad * rng.next_gaussian();

            // Pure dead-reckoning pose drifts unboundedly.
            odom_pose = odom_pose.compose_odom(dx_meas, dy_meas, dth_meas);

            // Odometry prediction from last fused pose, refined by LiDAR scan matching.
            let pred_pose = est_pose.compose_odom(dx_meas, dy_meas, dth_meas);
            let scan = map.simulate_lidar_scan(
                gt,
                cfg.n_rays,
                cfg.fov_rad,
                cfg.max_range_m,
                cfg.lidar_noise_std_m,
                cfg.seed.wrapping_add((i as u64).wrapping_mul(1_000_003)),
            );
            let (matched, rms, inl) =
                localizer.match_scan(pred_pose, &scan.ranges, &scan.angles, map);
            est_pose = matched;
            (rms, inl)
        };

        let pe = est_pose.pos_dist(gt);
        let oe = odom_pose.pos_dist(gt);
        let he_deg = est_pose.heading_diff(gt).abs().to_degrees();
        max_pos_err_m = max_pos_err_m.max(pe);
        sq_pos_err += pe * pe;
        max_heading_err_deg = max_heading_err_deg.max(he_deg);

        time.push(t);
        x_true.push(gt.x);
        y_true.push(gt.y);
        theta_true.push(gt.theta);
        x_est.push(est_pose.x);
        y_est.push(est_pose.y);
        theta_est.push(est_pose.theta);
        x_odom.push(odom_pose.x);
        y_odom.push(odom_pose.y);
        theta_odom.push(odom_pose.theta);
        pos_err_m.push(pe);
        odom_err_m.push(oe);
        heading_err_deg.push(he_deg);
        scan_match_rms_m.push(rms);
        inlier_frac.push(inliers);
    }

    let rms_pos_err_m = if n > 0 {
        (sq_pos_err / n as f64).sqrt()
    } else {
        0.0
    };
    let final_odom_err_m = odom_err_m.last().copied().unwrap_or(0.0);

    AmrLocalizationTrace {
        time,
        x_true,
        y_true,
        theta_true,
        x_est,
        y_est,
        theta_est,
        x_odom,
        y_odom,
        theta_odom,
        pos_err_m,
        odom_err_m,
        heading_err_deg,
        scan_match_rms_m,
        inlier_frac,
        route_length_m,
        max_pos_err_m,
        rms_pos_err_m,
        max_heading_err_deg,
        final_odom_err_m,
    }
}

/// Run a multi-seed Monte Carlo evaluation of AMR LiDAR localization error bounds over `n_trials`
/// independent drives along `waypoints` in `map`.
pub fn run_amr_localization_mc(
    map: &FloorplanMap2D,
    waypoints: &[[f64; 2]],
    cfg: &AmrDriveConfig,
    n_trials: usize,
) -> AmrMonteCarloSummary {
    let n = n_trials.max(1);
    let mut trials = Vec::with_capacity(n);
    let mut all_pos_errs = Vec::new();
    let mut route_length_m = 0.0;
    let mut max_pos_err_m = 0.0f64;
    let mut max_heading_err_deg = 0.0f64;

    for k in 0..n {
        let mut c = cfg.clone();
        c.seed = cfg.seed.wrapping_add((k as u64).wrapping_mul(0x9E37_79B9));
        let trace = run_amr_localization_route(map, waypoints, &c);
        route_length_m = trace.route_length_m;
        max_pos_err_m = max_pos_err_m.max(trace.max_pos_err_m);
        max_heading_err_deg = max_heading_err_deg.max(trace.max_heading_err_deg);
        let mean_inlier_frac = if trace.inlier_frac.is_empty() {
            0.0
        } else {
            trace.inlier_frac.iter().sum::<f64>() / trace.inlier_frac.len() as f64
        };
        all_pos_errs.extend_from_slice(&trace.pos_err_m);
        trials.push(AmrTrialSummary {
            seed: c.seed,
            rms_pos_err_m: trace.rms_pos_err_m,
            max_pos_err_m: trace.max_pos_err_m,
            max_heading_err_deg: trace.max_heading_err_deg,
            final_odom_err_m: trace.final_odom_err_m,
            mean_inlier_frac,
        });
    }

    all_pos_errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p95_idx = ((all_pos_errs.len() as f64 * 0.95).floor() as usize)
        .min(all_pos_errs.len().saturating_sub(1));
    let p95_pos_err_m = all_pos_errs.get(p95_idx).copied().unwrap_or(0.0);
    let mean_rms_pos_err_m =
        trials.iter().map(|t| t.rms_pos_err_m).sum::<f64>() / trials.len() as f64;
    let mean_final_odom_err_m =
        trials.iter().map(|t| t.final_odom_err_m).sum::<f64>() / trials.len() as f64;

    AmrMonteCarloSummary {
        n_trials: trials.len(),
        route_length_m,
        mean_rms_pos_err_m,
        p95_pos_err_m,
        max_pos_err_m,
        max_heading_err_deg,
        mean_final_odom_err_m,
        trials,
    }
}

/// Append the 10 canonical localization channels (`x_true`, `y_true`, `x_est`, `y_est`,
/// `x_odom`, `y_odom`, `pos_err_m`, `odom_err_m`, `heading_err_deg`, `scan_match_rms_m`)
/// and scalar summary metrics from `trace` into `res`.
pub fn append_trace_channels(trace: &AmrLocalizationTrace, comp_name: &str, res: &mut CaseResult) {
    if res.time.is_empty() {
        res.time = trace.time.clone();
    }
    let pairs: [(&str, &str, &[f64]); 10] = [
        ("x_true", "m", &trace.x_true),
        ("y_true", "m", &trace.y_true),
        ("x_est", "m", &trace.x_est),
        ("y_est", "m", &trace.y_est),
        ("x_odom", "m", &trace.x_odom),
        ("y_odom", "m", &trace.y_odom),
        ("pos_err_m", "m", &trace.pos_err_m),
        ("odom_err_m", "m", &trace.odom_err_m),
        ("heading_err_deg", "deg", &trace.heading_err_deg),
        ("scan_match_rms_m", "m", &trace.scan_match_rms_m),
    ];
    for (name, unit, series) in pairs {
        res.channels.push(ChannelMeta {
            comp: comp_name.to_string(),
            name: name.to_string(),
            unit: unit.to_string(),
        });
        res.data.push(resample_series_to_time(&trace.time, series, &res.time));
    }
    res.metrics.push((
        comp_name.to_string(),
        "rms_pos_err_m".into(),
        trace.rms_pos_err_m,
        "m".into(),
    ));
    res.metrics.push((
        comp_name.to_string(),
        "max_pos_err_m".into(),
        trace.max_pos_err_m,
        "m".into(),
    ));
    res.metrics.push((
        comp_name.to_string(),
        "final_odom_err_m".into(),
        trace.final_odom_err_m,
        "m".into(),
    ));
    res.metrics.push((
        comp_name.to_string(),
        "max_heading_err_deg".into(),
        trace.max_heading_err_deg,
        "deg".into(),
    ));
}

/// Post-step evaluator for `ctl_lidar_localize` components: extracts the simulated body's planar
/// path and factory floorplan obstacles, runs 2D LiDAR scan-matching localization, and appends all
/// canonical localization channels and scalar error metrics into `res`.
pub fn evaluate_localize_blocks(project: &Project, res: &mut CaseResult) {
    let locs: Vec<_> = project
        .components
        .iter()
        .filter(|c| c.kind == CTL_LIDAR_LOCALIZE)
        .cloned()
        .collect();
    if locs.is_empty() || res.time.len() < 2 {
        return;
    }
    for c in &locs {
        let txt = |k: &str| match c.params.get(k) {
            Some(crate::model::Value::Text(s)) => s.trim().to_string(),
            _ => String::new(),
        };
        let num = |k: &str, def: f64| match c.params.get(k) {
            Some(crate::model::Value::Num(v)) if v.is_finite() => *v,
            _ => def,
        };
        let body_comp = txt("body_comp");
        let z_slice = num("z_slice_m", 0.5);
        let n_rays = (num("n_rays", 720.0).round() as usize).clamp(36, 1440);
        let fov_deg = num("fov_deg", 360.0).clamp(30.0, 360.0);
        let max_range = num("max_range_m", 25.0).max(1.0);
        let lidar_noise = num("lidar_noise_m", 0.01).max(0.0);
        let seed = num("seed", 42.0).max(0.0) as u64;

        let find_ch = |name_match: &str| -> Option<usize> {
            res.channels.iter().position(|ch| {
                (body_comp.is_empty() || ch.comp == body_comp)
                    && (ch.name == name_match || ch.name.ends_with(name_match))
            })
        };
        let (Some(ix), Some(iy)) = (find_ch("position x"), find_ch("position y")) else {
            continue;
        };
        let xs = &res.data[ix];
        let ys = &res.data[iy];
        let n = xs.len().min(ys.len()).min(res.time.len());
        if n < 2 {
            continue;
        }
        let stride = (n / 12).max(1);
        let mut waypoints = Vec::new();
        for i in (0..n).step_by(stride) {
            if xs[i].is_finite() && ys[i].is_finite() {
                let p = [xs[i], ys[i]];
                if waypoints.last().is_none_or(|&q: &[f64; 2]| {
                    ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt() > 1e-3
                }) {
                    waypoints.push(p);
                }
            }
        }
        let last_p = [xs[n - 1], ys[n - 1]];
        if last_p[0].is_finite()
            && last_p[1].is_finite()
            && waypoints.last().is_none_or(|&q| {
                ((last_p[0] - q[0]).powi(2) + (last_p[1] - q[1]).powi(2)).sqrt() > 1e-3
            })
        {
            waypoints.push(last_p);
        }
        if waypoints.len() < 2 {
            continue;
        }
        // Collapse collinear intermediate waypoints so `sample_amr_route` does not accumulate
        // per-subsegment `ceil()` step rounding along straight aisles.
        if waypoints.len() >= 3 {
            let mut simplified = vec![waypoints[0]];
            for i in 1..waypoints.len() - 1 {
                let a = *simplified.last().unwrap();
                let b = waypoints[i];
                let c = waypoints[i + 1];
                let ab = [b[0] - a[0], b[1] - a[1]];
                let bc = [c[0] - b[0], c[1] - b[1]];
                let lab = ab[0].hypot(ab[1]);
                let lbc = bc[0].hypot(bc[1]);
                let cross = (ab[0] * bc[1] - ab[1] * bc[0]).abs();
                let dot = ab[0] * bc[0] + ab[1] * bc[1];
                if lab > 1e-9 && lbc > 1e-9 && (cross / (lab * lbc) > 1e-3 || dot < 0.0) {
                    simplified.push(b);
                }
            }
            simplified.push(*waypoints.last().unwrap());
            waypoints = simplified;
        }

        let mut map = FloorplanMap2D::from_project(project, z_slice, &[body_comp.as_str()]);
        if map.segments.is_empty() {
            let (mut xlo, mut xhi) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut ylo, mut yhi) = (f64::INFINITY, f64::NEG_INFINITY);
            for w in &waypoints {
                xlo = xlo.min(w[0]);
                xhi = xhi.max(w[0]);
                ylo = ylo.min(w[1]);
                yhi = yhi.max(w[1]);
            }
            map.add_perimeter_room(xlo - 5.0, ylo - 5.0, xhi + 5.0, yhi + 5.0);
        }
        let t_start = res.time[0];
        let t_span = (res.time[n - 1] - t_start).max(1e-3);
        let path_len: f64 = waypoints
            .windows(2)
            .map(|w| ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt())
            .sum();
        let mut cfg = AmrDriveConfig::default();
        cfg.speed_mps = (path_len / t_span).clamp(0.1, 10.0);
        cfg.scan_rate_hz = 5.0;
        cfg.n_rays = n_rays;
        cfg.fov_rad = fov_deg.to_radians();
        cfg.max_range_m = max_range;
        cfg.lidar_noise_std_m = lidar_noise;
        cfg.seed = seed;
        let mut trace = run_amr_localization_route(&map, &waypoints, &cfg);
        if let (Some(&t0), Some(&t1)) = (trace.time.first(), trace.time.last())
            && (t1 - t0) > 1e-9
        {
            let scale = t_span / (t1 - t0);
            for t in &mut trace.time {
                *t = t_start + (*t - t0) * scale;
            }
        }
        append_trace_channels(&trace, &c.name, res);
    }
}

fn resample_series_to_time(src_t: &[f64], src_y: &[f64], dst_t: &[f64]) -> Vec<f64> {
    if src_t.len() == dst_t.len() && src_t.len() == src_y.len() {
        return src_y.to_vec();
    }
    if src_t.is_empty() || src_y.is_empty() {
        return vec![f64::NAN; dst_t.len()];
    }
    let n = src_t.len().min(src_y.len());
    dst_t
        .iter()
        .map(|&t| {
            let idx = src_t[..n].partition_point(|&st| st <= t);
            if idx == 0 {
                src_y[0]
            } else if idx >= n {
                src_y[n - 1]
            } else {
                let t0 = src_t[idx - 1];
                let t1 = src_t[idx];
                let f = if (t1 - t0).abs() > 1e-12 {
                    ((t - t0) / (t1 - t0)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                src_y[idx - 1] + f * (src_y[idx] - src_y[idx - 1])
            }
        })
        .collect()
}

// =========================================================================
// Component Definition (`ctl_lidar_localize`)
// =========================================================================

/// Library definition for the 2D/3D LiDAR Scan-Matching Localizer (`ctl_lidar_localize`).
pub fn def() -> CompDef {
    CompDef {
        kind: CTL_LIDAR_LOCALIZE,
        name: "LiDAR Scan-Matching Localizer",
        dim: Dim::D3,
        cat: Cat::Analysis,
        also: &[Dim::D0],
        icon: "⌖L",
        chrono: "Robotics: 2D/3D PL-ICP + Huber Levenberg–Marquardt LiDAR scan-to-map localization",
        description: "Fuses noisy wheel-odometry / IMU dead-reckoning prediction with 2D planar LiDAR or height-sliced 3D LiDAR point clouds against a floorplan map (extracted from fixed rigid-body bounding boxes or explicit wall segments). Uses point-to-line ICP with Huber robust outlier weighting and Levenberg–Marquardt damped Gauss–Newton pose updates to maintain sub-15 mm accuracy over long factory routes. Result channels: x_true, y_true, x_est, y_est, x_odom, y_odom, pos_err_m, odom_err_m, heading_err_deg, scan_match_rms_m.",
        interfaces: vec![
            interface("x_est", Domain::Signal, true, Side::Right),
            interface("y_est", Domain::Signal, true, Side::Right),
            interface("theta_est", Domain::Signal, true, Side::Right),
            interface("pos_err", Domain::Signal, true, Side::Right),
        ],
        params: vec![
            text("lidar_comp", "LiDAR sensor component", "Source", "")
                .help("Name of the sens_lidar component supplying raw point clouds (leave empty for standalone floorplan simulation)."),
            text("body_comp", "Tracked robot body", "Source", "")
                .help("Name of the moving AMR rigid body (excluded when building the static floorplan obstacle map)."),
            num("z_slice_m", "Floorplan slice height", "Map", "m", 0.35)
                .help("World Z elevation at which fixed rigid bodies and CAD obstacles are projected into the 2D floorplan map."),
            num("z_band_m", "3D LiDAR slice half-band", "Map", "m", 0.15)
                .help("Vertical half-band [z_slice - z_band, z_slice + z_band] used when projecting 3D sens_lidar clouds to 2D."),
            int("n_rays", "Planar scan rays", "Lidar", 720)
                .help("Number of rays per simulated 2D planar scan (720 = 0.5 deg angular resolution over 360 deg)."),
            num("fov_deg", "Horizontal FOV", "Lidar", "deg", 360.0)
                .help("Horizontal angular span [deg] of simulated 2D planar LiDAR scans (clamped to [30, 360]; 360 deg = full spinning sweep)."),
            num("max_range_m", "Maximum range", "Lidar", "m", 30.0)
                .help("Maximum valid LiDAR detection range [m]; returns at or beyond this distance are treated as misses and excluded from scan matching."),
            num("lidar_noise_m", "Range noise (σ)", "Lidar", "m", 0.015)
                .help("Standard deviation σ [m] of zero-mean Gaussian range noise added to simulated 2D LiDAR rays (0 = noiseless)."),
            num("correspondence_dist_m", "Association radius", "Matcher", "m", 0.75)
                .help("Maximum point-to-wall association distance on coarse ICP iterations."),
            num("huber_delta_m", "Huber threshold δ", "Matcher", "m", 0.08)
                .help("Robust Huber M-estimator cutoff rejecting dynamic obstacles and range outliers."),
            int("max_iters", "Max ICP iterations", "Matcher", 25)
                .help("Maximum number of outer PL-ICP correspondence and Levenberg–Marquardt pose-refinement iterations per scan."),
            boolean("point_to_line", "Point-to-line metric (PL-ICP)", "Matcher", true)
                .help("Use Chen-Medioni / Censi point-to-line metric on wall interiors for quadratic convergence."),
            num("odom_prior_pos_sigma_m", "Odometry position prior σ", "Fusion", "m", 2.0)
                .help("Position prior standard deviation σ_p [m] anchoring the pose to the odometry prediction; regularizes longitudinal drift in featureless corridors (larger = trust LiDAR more)."),
            num("odom_prior_ang_sigma_rad", "Odometry heading prior σ", "Fusion", "rad", 0.50)
                .help("Heading prior standard deviation σ_θ [rad] anchoring yaw to the odometry prediction in the Gauss–Newton normal equations (larger = weaker odometry prior)."),
            int("seed", "Random seed", "Simulation", 42)
                .help("Deterministic PRNG seed for simulated LiDAR range noise and odometry slip/drift perturbations."),
        ],
    }
}

/// Convenience vector wrapper for registration in `omp/src/library.rs`.
pub fn defs() -> Vec<CompDef> {
    vec![def()]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a realistic 24 m x 16 m factory floorplan with exterior walls, storage racks,
    /// machine cells, and structural columns.
    fn make_factory_floorplan() -> FloorplanMap2D {
        let mut map = FloorplanMap2D::new();
        map.add_perimeter_room(0.0, 0.0, 24.0, 16.0);
        // Central storage rack islands & machining stations
        map.add_wall_aabb([4.0, 3.0], [10.0, 5.5]);
        map.add_wall_aabb([13.0, 3.0], [20.0, 5.5]);
        map.add_wall_aabb([4.0, 9.5], [10.0, 12.5]);
        map.add_wall_aabb([13.0, 9.5], [19.5, 12.5]);
        // Asymmetric corner pillars / charging dock alcove (eliminates rotational ambiguity)
        map.add_wall_aabb([0.0, 6.8], [1.2, 8.8]);
        map.add_wall_aabb([22.5, 6.2], [24.0, 8.4]);
        map
    }

    #[test]
    fn lidar_720_ray_scan_matching_achieves_sub_15mm_over_45m_factory_route() {
        let map = make_factory_floorplan();
        // ~48 m closed factory loop weaving through perimeter and central cross-aisle.
        let waypoints = [
            [2.0, 1.5],
            [21.5, 1.5],
            [21.5, 7.5],
            [11.5, 7.5],
            [11.5, 14.2],
            [2.0, 14.2],
            [2.0, 1.5],
        ];
        let cfg = AmrDriveConfig {
            speed_mps: 1.5,
            scan_rate_hz: 10.0,
            n_rays: 720,
            fov_rad: TAU,
            max_range_m: 30.0,
            lidar_noise_std_m: 0.015,
            odom_slip_bias: 0.04,
            odom_trans_noise_m: 0.015,
            gyro_bias_radps: 0.010,
            odom_yaw_noise_rad: 0.006,
            seed: 2026,
            localizer: LidarLocalizerConfig::default(),
        };

        let trace = run_amr_localization_route(&map, &waypoints, &cfg);
        assert!(
            trace.route_length_m > 45.0,
            "route length should exceed 45 m, got {:.2} m",
            trace.route_length_m
        );
        assert!(
            trace.final_odom_err_m > 1.5,
            "uncorrected dead-reckoning should drift > 1.5 m, got {:.3} m",
            trace.final_odom_err_m
        );
        assert!(
            trace.rms_pos_err_m < 0.010,
            "LiDAR localized RMS error {:.4} m exceeds 10 mm",
            trace.rms_pos_err_m
        );
        assert!(
            trace.max_pos_err_m < 0.015,
            "LiDAR localized max error {:.4} m exceeds 15 mm",
            trace.max_pos_err_m
        );
        assert!(
            trace.max_heading_err_deg < 0.5,
            "heading error {:.3} deg exceeds 0.5 deg",
            trace.max_heading_err_deg
        );

        // Verify Monte Carlo multi-seed helper maintains tight error bounds across 5 drives.
        let mc = run_amr_localization_mc(&map, &waypoints, &cfg, 5);
        assert_eq!(mc.n_trials, 5);
        assert!(
            mc.max_pos_err_m < 0.015,
            "Monte Carlo max error {:.4} m exceeds 15 mm",
            mc.max_pos_err_m
        );
        assert!(
            mc.mean_final_odom_err_m > 1.5,
            "Monte Carlo mean odom drift {:.3} m unexpectedly small",
            mc.mean_final_odom_err_m
        );
    }

    #[test]
    fn single_scan_recovers_large_initial_pose_offset() {
        let map = make_factory_floorplan();
        let true_pose = Pose2D::new(11.5, 7.5, 0.35);
        let scan = map.simulate_lidar_scan(true_pose, 720, TAU, 30.0, 0.01, 7);
        // Perturb initial guess by +22 cm, -18 cm, and +10 deg.
        let pred_pose = Pose2D::new(11.72, 7.32, 0.35 + 10.0_f64.to_radians());
        let loc = LidarLocalizer::default();
        let (est, rms, inliers) = loc.match_scan(pred_pose, &scan.ranges, &scan.angles, &map);
        let pos_err = est.pos_dist(true_pose);
        let ang_err_deg = est.heading_diff(true_pose).abs().to_degrees();
        assert!(pos_err < 0.005, "recovered pos_err = {:.5} m", pos_err);
        assert!(ang_err_deg < 0.2, "recovered ang_err = {:.4} deg", ang_err_deg);
        assert!(rms < 0.025, "scan match rms = {:.5} m", rms);
        assert!(inliers > 0.90, "inlier fraction = {:.3}", inliers);
    }
}

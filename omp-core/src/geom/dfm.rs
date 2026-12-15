//! Sub-millisecond Design-for-Manufacturing (DFM) and Design-for-Additive-Manufacturing (DfAM)
//! query engine operating directly on [`Implicit2D`], [`Implicit3D`], and multi-region stacks.
//!
//! # Continuous Signed Violations (Optimization-Ready)
//! Every geometric check returns a continuous signed constraint value `g(x)`:
//! - `g(x) <= 0.0`: feasible (`|g(x)|` is the safety margin),
//! - `g(x) > 0.0`: violated (`g(x)` measures violation magnitude).
//!
//! This continuity across the feasible/infeasible boundary is essential for constrained Bayesian
//! optimization and gradient-based topology optimization.
//!
//! # Governing Geometric Checks
//! - **Minimum wall / bridge thickness** ($t_{\min}$): opposing-normal inward ray marching from
//!   projected boundary points $\mathbf{x}_b \in \partial\Omega$ along $-\hat{\mathbf{n}}$ until
//!   exiting the solid ($\phi(\mathbf{x}_b - s\hat{\mathbf{n}}) \ge 0$) at an opposing face
//!   ($\hat{\mathbf{n}}_{\text{exit}} \cdot \hat{\mathbf{n}}_b < -0.5$); $g = t_{\min} - t_{\text{meas}}$.
//! - **Maximum member thickness** ($t_{\max}$): inscribed diameter from the minimum interior SDF
//!   value, $t_{\text{max,meas}} = 2 \max(0, -\min_{\mathbf{x}} \phi(\mathbf{x}))$;
//!   $g = t_{\text{max,meas}} - t_{\max}$.
//! - **Minimum fillet / corner radius** ($R_{\min}$): boundary curvature radius
//!   $R_{\text{meas}} = 1 / \max_{\mathbf{x}_b} |\kappa(\mathbf{x}_b)|$;
//!   $g = R_{\min} - R_{\text{meas}}$.
//! - **Pairwise region clearance** ($c_{\min}$):
//!   $c(A, B) = \min\bigl(\min_{\mathbf{x}\in A} \phi_B(\mathbf{x}),\, \min_{\mathbf{x}\in B} \phi_A(\mathbf{x})\bigr)$;
//!   $g = c_{\min} - c(A, B)$.
//! - **AM overhang angle** ($\beta_{\max}$ from vertical, equivalent to minimum self-supporting
//!   angle $\theta_{\text{over}} = 90^\circ - \beta_{\max}$ from horizontal along build axis
//!   $\hat{\mathbf{b}}$): constraint $\hat{\mathbf{n}} \cdot \hat{\mathbf{b}} \ge -\cos(\theta_{\text{over}})$;
//!   smooth violation $g = (-\hat{\mathbf{n}} \cdot \hat{\mathbf{b}}) - \cos(\theta_{\text{over}})$.
//! - **Casting / milling draft angle** ($\theta_{\text{draft}}$ along draw axis $\hat{\mathbf{d}}$):
//!   constraint $\hat{\mathbf{n}} \cdot \hat{\mathbf{d}} \ge \sin(\theta_{\text{draft}})$ (or
//!   $|\hat{\mathbf{n}} \cdot \hat{\mathbf{d}}| \ge \sin(\theta_{\text{draft}})$ for two-part molds);
//!   smooth violation $g = \sin(\theta_{\text{draft}}) - d_n$.
//! - **Topology checks**: 4-connected (2D) / 6-connected (3D) BFS detection of disconnected
//!   floating solid islands and enclosed trapped internal voids (powder / casting core traps).

use super::export_implicit::SdfGrid3D;
use super::implicit::{
    DomainRole, Implicit2D, Implicit3D, MultiRegionImplicit2D, MultiRegionImplicit3D,
};
use crate::fe::geom::{V2, V3};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::f64::consts::PI;

/// Category of a DFM / DfAM check violation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DfmViolationKind {
    MinWallThickness,
    MaxWallThickness,
    MinCurvatureRadius,
    MinClearance,
    OverhangAngle,
    DraftAngle,
    DisconnectedIsland,
    TrappedVoid,
    RadialBridgeThickness,
}

/// One DFM / DfAM violation record with continuous signed violation and worst-case location.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DfmViolation {
    pub kind: DfmViolationKind,
    /// Measured quantity (meters `[m]` for length checks, degrees `[deg]` for angles, count for topology).
    pub value: f64,
    /// Required specification limit in the same units as `value`.
    pub limit: f64,
    /// Continuous signed violation (`> 0.0` violated, `<= 0.0` feasible).
    pub signed_violation: f64,
    /// Spatial location of the worst violation (`[x, y, 0.0]` in 2D) [m].
    pub location: V3,
    pub message: String,
}

/// Optional radial outer-bridge sampling specification for rotating machine laminations (e.g. IPM rotors).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RadialBridgeSpec {
    /// Rotation axis center [m].
    pub center: V2,
    /// Outer rotor radius [m].
    pub r_outer: f64,
    /// Start angle [rad].
    pub theta_min: f64,
    /// End angle [rad].
    pub theta_max: f64,
    /// Number of angular rays sampled in `[theta_min, theta_max]`.
    pub n_angles: usize,
    /// Required minimum radial bridge thickness [m].
    pub min_bridge_m: f64,
    /// Maximum inward radial search depth [m].
    pub max_depth_m: f64,
}

fn default_build_dir() -> V3 {
    [0.0, 0.0, 1.0]
}

fn default_true() -> bool {
    true
}

fn default_grid_2d() -> [usize; 2] {
    [96, 96]
}

fn default_grid_3d() -> [usize; 3] {
    [32, 32, 32]
}

/// Manufacturing and DfAM constraints evaluated by [`evaluate_dfm_2d`] and [`evaluate_dfm_3d`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DfmSpec {
    /// Minimum wall / rib / bridge thickness [m].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_wall_m: Option<f64>,
    /// Maximum member thickness [m] (e.g. casting hot-spot / shrinkage limit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_wall_m: Option<f64>,
    /// Minimum corner / fillet radius of curvature [m].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_curvature_radius_m: Option<f64>,
    /// Minimum clearance between distinct solid/active regions [m].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_clearance_m: Option<f64>,
    /// Maximum allowed AM overhang angle from vertical in `[0, 90]` [deg]
    /// (`0°` = vertical wall only, `45°` = standard self-supporting LPBF limit, `90°` = flat ceiling).
    /// Equivalently enforces `n · build_dir >= -cos(90° - max_overhang_deg)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_overhang_deg: Option<f64>,
    /// Additive build direction (unitized internally; default `+Z`).
    #[serde(default = "default_build_dir")]
    pub build_dir: V3,
    /// Optional build-plate coordinate `p · build_dir <= baseplate_z` excluded from overhang checks [m].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseplate_z: Option<f64>,
    /// Minimum casting / milling draft angle `theta_draft` [deg] (`n · draw_dir >= sin(theta_draft)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_draft_deg: Option<f64>,
    /// Mold draw / tool approach direction (unitized internally; default `+Z`).
    #[serde(default = "default_build_dir")]
    pub draw_dir: V3,
    /// If `true`, checks two-part split-mold draft `|n · draw_dir| >= sin(theta_draft)`.
    #[serde(default)]
    pub draft_two_part_mold: bool,
    /// Detect disconnected floating solid islands via connected-component BFS.
    #[serde(default = "default_true")]
    pub check_islands: bool,
    /// Detect enclosed trapped internal voids (powder / casting core traps) via exterior BFS.
    #[serde(default = "default_true")]
    pub check_trapped_voids: bool,
    /// Optional 2D radial outer-bridge sampling check for electric machine rotors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radial_bridge: Option<RadialBridgeSpec>,
    /// 2D background sampling grid `[nx, ny]` (default `[96, 96]`).
    #[serde(default = "default_grid_2d")]
    pub grid_res_2d: [usize; 2],
    /// 3D background sampling grid `[nx, ny, nz]` (default `[32, 32, 32]`).
    #[serde(default = "default_grid_3d")]
    pub grid_res_3d: [usize; 3],
}

impl Default for DfmSpec {
    fn default() -> Self {
        Self {
            min_wall_m: None,
            max_wall_m: None,
            min_curvature_radius_m: None,
            min_clearance_m: None,
            max_overhang_deg: None,
            build_dir: default_build_dir(),
            baseplate_z: None,
            min_draft_deg: None,
            draw_dir: default_build_dir(),
            draft_two_part_mold: false,
            check_islands: true,
            check_trapped_voids: true,
            radial_bridge: None,
            grid_res_2d: default_grid_2d(),
            grid_res_3d: default_grid_3d(),
        }
    }
}

/// Complete DFM / DfAM diagnostic report with continuous signed violation metrics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DfmReport {
    /// `true` iff all active constraints are satisfied (`violations.is_empty()`).
    pub passed: bool,
    /// Worst continuous signed violation across enabled checks (`> 0` violated, `<= 0` feasible margin).
    pub max_violation: f64,
    /// Measured minimum wall / bridge thickness [m] (`f64::INFINITY` if no solid boundary found).
    pub min_wall_m: f64,
    /// Measured maximum member thickness `2 * max(0, -min(phi))` [m].
    pub max_wall_m: f64,
    /// Measured minimum boundary radius of curvature `1 / max|kappa|` [m].
    pub min_curvature_radius_m: f64,
    /// Measured minimum clearance between distinct regions [m] (`f64::INFINITY` for single region).
    pub min_clearance_m: f64,
    /// Worst measured AM overhang angle from vertical in `[0, 90]` [deg] (`0.0` in 2D).
    pub max_overhang_deg: f64,
    /// Worst (smallest) measured draft angle in `[-90, 90]` [deg] (`90.0` in 2D).
    pub min_draft_deg: f64,
    /// Count of disconnected floating solid islands.
    pub disconnected_islands: usize,
    /// Count of enclosed trapped internal void pockets.
    pub trapped_voids: usize,
    /// Detailed records for every violated constraint (`signed_violation > 0.0`).
    pub violations: Vec<DfmViolation>,
}

#[inline]
fn unit3(v: V3) -> V3 {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len < 1e-30 {
        [0.0, 0.0, 1.0]
    } else {
        [v[0] / len, v[1] / len, v[2] / len]
    }
}

#[inline]
fn dot3(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

// ============================================================================
// 2D DFM Evaluator
// ============================================================================

/// Evaluates DFM constraints for a single 2D implicit SDF over `bbox = [min, max]` [m].
pub fn evaluate_dfm_2d(sdf: &Implicit2D, bbox: [V2; 2], spec: &DfmSpec) -> DfmReport {
    evaluate_dfm_2d_with_mount(sdf, None, bbox, spec)
}

/// Evaluates DFM constraints for a 2D implicit SDF with an optional keep-in / mount region that
/// every solid component must touch to avoid being flagged as a floating island.
pub fn evaluate_dfm_2d_with_mount(
    sdf: &Implicit2D,
    mount: Option<&Implicit2D>,
    bbox: [V2; 2],
    spec: &DfmSpec,
) -> DfmReport {
    let nx = spec.grid_res_2d[0].max(8);
    let ny = spec.grid_res_2d[1].max(8);
    let sx = (bbox[1][0] - bbox[0][0]).abs().max(1e-9);
    let sy = (bbox[1][1] - bbox[0][1]).abs().max(1e-9);
    let dx = sx / (nx - 1) as f64;
    let dy = sy / (ny - 1) as f64;
    let h_min = dx.min(dy);
    let diag = (sx * sx + sy * sy).sqrt();

    // 1. Sample SDF on grid
    let total = nx * ny;
    let mut phi = vec![0.0f64; total];
    let mut min_phi = f64::INFINITY;
    let mut min_phi_loc: V2 = bbox[0];
    let mut any_solid = false;

    for i in 0..nx {
        let x = bbox[0][0] + i as f64 * dx;
        for j in 0..ny {
            let y = bbox[0][1] + j as f64 * dy;
            let v = sdf.eval([x, y]);
            phi[i * ny + j] = v;
            if v <= 0.0 {
                any_solid = true;
            }
            if v < min_phi {
                min_phi = v;
                min_phi_loc = [x, y];
            }
        }
    }

    let max_wall_m = 2.0 * (-min_phi).max(0.0);

    let need_wall = spec.min_wall_m.is_some();
    let need_curv = spec.min_curvature_radius_m.is_some();
    let need_boundary = need_wall || need_curv;

    let grad_eps = match spec.min_wall_m {
        Some(tw) if tw.is_finite() && tw > 0.0 => (0.02 * tw).min(0.1 * h_min).max(1e-7),
        _ => (0.1 * h_min).max(1e-7),
    };
    let curv_eps = match spec.min_curvature_radius_m {
        Some(r_min) if r_min.is_finite() && r_min > 0.0 => {
            (0.05 * r_min).clamp(1e-6, (0.15 * h_min).max(1e-6))
        }
        _ => (0.15 * h_min).max(1e-6),
    };

    // 2 & 3. Collect projected boundary points and evaluate wall thickness / curvature only when needed
    let mut min_wall_m = f64::INFINITY;
    let mut min_wall_loc: V2 = bbox[0];
    let mut max_abs_kappa = 0.0f64;
    let mut max_kappa_loc: V2 = bbox[0];

    if need_boundary {
        let mut bpts: Vec<V2> = Vec::with_capacity(nx + ny);
        for i in 0..nx {
            let x = bbox[0][0] + i as f64 * dx;
            for j in 0..ny {
                let y = bbox[0][1] + j as f64 * dy;
                let f0 = phi[i * ny + j];
                if i + 1 < nx {
                    let f1 = phi[(i + 1) * ny + j];
                    if (f0 <= 0.0) != (f1 <= 0.0) {
                        let denom = f0 - f1;
                        let t = if denom.abs() > 1e-30 {
                            (f0 / denom).clamp(0.0, 1.0)
                        } else {
                            0.5
                        };
                        let p0 = [x + t * dx, y];
                        bpts.push(sdf.project_to_iso(p0, 0.0, grad_eps, 2, 0.5 * dx));
                    }
                }
                if j + 1 < ny {
                    let f1 = phi[i * ny + (j + 1)];
                    if (f0 <= 0.0) != (f1 <= 0.0) {
                        let denom = f0 - f1;
                        let t = if denom.abs() > 1e-30 {
                            (f0 / denom).clamp(0.0, 1.0)
                        } else {
                            0.5
                        };
                        let p0 = [x, y + t * dy];
                        bpts.push(sdf.project_to_iso(p0, 0.0, grad_eps, 2, 0.5 * dy));
                    }
                }
            }
        }

        let base_step = match spec.min_wall_m {
            Some(tw) => (0.25 * tw).min(0.5 * h_min).max(1e-6),
            None => (0.5 * h_min).max(1e-6),
        };
        let s_start = (0.15 * base_step).max(1e-6);

        for &pb in &bpts {
            let nb = sdf.unit_normal(pb, grad_eps);
            if need_curv {
                let k_abs = sdf.curvature_2d(pb, curv_eps).abs();
                if k_abs.is_finite() && k_abs > max_abs_kappa {
                    max_abs_kappa = k_abs;
                    max_kappa_loc = pb;
                }
            }

            if need_wall {
                if sdf.eval(pb).abs() > 0.25 * base_step {
                    continue;
                }
                let max_s = diag.min(min_wall_m);
                if !(max_s > 0.0) {
                    continue;
                }
                let mut s = s_start.min(max_s);
                let mut f_cur = sdf.eval([pb[0] - s * nb[0], pb[1] - s * nb[1]]);
                if f_cur >= 0.0 {
                    // Verify the ray actually entered solid inside (0, s) before exiting (avoids corner grazing).
                    let mut entered_s = None;
                    let mut probe = 0.5 * s;
                    for _ in 0..4 {
                        if sdf.eval([pb[0] - probe * nb[0], pb[1] - probe * nb[1]]) < 0.0 {
                            entered_s = Some(probe);
                            break;
                        }
                        probe *= 0.5;
                    }
                    if let Some(mut lo) = entered_s {
                        let mut hi = s;
                        for _ in 0..5 {
                            let mid = 0.5 * (lo + hi);
                            if sdf.eval([pb[0] - mid * nb[0], pb[1] - mid * nb[1]]) < 0.0 {
                                lo = mid;
                            } else {
                                hi = mid;
                            }
                        }
                        let s_hit = 0.5 * (lo + hi);
                        let p_ex = [pb[0] - s_hit * nb[0], pb[1] - s_hit * nb[1]];
                        let n_ex = sdf.unit_normal(p_ex, grad_eps);
                        if n_ex[0] * nb[0] + n_ex[1] * nb[1] < -0.5 && s_hit < min_wall_m {
                            min_wall_m = s_hit;
                            min_wall_loc = pb;
                        }
                    }
                } else {
                    let mut iter = 0;
                    while s < max_s && iter < 128 {
                        iter += 1;
                        let ds = ((-f_cur) * 0.5).max(base_step);
                        let s_prev = s;
                        s = (s + ds).min(max_s);
                        f_cur = sdf.eval([pb[0] - s * nb[0], pb[1] - s * nb[1]]);
                        if f_cur >= 0.0 {
                            // Bisect in [s_prev, s]
                            let mut lo = s_prev;
                            let mut hi = s;
                            for _ in 0..6 {
                                let mid = 0.5 * (lo + hi);
                                let fm = sdf.eval([pb[0] - mid * nb[0], pb[1] - mid * nb[1]]);
                                if fm < 0.0 {
                                    lo = mid;
                                } else {
                                    hi = mid;
                                }
                            }
                            let s_hit = 0.5 * (lo + hi);
                            let p_mid = [
                                pb[0] - 0.5 * s_hit * nb[0],
                                pb[1] - 0.5 * s_hit * nb[1],
                            ];
                            let p_ex = [pb[0] - s_hit * nb[0], pb[1] - s_hit * nb[1]];
                            let n_ex = sdf.unit_normal(p_ex, grad_eps);
                            if sdf.eval(p_mid) < 0.0
                                && n_ex[0] * nb[0] + n_ex[1] * nb[1] < -0.5
                                && s_hit < min_wall_m
                            {
                                min_wall_m = s_hit;
                                min_wall_loc = pb;
                            }
                            break;
                        }
                    }
                }
            }
        }
    }

    if !any_solid {
        min_wall_m = 0.0;
    }
    let min_curvature_radius_m = if max_abs_kappa > 1e-12 {
        1.0 / max_abs_kappa
    } else {
        f64::INFINITY
    };

    // 4. Connected-component BFS for floating solid islands & trapped internal voids
    let (disconnected_islands, island_gap, island_loc) = if spec.check_islands {
        detect_islands_2d(&phi, nx, ny, bbox, dx, dy, mount)
    } else {
        (0, 0.0, bbox[0])
    };

    let (trapped_voids, void_rad, void_loc) = if spec.check_trapped_voids {
        detect_trapped_voids_2d(&phi, nx, ny, bbox, dx, dy)
    } else {
        (0, 0.0, bbox[0])
    };

    // 5. Assemble continuous violations
    let mut violations = Vec::new();
    let mut max_violation = f64::NEG_INFINITY;
    let mut record = |kind: DfmViolationKind,
                      value: f64,
                      limit: f64,
                      sv: f64,
                      loc: V2,
                      msg: String| {
        if sv > max_violation {
            max_violation = sv;
        }
        if sv > 0.0 {
            violations.push(DfmViolation {
                kind,
                value,
                limit,
                signed_violation: sv,
                location: [loc[0], loc[1], 0.0],
                message: msg,
            });
        }
    };

    if let Some(t_min) = spec.min_wall_m {
        let meas = if min_wall_m.is_finite() { min_wall_m } else { 0.0 };
        let sv = t_min - meas;
        record(
            DfmViolationKind::MinWallThickness,
            meas,
            t_min,
            sv,
            min_wall_loc,
            format!("min wall thickness {:.4e} m < limit {:.4e} m", meas, t_min),
        );
    }

    if let Some(t_max) = spec.max_wall_m {
        let sv = max_wall_m - t_max;
        record(
            DfmViolationKind::MaxWallThickness,
            max_wall_m,
            t_max,
            sv,
            min_phi_loc,
            format!("max member thickness {:.4e} m > limit {:.4e} m", max_wall_m, t_max),
        );
    }

    if let Some(r_min) = spec.min_curvature_radius_m {
        let sv = if min_curvature_radius_m.is_finite() {
            r_min - min_curvature_radius_m
        } else {
            -r_min
        };
        record(
            DfmViolationKind::MinCurvatureRadius,
            min_curvature_radius_m,
            r_min,
            sv,
            max_kappa_loc,
            format!(
                "min curvature radius {:.4e} m < limit {:.4e} m",
                min_curvature_radius_m, r_min
            ),
        );
    }

    if let Some(rb) = spec.radial_bridge {
        let (meas_bridge, loc_b) = sample_radial_bridge_2d(sdf, rb);
        if meas_bridge < min_wall_m {
            min_wall_m = meas_bridge;
        }
        let sv = rb.min_bridge_m - meas_bridge;
        record(
            DfmViolationKind::RadialBridgeThickness,
            meas_bridge,
            rb.min_bridge_m,
            sv,
            loc_b,
            format!(
                "radial bridge thickness {:.4e} m < limit {:.4e} m",
                meas_bridge, rb.min_bridge_m
            ),
        );
    }

    if spec.check_islands && disconnected_islands > 0 {
        let sv = island_gap.max(1e-6);
        record(
            DfmViolationKind::DisconnectedIsland,
            disconnected_islands as f64,
            0.0,
            sv,
            island_loc,
            format!(
                "{} disconnected solid island(s) detected (gap {:.4e} m)",
                disconnected_islands, island_gap
            ),
        );
    }

    if spec.check_trapped_voids && trapped_voids > 0 {
        let sv = void_rad.max(1e-6);
        record(
            DfmViolationKind::TrappedVoid,
            trapped_voids as f64,
            0.0,
            sv,
            void_loc,
            format!(
                "{} trapped internal void(s) detected (eq. radius {:.4e} m)",
                trapped_voids, void_rad
            ),
        );
    }

    if !max_violation.is_finite() {
        max_violation = 0.0;
    }

    DfmReport {
        passed: violations.is_empty(),
        max_violation,
        min_wall_m,
        max_wall_m,
        min_curvature_radius_m,
        min_clearance_m: f64::INFINITY,
        max_overhang_deg: 0.0,
        min_draft_deg: 90.0,
        disconnected_islands,
        trapped_voids,
        violations,
    }
}

/// Evaluates DFM constraints on a 2D multi-region implicit stack, including pairwise clearance
/// checks between all distinct non-void regions when `spec.min_clearance_m` is set.
pub fn evaluate_dfm_multi_2d(
    multi: &MultiRegionImplicit2D,
    bbox: [V2; 2],
    spec: &DfmSpec,
    blend_k: f64,
) -> DfmReport {
    let Some(eff) = multi.to_effective_implicit(blend_k) else {
        return DfmReport {
            passed: false,
            max_violation: 1.0,
            min_wall_m: 0.0,
            max_wall_m: 0.0,
            min_curvature_radius_m: f64::INFINITY,
            min_clearance_m: f64::INFINITY,
            max_overhang_deg: 0.0,
            min_draft_deg: 90.0,
            disconnected_islands: 0,
            trapped_voids: 0,
            violations: vec![DfmViolation {
                kind: DfmViolationKind::MinWallThickness,
                value: 0.0,
                limit: 0.0,
                signed_violation: 1.0,
                location: [0.0; 3],
                message: "empty multi-region implicit stack".to_string(),
            }],
        };
    };

    let mut report = evaluate_dfm_2d(&eff, bbox, spec);

    // Pairwise clearance between distinct non-void regions, subtracting any subsequent
    // PassiveVoid regions in painter's order so carved pockets/slots are respected.
    let eff_solids: Vec<Implicit2D> = multi
        .regions
        .iter()
        .enumerate()
        .filter(|(_, r)| !matches!(r.role, DomainRole::PassiveVoid))
        .map(|(idx, r)| {
            let later_voids: Vec<Implicit2D> = multi.regions[(idx + 1)..]
                .iter()
                .filter(|v| matches!(v.role, DomainRole::PassiveVoid))
                .map(|v| v.sdf.clone())
                .collect();
            if later_voids.is_empty() {
                r.sdf.clone()
            } else {
                let v_union = if later_voids.len() == 1 {
                    later_voids.into_iter().next().unwrap()
                } else {
                    Implicit2D::SmoothUnionAll {
                        items: later_voids,
                        k: 0.0,
                    }
                };
                if blend_k > 0.0 {
                    r.sdf.clone().smooth_subtract(v_union, blend_k)
                } else {
                    r.sdf.clone().subtract(v_union)
                }
            }
        })
        .collect();
    if eff_solids.len() >= 2 {
        let mut worst_clr = f64::INFINITY;
        let mut worst_loc = bbox[0];
        let nx = spec.grid_res_2d[0].clamp(16, 96);
        let ny = spec.grid_res_2d[1].clamp(16, 96);
        for a in 0..eff_solids.len() {
            for b in (a + 1)..eff_solids.len() {
                let (c, loc) = min_clearance_2d(&eff_solids[a], &eff_solids[b], bbox, nx, ny);
                if c < worst_clr {
                    worst_clr = c;
                    worst_loc = loc;
                }
            }
        }
        report.min_clearance_m = worst_clr;
        if let Some(c_min) = spec.min_clearance_m {
            let sv = c_min - worst_clr;
            if sv > report.max_violation {
                report.max_violation = sv;
            }
            if sv > 0.0 {
                report.passed = false;
                report.violations.push(DfmViolation {
                    kind: DfmViolationKind::MinClearance,
                    value: worst_clr,
                    limit: c_min,
                    signed_violation: sv,
                    location: [worst_loc[0], worst_loc[1], 0.0],
                    message: format!(
                        "pairwise region clearance {:.4e} m < limit {:.4e} m",
                        worst_clr, c_min
                    ),
                });
            }
        }
    }

    report
}

/// Computes continuous pairwise clearance between two 2D implicit regions:
/// `min(min_{x in A} phi_B(x), min_{x in B} phi_A(x))` [m].
///
/// Positive when separated, zero when touching, negative (overlap depth) when intersecting.
pub fn min_clearance_2d(
    a: &Implicit2D,
    b: &Implicit2D,
    bbox: [V2; 2],
    nx: usize,
    ny: usize,
) -> (f64, V2) {
    let nx = nx.max(4);
    let ny = ny.max(4);
    let dx = (bbox[1][0] - bbox[0][0]) / (nx - 1) as f64;
    let dy = (bbox[1][1] - bbox[0][1]) / (ny - 1) as f64;
    let mut best = f64::INFINITY;
    let mut best_loc = bbox[0];

    for i in 0..nx {
        let x = bbox[0][0] + i as f64 * dx;
        for j in 0..ny {
            let y = bbox[0][1] + j as f64 * dy;
            let fa = a.eval([x, y]);
            let fb = b.eval([x, y]);
            if fa <= 0.0 && fb < best {
                best = fb;
                best_loc = [x, y];
            }
            if fb <= 0.0 && fa < best {
                best = fa;
                best_loc = [x, y];
            }
        }
    }
    (best, best_loc)
}

/// Samples radial outer-bridge thickness inward from `spec.r_outer` across `spec.n_angles` rays.
pub fn sample_radial_bridge_2d(sdf: &Implicit2D, spec: RadialBridgeSpec) -> (f64, V2) {
    let n = spec.n_angles.max(2);
    let ds = (0.2 * spec.min_bridge_m).clamp(1e-5, 2e-4);
    let max_d = spec.max_depth_m.abs().max(spec.min_bridge_m * 2.0);
    let mut min_bridge = f64::INFINITY;
    let mut worst_loc = [
        spec.center[0] + spec.r_outer * spec.theta_min.cos(),
        spec.center[1] + spec.r_outer * spec.theta_min.sin(),
    ];

    for k in 0..n {
        let u = k as f64 / (n - 1) as f64;
        let th = spec.theta_min + u * (spec.theta_max - spec.theta_min);
        let (st, ct) = th.sin_cos();
        let p_rim = [
            spec.center[0] + (spec.r_outer - 1e-6) * ct,
            spec.center[1] + (spec.r_outer - 1e-6) * st,
        ];
        if sdf.eval(p_rim) > 0.0 {
            return (0.0, p_rim);
        }
        let mut s_prev = 0.0;
        let mut s = ds;
        while s <= max_d {
            let r = spec.r_outer - s;
            let p = [spec.center[0] + r * ct, spec.center[1] + r * st];
            if sdf.eval(p) > 0.0 {
                // Bisect for precise barrier entry depth
                let mut lo = s_prev;
                let mut hi = s;
                for _ in 0..6 {
                    let mid = 0.5 * (lo + hi);
                    let rm = spec.r_outer - mid;
                    let pm = [spec.center[0] + rm * ct, spec.center[1] + rm * st];
                    if sdf.eval(pm) <= 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let bridge = 0.5 * (lo + hi);
                if bridge < min_bridge {
                    min_bridge = bridge;
                    worst_loc = [
                        spec.center[0] + (spec.r_outer - bridge) * ct,
                        spec.center[1] + (spec.r_outer - bridge) * st,
                    ];
                }
                break;
            }
            s_prev = s;
            s += ds;
        }
    }
    if !min_bridge.is_finite() {
        min_bridge = max_d;
    }
    (min_bridge, worst_loc)
}

fn detect_islands_2d(
    phi: &[f64],
    nx: usize,
    ny: usize,
    bbox: [V2; 2],
    dx: f64,
    dy: f64,
    mount: Option<&Implicit2D>,
) -> (usize, f64, V2) {
    let total = nx * ny;
    let mut comp = vec![u32::MAX; total];
    let mut comp_cells: Vec<Vec<usize>> = Vec::new();
    let mut queue = VecDeque::new();

    for idx in 0..total {
        if phi[idx] > 0.0 || comp[idx] != u32::MAX {
            continue;
        }
        let cid = comp_cells.len() as u32;
        let mut cells = Vec::new();
        comp[idx] = cid;
        queue.push_back(idx);
        while let Some(cur) = queue.pop_front() {
            cells.push(cur);
            let ci = cur / ny;
            let cj = cur % ny;
            let nbrs = [
                (ci > 0).then(|| (ci - 1) * ny + cj),
                (ci + 1 < nx).then(|| (ci + 1) * ny + cj),
                (cj > 0).then(|| ci * ny + (cj - 1)),
                (cj + 1 < ny).then(|| ci * ny + (cj + 1)),
            ];
            for n_idx in nbrs.into_iter().flatten() {
                if phi[n_idx] <= 0.0 && comp[n_idx] == u32::MAX {
                    comp[n_idx] = cid;
                    queue.push_back(n_idx);
                }
            }
        }
        comp_cells.push(cells);
    }

    if comp_cells.is_empty() {
        return (0, 0.0, bbox[0]);
    }

    let pos = |idx: usize| -> V2 {
        let i = idx / ny;
        let j = idx % ny;
        [bbox[0][0] + i as f64 * dx, bbox[0][1] + j as f64 * dy]
    };

    if let Some(m) = mount {
        let mut islands = 0usize;
        let mut max_gap = 0.0f64;
        let mut worst_loc = bbox[0];
        for cells in &comp_cells {
            let mut min_m = f64::INFINITY;
            let mut best_p = pos(cells[0]);
            for &c in cells {
                let p = pos(c);
                let dm = m.eval(p);
                if dm < min_m {
                    min_m = dm;
                    best_p = p;
                }
            }
            if min_m > 0.0 {
                islands += 1;
                if min_m > max_gap {
                    max_gap = min_m;
                    worst_loc = best_p;
                }
            }
        }
        return (islands, max_gap, worst_loc);
    }

    if comp_cells.len() <= 1 {
        return (0, 0.0, bbox[0]);
    }

    // Largest component is the main body; compute gap from each floating island to main body
    let main_id = comp_cells
        .iter()
        .enumerate()
        .max_by_key(|(_, c)| c.len())
        .map(|(i, _)| i)
        .unwrap_or(0);
    // Collect boundary cells of main component for fast distance query
    let main_bdy: Vec<V2> = comp_cells[main_id]
        .iter()
        .copied()
        .filter(|&cur| {
            let ci = cur / ny;
            let cj = cur % ny;
            (ci > 0 && phi[(ci - 1) * ny + cj] > 0.0)
                || (ci + 1 < nx && phi[(ci + 1) * ny + cj] > 0.0)
                || (cj > 0 && phi[ci * ny + (cj - 1)] > 0.0)
                || (cj + 1 < ny && phi[ci * ny + (cj + 1)] > 0.0)
        })
        .map(pos)
        .collect();

    let mut max_gap = 0.0f64;
    let mut worst_loc = bbox[0];
    for (cid, cells) in comp_cells.iter().enumerate() {
        if cid == main_id {
            continue;
        }
        let mut gap2 = f64::INFINITY;
        let mut loc = pos(cells[0]);
        for &c in cells {
            let p = pos(c);
            for &q in &main_bdy {
                let d2 = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2);
                if d2 < gap2 {
                    gap2 = d2;
                    loc = p;
                }
            }
        }
        let gap = if gap2.is_finite() { gap2.sqrt() } else { dx.min(dy) };
        if gap > max_gap {
            max_gap = gap;
            worst_loc = loc;
        }
    }
    (comp_cells.len() - 1, max_gap, worst_loc)
}

fn detect_trapped_voids_2d(
    phi: &[f64],
    nx: usize,
    ny: usize,
    bbox: [V2; 2],
    dx: f64,
    dy: f64,
) -> (usize, f64, V2) {
    let total = nx * ny;
    let mut visited = vec![false; total];
    let mut queue = VecDeque::new();

    // Seed all exterior void cells on the grid boundary
    for i in 0..nx {
        for j in 0..ny {
            if i == 0 || i + 1 == nx || j == 0 || j + 1 == ny {
                let idx = i * ny + j;
                if phi[idx] > 0.0 && !visited[idx] {
                    visited[idx] = true;
                    queue.push_back(idx);
                }
            }
        }
    }

    while let Some(cur) = queue.pop_front() {
        let ci = cur / ny;
        let cj = cur % ny;
        let nbrs = [
            (ci > 0).then(|| (ci - 1) * ny + cj),
            (ci + 1 < nx).then(|| (ci + 1) * ny + cj),
            (cj > 0).then(|| ci * ny + (cj - 1)),
            (cj + 1 < ny).then(|| ci * ny + (cj + 1)),
        ];
        for n_idx in nbrs.into_iter().flatten() {
            if phi[n_idx] > 0.0 && !visited[n_idx] {
                visited[n_idx] = true;
                queue.push_back(n_idx);
            }
        }
    }

    // Count remaining unvisited void components
    let mut n_trapped = 0usize;
    let mut max_cells = 0usize;
    let mut worst_loc = bbox[0];
    for idx in 0..total {
        if phi[idx] <= 0.0 || visited[idx] {
            continue;
        }
        n_trapped += 1;
        let mut count = 0usize;
        let mut sx = 0.0;
        let mut sy = 0.0;
        visited[idx] = true;
        queue.push_back(idx);
        while let Some(cur) = queue.pop_front() {
            count += 1;
            let ci = cur / ny;
            let cj = cur % ny;
            sx += bbox[0][0] + ci as f64 * dx;
            sy += bbox[0][1] + cj as f64 * dy;
            let nbrs = [
                (ci > 0).then(|| (ci - 1) * ny + cj),
                (ci + 1 < nx).then(|| (ci + 1) * ny + cj),
                (cj > 0).then(|| ci * ny + (cj - 1)),
                (cj + 1 < ny).then(|| ci * ny + (cj + 1)),
            ];
            for n_idx in nbrs.into_iter().flatten() {
                if phi[n_idx] > 0.0 && !visited[n_idx] {
                    visited[n_idx] = true;
                    queue.push_back(n_idx);
                }
            }
        }
        if count > max_cells {
            max_cells = count;
            worst_loc = [sx / count as f64, sy / count as f64];
        }
    }
    let eq_radius = ((max_cells as f64 * dx * dy) / PI).sqrt();
    (n_trapped, eq_radius, worst_loc)
}

// ============================================================================
// 3D DFM / DfAM Evaluator
// ============================================================================

/// Evaluates 3D DFM / DfAM constraints for a single [`Implicit3D`] over `bbox = [min, max]` [m].
pub fn evaluate_dfm_3d(sdf: &Implicit3D, bbox: [V3; 2], spec: &DfmSpec) -> DfmReport {
    evaluate_dfm_3d_with_mount(sdf, None, bbox, spec)
}

/// Evaluates 3D DFM / DfAM constraints with an optional keep-in / mount region.
pub fn evaluate_dfm_3d_with_mount(
    sdf: &Implicit3D,
    mount: Option<&Implicit3D>,
    bbox: [V3; 2],
    spec: &DfmSpec,
) -> DfmReport {
    let nx = spec.grid_res_3d[0].max(6);
    let ny = spec.grid_res_3d[1].max(6);
    let nz = spec.grid_res_3d[2].max(6);
    let grid = SdfGrid3D::sample(sdf, bbox, nx, ny, nz);
    evaluate_dfm_3d_on_grid(&grid, sdf, mount, spec)
}

/// Evaluates 3D DFM / DfAM constraints on a pre-sampled [`SdfGrid3D`] with an optional
/// keep-in / mount region.
///
/// Reuses `grid.phi` for maximum member thickness, boundary crossing detection, island BFS, and
/// trapped-void BFS without re-evaluating the 3D SDF grid. `sdf` is queried only for boundary
/// projection, normals, curvature, and wall-thickness ray marching when at least one of
/// `min_wall_m`, `min_curvature_radius_m`, `max_overhang_deg`, or `min_draft_deg` is `Some(_)`.
pub fn evaluate_dfm_3d_on_grid(
    grid: &SdfGrid3D,
    sdf: &Implicit3D,
    mount: Option<&Implicit3D>,
    spec: &DfmSpec,
) -> DfmReport {
    let bbox = grid.bbox;
    let nx = grid.nx;
    let ny = grid.ny;
    let nz = grid.nz;
    let sx = (bbox[1][0] - bbox[0][0]).abs().max(1e-9);
    let sy = (bbox[1][1] - bbox[0][1]).abs().max(1e-9);
    let sz = (bbox[1][2] - bbox[0][2]).abs().max(1e-9);
    let dx = grid.dx;
    let dy = grid.dy;
    let dz = grid.dz;
    let h_min = dx.abs().min(dy.abs()).min(dz.abs()).max(1e-12);
    let diag = (sx * sx + sy * sy + sz * sz).sqrt();
    let phi = &grid.phi;

    let mut min_phi = f64::INFINITY;
    let mut min_phi_loc: V3 = bbox[0];
    let mut any_solid = false;

    let idx3 = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;
    for i in 0..nx {
        let x = bbox[0][0] + i as f64 * dx;
        for j in 0..ny {
            let y = bbox[0][1] + j as f64 * dy;
            for k in 0..nz {
                let z = bbox[0][2] + k as f64 * dz;
                let v = phi[idx3(i, j, k)];
                if v <= 0.0 {
                    any_solid = true;
                }
                if v < min_phi {
                    min_phi = v;
                    min_phi_loc = [x, y, z];
                }
            }
        }
    }

    let max_wall_m = 2.0 * (-min_phi).max(0.0);
    let need_wall = spec.min_wall_m.is_some();
    let need_curv = spec.min_curvature_radius_m.is_some();
    let need_overhang = spec.max_overhang_deg.is_some();
    let need_draft = spec.min_draft_deg.is_some();
    let need_boundary = need_wall || need_curv || need_overhang || need_draft;

    let grad_eps = match spec.min_wall_m {
        Some(tw) if tw.is_finite() && tw > 0.0 => (0.02 * tw).min(0.1 * h_min).max(1e-7),
        _ => (0.1 * h_min).max(1e-7),
    };
    let curv_eps = match spec.min_curvature_radius_m {
        Some(r_min) if r_min.is_finite() && r_min > 0.0 => {
            (0.05 * r_min).clamp(1e-6, (0.15 * h_min).max(1e-6))
        }
        _ => (0.15 * h_min).max(1e-6),
    };

    let b_hat = unit3(spec.build_dir);
    let d_hat = unit3(spec.draw_dir);
    let base_tol = 0.75 * h_min;

    let mut min_wall_m = f64::INFINITY;
    let mut min_wall_loc = bbox[0];
    let mut max_abs_kappa = 0.0f64;
    let mut max_kappa_loc = bbox[0];
    let mut max_neg_nb = f64::NEG_INFINITY;
    let mut worst_overhang_loc = bbox[0];
    let mut min_dn = 1.0f64;
    let mut worst_draft_loc = bbox[0];

    if need_boundary {
        // Collect boundary crossing points along grid edges
        let mut bpts: Vec<V3> = Vec::with_capacity(nx * ny * 2);
        let proj_iters = if need_wall || need_curv { 2 } else { 1 };
        for i in 0..nx {
            let x = bbox[0][0] + i as f64 * dx;
            for j in 0..ny {
                let y = bbox[0][1] + j as f64 * dy;
                for k in 0..nz {
                    let z = bbox[0][2] + k as f64 * dz;
                    let f0 = phi[idx3(i, j, k)];
                    if i + 1 < nx {
                        let f1 = phi[idx3(i + 1, j, k)];
                        if (f0 <= 0.0) != (f1 <= 0.0) {
                            let t = if (f0 - f1).abs() > 1e-30 {
                                (f0 / (f0 - f1)).clamp(0.0, 1.0)
                            } else {
                                0.5
                            };
                            bpts.push(sdf.project_to_iso(
                                [x + t * dx, y, z],
                                0.0,
                                grad_eps,
                                proj_iters,
                                0.5 * dx.abs(),
                            ));
                        }
                    }
                    if j + 1 < ny {
                        let f1 = phi[idx3(i, j + 1, k)];
                        if (f0 <= 0.0) != (f1 <= 0.0) {
                            let t = if (f0 - f1).abs() > 1e-30 {
                                (f0 / (f0 - f1)).clamp(0.0, 1.0)
                            } else {
                                0.5
                            };
                            bpts.push(sdf.project_to_iso(
                                [x, y + t * dy, z],
                                0.0,
                                grad_eps,
                                proj_iters,
                                0.5 * dy.abs(),
                            ));
                        }
                    }
                    if k + 1 < nz {
                        let f1 = phi[idx3(i, j, k + 1)];
                        if (f0 <= 0.0) != (f1 <= 0.0) {
                            let t = if (f0 - f1).abs() > 1e-30 {
                                (f0 / (f0 - f1)).clamp(0.0, 1.0)
                            } else {
                                0.5
                            };
                            bpts.push(sdf.project_to_iso(
                                [x, y, z + t * dz],
                                0.0,
                                grad_eps,
                                proj_iters,
                                0.5 * dz.abs(),
                            ));
                        }
                    }
                }
            }
        }

        let base_step = match spec.min_wall_m {
            Some(tw) => (0.3 * tw).min(0.6 * h_min).max(1e-6),
            None => (0.6 * h_min).max(1e-6),
        };
        let s_start = (0.2 * base_step).max(1e-6);

        for &pb in &bpts {
            let nb = sdf.unit_normal(pb, grad_eps);

            // Overhang check: n · b_hat >= -cos(theta_over), excluding build-plate contact faces
            if need_overhang {
                let on_base = spec
                    .baseplate_z
                    .is_some_and(|zb| dot3(pb, b_hat) <= zb + base_tol);
                if !on_base {
                    let neg_nb = -dot3(nb, b_hat);
                    if neg_nb > max_neg_nb {
                        max_neg_nb = neg_nb;
                        worst_overhang_loc = pb;
                    }
                }
            }

            // Draft check: n · d_hat >= sin(theta_draft) (or |n · d_hat| for two-part mold).
            // Never excluded by AM baseplate_z.
            if need_draft {
                let dn_raw = dot3(nb, d_hat);
                let dn = if spec.draft_two_part_mold {
                    dn_raw.abs()
                } else {
                    dn_raw
                };
                if dn < min_dn {
                    min_dn = dn;
                    worst_draft_loc = pb;
                }
            }

            // Principal curvature check (only when requested to keep 3D queries fast)
            if need_curv {
                let (k1, k2) = sdf.principal_curvatures_3d(pb, curv_eps);
                let km = k1.abs().max(k2.abs());
                if km.is_finite() && km > max_abs_kappa {
                    max_abs_kappa = km;
                    max_kappa_loc = pb;
                }
            }

            // Opposing-normal wall thickness check capped at running minimum `min_wall_m`
            if need_wall {
                if sdf.eval(pb).abs() > 0.25 * base_step {
                    continue;
                }
                let max_s = diag.min(min_wall_m);
                if !(max_s > 0.0) {
                    continue;
                }
                let mut s = s_start.min(max_s);
                let mut f_cur = sdf.eval([
                    pb[0] - s * nb[0],
                    pb[1] - s * nb[1],
                    pb[2] - s * nb[2],
                ]);
                if f_cur >= 0.0 {
                    // Verify the ray genuinely entered solid in (0, s) before exiting (avoids corner grazing).
                    let mut entered_s = None;
                    let mut probe = 0.5 * s;
                    for _ in 0..4 {
                        if sdf.eval([
                            pb[0] - probe * nb[0],
                            pb[1] - probe * nb[1],
                            pb[2] - probe * nb[2],
                        ]) < 0.0
                        {
                            entered_s = Some(probe);
                            break;
                        }
                        probe *= 0.5;
                    }
                    if let Some(mut lo) = entered_s {
                        let mut hi = s;
                        for _ in 0..5 {
                            let mid = 0.5 * (lo + hi);
                            if sdf.eval([
                                pb[0] - mid * nb[0],
                                pb[1] - mid * nb[1],
                                pb[2] - mid * nb[2],
                            ]) < 0.0
                            {
                                lo = mid;
                            } else {
                                hi = mid;
                            }
                        }
                        let s_hit = 0.5 * (lo + hi);
                        let p_ex = [
                            pb[0] - s_hit * nb[0],
                            pb[1] - s_hit * nb[1],
                            pb[2] - s_hit * nb[2],
                        ];
                        let n_ex = sdf.unit_normal(p_ex, grad_eps);
                        if dot3(n_ex, nb) < -0.5 && s_hit < min_wall_m {
                            min_wall_m = s_hit;
                            min_wall_loc = pb;
                        }
                    }
                } else {
                    let mut iter = 0;
                    while s < max_s && iter < 64 {
                        iter += 1;
                        let ds = ((-f_cur) * 0.5).max(base_step);
                        let s_prev = s;
                        s = (s + ds).min(max_s);
                        f_cur = sdf.eval([
                            pb[0] - s * nb[0],
                            pb[1] - s * nb[1],
                            pb[2] - s * nb[2],
                        ]);
                        if f_cur >= 0.0 {
                            let mut lo = s_prev;
                            let mut hi = s;
                            for _ in 0..5 {
                                let mid = 0.5 * (lo + hi);
                                let fm = sdf.eval([
                                    pb[0] - mid * nb[0],
                                    pb[1] - mid * nb[1],
                                    pb[2] - mid * nb[2],
                                ]);
                                if fm < 0.0 {
                                    lo = mid;
                                } else {
                                    hi = mid;
                                }
                            }
                            let s_hit = 0.5 * (lo + hi);
                            let p_mid = [
                                pb[0] - 0.5 * s_hit * nb[0],
                                pb[1] - 0.5 * s_hit * nb[1],
                                pb[2] - 0.5 * s_hit * nb[2],
                            ];
                            let p_ex = [
                                pb[0] - s_hit * nb[0],
                                pb[1] - s_hit * nb[1],
                                pb[2] - s_hit * nb[2],
                            ];
                            let n_ex = sdf.unit_normal(p_ex, grad_eps);
                            if sdf.eval(p_mid) < 0.0
                                && dot3(n_ex, nb) < -0.5
                                && s_hit < min_wall_m
                            {
                                min_wall_m = s_hit;
                                min_wall_loc = pb;
                            }
                            break;
                        }
                    }
                }
            }
        }
    }

    if !any_solid {
        min_wall_m = 0.0;
    }
    let min_curvature_radius_m = if max_abs_kappa > 1e-12 {
        1.0 / max_abs_kappa
    } else {
        f64::INFINITY
    };
    let max_neg_nb_eff = if max_neg_nb.is_finite() {
        max_neg_nb
    } else {
        0.0
    };
    let max_overhang_deg = max_neg_nb_eff.clamp(0.0, 1.0).asin().to_degrees();
    let min_draft_deg = min_dn.clamp(-1.0, 1.0).asin().to_degrees();

    let (disconnected_islands, island_gap, island_loc) = if spec.check_islands {
        detect_islands_3d(phi, nx, ny, nz, bbox, dx, dy, dz, mount)
    } else {
        (0, 0.0, bbox[0])
    };

    let (trapped_voids, void_rad, void_loc) = if spec.check_trapped_voids {
        detect_trapped_voids_3d(phi, nx, ny, nz, bbox, dx, dy, dz)
    } else {
        (0, 0.0, bbox[0])
    };

    let mut violations = Vec::new();
    let mut max_violation = f64::NEG_INFINITY;
    let mut record = |kind: DfmViolationKind,
                      value: f64,
                      limit: f64,
                      sv: f64,
                      loc: V3,
                      msg: String| {
        if sv > max_violation {
            max_violation = sv;
        }
        if sv > 0.0 {
            violations.push(DfmViolation {
                kind,
                value,
                limit,
                signed_violation: sv,
                location: loc,
                message: msg,
            });
        }
    };

    if let Some(t_min) = spec.min_wall_m {
        let meas = if min_wall_m.is_finite() { min_wall_m } else { 0.0 };
        let sv = t_min - meas;
        record(
            DfmViolationKind::MinWallThickness,
            meas,
            t_min,
            sv,
            min_wall_loc,
            format!("min 3D wall thickness {:.4e} m < limit {:.4e} m", meas, t_min),
        );
    }

    if let Some(t_max) = spec.max_wall_m {
        let sv = max_wall_m - t_max;
        record(
            DfmViolationKind::MaxWallThickness,
            max_wall_m,
            t_max,
            sv,
            min_phi_loc,
            format!("max 3D member thickness {:.4e} m > limit {:.4e} m", max_wall_m, t_max),
        );
    }

    if let Some(r_min) = spec.min_curvature_radius_m {
        let sv = if min_curvature_radius_m.is_finite() {
            r_min - min_curvature_radius_m
        } else {
            -r_min
        };
        record(
            DfmViolationKind::MinCurvatureRadius,
            min_curvature_radius_m,
            r_min,
            sv,
            max_kappa_loc,
            format!(
                "min 3D curvature radius {:.4e} m < limit {:.4e} m",
                min_curvature_radius_m, r_min
            ),
        );
    }

    if let Some(max_ov_deg) = spec.max_overhang_deg {
        // theta_over = minimum self-supporting angle from horizontal = 90° - max_overhang_deg
        // Constraint: n · b_hat >= -cos(theta_over) <=> (-n · b_hat) - cos(theta_over) <= 0
        let theta_over = (90.0 - max_ov_deg.clamp(0.0, 90.0)).to_radians();
        let sv = max_neg_nb_eff - theta_over.cos();
        record(
            DfmViolationKind::OverhangAngle,
            max_overhang_deg,
            max_ov_deg,
            sv,
            worst_overhang_loc,
            format!(
                "overhang angle {:.2} deg > limit {:.2} deg",
                max_overhang_deg, max_ov_deg
            ),
        );
    }

    if let Some(min_dr_deg) = spec.min_draft_deg {
        let theta_draft = min_dr_deg.clamp(0.0, 90.0).to_radians();
        let sv = theta_draft.sin() - min_dn;
        record(
            DfmViolationKind::DraftAngle,
            min_draft_deg,
            min_dr_deg,
            sv,
            worst_draft_loc,
            format!(
                "draft angle {:.2} deg < limit {:.2} deg",
                min_draft_deg, min_dr_deg
            ),
        );
    }

    if spec.check_islands && disconnected_islands > 0 {
        let sv = island_gap.max(1e-6);
        record(
            DfmViolationKind::DisconnectedIsland,
            disconnected_islands as f64,
            0.0,
            sv,
            island_loc,
            format!(
                "{} disconnected 3D solid island(s) detected (gap {:.4e} m)",
                disconnected_islands, island_gap
            ),
        );
    }

    if spec.check_trapped_voids && trapped_voids > 0 {
        let sv = void_rad.max(1e-6);
        record(
            DfmViolationKind::TrappedVoid,
            trapped_voids as f64,
            0.0,
            sv,
            void_loc,
            format!(
                "{} trapped 3D internal void(s) detected (eq. radius {:.4e} m)",
                trapped_voids, void_rad
            ),
        );
    }

    if !max_violation.is_finite() {
        max_violation = 0.0;
    }

    DfmReport {
        passed: violations.is_empty(),
        max_violation,
        min_wall_m,
        max_wall_m,
        min_curvature_radius_m,
        min_clearance_m: f64::INFINITY,
        max_overhang_deg,
        min_draft_deg,
        disconnected_islands,
        trapped_voids,
        violations,
    }
}

/// Evaluates 3D DFM / DfAM constraints on a multi-region implicit stack, including pairwise
/// clearances between distinct non-void regions.
pub fn evaluate_dfm_multi_3d(
    multi: &MultiRegionImplicit3D,
    bbox: [V3; 2],
    spec: &DfmSpec,
    blend_k: f64,
) -> DfmReport {
    let Some(eff) = multi.to_effective_implicit(blend_k) else {
        return DfmReport {
            passed: false,
            max_violation: 1.0,
            min_wall_m: 0.0,
            max_wall_m: 0.0,
            min_curvature_radius_m: f64::INFINITY,
            min_clearance_m: f64::INFINITY,
            max_overhang_deg: 0.0,
            min_draft_deg: 90.0,
            disconnected_islands: 0,
            trapped_voids: 0,
            violations: vec![DfmViolation {
                kind: DfmViolationKind::MinWallThickness,
                value: 0.0,
                limit: 0.0,
                signed_violation: 1.0,
                location: [0.0; 3],
                message: "empty 3D multi-region implicit stack".to_string(),
            }],
        };
    };

    let mut report = evaluate_dfm_3d(&eff, bbox, spec);

    let eff_solids: Vec<Implicit3D> = multi
        .regions
        .iter()
        .enumerate()
        .filter(|(_, r)| !matches!(r.role, DomainRole::PassiveVoid))
        .map(|(idx, r)| {
            let later_voids: Vec<Implicit3D> = multi.regions[(idx + 1)..]
                .iter()
                .filter(|v| matches!(v.role, DomainRole::PassiveVoid))
                .map(|v| v.sdf.clone())
                .collect();
            if later_voids.is_empty() {
                r.sdf.clone()
            } else {
                let v_union = if later_voids.len() == 1 {
                    later_voids.into_iter().next().unwrap()
                } else {
                    Implicit3D::SmoothUnionAll {
                        items: later_voids,
                        k: 0.0,
                    }
                };
                if blend_k > 0.0 {
                    r.sdf.clone().smooth_subtract(v_union, blend_k)
                } else {
                    r.sdf.clone().subtract(v_union)
                }
            }
        })
        .collect();
    if eff_solids.len() >= 2 {
        let mut worst_clr = f64::INFINITY;
        let mut worst_loc = bbox[0];
        let nx = spec.grid_res_3d[0].clamp(12, 40);
        let ny = spec.grid_res_3d[1].clamp(12, 40);
        let nz = spec.grid_res_3d[2].clamp(12, 40);
        for a in 0..eff_solids.len() {
            for b in (a + 1)..eff_solids.len() {
                let (c, loc) = min_clearance_3d(
                    &eff_solids[a],
                    &eff_solids[b],
                    bbox,
                    nx,
                    ny,
                    nz,
                );
                if c < worst_clr {
                    worst_clr = c;
                    worst_loc = loc;
                }
            }
        }
        report.min_clearance_m = worst_clr;
        if let Some(c_min) = spec.min_clearance_m {
            let sv = c_min - worst_clr;
            if sv > report.max_violation {
                report.max_violation = sv;
            }
            if sv > 0.0 {
                report.passed = false;
                report.violations.push(DfmViolation {
                    kind: DfmViolationKind::MinClearance,
                    value: worst_clr,
                    limit: c_min,
                    signed_violation: sv,
                    location: worst_loc,
                    message: format!(
                        "pairwise 3D clearance {:.4e} m < limit {:.4e} m",
                        worst_clr, c_min
                    ),
                });
            }
        }
    }

    report
}

/// Computes continuous pairwise clearance between two 3D implicit regions [m].
pub fn min_clearance_3d(
    a: &Implicit3D,
    b: &Implicit3D,
    bbox: [V3; 2],
    nx: usize,
    ny: usize,
    nz: usize,
) -> (f64, V3) {
    let nx = nx.max(4);
    let ny = ny.max(4);
    let nz = nz.max(4);
    let dx = (bbox[1][0] - bbox[0][0]) / (nx - 1) as f64;
    let dy = (bbox[1][1] - bbox[0][1]) / (ny - 1) as f64;
    let dz = (bbox[1][2] - bbox[0][2]) / (nz - 1) as f64;
    let mut best = f64::INFINITY;
    let mut best_loc = bbox[0];

    for i in 0..nx {
        let x = bbox[0][0] + i as f64 * dx;
        for j in 0..ny {
            let y = bbox[0][1] + j as f64 * dy;
            for k in 0..nz {
                let z = bbox[0][2] + k as f64 * dz;
                let fa = a.eval([x, y, z]);
                let fb = b.eval([x, y, z]);
                if fa <= 0.0 && fb < best {
                    best = fb;
                    best_loc = [x, y, z];
                }
                if fb <= 0.0 && fa < best {
                    best = fa;
                    best_loc = [x, y, z];
                }
            }
        }
    }
    (best, best_loc)
}

#[allow(clippy::too_many_arguments)]
fn detect_islands_3d(
    phi: &[f64],
    nx: usize,
    ny: usize,
    nz: usize,
    bbox: [V3; 2],
    dx: f64,
    dy: f64,
    dz: f64,
    mount: Option<&Implicit3D>,
) -> (usize, f64, V3) {
    let total = nx * ny * nz;
    let stride_i = ny * nz;
    let mut comp = vec![u32::MAX; total];
    let mut comp_cells: Vec<Vec<usize>> = Vec::new();
    let mut queue = VecDeque::new();

    for idx in 0..total {
        if phi[idx] > 0.0 || comp[idx] != u32::MAX {
            continue;
        }
        let cid = comp_cells.len() as u32;
        let mut cells = Vec::new();
        comp[idx] = cid;
        queue.push_back(idx);
        while let Some(cur) = queue.pop_front() {
            cells.push(cur);
            let ci = cur / stride_i;
            let rem = cur % stride_i;
            let cj = rem / nz;
            let ck = rem % nz;
            let nbrs = [
                (ci > 0).then(|| cur - stride_i),
                (ci + 1 < nx).then(|| cur + stride_i),
                (cj > 0).then(|| cur - nz),
                (cj + 1 < ny).then(|| cur + nz),
                (ck > 0).then(|| cur - 1),
                (ck + 1 < nz).then(|| cur + 1),
            ];
            for n_idx in nbrs.into_iter().flatten() {
                if phi[n_idx] <= 0.0 && comp[n_idx] == u32::MAX {
                    comp[n_idx] = cid;
                    queue.push_back(n_idx);
                }
            }
        }
        comp_cells.push(cells);
    }

    if comp_cells.is_empty() {
        return (0, 0.0, bbox[0]);
    }

    let pos = |idx: usize| -> V3 {
        let i = idx / stride_i;
        let rem = idx % stride_i;
        let j = rem / nz;
        let k = rem % nz;
        [
            bbox[0][0] + i as f64 * dx,
            bbox[0][1] + j as f64 * dy,
            bbox[0][2] + k as f64 * dz,
        ]
    };

    if let Some(m) = mount {
        let mut islands = 0usize;
        let mut max_gap = 0.0f64;
        let mut worst_loc = bbox[0];
        for cells in &comp_cells {
            let mut min_m = f64::INFINITY;
            let mut best_p = pos(cells[0]);
            for &c in cells {
                let p = pos(c);
                let dm = m.eval(p);
                if dm < min_m {
                    min_m = dm;
                    best_p = p;
                }
            }
            if min_m > 0.0 {
                islands += 1;
                if min_m > max_gap {
                    max_gap = min_m;
                    worst_loc = best_p;
                }
            }
        }
        return (islands, max_gap, worst_loc);
    }

    if comp_cells.len() <= 1 {
        return (0, 0.0, bbox[0]);
    }

    let main_id = comp_cells
        .iter()
        .enumerate()
        .max_by_key(|(_, c)| c.len())
        .map(|(i, _)| i)
        .unwrap_or(0);
    // Use boundary cells of main component (subsampled if huge)
    let mut main_bdy: Vec<V3> = comp_cells[main_id]
        .iter()
        .copied()
        .filter(|&cur| {
            let ci = cur / stride_i;
            let rem = cur % stride_i;
            let cj = rem / nz;
            let ck = rem % nz;
            (ci > 0 && phi[cur - stride_i] > 0.0)
                || (ci + 1 < nx && phi[cur + stride_i] > 0.0)
                || (cj > 0 && phi[cur - nz] > 0.0)
                || (cj + 1 < ny && phi[cur + nz] > 0.0)
                || (ck > 0 && phi[cur - 1] > 0.0)
                || (ck + 1 < nz && phi[cur + 1] > 0.0)
        })
        .map(pos)
        .collect();
    if main_bdy.len() > 512 {
        let step = main_bdy.len() / 512;
        main_bdy = main_bdy.into_iter().step_by(step.max(1)).collect();
    }

    let mut max_gap = 0.0f64;
    let mut worst_loc = bbox[0];
    for (cid, cells) in comp_cells.iter().enumerate() {
        if cid == main_id {
            continue;
        }
        let mut gap2 = f64::INFINITY;
        let mut loc = pos(cells[0]);
        let c_step = (cells.len() / 128).max(1);
        for &c in cells.iter().step_by(c_step) {
            let p = pos(c);
            for &q in &main_bdy {
                let d2 = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2);
                if d2 < gap2 {
                    gap2 = d2;
                    loc = p;
                }
            }
        }
        let gap = if gap2.is_finite() {
            gap2.sqrt()
        } else {
            dx.min(dy).min(dz)
        };
        if gap > max_gap {
            max_gap = gap;
            worst_loc = loc;
        }
    }
    (comp_cells.len() - 1, max_gap, worst_loc)
}

#[allow(clippy::too_many_arguments)]
fn detect_trapped_voids_3d(
    phi: &[f64],
    nx: usize,
    ny: usize,
    nz: usize,
    bbox: [V3; 2],
    dx: f64,
    dy: f64,
    dz: f64,
) -> (usize, f64, V3) {
    let total = nx * ny * nz;
    let stride_i = ny * nz;
    let mut visited = vec![false; total];
    let mut queue = VecDeque::new();

    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                if i == 0 || i + 1 == nx || j == 0 || j + 1 == ny || k == 0 || k + 1 == nz {
                    let idx = i * stride_i + j * nz + k;
                    if phi[idx] > 0.0 && !visited[idx] {
                        visited[idx] = true;
                        queue.push_back(idx);
                    }
                }
            }
        }
    }

    while let Some(cur) = queue.pop_front() {
        let ci = cur / stride_i;
        let rem = cur % stride_i;
        let cj = rem / nz;
        let ck = rem % nz;
        let nbrs = [
            (ci > 0).then(|| cur - stride_i),
            (ci + 1 < nx).then(|| cur + stride_i),
            (cj > 0).then(|| cur - nz),
            (cj + 1 < ny).then(|| cur + nz),
            (ck > 0).then(|| cur - 1),
            (ck + 1 < nz).then(|| cur + 1),
        ];
        for n_idx in nbrs.into_iter().flatten() {
            if phi[n_idx] > 0.0 && !visited[n_idx] {
                visited[n_idx] = true;
                queue.push_back(n_idx);
            }
        }
    }

    let mut n_trapped = 0usize;
    let mut max_cells = 0usize;
    let mut worst_loc = bbox[0];
    for idx in 0..total {
        if phi[idx] <= 0.0 || visited[idx] {
            continue;
        }
        n_trapped += 1;
        let mut count = 0usize;
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sz = 0.0;
        visited[idx] = true;
        queue.push_back(idx);
        while let Some(cur) = queue.pop_front() {
            count += 1;
            let ci = cur / stride_i;
            let rem = cur % stride_i;
            let cj = rem / nz;
            let ck = rem % nz;
            sx += bbox[0][0] + ci as f64 * dx;
            sy += bbox[0][1] + cj as f64 * dy;
            sz += bbox[0][2] + ck as f64 * dz;
            let nbrs = [
                (ci > 0).then(|| cur - stride_i),
                (ci + 1 < nx).then(|| cur + stride_i),
                (cj > 0).then(|| cur - nz),
                (cj + 1 < ny).then(|| cur + nz),
                (ck > 0).then(|| cur - 1),
                (ck + 1 < nz).then(|| cur + 1),
            ];
            for n_idx in nbrs.into_iter().flatten() {
                if phi[n_idx] > 0.0 && !visited[n_idx] {
                    visited[n_idx] = true;
                    queue.push_back(n_idx);
                }
            }
        }
        if count > max_cells {
            max_cells = count;
            worst_loc = [sx / count as f64, sy / count as f64, sz / count as f64];
        }
    }
    let vol = max_cells as f64 * dx * dy * dz;
    let eq_radius = (3.0 * vol / (4.0 * PI)).cbrt();
    (n_trapped, eq_radius, worst_loc)
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytic_annulus_wall_and_curvature_detection() {
        // Annulus with inner radius 0.020 m, outer radius 0.025 m => wall thickness = 0.005 m,
        // minimum curvature radius = 0.020 m (inner circle).
        let ring = Implicit2D::Annulus {
            center: [0.0, 0.0],
            inner_radius: 0.020,
            outer_radius: 0.025,
        };
        let bbox = [[-0.032, -0.032], [0.032, 0.032]];

        // Pass case: min_wall = 0.003 m, max_wall = 0.008 m, min_R = 0.015 m
        let spec_pass = DfmSpec {
            min_wall_m: Some(0.003),
            max_wall_m: Some(0.008),
            min_curvature_radius_m: Some(0.015),
            check_islands: true,
            check_trapped_voids: false, // 2D center bore is intentional
            grid_res_2d: [96, 96],
            ..Default::default()
        };
        let rep = evaluate_dfm_2d(&ring, bbox, &spec_pass);
        assert!(rep.passed, "expected pass, got {:?}", rep.violations);
        assert!((rep.min_wall_m - 0.005).abs() < 4e-4, "min_wall={}", rep.min_wall_m);
        assert!((rep.max_wall_m - 0.005).abs() < 6e-4, "max_wall={}", rep.max_wall_m);
        assert!(
            (rep.min_curvature_radius_m - 0.020).abs() < 1e-3,
            "min_R={}",
            rep.min_curvature_radius_m
        );
        assert!(rep.max_violation < 0.0);
        assert_eq!(rep.disconnected_islands, 0);

        // Fail case: require min_wall = 0.007 m -> violation ~ +0.002 m
        let spec_fail = DfmSpec {
            min_wall_m: Some(0.007),
            check_trapped_voids: false,
            ..spec_pass
        };
        let rep_fail = evaluate_dfm_2d(&ring, bbox, &spec_fail);
        assert!(!rep_fail.passed);
        assert!((rep_fail.max_violation - 0.002).abs() < 5e-4);
        assert!(rep_fail
            .violations
            .iter()
            .any(|v| v.kind == DfmViolationKind::MinWallThickness));
    }

    #[test]
    fn island_and_trapped_void_detection_2d_and_3d() {
        // Two disjoint circles in 2D -> 1 floating island
        let two_disks = Implicit2D::Circle {
            center: [-0.015, 0.0],
            radius: 0.008,
        }
        .union(Implicit2D::Circle {
            center: [0.015, 0.0],
            radius: 0.005,
        });
        let rep2 = evaluate_dfm_2d(
            &two_disks,
            [[-0.03, -0.02], [0.03, 0.02]],
            &DfmSpec {
                check_islands: true,
                check_trapped_voids: true,
                grid_res_2d: [64, 64],
                ..Default::default()
            },
        );
        assert!(!rep2.passed);
        assert_eq!(rep2.disconnected_islands, 1);
        assert_eq!(rep2.trapped_voids, 0);

        // Hollow 3D sphere -> 0 islands, 1 trapped internal void (powder trap!)
        let hollow_sphere = Implicit3D::Sphere {
            center: [0.0, 0.0, 0.0],
            radius: 0.020,
        }
        .subtract(Implicit3D::Sphere {
            center: [0.0, 0.0, 0.0],
            radius: 0.010,
        });
        let rep3 = evaluate_dfm_3d(
            &hollow_sphere,
            [[-0.026, -0.026, -0.026], [0.026, 0.026, 0.026]],
            &DfmSpec {
                check_islands: true,
                check_trapped_voids: true,
                grid_res_3d: [24, 24, 24],
                ..Default::default()
            },
        );
        assert!(!rep3.passed);
        assert_eq!(rep3.disconnected_islands, 0);
        assert_eq!(rep3.trapped_voids, 1);
        assert!(rep3
            .violations
            .iter()
            .any(|v| v.kind == DfmViolationKind::TrappedVoid));
    }

    #[test]
    fn overhang_and_clearance_checks() {
        // Upward-pointing 30-deg overhang cone (base wider than top? Wait: inverted cone wider at top has overhang!)
        // Cylinder along Z resting on z = 0: vertical walls (0 deg overhang) -> passes 45 deg limit when baseplate_z = 0!
        let cyl = Implicit3D::Cylinder {
            a: [0.0, 0.0, 0.0],
            b: [0.0, 0.0, 0.04],
            radius: 0.015,
        };
        let rep_cyl = evaluate_dfm_3d(
            &cyl,
            [[-0.025, -0.025, -0.005], [0.025, 0.025, 0.045]],
            &DfmSpec {
                max_overhang_deg: Some(45.0),
                build_dir: [0.0, 0.0, 1.0],
                baseplate_z: Some(0.0),
                check_islands: true,
                check_trapped_voids: true,
                grid_res_3d: [24, 24, 24],
                ..Default::default()
            },
        );
        assert!(rep_cyl.passed, "vertical cylinder should pass overhang: {:?}", rep_cyl.violations);

        // Floating horizontal bar (flat bottom at z = 0.02 -> 90 deg overhang -> fails 45 deg limit!)
        let bar = Implicit3D::Box {
            center: [0.0, 0.0, 0.025],
            half_extents: [0.015, 0.010, 0.005],
        };
        let rep_bar = evaluate_dfm_3d(
            &bar,
            [[-0.025, -0.020, 0.0], [0.025, 0.020, 0.04]],
            &DfmSpec {
                max_overhang_deg: Some(45.0),
                build_dir: [0.0, 0.0, 1.0],
                baseplate_z: Some(0.0),
                check_islands: false,
                check_trapped_voids: false,
                grid_res_3d: [20, 20, 20],
                ..Default::default()
            },
        );
        assert!(!rep_bar.passed);
        assert!(rep_bar.max_overhang_deg > 80.0);

        // Pairwise clearance between two 2D circles: centers at x = +/- 0.015, radius = 0.010 => gap = 0.010 m
        let a = Implicit2D::Circle {
            center: [-0.015, 0.0],
            radius: 0.010,
        };
        let b = Implicit2D::Circle {
            center: [0.015, 0.0],
            radius: 0.010,
        };
        let (clr, _) = min_clearance_2d(&a, &b, [[-0.03, -0.02], [0.03, 0.02]], 64, 48);
        assert!((clr - 0.010).abs() < 1e-3, "clearance={clr}");

        // Multi-region pairwise clearance respects PassiveVoid pocket between iron and magnet
        let multi = MultiRegionImplicit2D::new(vec![
            super::super::implicit::ImplicitRegion2D {
                id: 1,
                name: "iron".into(),
                role: DomainRole::DesignZone,
                sdf: Implicit2D::OrientedRect {
                    center: [0.0, 0.0],
                    half_extents: [0.03, 0.02],
                    angle_rad: 0.0,
                },
                bbox: [[-0.03, -0.02], [0.03, 0.02]],
            },
            super::super::implicit::ImplicitRegion2D {
                id: 2,
                name: "pocket".into(),
                role: DomainRole::PassiveVoid,
                sdf: Implicit2D::Circle {
                    center: [0.0, 0.0],
                    radius: 0.010,
                },
                bbox: [[-0.03, -0.02], [0.03, 0.02]],
            },
            super::super::implicit::ImplicitRegion2D {
                id: 3,
                name: "magnet".into(),
                role: DomainRole::ActiveMaterial("NdFeB".into()),
                sdf: Implicit2D::Circle {
                    center: [0.0, 0.0],
                    radius: 0.007,
                },
                bbox: [[-0.03, -0.02], [0.03, 0.02]],
            },
        ]);
        let rep_m = evaluate_dfm_multi_2d(
            &multi,
            [[-0.035, -0.025], [0.035, 0.025]],
            &DfmSpec {
                min_clearance_m: Some(0.002),
                check_islands: false,
                check_trapped_voids: false,
                grid_res_2d: [64, 64],
                ..Default::default()
            },
            0.0,
        );
        assert!(
            rep_m.passed && (rep_m.min_clearance_m - 0.003).abs() < 1.5e-3,
            "expected ~0.003 m pocket clearance, got {} ({:?})",
            rep_m.min_clearance_m,
            rep_m.violations
        );

        // DraftAngle is NOT suppressed by baseplate_z: vertical cylinder fails 5 deg draft even with baseplate_z = 0
        let rep_draft = evaluate_dfm_3d(
            &cyl,
            [[-0.025, -0.025, -0.005], [0.025, 0.025, 0.045]],
            &DfmSpec {
                min_draft_deg: Some(5.0),
                draw_dir: [0.0, 0.0, 1.0],
                baseplate_z: Some(0.0),
                check_islands: false,
                check_trapped_voids: false,
                grid_res_3d: [18, 18, 18],
                ..Default::default()
            },
        );
        assert!(!rep_draft.passed, "vertical cylinder must fail 5 deg draft even with baseplate_z");
    }
}

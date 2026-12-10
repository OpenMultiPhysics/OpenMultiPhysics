//! Live Chrono thermo-elastic `fe_solid` to STOP (Structural-Thermal-Optical Performance) bridge.
//!
//! Projects deformed 3D finite-element structural surface nodes onto regular [`FeSagGrid`]
//! optical sag maps via 2D Thin-Plate Spline (TPS) interpolation augmented with a complete
//! quadratic polynomial basis `[1, u, v, u^2, u v, v^2]` (Duchon 1977; Bookstein 1989),
//! then evaluates sequential 3D ray-tracing, Zernike wavefront decomposition, Marechal & PSF
//! Strehl ratios, 2D FFT MTF, and active refocusing / athermalization on [`OpticalSystem`].
//!
//! References:
//! - Duchon, J., "Splines minimizing rotation-invariant semi-norms in Sobolev spaces",
//!   in *Constructive Theory of Functions of Several Variables*, Lecture Notes in Math. 571,
//!   Springer (1977), pp. 85-100.
//! - Bookstein, F. L., "Principal warps: Thin-plate splines and the decomposition of deformations",
//!   IEEE Trans. Pattern Anal. Mach. Intell. 11(6), 567-585 (1989).
//! - Thibos, L. N. et al., "Standards for reporting the optical aberrations of eyes",
//!   J. Refract. Surg. 18(5), S652-S660 (2002) [OSA/ANSI Z80.28 Zernike standard].
//! - Goodman, J. W., *Introduction to Fourier Optics*, 4th ed., W. H. Freeman (2017).

use std::collections::HashMap;

use faer::linalg::solvers::Solve;
use faer::Mat;

use crate::assemble::{NodeSrc, Visual};
use crate::optics::mtf::{compute_mtf_from_zernike, MtfOptions, MtfResult};
use crate::optics::raytrace::{
    FeSagGrid, OpticalMaterial, OpticalSystem, PupilTraceResult, SurfaceInteraction,
};
use crate::optics::zernike::{
    fit_zernike, marechal_strehl, ZernikeConvention, ZernikeFit,
};
use crate::run::{CaseResult, Snapshot};

/// Maximum number of surface centers solved by dense global TPS factorization;
/// larger point clouds automatically switch to local weighted quadratic MLS.
const TPS_GLOBAL_MAX_CENTERS: usize = 1500;

/// Orthonormal local frame on a deformed structural/optical FE face.
#[derive(Debug, Clone, Copy)]
pub struct FeSurfaceFrame {
    /// Reference point `[x, y, z]` (m) on the nominal optical/FE plane.
    pub origin: [f64; 3],
    /// Outward surface normal `[nx, ny, nz]` along which normal sag displacement is measured.
    pub normal: [f64; 3],
    /// First in-plane tangential axis mapped to `FeSagGrid` `x` (u).
    pub u_axis: [f64; 3],
    /// Second in-plane tangential axis mapped to `FeSagGrid` `y` (v).
    pub v_axis: [f64; 3],
    /// Clear aperture semi-diameter `[m]` mapped onto `[-aperture_radius, +aperture_radius]`.
    pub aperture_radius: f64,
}

/// Configuration for evaluating coupled thermo-elastic FE -> STOP optical performance.
#[derive(Debug, Clone)]
pub struct StopFeOptions {
    /// Field angle `(theta_x, theta_y)` in radians (default on-axis `[0.0, 0.0]`).
    pub field_angle_rad: [f64; 2],
    /// Optical evaluation wavelength in meters (default HeNe `632.8e-9` m).
    pub wavelength_m: f64,
    /// Stress-free optical reference temperature in Kelvin (default `293.15` K).
    pub t_ref_k: f64,
    /// Analytical barrel/spacer CTE (1/K) applied to surfaces not driven by FE axial displacement.
    /// Defaults to `0.0` so FEA axial expansion is not double-counted.
    pub housing_cte: f64,
    /// `FeSagGrid` resolution `grid_n x grid_n` (default `65`).
    pub surface_grid_n: usize,
    /// Pupil ray-trace sampling resolution `pupil_grid_n x pupil_grid_n` (default `31`).
    pub pupil_grid_n: usize,
    /// Number of Zernike modes to fit (`16` for OSA/ANSI `Z_0..=Z_15`).
    pub zernike_terms: usize,
    /// Zernike indexing convention (default `OsaAnsi`).
    pub zernike_convention: ZernikeConvention,
    /// FFT MTF evaluation options (`wavelength_m` and optionally `f_number` are synchronized).
    pub mtf_options: MtfOptions,
    /// When `true` (default), override `mtf_options.f_number` with the traced system's working F/#.
    pub sync_mtf_f_number: bool,
    /// Optional explicit FE surface extraction frame (`None` auto-detects from mesh and displacement).
    pub surface_frame: Option<FeSurfaceFrame>,
    /// Snapshot index to evaluate (`None` selects the final frame of `case_result`).
    pub frame_index: Option<usize>,
    /// Surface index shifted during active refocusing (`None` selects the final `Image` surface).
    pub refocus_surface_idx: Option<usize>,
    /// Half-range (m) for active image-plane refocusing search (default `0.025` m, clamped to clear neighboring surfaces).
    pub focus_search_half_range_m: f64,
    /// Remove piston and tip/tilt before computing PSF/MTF (default `true`).
    pub remove_piston_tilt_for_mtf: bool,
}

impl Default for StopFeOptions {
    fn default() -> Self {
        Self {
            field_angle_rad: [0.0, 0.0],
            wavelength_m: 632.8e-9,
            t_ref_k: 293.15,
            housing_cte: 0.0,
            surface_grid_n: 65,
            pupil_grid_n: 31,
            zernike_terms: 16,
            zernike_convention: ZernikeConvention::OsaAnsi,
            mtf_options: MtfOptions::default(),
            sync_mtf_f_number: true,
            surface_frame: None,
            frame_index: None,
            refocus_surface_idx: None,
            focus_search_half_range_m: 0.025,
            remove_piston_tilt_for_mtf: true,
        }
    }
}

/// Complete optical quality metrics at one configuration stage (nominal, deformed, or athermalized).
#[derive(Debug, Clone)]
pub struct StopStageEvaluation {
    pub trace: PupilTraceResult,
    pub zernike: ZernikeFit,
    pub mtf: MtfResult,
    /// Piston-removed RMS wavefront error (waves).
    pub rms_wfe_waves: f64,
    /// Piston-removed RMS wavefront error (m).
    pub rms_wfe_m: f64,
    /// Peak-to-valley OPD (waves).
    pub pv_waves: f64,
    /// RMS geometric spot radius at image plane (m).
    pub rms_spot_radius_m: f64,
    /// Defocus Zernike coefficient `Z_4` in waves (OSA/ANSI & Noll share index 4 for Defocus).
    pub defocus_z4_waves: f64,
    /// Marechal approximation Strehl ratio `exp(-(2 * pi * W_rms)^2)`.
    pub strehl_marechal: f64,
    /// Exact 2D FFT PSF Strehl ratio `max(PSF) / max(PSF_ideal)`.
    pub strehl_psf: f64,
    /// Average of tangential and sagittal MTF at half the diffraction cutoff frequency (`0.5 * nu_c`).
    pub mtf_at_half_cutoff_avg: f64,
}

/// Complete coupled FE-to-STOP evaluation comparing nominal, thermally/FE-degraded, and refocused states.
#[derive(Debug, Clone)]
pub struct StopFeReport {
    pub part_name: String,
    pub surface_idx: usize,
    pub temp_delta_k: f64,
    pub eval_temp_k: f64,
    /// Mean FE nodal temperature (K) at target snapshot if multiphysics temperature channel is present.
    pub fe_surface_mean_temp_k: Option<f64>,
    /// Mean FE nodal temperature rise (K) relative to reference snapshot if available.
    pub fe_surface_temp_delta_k: Option<f64>,
    pub surface_frame: FeSurfaceFrame,
    /// Raw normal displacement field `dot(u, n_hat)` interpolated on `[-R, R]^2`.
    pub raw_fe_sag: FeSagGrid,
    /// Vertex-centered FE sag (`raw_fe_sag - axial_despace_m`) attached to `surface_idx`.
    pub surface_fe_sag: FeSagGrid,
    /// Mean/vertex rigid axial displacement along surface normal applied to `surface_idx` vertex (m).
    pub axial_despace_m: f64,
    /// Aperture RMS of `surface_fe_sag` over `u^2 + v^2 <= R^2` (m).
    pub fe_surface_rms_sag_m: f64,
    /// Aperture peak-to-valley of `surface_fe_sag` over `u^2 + v^2 <= R^2` (m).
    pub fe_surface_pv_sag_m: f64,
    /// Signed focus shift along exit ray propagation direction relative to nominal best focus (m).
    pub focal_shift_m: f64,
    /// Axial shift `dz_img` (m) applied to the refocus/image plane to reach minimum RMS WFE.
    pub active_refocus_shift_m: f64,
    /// Effective housing CTE (1/K) corresponding to active refocus compensation stroke.
    pub optimal_housing_cte_estimate: f64,
    pub nominal: StopStageEvaluation,
    pub deformed: StopStageEvaluation,
    pub athermalized: StopStageEvaluation,
    pub deformed_system: OpticalSystem,
    pub athermalized_system: OpticalSystem,
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn normalize3(a: [f64; 3]) -> Option<[f64; 3]> {
    let n = norm3(a);
    if !n.is_finite() || n < 1e-12 {
        None
    } else {
        Some([a[0] / n, a[1] / n, a[2] / n])
    }
}

fn build_orthonormal_frame(
    normal: [f64; 3],
    u_axis: [f64; 3],
    v_axis: [f64; 3],
) -> Result<([f64; 3], [f64; 3], [f64; 3]), String> {
    let n_hat = normalize3(normal).ok_or_else(|| "Surface normal vector is zero or non-finite".to_string())?;

    let u_dot_n = dot3(u_axis, n_hat);
    let u_proj = [
        u_axis[0] - u_dot_n * n_hat[0],
        u_axis[1] - u_dot_n * n_hat[1],
        u_axis[2] - u_dot_n * n_hat[2],
    ];
    let u_hat = normalize3(u_proj).unwrap_or_else(|| {
        let seed = if n_hat[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        normalize3(cross3(seed, n_hat)).unwrap_or([1.0, 0.0, 0.0])
    });

    let v_dot_n = dot3(v_axis, n_hat);
    let v_dot_u = dot3(v_axis, u_hat);
    let v_proj = [
        v_axis[0] - v_dot_n * n_hat[0] - v_dot_u * u_hat[0],
        v_axis[1] - v_dot_n * n_hat[1] - v_dot_u * u_hat[1],
        v_axis[2] - v_dot_n * n_hat[2] - v_dot_u * u_hat[2],
    ];
    let v_hat = normalize3(v_proj)
        .unwrap_or_else(|| normalize3(cross3(n_hat, u_hat)).unwrap_or([0.0, 1.0, 0.0]));

    Ok((u_hat, v_hat, n_hat))
}

#[derive(Clone, Copy)]
struct ProjectedNode {
    u: f64,
    v: f64,
    w: f64,
    dn: f64,
}

fn select_surface_nodes(
    raw: &[ProjectedNode],
    aperture_radius: f64,
) -> Vec<(f64, f64, f64)> {
    // Broad radial window covers full clear aperture plus boundary support for slopes.
    let r_cut = (1.6 * aperture_radius).max(aperture_radius + 0.02);
    let radial: Vec<ProjectedNode> = raw
        .iter()
        .copied()
        .filter(|p| p.u.hypot(p.v) <= r_cut)
        .collect();
    let pool: &[ProjectedNode] = if radial.len() >= 6 { &radial } else { raw };

    // Detect 3D stacked through-thickness layers sharing nearly identical (u, v) coordinates
    // while separated significantly along normal w.
    let bin_size = (0.05 * aperture_radius).max(1e-5);
    let w_stack_tol = (2.0e-3 * aperture_radius).max(2.0e-4);
    let mut bins: HashMap<(i64, i64), (f64, f64)> = HashMap::with_capacity(pool.len());
    let mut is_3d_stacked = false;

    for p in pool {
        let bx = (p.u / bin_size).round() as i64;
        let by = (p.v / bin_size).round() as i64;
        if let Some((w_min, w_max)) = bins.get_mut(&(bx, by)) {
            *w_min = w_min.min(p.w);
            *w_max = w_max.max(p.w);
            if *w_max - *w_min > w_stack_tol {
                is_3d_stacked = true;
                break;
            }
        } else {
            bins.insert((bx, by), (p.w, p.w));
        }
    }

    let chosen: Vec<ProjectedNode> = if is_3d_stacked {
        let slab_tol = (1.5e-3 * aperture_radius).max(1.5e-4);
        let plane_nodes: Vec<ProjectedNode> = pool
            .iter()
            .copied()
            .filter(|p| p.w.abs() <= slab_tol)
            .collect();
        if plane_nodes.len() >= 4 {
            plane_nodes
        } else {
            // Curved 3D solid: retain node closest to w = 0 per local (u, v) column.
            let mut closest: HashMap<(i64, i64), ProjectedNode> = HashMap::with_capacity(pool.len());
            for &p in pool {
                let bx = (p.u / bin_size).round() as i64;
                let by = (p.v / bin_size).round() as i64;
                closest
                    .entry((bx, by))
                    .and_modify(|cur| {
                        if p.w.abs() < cur.w.abs() {
                            *cur = p;
                        }
                    })
                    .or_insert(p);
            }
            closest.into_values().collect()
        }
    } else {
        // Single curved or flat surface sheet: retain all nodes within generous normal envelope.
        let sheet_tol = (0.6 * aperture_radius).max(0.05);
        let in_sheet: Vec<ProjectedNode> = pool
            .iter()
            .copied()
            .filter(|p| p.w.abs() <= sheet_tol)
            .collect();
        if in_sheet.len() >= 3 {
            in_sheet
        } else {
            pool.to_vec()
        }
    };

    // Deduplicate coincident (u, v) nodes cleanly so TPS kernel rows never collide.
    let dedup_tol = (1e-8 * aperture_radius).max(1e-11);
    let mut out: Vec<(f64, f64, f64, f64, usize)> = Vec::with_capacity(chosen.len());
    for p in chosen {
        if let Some(existing) = out
            .iter_mut()
            .find(|e| (e.0 - p.u).hypot(e.1 - p.v) <= dedup_tol)
        {
            if (p.w - existing.2).abs() <= 1e-6 * aperture_radius.max(1e-3) {
                let c = existing.4 as f64;
                existing.0 = (existing.0 * c + p.u) / (c + 1.0);
                existing.1 = (existing.1 * c + p.v) / (c + 1.0);
                existing.3 = (existing.3 * c + p.dn) / (c + 1.0);
                existing.4 += 1;
            } else if p.w.abs() < existing.2.abs() {
                *existing = (p.u, p.v, p.w, p.dn, 1);
            }
        } else {
            out.push((p.u, p.v, p.w, p.dn, 1));
        }
    }

    out.into_iter().map(|(u, v, _, dn, _)| (u, v, dn)).collect()
}

#[inline]
fn eval_poly_terms(xi: f64, eta: f64, m: usize, out: &mut [f64; 6]) {
    out[0] = 1.0;
    if m >= 3 {
        out[1] = xi;
        out[2] = eta;
    }
    if m == 6 {
        out[3] = xi * xi;
        out[4] = xi * eta;
        out[5] = eta * eta;
    }
}

/// Checks full column rank of `m x m` symmetric normal matrix `P^T P` via pivoted elimination.
fn gram_is_well_conditioned(pts_norm: &[(f64, f64)], m: usize) -> bool {
    if pts_norm.len() < m {
        return false;
    }
    let mut g = vec![0.0_f64; m * m];
    let mut phi = [0.0_f64; 6];
    for &(xi, eta) in pts_norm {
        eval_poly_terms(xi, eta, m, &mut phi);
        for r in 0..m {
            for c in 0..m {
                g[r * m + c] += phi[r] * phi[c];
            }
        }
    }

    let mut max_pivot = 0.0_f64;
    let mut min_pivot = f64::INFINITY;
    for k in 0..m {
        let mut piv_row = k;
        let mut piv_val = g[k * m + k].abs();
        for r in (k + 1)..m {
            let v = g[r * m + k].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = r;
            }
        }
        if piv_val < 1e-13 {
            return false;
        }
        if piv_row != k {
            for c in k..m {
                g.swap(k * m + c, piv_row * m + c);
            }
        }
        let diag = g[k * m + k];
        max_pivot = max_pivot.max(diag.abs());
        min_pivot = min_pivot.min(diag.abs());
        for r in (k + 1)..m {
            let factor = g[r * m + k] / diag;
            for c in k..m {
                g[r * m + c] -= factor * g[k * m + c];
            }
        }
    }
    max_pivot > 0.0 && (min_pivot / max_pivot) > 1e-10
}

fn solve_small_dense_linear(a: &mut [f64], b: &mut [f64], m: usize) -> Option<Vec<f64>> {
    for k in 0..m {
        let mut piv_row = k;
        let mut piv_val = a[k * m + k].abs();
        for r in (k + 1)..m {
            let v = a[r * m + k].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = r;
            }
        }
        if !piv_val.is_finite() || piv_val < 1e-14 {
            return None;
        }
        if piv_row != k {
            for c in k..m {
                a.swap(k * m + c, piv_row * m + c);
            }
            b.swap(k, piv_row);
        }
        let diag = a[k * m + k];
        for r in (k + 1)..m {
            let factor = a[r * m + k] / diag;
            a[r * m + k] = 0.0;
            for c in (k + 1)..m {
                a[r * m + c] -= factor * a[k * m + c];
            }
            b[r] -= factor * b[k];
        }
    }
    let mut x = vec![0.0_f64; m];
    for r in (0..m).rev() {
        let mut rhs = b[r];
        for c in (r + 1)..m {
            rhs -= a[r * m + c] * x[c];
        }
        x[r] = rhs / a[r * m + r];
        if !x[r].is_finite() {
            return None;
        }
    }
    Some(x)
}

#[inline]
fn tps_kernel(r2: f64) -> f64 {
    if r2 <= 1e-24 {
        0.0
    } else {
        0.5 * r2 * r2.ln()
    }
}

struct TpsInterpolator {
    centers: Vec<(f64, f64)>,
    weights: Vec<f64>,
    poly_coeffs: Vec<f64>,
    poly_terms: usize,
    inv_radius: f64,
}

impl TpsInterpolator {
    fn fit(samples: &[(f64, f64, f64)], aperture_radius: f64) -> Option<Self> {
        let n = samples.len();
        if n == 0 || n > TPS_GLOBAL_MAX_CENTERS {
            return None;
        }
        let inv_radius = 1.0 / aperture_radius;
        let pts_norm: Vec<(f64, f64)> = samples
            .iter()
            .map(|&(u, v, _)| (u * inv_radius, v * inv_radius))
            .collect();
        let vals: Vec<f64> = samples.iter().map(|&(_, _, f)| f).collect();

        let val_scale = vals
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max)
            .max(1e-12);

        // Try quadratic Poly2 -> affine Poly1 -> constant Poly0 augmentation.
        let candidates: &[usize] = if n >= 6 {
            &[6, 3, 1]
        } else if n >= 3 {
            &[3, 1]
        } else {
            &[1]
        };

        for &m in candidates {
            if !gram_is_well_conditioned(&pts_norm, m) {
                continue;
            }
            let dim = n + m;
            let mut a = Mat::<f64>::zeros(dim, dim);
            let mut rhs = Mat::<f64>::zeros(dim, 1);

            for i in 0..n {
                a[(i, i)] = 1e-11;
                rhs[(i, 0)] = vals[i];
                let (xi, eta) = pts_norm[i];
                for j in (i + 1)..n {
                    let dx = xi - pts_norm[j].0;
                    let dy = eta - pts_norm[j].1;
                    let k = tps_kernel(dx * dx + dy * dy);
                    a[(i, j)] = k;
                    a[(j, i)] = k;
                }
                let mut phi = [0.0_f64; 6];
                eval_poly_terms(xi, eta, m, &mut phi);
                for p in 0..m {
                    a[(i, n + p)] = phi[p];
                    a[(n + p, i)] = phi[p];
                }
            }

            let lu = a.partial_piv_lu();
            let sol = Solve::solve(&lu, &rhs);

            let mut weights = Vec::with_capacity(n);
            let mut ok = true;
            for i in 0..n {
                let w = sol[(i, 0)];
                if !w.is_finite() {
                    ok = false;
                    break;
                }
                weights.push(w);
            }
            if !ok {
                continue;
            }
            let mut poly_coeffs = Vec::with_capacity(m);
            for p in 0..m {
                let c = sol[(n + p, 0)];
                if !c.is_finite() {
                    ok = false;
                    break;
                }
                poly_coeffs.push(c);
            }
            if !ok {
                continue;
            }

            let interp = Self {
                centers: pts_norm.clone(),
                weights,
                poly_coeffs,
                poly_terms: m,
                inv_radius,
            };

            let max_res = samples
                .iter()
                .map(|&(u, v, f)| (interp.eval(u, v) - f).abs())
                .fold(0.0_f64, f64::max);
            if max_res.is_finite() && max_res <= 1e-3 * val_scale + 1e-14 {
                return Some(interp);
            }
        }
        None
    }

    fn eval(&self, u: f64, v: f64) -> f64 {
        let xi = u * self.inv_radius;
        let eta = v * self.inv_radius;
        let mut s = 0.0_f64;
        for (&(cx, cy), &w) in self.centers.iter().zip(self.weights.iter()) {
            let dx = xi - cx;
            let dy = eta - cy;
            s += w * tps_kernel(dx * dx + dy * dy);
        }
        let mut phi = [0.0_f64; 6];
        eval_poly_terms(xi, eta, self.poly_terms, &mut phi);
        for p in 0..self.poly_terms {
            s += self.poly_coeffs[p] * phi[p];
        }
        s
    }
}

/// Weighted local Moving Least Squares (MLS) quadratic / linear / IDW fallback
/// used for very large FE meshes (`N > 1500`) or collinear/sparse node sets.
fn eval_local_mls(samples: &[(f64, f64, f64)], u: f64, v: f64, aperture_radius: f64) -> f64 {
    let n = samples.len();
    if n == 1 {
        return samples[0].2;
    }
    let inv_r = 1.0 / aperture_radius;
    let xi0 = u * inv_r;
    let eta0 = v * inv_r;

    let mut nearest: Vec<(f64, f64, f64, f64)> = samples
        .iter()
        .map(|&(su, sv, sf)| {
            let dx = su * inv_r - xi0;
            let dy = sv * inv_r - eta0;
            (dx * dx + dy * dy, dx, dy, sf)
        })
        .collect();
    let k = n.min(48);
    nearest.sort_by(|a, b| a.0.total_cmp(&b.0));
    if nearest[0].0 < 1e-24 {
        return nearest[0].3;
    }
    let h2 = nearest[k - 1].0.max(1e-6) * 1.25;

    for &m in &[6_usize, 3, 1] {
        if k < m {
            continue;
        }
        let mut ata = vec![0.0_f64; m * m];
        let mut atb = vec![0.0_f64; m];
        let mut phi = [0.0_f64; 6];
        for &(r2, dx, dy, f) in &nearest[..k] {
            let w = (-r2 / h2).exp();
            eval_poly_terms(dx, dy, m, &mut phi);
            for r in 0..m {
                atb[r] += w * phi[r] * f;
                for c in 0..m {
                    ata[r * m + c] += w * phi[r] * phi[c];
                }
            }
        }
        for d in 0..m {
            ata[d * m + d] += 1e-12;
        }
        if let Some(sol) = solve_small_dense_linear(&mut ata, &mut atb, m) {
            return sol[0];
        }
    }

    // Shepard inverse-distance weighted fallback.
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for &(r2, _, _, f) in &nearest[..k] {
        let w = 1.0 / (r2 + 1e-18);
        num += w * f;
        den += w;
    }
    num / den.max(1e-30)
}

/// Projects 3D FE structural nodal displacements `(x, y, z) -> (dx, dy, dz)` on a face defined
/// by `(surface_plane_origin, normal, u_axis, v_axis)` onto a uniform `grid_n x grid_n` [`FeSagGrid`]
/// spanning `[-aperture_radius, +aperture_radius]^2` using 2D Thin-Plate Spline + quadratic polynomial
/// augmentation (`[1, u, v, u^2, u v, v^2]`), with local quadratic MLS fallback for large meshes.
pub fn extract_surface_sag_grid_from_fe(
    fe_mesh_nodes: &[[f64; 3]],
    displacements: &[[f64; 3]],
    surface_plane_origin: [f64; 3],
    normal: [f64; 3],
    u_axis: [f64; 3],
    v_axis: [f64; 3],
    aperture_radius: f64,
    grid_n: usize,
) -> Result<FeSagGrid, String> {
    if fe_mesh_nodes.is_empty() {
        return Err("fe_mesh_nodes must not be empty".into());
    }
    if fe_mesh_nodes.len() != displacements.len() {
        return Err(format!(
            "fe_mesh_nodes len {} does not match displacements len {}",
            fe_mesh_nodes.len(),
            displacements.len()
        ));
    }
    if !aperture_radius.is_finite() || aperture_radius <= 0.0 {
        return Err(format!(
            "aperture_radius must be finite and positive, got {aperture_radius}"
        ));
    }
    if grid_n < 2 {
        return Err(format!("grid_n must be >= 2, got {grid_n}"));
    }

    let (u_hat, v_hat, n_hat) = build_orthonormal_frame(normal, u_axis, v_axis)?;

    let mut projected = Vec::with_capacity(fe_mesh_nodes.len());
    for (&pos, &disp) in fe_mesh_nodes.iter().zip(displacements.iter()) {
        if !(pos[0].is_finite()
            && pos[1].is_finite()
            && pos[2].is_finite()
            && disp[0].is_finite()
            && disp[1].is_finite()
            && disp[2].is_finite())
        {
            continue;
        }
        let rel = sub3(pos, surface_plane_origin);
        projected.push(ProjectedNode {
            u: dot3(rel, u_hat),
            v: dot3(rel, v_hat),
            w: dot3(rel, n_hat),
            dn: dot3(disp, n_hat),
        });
    }
    if projected.is_empty() {
        return Err("No finite FE nodes/displacements supplied".into());
    }

    let surface_pts = select_surface_nodes(&projected, aperture_radius);
    if surface_pts.is_empty() {
        return Err("Failed to select surface nodes near optical plane".into());
    }

    let tps = TpsInterpolator::fit(&surface_pts, aperture_radius);

    let mut dz = Vec::with_capacity(grid_n * grid_n);
    let step = (2.0 * aperture_radius) / (grid_n - 1) as f64;
    for j in 0..grid_n {
        let v = -aperture_radius + step * j as f64;
        for i in 0..grid_n {
            let u = -aperture_radius + step * i as f64;
            let val = match &tps {
                Some(interp) => interp.eval(u, v),
                None => eval_local_mls(&surface_pts, u, v, aperture_radius),
            };
            dz.push(val);
        }
    }

    FeSagGrid::new(grid_n, grid_n, aperture_radius, aperture_radius, dz)
}

fn find_mesh_visual<'a>(
    res: &'a CaseResult,
    part_name: &str,
) -> Result<(NodeSrc, &'a [i32]), String> {
    let target = part_name.trim();
    let mut available = Vec::new();
    let mut ci_match: Option<(NodeSrc, &[i32])> = None;

    for vis in &res.visuals {
        if let Visual::Mesh {
            src, nodes, name, ..
        } = vis
        {
            if name == target {
                return Ok((*src, nodes.as_slice()));
            }
            if name.eq_ignore_ascii_case(target) && ci_match.is_none() {
                ci_match = Some((*src, nodes.as_slice()));
            }
            available.push(name.clone());
        }
    }

    if let Some(found) = ci_match {
        return Ok(found);
    }

    Err(format!(
        "FE mesh part '{part_name}' not found in CaseResult visuals (available meshes: {available:?})"
    ))
}

fn read_node_pos_temp(snap: &Snapshot, src: NodeSrc, id: usize) -> Option<([f64; 3], Option<f64>)> {
    match src {
        NodeSrc::Global => snap
            .nodes
            .get(id)
            .map(|p| ([p[0] as f64, p[1] as f64, p[2] as f64], None)),
        NodeSrc::Mp(m) => snap.mp.get(m).and_then(|v| v.get(id)).map(|p| {
            let t = p[3] as f64;
            (
                [p[0] as f64, p[1] as f64, p[2] as f64],
                if t.is_finite() { Some(t) } else { None },
            )
        }),
    }
}

/// Extracts undeformed nodal coordinates, nodal displacements `u = x_target - x_ref`, and
/// optional nodal temperatures (for multiphysics thermo-elastic parts) for `part_name`.
pub fn extract_part_nodes_and_displacements(
    case_result: &CaseResult,
    part_name: &str,
    frame_index: Option<usize>,
) -> Result<(Vec<[f64; 3]>, Vec<[f64; 3]>, Option<Vec<f64>>, Option<Vec<f64>>), String> {
    if case_result.frames.is_empty() {
        return Err("CaseResult contains no snapshot frames".into());
    }
    let idx_target = match frame_index {
        Some(idx) if idx < case_result.frames.len() => idx,
        Some(idx) => {
            return Err(format!(
                "frame_index {idx} out of bounds for {} frames",
                case_result.frames.len()
            ))
        }
        None => case_result.frames.len() - 1,
    };

    let (src, node_ids) = find_mesh_visual(case_result, part_name)?;
    if node_ids.is_empty() {
        return Err(format!("FE mesh part '{part_name}' has zero nodes"));
    }
    let snap_ref = &case_result.frames[0];
    let snap_cur = &case_result.frames[idx_target];

    let mut nodes = Vec::with_capacity(node_ids.len());
    let mut displacements = Vec::with_capacity(node_ids.len());
    let mut temps_ref = Vec::with_capacity(node_ids.len());
    let mut temps_cur = Vec::with_capacity(node_ids.len());
    let mut has_temps = true;

    for &raw_id in node_ids {
        if raw_id < 0 {
            continue;
        }
        let id = raw_id as usize;
        let (p0, t0) = read_node_pos_temp(snap_ref, src, id).ok_or_else(|| {
            format!("Missing reference node index {id} in snapshot 0 for '{part_name}'")
        })?;
        let (p1, t1) = read_node_pos_temp(snap_cur, src, id).ok_or_else(|| {
            format!("Missing deformed node index {id} in snapshot {idx_target} for '{part_name}'")
        })?;
        nodes.push(p0);
        displacements.push(sub3(p1, p0));
        match (t0, t1) {
            (Some(a), Some(b)) => {
                temps_ref.push(a);
                temps_cur.push(b);
            }
            _ => {
                has_temps = false;
            }
        }
    }

    if nodes.is_empty() {
        return Err(format!("No valid non-negative node ids for '{part_name}'"));
    }

    if has_temps {
        Ok((nodes, displacements, Some(temps_ref), Some(temps_cur)))
    } else {
        Ok((nodes, displacements, None, None))
    }
}

fn auto_detect_surface_frame(
    nodes: &[[f64; 3]],
    displacements: &[[f64; 3]],
    aperture_radius: f64,
) -> FeSurfaceFrame {
    let mut min_c = [f64::INFINITY; 3];
    let mut max_c = [f64::NEG_INFINITY; 3];
    for p in nodes {
        for a in 0..3 {
            min_c[a] = min_c[a].min(p[a]);
            max_c[a] = max_c[a].max(p[a]);
        }
    }
    let spans = [
        (max_c[0] - min_c[0]).max(0.0),
        (max_c[1] - min_c[1]).max(0.0),
        (max_c[2] - min_c[2]).max(0.0),
    ];
    let mids = [
        0.5 * (min_c[0] + max_c[0]),
        0.5 * (min_c[1] + max_c[1]),
        0.5 * (min_c[2] + max_c[2]),
    ];

    let mut axes = [0usize, 1, 2];
    axes.sort_by(|&a, &b| spans[b].total_cmp(&spans[a]));
    let a_max = axes[0];
    let a_mid = axes[1];
    let a_min = axes[2];

    // Elongated optical barrel/metering segment (e.g. LiDAR OpticalBarrel along +x):
    // choose the axis longest dimension and pick the free end with larger displacement.
    let axis_idx = if spans[a_max] > 1.8 * spans[a_mid].max(1e-9) {
        a_max
    } else if spans[2] <= spans[a_min] * 1.1 || (spans[0] - spans[1]).abs() <= 0.25 * spans[0].max(spans[1]).max(1e-9) {
        // Default axisymmetric optical wafer / lens / mirror convention: optical axis along z.
        2
    } else {
        a_min
    };

    let end_tol = (0.08 * spans[axis_idx]).max(1e-5);
    let mut sum_hi = 0.0_f64;
    let mut cnt_hi = 0usize;
    let mut sum_lo = 0.0_f64;
    let mut cnt_lo = 0usize;
    for (p, u) in nodes.iter().zip(displacements.iter()) {
        let umag = norm3(*u);
        if (max_c[axis_idx] - p[axis_idx]) <= end_tol {
            sum_hi += umag;
            cnt_hi += 1;
        }
        if (p[axis_idx] - min_c[axis_idx]) <= end_tol {
            sum_lo += umag;
            cnt_lo += 1;
        }
    }
    let mean_hi = if cnt_hi > 0 { sum_hi / cnt_hi as f64 } else { 0.0 };
    let mean_lo = if cnt_lo > 0 { sum_lo / cnt_lo as f64 } else { 0.0 };
    let use_hi = mean_hi >= mean_lo;

    let mut origin = mids;
    origin[axis_idx] = if use_hi { max_c[axis_idx] } else { min_c[axis_idx] };
    let mut normal = [0.0; 3];
    normal[axis_idx] = if use_hi { 1.0 } else { -1.0 };

    let (u_axis, v_axis) = match axis_idx {
        0 => ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        1 => ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        _ => ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
    };

    FeSurfaceFrame {
        origin,
        normal,
        u_axis,
        v_axis,
        aperture_radius: aperture_radius.max(1e-5),
    }
}

fn aperture_sag_stats(
    grid: &FeSagGrid,
    aperture_radius: f64,
) -> (f64, f64) {
    let n = 33usize;
    let r2_lim = aperture_radius * aperture_radius;
    let mut sum_sq = 0.0_f64;
    let mut count = 0usize;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;

    for j in 0..n {
        let y = -aperture_radius + 2.0 * aperture_radius * (j as f64 + 0.5) / n as f64;
        for i in 0..n {
            let x = -aperture_radius + 2.0 * aperture_radius * (i as f64 + 0.5) / n as f64;
            if x * x + y * y <= r2_lim {
                let val = grid.eval_with_grad(x, y).0;
                sum_sq += val * val;
                min_v = min_v.min(val);
                max_v = max_v.max(val);
                count += 1;
            }
        }
    }
    if count == 0 {
        (0.0, 0.0)
    } else {
        ((sum_sq / count as f64).sqrt(), max_v - min_v)
    }
}

fn mean_face_temperature(
    nodes: &[[f64; 3]],
    temps: Option<&[f64]>,
    frame: &FeSurfaceFrame,
) -> Option<f64> {
    let ts = temps?;
    let n_hat = normalize3(frame.normal)?;
    let slab = (0.05 * frame.aperture_radius).max(1e-3);
    let r_lim = 1.6 * frame.aperture_radius;
    let mut sum = 0.0_f64;
    let mut cnt = 0usize;
    for (p, &t) in nodes.iter().zip(ts.iter()) {
        let rel = sub3(*p, frame.origin);
        let w = dot3(rel, n_hat).abs();
        let u_tan = norm3([
            rel[0] - dot3(rel, n_hat) * n_hat[0],
            rel[1] - dot3(rel, n_hat) * n_hat[1],
            rel[2] - dot3(rel, n_hat) * n_hat[2],
        ]);
        if w <= slab && u_tan <= r_lim {
            sum += t;
            cnt += 1;
        }
    }
    if cnt > 0 {
        Some(sum / cnt as f64)
    } else {
        let m = ts.len();
        if m > 0 {
            Some(ts.iter().sum::<f64>() / m as f64)
        } else {
            None
        }
    }
}

fn evaluate_stage(
    sys: &OpticalSystem,
    temp_k: f64,
    options: &StopFeOptions,
    f_number_override: Option<f64>,
) -> Result<StopStageEvaluation, String> {
    let trace = sys.trace_pupil_grid(
        options.field_angle_rad,
        options.wavelength_m,
        temp_k,
        options.pupil_grid_n,
        None,
    )?;
    let zernike = fit_zernike(
        &trace.samples,
        options.zernike_terms,
        options.zernike_convention,
        true,
    )?;
    let mut mtf_opts = options.mtf_options;
    mtf_opts.wavelength_m = options.wavelength_m;
    if let Some(fnum) = f_number_override.filter(|v| v.is_finite() && *v > 0.0) {
        mtf_opts.f_number = fnum.max(0.25);
    } else if options.sync_mtf_f_number {
        if let Some(fnum) = trace.f_number.filter(|v| v.is_finite() && *v > 0.0) {
            mtf_opts.f_number = fnum.max(0.25);
        }
    }
    let mtf = compute_mtf_from_zernike(&zernike, mtf_opts, options.remove_piston_tilt_for_mtf)?;
    let ns = mtf.curve.mtf_tangential.len();
    let mid = ns / 2;
    let mtf_at_half_cutoff_avg = if ns > 0 {
        0.5 * (mtf.curve.mtf_tangential[mid] + mtf.curve.mtf_sagittal[mid])
    } else {
        0.0
    };

    Ok(StopStageEvaluation {
        rms_wfe_waves: trace.rms_wfe_waves,
        rms_wfe_m: trace.rms_wfe_m,
        pv_waves: trace.pv_waves,
        rms_spot_radius_m: trace.rms_spot_radius_m,
        defocus_z4_waves: zernike.coeff(4).unwrap_or(0.0),
        strehl_marechal: marechal_strehl(trace.rms_wfe_waves),
        strehl_psf: mtf.strehl_psf,
        mtf_at_half_cutoff_avg,
        trace,
        zernike,
        mtf,
    })
}

fn exit_propagation_sign(sys: &OpticalSystem, up_to_idx: usize) -> f64 {
    let mut sign = 1.0_f64;
    for (idx, s) in sys.surfaces.iter().enumerate() {
        if idx >= up_to_idx {
            break;
        }
        if s.interaction == SurfaceInteraction::Reflect {
            sign = -sign;
        }
    }
    sign
}

fn safe_refocus_bounds(
    sys: &OpticalSystem,
    refocus_idx: usize,
    half_range: f64,
    exit_sign: f64,
) -> (f64, f64) {
    let z_ref = sys.surfaces[refocus_idx].z_vertex;
    let mut dz_lo = -half_range.abs();
    let mut dz_hi = half_range.abs();

    if refocus_idx > 0 {
        let z_prev = sys.surfaces[refocus_idx - 1].z_vertex;
        let gap = (z_ref - z_prev) * exit_sign;
        if gap > 1e-6 {
            let max_toward_prev = 0.75 * gap;
            if exit_sign > 0.0 {
                dz_lo = dz_lo.max(-max_toward_prev);
            } else {
                dz_hi = dz_hi.min(max_toward_prev);
            }
        }
    }
    if dz_hi <= dz_lo {
        let span = half_range.abs().max(1e-4);
        (-0.5 * span, 0.5 * span)
    } else {
        (dz_lo, dz_hi)
    }
}

fn optimize_refocus_shift(
    sys: &OpticalSystem,
    refocus_idx: usize,
    wavelength_m: f64,
    temp_k: f64,
    field_angle_rad: [f64; 2],
    pupil_grid: usize,
    dz_lo: f64,
    dz_hi: f64,
) -> f64 {
    let eval_wfe = |dz: f64| -> f64 {
        let mut trial = sys.clone();
        trial.surfaces[refocus_idx].z_vertex = sys.surfaces[refocus_idx].z_vertex + dz;
        trial
            .trace_pupil_grid(field_angle_rad, wavelength_m, temp_k, pupil_grid, None)
            .map(|r| r.rms_wfe_waves)
            .unwrap_or(1e9)
    };

    // Coarse scan first so narrow defocus minima inside a wide search range are always bracketed.
    let n_coarse = 25usize;
    let mut best_k = 0usize;
    let mut best_val = f64::INFINITY;
    let mut grid_dz = Vec::with_capacity(n_coarse);
    for k in 0..n_coarse {
        let dz = dz_lo + (dz_hi - dz_lo) * (k as f64) / ((n_coarse - 1) as f64);
        let val = eval_wfe(dz);
        if val < best_val {
            best_val = val;
            best_k = k;
        }
        grid_dz.push(dz);
    }

    let left = grid_dz[best_k.saturating_sub(1)];
    let right = grid_dz[(best_k + 1).min(n_coarse - 1)];
    let (mut a, mut b) = if (right - left).abs() > 1e-12 {
        (left, right)
    } else {
        (dz_lo, dz_hi)
    };

    let inv_phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut c = b - inv_phi * (b - a);
    let mut d = a + inv_phi * (b - a);
    let mut fc = eval_wfe(c);
    let mut fd = eval_wfe(d);
    for _ in 0..64 {
        if (b - a).abs() < 1e-11 {
            break;
        }
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - inv_phi * (b - a);
            fc = eval_wfe(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + inv_phi * (b - a);
            fd = eval_wfe(d);
        }
    }
    let mid = 0.5 * (a + b);
    let fmid = eval_wfe(mid);
    let zero_val = eval_wfe(0.0);
    if zero_val < fmid && zero_val <= best_val {
        0.0
    } else {
        mid
    }
}

fn infer_optical_t_ref(sys: &OpticalSystem, default_t_ref: f64) -> f64 {
    for s in &sys.surfaces {
        if !matches!(
            s.material_after,
            OpticalMaterial::Vacuum | OpticalMaterial::Air
        ) {
            return s.material_after.t_ref_k();
        }
    }
    default_t_ref
}

/// Evaluates coupled thermo-elastic FE -> STOP optical performance using default [`StopFeOptions`].
pub fn evaluate_stop_from_fe_result(
    case_result: &CaseResult,
    part_name: &str,
    optical_system: &OpticalSystem,
    surface_idx: usize,
    temp_delta_k: f64,
) -> Result<StopFeReport, String> {
    let mut opts = StopFeOptions::default();
    opts.t_ref_k = infer_optical_t_ref(optical_system, opts.t_ref_k);
    evaluate_stop_from_fe_result_with_options(
        case_result,
        part_name,
        optical_system,
        surface_idx,
        temp_delta_k,
        &opts,
    )
}

/// Evaluates coupled thermo-elastic FE -> STOP optical performance with explicit [`StopFeOptions`].
pub fn evaluate_stop_from_fe_result_with_options(
    case_result: &CaseResult,
    part_name: &str,
    optical_system: &OpticalSystem,
    surface_idx: usize,
    temp_delta_k: f64,
    options: &StopFeOptions,
) -> Result<StopFeReport, String> {
    if optical_system.surfaces.is_empty() {
        return Err("OpticalSystem contains no surfaces".into());
    }
    if surface_idx >= optical_system.surfaces.len() {
        return Err(format!(
            "surface_idx {surface_idx} out of bounds for {} optical surfaces",
            optical_system.surfaces.len()
        ));
    }

    let (nodes, displacements, temps_ref, temps_cur) =
        extract_part_nodes_and_displacements(case_result, part_name, options.frame_index)?;

    let surface_aperture = optical_system.surfaces[surface_idx].semi_diameter.max(1e-5);
    let surface_frame = options
        .surface_frame
        .unwrap_or_else(|| auto_detect_surface_frame(&nodes, &displacements, surface_aperture));

    let fe_surface_mean_temp_k =
        mean_face_temperature(&nodes, temps_cur.as_deref(), &surface_frame);
    let fe_surface_temp_delta_k = match (
        fe_surface_mean_temp_k,
        mean_face_temperature(&nodes, temps_ref.as_deref(), &surface_frame),
    ) {
        (Some(t1), Some(t0)) => Some(t1 - t0),
        _ => None,
    };

    let eff_dt_k = if temp_delta_k.is_finite() {
        temp_delta_k
    } else if let Some(dt_fe) = fe_surface_temp_delta_k {
        dt_fe
    } else {
        return Err("temp_delta_k is non-finite and FE mesh carries no temperature field".into());
    };
    let eval_temp_k = options.t_ref_k + eff_dt_k;

    let raw_fe_sag = extract_surface_sag_grid_from_fe(
        &nodes,
        &displacements,
        surface_frame.origin,
        surface_frame.normal,
        surface_frame.u_axis,
        surface_frame.v_axis,
        surface_frame.aperture_radius,
        options.surface_grid_n,
    )?;

    // Separate vertex rigid axial piston into `axial_displacements[surface_idx]` so the
    // surface's vertex coordinate `z_vertex` tracks FE translation without double-counting sag.
    let axial_despace_m = raw_fe_sag.eval_with_grad(0.0, 0.0).0;
    let centered_dz: Vec<f64> = raw_fe_sag
        .dz
        .iter()
        .map(|&v| v - axial_despace_m)
        .collect();
    let surface_fe_sag = FeSagGrid::new(
        raw_fe_sag.nx,
        raw_fe_sag.ny,
        raw_fe_sag.half_width_x,
        raw_fe_sag.half_width_y,
        centered_dz,
    )?;
    let (fe_surface_rms_sag_m, fe_surface_pv_sag_m) =
        aperture_sag_stats(&surface_fe_sag, surface_frame.aperture_radius);

    let n_surf = optical_system.surfaces.len();
    let mut axial_disps = vec![0.0_f64; n_surf];
    axial_disps[surface_idx] = axial_despace_m;
    let mut fe_sags: Vec<Option<FeSagGrid>> = vec![None; n_surf];
    fe_sags[surface_idx] = Some(surface_fe_sag.clone());

    let deformed_system = optical_system.with_thermal_structural(
        eff_dt_k,
        &axial_disps,
        &fe_sags,
        options.housing_cte,
    );

    let nominal = evaluate_stage(optical_system, options.t_ref_k, options, None)?;
    let ref_fnum = if options.sync_mtf_f_number {
        nominal.trace.f_number
    } else {
        None
    };
    let deformed = evaluate_stage(&deformed_system, eval_temp_k, options, ref_fnum)?;

    let refocus_idx = options.refocus_surface_idx.unwrap_or_else(|| {
        optical_system
            .surfaces
            .iter()
            .rposition(|s| s.interaction == SurfaceInteraction::Image)
            .unwrap_or(n_surf - 1)
    });
    if refocus_idx >= n_surf {
        return Err(format!(
            "refocus_surface_idx {refocus_idx} out of bounds for {n_surf} surfaces"
        ));
    }

    let exit_sign = exit_propagation_sign(optical_system, refocus_idx);
    let search_half = if options.focus_search_half_range_m > 0.0 {
        options.focus_search_half_range_m
    } else {
        0.02 * nominal.trace.paraxial_efl_m.unwrap_or(0.5).abs().max(0.05)
    };
    let refocus_pupil = options.pupil_grid_n.clamp(9, 41);

    let (nom_lo, nom_hi) = safe_refocus_bounds(optical_system, refocus_idx, search_half, exit_sign);
    let dz_best_nom = optimize_refocus_shift(
        optical_system,
        refocus_idx,
        options.wavelength_m,
        options.t_ref_k,
        options.field_angle_rad,
        refocus_pupil,
        nom_lo,
        nom_hi,
    );
    let z_best_nom = optical_system.surfaces[refocus_idx].z_vertex + dz_best_nom;

    let (def_lo, def_hi) = safe_refocus_bounds(&deformed_system, refocus_idx, search_half, exit_sign);
    let dz_best_def = optimize_refocus_shift(
        &deformed_system,
        refocus_idx,
        options.wavelength_m,
        eval_temp_k,
        options.field_angle_rad,
        refocus_pupil,
        def_lo,
        def_hi,
    );
    let z_best_def = deformed_system.surfaces[refocus_idx].z_vertex + dz_best_def;
    let focal_shift_m = exit_sign * (z_best_def - z_best_nom);

    let mut athermalized_system = deformed_system.clone();
    athermalized_system.surfaces[refocus_idx].z_vertex = z_best_def;
    let athermalized = evaluate_stage(&athermalized_system, eval_temp_k, options, ref_fnum)?;

    let z_span = (optical_system.surfaces[n_surf - 1].z_vertex - optical_system.surfaces[0].z_vertex)
        .abs()
        .max(1e-6);
    let optimal_housing_cte_estimate = if eff_dt_k.abs() > 1e-6 {
        options.housing_cte + (z_best_def - optical_system.surfaces[refocus_idx].z_vertex) / (z_span * eff_dt_k)
    } else {
        options.housing_cte
    };

    Ok(StopFeReport {
        part_name: part_name.to_string(),
        surface_idx,
        temp_delta_k: eff_dt_k,
        eval_temp_k,
        fe_surface_mean_temp_k,
        fe_surface_temp_delta_k,
        surface_frame,
        raw_fe_sag,
        surface_fe_sag,
        axial_despace_m,
        fe_surface_rms_sag_m,
        fe_surface_pv_sag_m,
        focal_shift_m,
        active_refocus_shift_m: dz_best_def,
        optimal_housing_cte_estimate,
        nominal,
        deformed,
        athermalized,
        deformed_system,
        athermalized_system,
    })
}

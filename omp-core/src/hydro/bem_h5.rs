//! Pure-Rust exporter from 3D Panel BEM (`crate::hydro::bem`) to HydroChrono / BEMIO `.h5`
//! format using [`crate::hdf5::Hdf5Writer`] (zero external HDF5 C library required).
//!
//! # Physics & Sign Conventions
//! - Time-harmonic convention: $\operatorname{Re}[\cdot\,e^{+i\omega t}]$, calm free surface at $z = 0$, $+z$ up,
//!   incident wave elevation $\eta(x, y, t) = \cos(\nu(x\cos\beta + y\sin\beta) - \omega t)$.
//! - Cummins radiation impulse response function (Cummins, 1962; Ogilvie, 1964):
//!   $$K_{ij}(t) = \frac{2}{\pi} \int_0^\infty B_{ij}(\omega)\cos(\omega t)\,d\omega, \qquad
//!     B_{ij}(\omega) = \int_0^\infty K_{ij}(t)\cos(\omega t)\,dt$$
//!   evaluated via analytical piecewise-linear Filon cosine quadrature (Filon, 1928) so high-frequency
//!   oscillatory tails ($\Delta\omega\,t \gtrsim 1$) and the $t \to 0$ limit remain accurate without
//!   aliasing or $0/0$ cancellation.
//! - Wave excitation impulse response function:
//!   $$f_i(\tau) = \frac{1}{\pi} \int_0^\infty \left[\operatorname{Re}(X_i(\omega))\cos(\omega\tau)
//!     - \operatorname{Im}(X_i(\omega))\sin(\omega\tau)\right] d\omega$$
//! - BEMIO HDF5 non-dimensionalization (matching `seastack::hydro_io::H5FileInfo`):
//!   - `/simulation_parameters/{rho, g, water_depth, w, T, wave_dir, scaled}`
//!   - `/body1/properties/{disp_vol, cg, cb, body_number, dof, dof_start, dof_end, name}`
//!   - `/body1/hydro_coeffs/linear_restoring_stiffness`: $C_{\text{hs}} / (\rho g)$ (`[6, 6]`)
//!   - `/body1/hydro_coeffs/added_mass/inf_freq`: $A_\infty / \rho$ (`[6, 6]`)
//!   - `/body1/hydro_coeffs/added_mass/all`: $A(\omega) / \rho$ (`[6, 6, n_freq]`)
//!   - `/body1/hydro_coeffs/radiation_damping/all`: $B(\omega) / \rho$ (`[6, 6, n_freq]`)
//!   - `/body1/hydro_coeffs/radiation_damping/impulse_response_fun/{t, K}`: $K(t) / \rho$ (`[6, 6, n_rirf_t]`)
//!   - `/body1/hydro_coeffs/excitation/{mag, phase, re, im}`: $|X|/(\rho g)$, $\arg X$, $\operatorname{Re} X/(\rho g)$, $\operatorname{Im} X/(\rho g)$ (`[6, 1, n_freq]`)
//!   - `/body1/hydro_coeffs/excitation/impulse_response_fun/{t, f}`: $f(\tau)/(\rho g)$ (`[6, 1, n_exc_t]`)
//!
//! # References
//! - Cummins, W. E. (1962). The impulse response function and ship motions. *Schiffstechnik* 9, 101–109.
//! - Ogilvie, T. F. (1964). Recent progress toward the understanding and prediction of ship motions.
//!   *5th Symp. Naval Hydrodynamics*, 3–128.
//! - Filon, L. N. G. (1928). On a quadrature formula for trigonometric integrals. *Proc. Roy. Soc. Edinburgh* 49, 38–47.
//! - Newman, J. N. (1977). *Marine Hydrodynamics*. MIT Press.

use crate::hdf5::{AttrValue, DType, Hdf5Writer};
use crate::hydro::bem::{
    BemConfig, BemFreqPoint, BemResult, HydrostaticsResult, WettedMesh, solve_bem,
};
use num_complex::Complex64;
use std::f64::consts::PI;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

const RHO_DEFAULT: f64 = 1025.0;
const GRAVITY_DEFAULT: f64 = 9.80665;
static TMP_H5_SEQ: AtomicU64 = AtomicU64::new(0);

/// Options governing HydroChrono / BEMIO `.h5` export from `omp::hydro::bem` outputs.
#[derive(Clone, Debug)]
pub struct BemioExportOptions {
    /// HDF5 group name for the body (default `"body1"`).
    pub body_name: String,
    /// Optional water density override `[kg/m^3]`. When `None`, inferred from `hydrostatics`.
    pub rho: Option<f64>,
    /// Optional gravitational acceleration override `[m/s^2]`. When `None`, inferred from `hydrostatics`.
    pub g: Option<f64>,
    /// Water depth `[m]`. `None` or non-finite writes `"infinite"` (deep water, matching `bem`).
    pub water_depth: Option<f64>,
    /// Optional center of gravity / hydrodynamic reference point `[m]`. When `None`, inferred from `hydrostatics`.
    pub cg: Option<[f64; 3]>,
    /// Incident wave propagation heading `[deg]` for the exported excitation block (default `0.0`).
    pub wave_heading_deg: f64,
    /// End time `[s]` for radiation IRF $K(t)$ (default `30.0`).
    pub rirf_t_end: f64,
    /// Time step `[s]` for radiation IRF $K(t)$ (default `0.025`).
    pub rirf_dt: f64,
    /// Half-width `[s]` for symmetric excitation IRF $f(\tau)$ on `[-t_end, +t_end]` (default `30.0`).
    pub exc_irf_t_end: f64,
    /// Time step `[s]` for excitation IRF $f(\tau)$ (default `0.05`).
    pub exc_irf_dt: f64,
    /// If `true`, export direct diffraction excitation `excitation_direct`; otherwise `excitation_haskind` (default `false`).
    pub use_direct_excitation: bool,
    /// If `true` and `bem_result` lacks an `omega = inf` point, run one $\omega = \infty$ Rankine solve on `mesh` (default `true`).
    pub compute_missing_a_inf: bool,
    /// If `true` (default), append a smooth $C^1$ high-frequency $\omega^{-4}$ roll-off tail above
    /// `omega_max` before computing Cummins RIRF $K(t)$ to eliminate Gibbs ringing from band truncation.
    pub high_freq_tail: bool,
}

impl Default for BemioExportOptions {
    fn default() -> Self {
        Self {
            body_name: "body1".to_string(),
            rho: None,
            g: None,
            water_depth: None,
            cg: None,
            wave_heading_deg: 0.0,
            rirf_t_end: 30.0,
            rirf_dt: 0.025,
            exc_irf_t_end: 30.0,
            exc_irf_dt: 0.05,
            use_direct_excitation: false,
            compute_missing_a_inf: true,
            high_freq_tail: true,
        }
    }
}

/// Summary metadata returned after exporting a BEMIO `.h5` file.
#[derive(Clone, Debug)]
pub struct BemioExportSummary {
    pub rho: f64,
    pub g: f64,
    pub cg: [f64; 3],
    pub n_freqs: usize,
    pub n_rirf_times: usize,
    pub n_exc_times: usize,
}

/// Computes the Cummins radiation impulse response function
/// $$K_{ij}(t) = \frac{2}{\pi} \int_0^\infty B_{ij}(\omega)\cos(\omega t)\,d\omega$$
/// for all 6x6 DOF pairs using piecewise-linear Filon cosine quadrature.
///
/// If `omegas[0] > 0.0`, the zero-frequency radiation damping limit $B_{ij}(0) = 0$ is prepended
/// linearly across $[0, \omega_0]$. `omegas` must be non-empty, finite, non-negative, and strictly
/// increasing, with `b_matrix.len() == omegas.len()`.
pub fn compute_cummins_rirf(
    omegas: &[f64],
    b_matrix: &[[[f64; 6]; 6]],
    times: &[f64],
) -> Result<Vec<[[f64; 6]; 6]>, String> {
    validate_omega_grid(omegas, b_matrix.len())?;
    if times.is_empty() {
        return Err("compute_cummins_rirf: times must not be empty".into());
    }
    if times.iter().any(|t| !t.is_finite()) {
        return Err("compute_cummins_rirf: times must be finite".into());
    }

    let (w_ext, b_ext) = prepend_zero_freq_damping(omegas, b_matrix);
    let mut out = vec![[[0.0_f64; 6]; 6]; times.len()];
    let scale = 2.0 / PI;

    for (ti, &t) in times.iter().enumerate() {
        for m in 0..(w_ext.len() - 1) {
            let a = w_ext[m];
            let b = w_ext[m + 1];
            let h = b - a;
            if h <= 0.0 {
                continue;
            }
            let (w_mid, w_diff) = filon_cos_weights(a, b, t);
            for i in 0..6 {
                for j in 0..6 {
                    let f0 = b_ext[m][i][j];
                    let f1 = b_ext[m + 1][i][j];
                    let f_mid = 0.5 * (f0 + f1);
                    let df = f1 - f0;
                    out[ti][i][j] += scale * (f_mid * w_mid + df * w_diff);
                }
            }
        }
    }

    Ok(out)
}

/// Evaluates the inverse Cummins cosine transform
/// $$B_{ij}(\omega) = \int_0^\infty K_{ij}(t)\cos(\omega t)\,dt$$
/// via piecewise-linear Filon cosine quadrature to verify consistency of `compute_cummins_rirf`.
pub fn invert_cummins_rirf(
    times: &[f64],
    rirf: &[[[f64; 6]; 6]],
    omegas: &[f64],
) -> Result<Vec<[[f64; 6]; 6]>, String> {
    if times.len() < 2 {
        return Err("invert_cummins_rirf: times must contain at least 2 points".into());
    }
    if rirf.len() != times.len() {
        return Err(format!(
            "invert_cummins_rirf: rirf len {} != times len {}",
            rirf.len(),
            times.len()
        ));
    }
    for w in times.windows(2) {
        if !w[0].is_finite() || !w[1].is_finite() || w[1] <= w[0] {
            return Err("invert_cummins_rirf: times must be finite and strictly increasing".into());
        }
    }
    if omegas.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err("invert_cummins_rirf: omegas must be finite and non-negative".into());
    }

    let mut out = vec![[[0.0_f64; 6]; 6]; omegas.len()];
    for (wi, &omega) in omegas.iter().enumerate() {
        for s in 0..(times.len() - 1) {
            let a = times[s];
            let b = times[s + 1];
            let (w_mid, w_diff) = filon_cos_weights(a, b, omega);
            for i in 0..6 {
                for j in 0..6 {
                    let f0 = rirf[s][i][j];
                    let f1 = rirf[s + 1][i][j];
                    let f_mid = 0.5 * (f0 + f1);
                    let df = f1 - f0;
                    out[wi][i][j] += f_mid * w_mid + df * w_diff;
                }
            }
        }
    }
    Ok(out)
}

/// Appends a smooth $C^1$ hydrodynamic high-frequency decay tail beyond $\omega_{\max}$ using
/// $B_{ij}(\omega) = B_{ij}(\omega_{\max})(\omega_{\max}/\omega)^4 \cos^2\!\left(\frac{\pi}{2}\frac{\omega - \omega_{\max}}{\omega_{\text{tail}} - \omega_{\max}}\right)$
/// down to zero at `tail_end_omega`, preventing discontinuous step-cutoff Gibbs oscillations in $K_{ij}(t)$.
pub fn extend_damping_high_freq_tail(
    omegas: &[f64],
    b_matrix: &[[[f64; 6]; 6]],
    tail_end_omega: f64,
    n_tail_steps: usize,
) -> Result<(Vec<f64>, Vec<[[f64; 6]; 6]>), String> {
    validate_omega_grid(omegas, b_matrix.len())?;
    let w_last = *omegas.last().unwrap();
    if !(tail_end_omega.is_finite() && tail_end_omega > w_last) {
        return Err(format!(
            "tail_end_omega ({tail_end_omega}) must exceed omega_max ({w_last})"
        ));
    }
    if n_tail_steps == 0 {
        return Ok((omegas.to_vec(), b_matrix.to_vec()));
    }
    let b_last = *b_matrix.last().unwrap();
    let max_abs_last = b_last
        .iter()
        .flat_map(|row| row.iter())
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    if max_abs_last <= 1e-18 || w_last <= 0.0 {
        return Ok((omegas.to_vec(), b_matrix.to_vec()));
    }

    let mut w_ext = Vec::with_capacity(omegas.len() + n_tail_steps);
    let mut b_ext = Vec::with_capacity(b_matrix.len() + n_tail_steps);
    w_ext.extend_from_slice(omegas);
    b_ext.extend_from_slice(b_matrix);

    let span = tail_end_omega - w_last;
    for k in 1..=n_tail_steps {
        let u = (k as f64) / (n_tail_steps as f64);
        let w = w_last + span * u;
        let cos_u = (0.5 * PI * u).cos();
        let decay = (w_last / w).powi(4) * (cos_u * cos_u);
        let mut mat = [[0.0_f64; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                mat[i][j] = b_last[i][j] * decay;
            }
        }
        w_ext.push(w);
        b_ext.push(mat);
    }
    Ok((w_ext, b_ext))
}

/// Computes the wave excitation impulse response function
/// $$f_i(\tau) = \frac{1}{\pi}\int_0^\infty \left[\operatorname{Re}(X_i(\omega))\cos(\omega\tau)
/// - \operatorname{Im}(X_i(\omega))\sin(\omega\tau)\right] d\omega$$
/// matching `seastack::hydro::ExcitationIrfComponent` in HydroChrono.
pub fn compute_excitation_irf(
    omegas: &[f64],
    excitation: &[[Complex64; 6]],
    times: &[f64],
) -> Result<Vec<[f64; 6]>, String> {
    validate_omega_grid(omegas, excitation.len())?;
    if times.is_empty() {
        return Err("compute_excitation_irf: times must not be empty".into());
    }
    if times.iter().any(|t| !t.is_finite()) {
        return Err("compute_excitation_irf: times must be finite".into());
    }

    let mut out = vec![[0.0_f64; 6]; times.len()];
    if omegas.len() < 2 {
        return Ok(out);
    }

    let inv_pi = 1.0 / PI;
    for (ti, &tau) in times.iter().enumerate() {
        for m in 0..(omegas.len() - 1) {
            let a = omegas[m];
            let b = omegas[m + 1];
            let (wc_mid, wc_diff) = filon_cos_weights(a, b, tau);
            let (ws_mid, ws_diff) = filon_sin_weights(a, b, tau);
            for dof in 0..6 {
                let z0 = excitation[m][dof];
                let z1 = excitation[m + 1][dof];
                let re_mid = 0.5 * (z0.re + z1.re);
                let dre = z1.re - z0.re;
                let im_mid = 0.5 * (z0.im + z1.im);
                let dim = z1.im - z0.im;
                let int_re_cos = re_mid * wc_mid + dre * wc_diff;
                let int_im_sin = im_mid * ws_mid + dim * ws_diff;
                out[ti][dof] += inv_pi * (int_re_cos - int_im_sin);
            }
        }
    }
    Ok(out)
}

/// Exports 3D Panel BEM results (`WettedMesh`, `BemResult`, `HydrostaticsResult`) directly to a
/// HydroChrono / BEMIO `.h5` file using pure-Rust [`crate::hdf5::Hdf5Writer`].
pub fn export_bem_to_bemio_h5(
    mesh: &WettedMesh,
    bem_result: &BemResult,
    hydrostatics: &HydrostaticsResult,
    path: &Path,
) -> Result<BemioExportSummary, String> {
    export_bem_to_bemio_h5_with_options(
        mesh,
        bem_result,
        hydrostatics,
        path,
        &BemioExportOptions::default(),
    )
}

/// Exports 3D Panel BEM results to a HydroChrono / BEMIO `.h5` file with explicit export options.
pub fn export_bem_to_bemio_h5_with_options(
    mesh: &WettedMesh,
    bem_result: &BemResult,
    hydrostatics: &HydrostaticsResult,
    path: &Path,
    opts: &BemioExportOptions,
) -> Result<BemioExportSummary, String> {
    let body_name = opts.body_name.trim().trim_matches('/');
    if body_name.is_empty() || body_name.contains('/') {
        return Err(format!("invalid BEMIO body name '{}'", opts.body_name));
    }
    if !(opts.rirf_t_end > 0.0 && opts.rirf_dt > 0.0 && opts.rirf_t_end >= opts.rirf_dt) {
        return Err("rirf_t_end and rirf_dt must be positive with rirf_t_end >= rirf_dt".into());
    }
    if !(opts.exc_irf_t_end > 0.0 && opts.exc_irf_dt > 0.0 && opts.exc_irf_t_end >= opts.exc_irf_dt) {
        return Err("exc_irf_t_end and exc_irf_dt must be positive with exc_irf_t_end >= exc_irf_dt".into());
    }

    let (rho, g, cg) = infer_env_and_cg(hydrostatics, opts)?;

    // Separate finite positive-frequency BEM points from infinite-frequency A_inf.
    let mut finite_pts: Vec<&BemFreqPoint> = Vec::new();
    let mut a_inf_opt: Option<[[f64; 6]; 6]> = None;

    for pt in &bem_result.points {
        if !pt.omega.is_finite() || pt.omega >= 1.0e5 {
            a_inf_opt = Some(pt.added_mass);
        } else if pt.omega > 0.0 {
            finite_pts.push(pt);
        }
    }
    if finite_pts.is_empty() {
        return Err("BemResult must contain at least one finite positive frequency point".into());
    }
    finite_pts.sort_by(|a, b| a.omega.total_cmp(&b.omega));
    for w in finite_pts.windows(2) {
        if (w[1].omega - w[0].omega).abs() <= 1e-12 {
            return Err(format!("duplicate frequency omega = {} rad/s in BemResult", w[0].omega));
        }
    }

    let a_inf = match a_inf_opt {
        Some(a) => a,
        None if opts.compute_missing_a_inf && !mesh.panels.is_empty() => {
            let inf_cfg = BemConfig {
                rho,
                g,
                free_surface: true,
                ref_point: cg,
                wave_heading_rad: opts.wave_heading_deg.to_radians(),
                omegas: vec![f64::INFINITY],
                ..Default::default()
            };
            solve_bem(mesh, &inf_cfg).points[0].added_mass
        }
        None => finite_pts.last().unwrap().added_mass,
    };

    let n_freq = finite_pts.len();
    let omegas: Vec<f64> = finite_pts.iter().map(|p| p.omega).collect();
    let periods: Vec<f64> = omegas.iter().map(|&w| 2.0 * PI / w).collect();
    let b_mats: Vec<[[f64; 6]; 6]> = finite_pts.iter().map(|p| p.damping).collect();
    let exc_vecs: Vec<[Complex64; 6]> = finite_pts
        .iter()
        .map(|p| {
            if opts.use_direct_excitation {
                p.excitation_direct
            } else {
                p.excitation_haskind
            }
        })
        .collect();

    // Uniform RIRF grid [0, dt, ..., t_end]
    let n_rirf = (opts.rirf_t_end / opts.rirf_dt).floor() as usize + 1;
    let rirf_t: Vec<f64> = (0..n_rirf).map(|k| k as f64 * opts.rirf_dt).collect();
    let rirf_k = if opts.high_freq_tail {
        let w_end = 2.5 * omegas.last().copied().unwrap_or(1.0);
        let (w_tail, b_tail) = extend_damping_high_freq_tail(&omegas, &b_mats, w_end, 40)?;
        compute_cummins_rirf(&w_tail, &b_tail, &rirf_t)?
    } else {
        compute_cummins_rirf(&omegas, &b_mats, &rirf_t)?
    };

    // Uniform symmetric excitation IRF grid [-t_end, ..., +t_end]
    let n_exc_half = (opts.exc_irf_t_end / opts.exc_irf_dt).floor() as usize;
    let exc_t: Vec<f64> = (-(n_exc_half as isize)..=(n_exc_half as isize))
        .map(|k| k as f64 * opts.exc_irf_dt)
        .collect();
    let exc_irf = compute_excitation_irf(&omegas, &exc_vecs, &exc_t)?;

    // Pack non-dimensional arrays in row-major order expected by H5FileInfo (h5_reader.cpp).
    let inv_rho = 1.0 / rho;
    let inv_rg = 1.0 / (rho * g);

    let mut c_hs_nd = Vec::with_capacity(36);
    let mut a_inf_nd = Vec::with_capacity(36);
    for i in 0..6 {
        for j in 0..6 {
            c_hs_nd.push(hydrostatics.restoring_6x6[i][j] * inv_rg);
            a_inf_nd.push(a_inf[i][j] * inv_rho);
        }
    }

    // [6, 6, n_freq]
    let mut a_all_nd = Vec::with_capacity(36 * n_freq);
    let mut b_all_nd = Vec::with_capacity(36 * n_freq);
    for i in 0..6 {
        for j in 0..6 {
            for pt in &finite_pts {
                a_all_nd.push(pt.added_mass[i][j] * inv_rho);
                b_all_nd.push(pt.damping[i][j] * inv_rho);
            }
        }
    }

    // [6, 6, n_rirf]
    let mut rirf_k_nd = Vec::with_capacity(36 * n_rirf);
    for i in 0..6 {
        for j in 0..6 {
            for k_mat in &rirf_k {
                rirf_k_nd.push(k_mat[i][j] * inv_rho);
            }
        }
    }

    // [6, 1, n_freq]
    let n_dir = 1usize;
    let mut exc_mag_nd = Vec::with_capacity(6 * n_dir * n_freq);
    let mut exc_phase = Vec::with_capacity(6 * n_dir * n_freq);
    let mut exc_re_nd = Vec::with_capacity(6 * n_dir * n_freq);
    let mut exc_im_nd = Vec::with_capacity(6 * n_dir * n_freq);
    for dof in 0..6 {
        for z in &exc_vecs {
            let c = z[dof];
            let mag = c.norm() * inv_rg;
            let phase = if c.norm() > 1e-18 { c.arg() } else { 0.0 };
            exc_mag_nd.push(mag);
            exc_phase.push(phase);
            exc_re_nd.push(c.re * inv_rg);
            exc_im_nd.push(c.im * inv_rg);
        }
    }

    // [6, 1, n_exc_t]
    let n_exc_t = exc_t.len();
    let mut exc_irf_nd = Vec::with_capacity(6 * n_dir * n_exc_t);
    for dof in 0..6 {
        for f_row in &exc_irf {
            exc_irf_nd.push(f_row[dof] * inv_rg);
        }
    }

    // Atomic file write via Hdf5Writer using contiguous F64 & FixedStr datasets.
    write_atomic_bemio_file(path, |w| {
        w.ensure_group("/bem_data")?;
        write_str_scalar(w, "/bem_data/code", "OMP-BEM")?;

        w.ensure_group("/simulation_parameters")?;
        write_f64(w, "/simulation_parameters/rho", &[1, 1], &[rho], &[
            ("description", AttrValue::Str("Water density".into())),
            ("units", AttrValue::Str("kg/m^3".into())),
        ])?;
        write_f64(w, "/simulation_parameters/g", &[1, 1], &[g], &[
            ("description", AttrValue::Str("Gravitational acceleration".into())),
            ("units", AttrValue::Str("m/s^2".into())),
        ])?;
        match opts.water_depth {
            Some(d) if d.is_finite() && d > 0.0 => {
                write_f64(w, "/simulation_parameters/water_depth", &[1, 1], &[d], &[
                    ("description", AttrValue::Str("Water depth".into())),
                    ("units", AttrValue::Str("m".into())),
                ])?;
            }
            _ => {
                write_str_scalar(w, "/simulation_parameters/water_depth", "infinite")?;
            }
        }
        write_f64(w, "/simulation_parameters/w", &[n_freq as u64, 1], &omegas, &[
            ("description", AttrValue::Str("Wave frequencies".into())),
            ("units", AttrValue::Str("rad/s".into())),
        ])?;
        write_f64(w, "/simulation_parameters/T", &[n_freq as u64, 1], &periods, &[
            ("description", AttrValue::Str("Wave periods".into())),
            ("units", AttrValue::Str("s".into())),
        ])?;
        write_f64(
            w,
            "/simulation_parameters/wave_dir",
            &[1, 1],
            &[opts.wave_heading_deg],
            &[
                ("description", AttrValue::Str("Wave direction".into())),
                ("units", AttrValue::Str("deg".into())),
            ],
        )?;
        write_f64(w, "/simulation_parameters/scaled", &[1, 1], &[0.0], &[])?;

        let bp = format!("/{body_name}");
        w.ensure_group(&format!("{bp}/properties"))?;
        write_f64(w, &format!("{bp}/properties/body_number"), &[1, 1], &[1.0], &[])?;
        write_str_scalar(w, &format!("{bp}/properties/name"), body_name)?;
        write_f64(
            w,
            &format!("{bp}/properties/disp_vol"),
            &[1, 1],
            &[hydrostatics.displaced_volume],
            &[
                ("description", AttrValue::Str("Displaced volume".into())),
                ("units", AttrValue::Str("m^3".into())),
            ],
        )?;
        write_f64(w, &format!("{bp}/properties/cg"), &[3, 1], &cg, &[
            ("description", AttrValue::Str("Center of gravity".into())),
            ("units", AttrValue::Str("m".into())),
        ])?;
        write_f64(
            w,
            &format!("{bp}/properties/cb"),
            &[3, 1],
            &hydrostatics.center_of_buoyancy,
            &[
                ("description", AttrValue::Str("Center of buoyancy".into())),
                ("units", AttrValue::Str("m".into())),
            ],
        )?;
        write_f64(w, &format!("{bp}/properties/dof"), &[1, 1], &[6.0], &[])?;
        write_f64(w, &format!("{bp}/properties/dof_start"), &[1, 1], &[1.0], &[])?;
        write_f64(w, &format!("{bp}/properties/dof_end"), &[1, 1], &[6.0], &[])?;

        let hc = format!("{bp}/hydro_coeffs");
        w.ensure_group(&hc)?;
        write_f64(w, &format!("{hc}/linear_restoring_stiffness"), &[6, 6], &c_hs_nd, &[
            ("description", AttrValue::Str("Hydrostatic stiffness matrix".into())),
        ])?;

        w.ensure_group(&format!("{hc}/added_mass"))?;
        write_f64(w, &format!("{hc}/added_mass/inf_freq"), &[6, 6], &a_inf_nd, &[
            ("description", AttrValue::Str("Infinite frequency added mass".into())),
        ])?;
        write_f64(
            w,
            &format!("{hc}/added_mass/all"),
            &[6, 6, n_freq as u64],
            &a_all_nd,
            &[("description", AttrValue::Str("Added mass".into()))],
        )?;

        w.ensure_group(&format!("{hc}/radiation_damping/impulse_response_fun"))?;
        write_f64(
            w,
            &format!("{hc}/radiation_damping/all"),
            &[6, 6, n_freq as u64],
            &b_all_nd,
            &[("description", AttrValue::Str("Radiation damping".into()))],
        )?;
        write_f64(
            w,
            &format!("{hc}/radiation_damping/impulse_response_fun/t"),
            &[n_rirf as u64, 1],
            &rirf_t,
            &[
                ("description", AttrValue::Str("Radiation IRF time vector".into())),
                ("units", AttrValue::Str("s".into())),
            ],
        )?;
        write_f64(
            w,
            &format!("{hc}/radiation_damping/impulse_response_fun/K"),
            &[6, 6, n_rirf as u64],
            &rirf_k_nd,
            &[("description", AttrValue::Str("Impulse response function".into()))],
        )?;

        w.ensure_group(&format!("{hc}/excitation/impulse_response_fun"))?;
        let exc_dims = [6u64, n_dir as u64, n_freq as u64];
        write_f64(w, &format!("{hc}/excitation/mag"), &exc_dims, &exc_mag_nd, &[
            ("description", AttrValue::Str("Magnitude of excitation force".into())),
        ])?;
        write_f64(w, &format!("{hc}/excitation/phase"), &exc_dims, &exc_phase, &[
            ("description", AttrValue::Str("Phase angle of excitation force".into())),
            ("units", AttrValue::Str("rad".into())),
        ])?;
        write_f64(w, &format!("{hc}/excitation/re"), &exc_dims, &exc_re_nd, &[
            ("description", AttrValue::Str("Real component of excitation force".into())),
        ])?;
        write_f64(w, &format!("{hc}/excitation/im"), &exc_dims, &exc_im_nd, &[
            ("description", AttrValue::Str("Imaginary component of excitation force".into())),
        ])?;
        write_f64(
            w,
            &format!("{hc}/excitation/impulse_response_fun/t"),
            &[n_exc_t as u64, 1],
            &exc_t,
            &[
                ("description", AttrValue::Str("Excitation IRF time vector".into())),
                ("units", AttrValue::Str("s".into())),
            ],
        )?;
        write_f64(
            w,
            &format!("{hc}/excitation/impulse_response_fun/f"),
            &[6, n_dir as u64, n_exc_t as u64],
            &exc_irf_nd,
            &[("description", AttrValue::Str("Excitation impulse response function".into()))],
        )?;

        Ok(())
    })?;

    Ok(BemioExportSummary {
        rho,
        g,
        cg,
        n_freqs: n_freq,
        n_rirf_times: n_rirf,
        n_exc_times: n_exc_t,
    })
}

// ---------------------------------------------------------------------------
// Internal Quadrature, Inference, and HDF5 Write Helpers
// ---------------------------------------------------------------------------

fn validate_omega_grid(omegas: &[f64], data_len: usize) -> Result<(), String> {
    if omegas.is_empty() {
        return Err("omega grid must not be empty".into());
    }
    if data_len != omegas.len() {
        return Err(format!(
            "frequency array len ({data_len}) does not match omegas len ({})",
            omegas.len()
        ));
    }
    if omegas.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err("omegas must be finite and non-negative".into());
    }
    for w in omegas.windows(2) {
        if w[1] <= w[0] {
            return Err("omegas must be strictly increasing".into());
        }
    }
    Ok(())
}

fn prepend_zero_freq_damping(omegas: &[f64], b_matrix: &[[[f64; 6]; 6]]) -> (Vec<f64>, Vec<[[f64; 6]; 6]>) {
    if omegas[0] <= 1e-12 {
        (omegas.to_vec(), b_matrix.to_vec())
    } else {
        let mut w_ext = Vec::with_capacity(omegas.len() + 1);
        let mut b_ext = Vec::with_capacity(b_matrix.len() + 1);
        w_ext.push(0.0);
        b_ext.push([[0.0; 6]; 6]);
        w_ext.extend_from_slice(omegas);
        b_ext.extend_from_slice(b_matrix);
        (w_ext, b_ext)
    }
}

/// Weights `(w_mid, w_diff)` such that for a linear function $f(x) = f_{\text{mid}} + \Delta f\,\frac{x - m}{h}$
/// on $[a, b]$ ($h = b - a$, $m = (a + b)/2$):
/// $$\int_a^b f(x)\cos(k x)\,dx = f_{\text{mid}}\,w_{\text{mid}} + \Delta f\,w_{\text{diff}}$$
/// Cancellation-free across all $z = k h / 2$ via 5th-order Taylor series for $|z| < 10^{-3}$.
#[inline]
fn filon_cos_weights(a: f64, b: f64, k: f64) -> (f64, f64) {
    let h = b - a;
    let mid = 0.5 * (a + b);
    let z = 0.5 * k * h;
    let (sinc, g) = sinc_and_linear_moment(z);
    let (s, c) = (mid * k).sin_cos();
    (h * c * sinc, -0.5 * h * s * g)
}

/// Same midpoint weights for $\int_a^b f(x)\sin(k x)\,dx = f_{\text{mid}}\,w_{\text{mid}} + \Delta f\,w_{\text{diff}}$.
#[inline]
fn filon_sin_weights(a: f64, b: f64, k: f64) -> (f64, f64) {
    let h = b - a;
    let mid = 0.5 * (a + b);
    let z = 0.5 * k * h;
    let (sinc, g) = sinc_and_linear_moment(z);
    let (s, c) = (mid * k).sin_cos();
    (h * s * sinc, 0.5 * h * c * g)
}

#[inline]
fn sinc_and_linear_moment(z: f64) -> (f64, f64) {
    if z.abs() < 1.0e-3 {
        let z2 = z * z;
        let sinc = 1.0 - z2 / 6.0 + z2 * z2 / 120.0;
        let g = z * (1.0 / 3.0 - z2 / 30.0 + z2 * z2 / 840.0);
        (sinc, g)
    } else {
        let (sz, cz) = z.sin_cos();
        let sinc = sz / z;
        let g = (sz - z * cz) / (z * z);
        (sinc, g)
    }
}

fn infer_env_and_cg(
    hydro: &HydrostaticsResult,
    opts: &BemioExportOptions,
) -> Result<(f64, f64, [f64; 3]), String> {
    let rho = opts.rho.unwrap_or_else(|| {
        if hydro.displaced_volume > 1e-12 && hydro.displaced_mass > 0.0 {
            hydro.displaced_mass / hydro.displaced_volume
        } else {
            RHO_DEFAULT
        }
    });
    if !(rho > 0.0 && rho.is_finite()) {
        return Err(format!("invalid water density rho = {rho}"));
    }

    let g = opts.g.unwrap_or_else(|| {
        if hydro.waterplane_area > 1e-12 && hydro.c33 > 0.0 {
            hydro.c33 / (rho * hydro.waterplane_area)
        } else {
            GRAVITY_DEFAULT
        }
    });
    if !(g > 0.0 && g.is_finite()) {
        return Err(format!("invalid gravitational acceleration g = {g}"));
    }

    let cg = opts.cg.unwrap_or_else(|| {
        let vol = hydro.displaced_volume;
        let rgv = rho * g * vol;
        let cx = if rgv > 1e-12 {
            hydro.center_of_buoyancy[0] + hydro.restoring_6x6[3][5] / rgv
        } else {
            hydro.center_of_buoyancy[0]
        };
        let cy = if rgv > 1e-12 {
            hydro.center_of_buoyancy[1] + hydro.restoring_6x6[4][5] / rgv
        } else {
            hydro.center_of_buoyancy[1]
        };
        let cz = hydro.center_of_buoyancy[2] + hydro.bm_transverse - hydro.gm_transverse;
        [cx, cy, cz]
    });

    Ok((rho, g, cg))
}

fn write_f64<W: std::io::Write + std::io::Seek>(
    w: &mut Hdf5Writer<W>,
    path: &str,
    dims: &[u64],
    vals: &[f64],
    attrs: &[(&str, AttrValue)],
) -> Result<(), String> {
    let expected: usize = dims.iter().map(|&d| d as usize).product();
    if vals.len() != expected {
        return Err(format!(
            "BEMIO dataset '{path}': len {} != expected shape product {expected} ({dims:?})",
            vals.len()
        ));
    }
    let mut bytes = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    w.write_dataset_contiguous(path, DType::F64, dims, &bytes, attrs)
}

fn write_str_scalar<W: std::io::Write + std::io::Seek>(
    w: &mut Hdf5Writer<W>,
    path: &str,
    text: &str,
) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(text.len() + 1);
    bytes.extend_from_slice(text.as_bytes());
    bytes.push(0);
    let dtype = DType::FixedStr { len: bytes.len(), utf8: !text.is_ascii() };
    w.write_dataset_contiguous(path, dtype, &[], &bytes, &[])
}

fn write_atomic_bemio_file<F>(path: &Path, build_fn: F) -> Result<(), String>
where
    F: FnOnce(&mut Hdf5Writer<BufWriter<File>>) -> Result<(), String>,
{
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create directory {}: {e}", parent.display()))?;
    }
    let seq = TMP_H5_SEQ.fetch_add(1, Ordering::Relaxed);
    let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("bemio.h5");
    let tmp = path.with_file_name(format!(".{fname}.tmp.{}.{seq}", std::process::id()));

    let res: Result<(), String> = (|| {
        let f = File::create(&tmp).map_err(|e| format!("cannot create {}: {e}", tmp.display()))?;
        let bw = BufWriter::with_capacity(256 * 1024, f);
        let mut hw = Hdf5Writer::new(bw)?;
        build_fn(&mut hw)?;
        let mut bw = hw.finish()?;
        bw.flush().map_err(|e| format!("flush {}: {e}", tmp.display()))?;
        Ok(())
    })();

    if let Err(e) = res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("cannot rename {} to {}: {e}", tmp.display(), path.display()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hdf5::Hdf5Reader;
    use crate::hydro::bem::compute_hydrostatics;

    #[test]
    fn filon_cummins_rirf_analytical_roundtrip() {
        // Exact Fourier cosine pair for smooth marine-like damping B(w) = C * w^2 * exp(-a * w):
        //   K(t) = (2/pi) * int_0^inf C w^2 e^{-aw} cos(wt) dw = (4 C / pi) * (a^3 - 3 a t^2) / (a^2 + t^2)^3
        let a = 0.8_f64;
        let c = 5.0e4_f64;
        let omegas: Vec<f64> = (0..=400).map(|i| i as f64 * 0.05).collect();
        let b_mats: Vec<[[f64; 6]; 6]> = omegas
            .iter()
            .map(|&w| {
                let mut m = [[0.0; 6]; 6];
                m[2][2] = c * w * w * (-a * w).exp();
                m
            })
            .collect();
        let times: Vec<f64> = (0..=1600).map(|i| i as f64 * 0.025).collect();

        let rirf = compute_cummins_rirf(&omegas, &b_mats, &times).unwrap();
        let mut l2_err = 0.0_f64;
        let mut l2_ref = 0.0_f64;
        for (ti, &t) in times.iter().enumerate() {
            let denom = (a * a + t * t).powi(3);
            let k_exact = (4.0 * c / PI) * (a.powi(3) - 3.0 * a * t * t) / denom;
            let diff = rirf[ti][2][2] - k_exact;
            l2_err += diff * diff;
            l2_ref += k_exact * k_exact;
        }
        let rel_k = (l2_err / l2_ref).sqrt();
        assert!(rel_k < 5e-4, "RIRF forward relative L2 error = {rel_k}");

        let b_rec = invert_cummins_rirf(&times, &rirf, &omegas).unwrap();
        let mut b_err = 0.0_f64;
        let mut b_ref = 0.0_f64;
        for (wi, bm) in b_mats.iter().enumerate() {
            let diff = b_rec[wi][2][2] - bm[2][2];
            b_err += diff * diff;
            b_ref += bm[2][2] * bm[2][2];
        }
        let rel_b = (b_err / b_ref).sqrt();
        assert!(rel_b < 2e-3, "RIRF inverse relative L2 error = {rel_b}");
    }

    #[test]
    fn bem_to_bemio_h5_hemisphere_schema_roundtrip() {
        let r = 5.0;
        let rho = 1000.0;
        let g = 9.81;
        let cg = [0.0, 0.0, -2.0];
        let mesh = WettedMesh::hemisphere(r, 6, 12);
        let hydro = compute_hydrostatics(&mesh, cg, rho, g);
        let omegas: Vec<f64> = (1..=10).map(|k| k as f64 * 0.25).collect();
        let bem_res = solve_bem(
            &mesh,
            &BemConfig {
                rho,
                g,
                free_surface: true,
                ref_point: cg,
                omegas,
                ..Default::default()
            },
        );

        let out_path = std::env::temp_dir().join(format!("omp_unit_hemi_bemio_{}.h5", std::process::id()));
        let sum = export_bem_to_bemio_h5(&mesh, &bem_res, &hydro, &out_path).unwrap();
        assert!((sum.rho - rho).abs() < 1e-9);
        assert!((sum.g - g).abs() < 1e-9);
        assert!((sum.cg[2] - cg[2]).abs() < 1e-9);

        let raw = std::fs::read(&out_path).unwrap();
        let _ = std::fs::remove_file(&out_path);
        let reader = Hdf5Reader::open(&raw).unwrap();
        assert_eq!(reader.read_f64_vec("/simulation_parameters/rho").unwrap(), vec![rho]);
        assert_eq!(reader.read_f64_vec("/simulation_parameters/w").unwrap().len(), 10);
        let c_hs = reader.read_f64_vec("/body1/hydro_coeffs/linear_restoring_stiffness").unwrap();
        assert_eq!(c_hs.len(), 36);
        assert!((c_hs[2 * 6 + 2] * rho * g - hydro.c33).abs() < 1e-6);
        let a_inf = reader.read_f64_vec("/body1/hydro_coeffs/added_mass/inf_freq").unwrap();
        assert_eq!(a_inf.len(), 36);
        assert!(a_inf[2 * 6 + 2] > 0.0);
    }
}

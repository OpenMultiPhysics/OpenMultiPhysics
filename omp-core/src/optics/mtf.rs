//! 2D FFT Point Spread Function (PSF), Modulation Transfer Function (MTF),
//! and thermal-structural defocus athermalization optimization.
//!
//! References:
//! - Goodman, J. W., *Introduction to Fourier Optics*, 4th ed., W. H. Freeman (2017).
//! - Born, M. & Wolf, E., *Principles of Optics*, 7th ed., Cambridge University Press (1999).

use std::f64::consts::PI;

use num_complex::Complex64;

use crate::optics::raytrace::OpticalSystem;
use crate::optics::zernike::ZernikeFit;
use crate::psychoacoustics::{fft, ifft};

/// Options controlling 2D Fourier-optics PSF / MTF computation.
#[derive(Debug, Clone, Copy)]
pub struct MtfOptions {
    /// Zero-padded FFT grid resolution `n x n` (power of 2 recommended, default `128`).
    pub grid_size: usize,
    /// Pupil diameter in pixels (`<= grid_size / 2` avoids OTF wrap-around aliasing, default `48`).
    pub pupil_diameter_px: usize,
    /// Optical wavelength (m).
    pub wavelength_m: f64,
    /// Working F-number (`EFL / D_ep`) defining coherent/incoherent cutoff `nu_c = 1 / (lambda * F/#)`.
    pub f_number: f64,
    /// Number of radial spatial frequency samples across `[0, nu_c]`.
    pub num_freq_samples: usize,
}

impl Default for MtfOptions {
    fn default() -> Self {
        Self {
            grid_size: 128,
            pupil_diameter_px: 48,
            wavelength_m: 632.8e-9,
            f_number: 4.0,
            num_freq_samples: 33,
        }
    }
}

/// Sampled 1D MTF profile along sagittal and tangential axes plus analytical diffraction limit.
#[derive(Debug, Clone)]
pub struct MtfCurve {
    /// Spatial frequencies in cycles / m.
    pub freq_cycles_per_m: Vec<f64>,
    /// Spatial frequencies in cycles / mm.
    pub freq_cycles_per_mm: Vec<f64>,
    /// Normalized spatial frequency `nu / nu_c` in `[0, 1]`.
    pub freq_normalized: Vec<f64>,
    /// Tangential (y-axis) MTF values.
    pub mtf_tangential: Vec<f64>,
    /// Sagittal (x-axis) MTF values.
    pub mtf_sagittal: Vec<f64>,
    /// Closed-form diffraction-limited MTF for circular unobstructed pupil.
    pub mtf_diffraction_limit: Vec<f64>,
}

/// Complete 2D PSF / MTF evaluation output.
#[derive(Debug, Clone)]
pub struct MtfResult {
    /// Incoherent diffraction cutoff spatial frequency `nu_c = 1 / (lambda * F/#)` (cycles / m).
    pub cutoff_cycles_per_m: f64,
    /// Incoherent cutoff in cycles / mm.
    pub cutoff_cycles_per_mm: f64,
    /// Normalized intensity PSF grid (`grid_size x grid_size`, sum = 1.0, peak shifted to `(0, 0)`).
    pub psf: Vec<f64>,
    pub grid_size: usize,
    /// Exact Strehl ratio `max(PSF) / max(PSF_ideal)`.
    pub strehl_psf: f64,
    /// Sampled MTF curves.
    pub curve: MtfCurve,
}

/// Closed-form diffraction-limited MTF of an unobstructed circular aperture:
/// `MTF_DL(u) = (2/pi) * (acos(u) - u * sqrt(1 - u^2))` for `0 <= u <= 1`, else `0`.
pub fn diffraction_limited_mtf(norm_freq: f64) -> f64 {
    if norm_freq <= 0.0 {
        return 1.0;
    }
    if norm_freq >= 1.0 {
        return 0.0;
    }
    (2.0 / PI) * (norm_freq.acos() - norm_freq * (1.0 - norm_freq * norm_freq).sqrt())
}

/// Evaluates 2D coherent impulse response, incoherent PSF, Strehl ratio, and tangential/sagittal MTF
/// from a wavefront phase map closure `wfe_waves(px, py)` defined over the unit circular pupil `px^2 + py^2 <= 1`.
pub fn compute_mtf<F>(opts: MtfOptions, mut wfe_waves: F) -> Result<MtfResult, String>
where
    F: FnMut(f64, f64) -> f64,
{
    let n = opts.grid_size.max(32);
    let d_px = opts.pupil_diameter_px.clamp(8, n / 2);
    if opts.wavelength_m <= 0.0 || opts.f_number <= 0.0 {
        return Err("wavelength_m and f_number must be strictly positive".into());
    }

    let cutoff_cpm = 1.0 / (opts.wavelength_m * opts.f_number);
    let radius_px = 0.5 * d_px as f64;
    let center = 0.5 * (n as f64);

    let mut pupil_aber = vec![Complex64::new(0.0, 0.0); n * n];
    let mut pupil_ideal = vec![Complex64::new(0.0, 0.0); n * n];
    let mut pupil_sum = 0.0_f64;

    for iy in 0..n {
        let dy = iy as f64 + 0.5 - center;
        let py = dy / radius_px;
        for ix in 0..n {
            let dx = ix as f64 + 0.5 - center;
            let px = dx / radius_px;
            let r2 = px * px + py * py;
            if r2 <= 1.0 {
                let w_waves = wfe_waves(px, py);
                let phase = 2.0 * PI * w_waves;
                pupil_aber[iy * n + ix] = Complex64::new(phase.cos(), phase.sin());
                pupil_ideal[iy * n + ix] = Complex64::new(1.0, 0.0);
                pupil_sum += 1.0;
            }
        }
    }
    if pupil_sum < 1.0 {
        return Err("Pupil aperture contains zero samples".into());
    }

    let psf_aber = pupil_to_psf(&mut pupil_aber, n);
    let psf_ideal = pupil_to_psf(&mut pupil_ideal, n);

    let peak_aber = psf_aber.iter().copied().fold(0.0_f64, f64::max);
    let peak_ideal = psf_ideal.iter().copied().fold(1e-30_f64, f64::max);
    let strehl_psf = (peak_aber / peak_ideal).clamp(0.0, 1.0);

    // OTF = normalized IFFT2(PSF).
    let mut otf_buf: Vec<Complex64> = psf_aber.iter().map(|&v| Complex64::new(v, 0.0)).collect();
    fft2d_inplace(&mut otf_buf, n, true);
    let dc = otf_buf[0].norm().max(1e-30);
    for c in &mut otf_buf {
        *c /= dc;
    }

    // Extract sagittal (along x: index ix) and tangential (along y: index iy) MTF using linear interpolation
    // over fractional pixel lag k = norm_freq * d_px.
    let ns = opts.num_freq_samples.max(5);
    let mut freq_cycles_per_m = Vec::with_capacity(ns);
    let mut freq_cycles_per_mm = Vec::with_capacity(ns);
    let mut freq_normalized = Vec::with_capacity(ns);
    let mut mtf_sagittal = Vec::with_capacity(ns);
    let mut mtf_tangential = Vec::with_capacity(ns);
    let mut mtf_diffraction_limit = Vec::with_capacity(ns);

    for i in 0..ns {
        let u = i as f64 / (ns - 1) as f64;
        let nu = u * cutoff_cpm;
        let k_float = u * d_px as f64;
        let k0 = (k_float.floor() as usize).min(n / 2 - 1);
        let frac = k_float - k0 as f64;

        let msag0 = otf_buf[k0].norm();
        let msag1 = otf_buf[k0 + 1].norm();
        let mtan0 = otf_buf[k0 * n].norm();
        let mtan1 = otf_buf[(k0 + 1) * n].norm();

        freq_normalized.push(u);
        freq_cycles_per_m.push(nu);
        freq_cycles_per_mm.push(nu * 1e-3);
        mtf_sagittal.push((1.0 - frac) * msag0 + frac * msag1);
        mtf_tangential.push((1.0 - frac) * mtan0 + frac * mtan1);
        mtf_diffraction_limit.push(diffraction_limited_mtf(u));
    }

    Ok(MtfResult {
        cutoff_cycles_per_m: cutoff_cpm,
        cutoff_cycles_per_mm: cutoff_cpm * 1e-3,
        psf: psf_aber,
        grid_size: n,
        strehl_psf,
        curve: MtfCurve {
            freq_cycles_per_m,
            freq_cycles_per_mm,
            freq_normalized,
            mtf_tangential,
            mtf_sagittal,
            mtf_diffraction_limit,
        },
    })
}

/// Evaluates PSF / MTF directly from a fitted Zernike wavefront expansion (excluding optional piston/tilt).
pub fn compute_mtf_from_zernike(
    fit: &ZernikeFit,
    opts: MtfOptions,
    remove_piston_tilt: bool,
) -> Result<MtfResult, String> {
    compute_mtf(opts, |px, py| {
        if remove_piston_tilt {
            let rho = (px * px + py * py).sqrt();
            let theta = py.atan2(px);
            fit.modes
                .iter()
                .zip(fit.coefficients.iter())
                .filter(|(m, _)| m.radial_n > 1)
                .map(|(m, &c)| c * crate::optics::zernike::eval_zernike_nm(m.radial_n, m.azimuthal_m, rho, theta))
                .sum()
        } else {
            fit.evaluate_xy(px, py)
        }
    })
}

fn pupil_to_psf(pupil: &mut [Complex64], n: usize) -> Vec<f64> {
    fft2d_inplace(pupil, n, false);
    let mut psf: Vec<f64> = pupil.iter().map(|c| c.norm_sqr()).collect();
    let total = psf.iter().sum::<f64>().max(1e-30);
    for v in &mut psf {
        *v /= total;
    }
    psf
}

fn fft2d_inplace(buf: &mut [Complex64], n: usize, inverse: bool) {
    for row in 0..n {
        let slice = &mut buf[row * n..(row + 1) * n];
        if inverse {
            ifft(slice);
        } else {
            fft(slice);
        }
    }
    let mut col = vec![Complex64::new(0.0, 0.0); n];
    for c in 0..n {
        for r in 0..n {
            col[r] = buf[r * n + c];
        }
        if inverse {
            ifft(&mut col);
        } else {
            fft(&mut col);
        }
        for r in 0..n {
            buf[r * n + c] = col[r];
        }
    }
}

/// Result of passive/active thermal focus optimization across a temperature range.
#[derive(Debug, Clone)]
pub struct AthermalizationResult {
    /// Optimal housing CTE (1/K) minimizing worst/RMS WFE over `temperatures_k` when compensating thermally.
    pub optimal_housing_cte: f64,
    /// Per-temperature optimal image-plane axial shift (m) minimizing RMS wavefront error.
    pub optimal_defocus_shifts_m: Vec<f64>,
    /// Uncompensated RMS WFE (waves) at each temperature with initial housing CTE.
    pub uncompensated_wfe_waves: Vec<f64>,
    /// Compensated RMS WFE (waves) at each temperature using `optimal_defocus_shifts_m`.
    pub compensated_wfe_waves: Vec<f64>,
}

/// Optimizes passive housing CTE (athermal barrel) and/or active image-plane focus stroke across
/// a set of operating temperatures to minimize on-axis RMS wavefront error.
pub fn athermalize_defocus(
    nominal_system: &OpticalSystem,
    wavelength_m: f64,
    t_ref_k: f64,
    temperatures_k: &[f64],
    initial_housing_cte: f64,
    focus_search_half_range_m: f64,
    pupil_grid: usize,
) -> Result<AthermalizationResult, String> {
    if temperatures_k.is_empty() {
        return Err("temperatures_k must not be empty".into());
    }
    let n_surf = nominal_system.surfaces.len();
    if n_surf < 2 {
        return Err("OpticalSystem needs at least 2 surfaces".into());
    }

    let mut uncompensated_wfe_waves = Vec::with_capacity(temperatures_k.len());
    let mut compensated_wfe_waves = Vec::with_capacity(temperatures_k.len());
    let mut optimal_defocus_shifts_m = Vec::with_capacity(temperatures_k.len());

    let zeros = vec![0.0; n_surf];
    let no_fe = vec![None; n_surf];

    for &tk in temperatures_k {
        let dt = tk - t_ref_k;
        let sys_uncomp = nominal_system.with_thermal_structural(dt, &zeros, &no_fe, initial_housing_cte);
        let trace_u = sys_uncomp.trace_pupil_grid([0.0, 0.0], wavelength_m, tk, pupil_grid, None)?;
        uncompensated_wfe_waves.push(trace_u.rms_wfe_waves);

        // Golden-section search on image-plane axial shift dz_img in [-range, +range].
        let eval_shift = |dz: f64| -> f64 {
            let mut shifts = vec![0.0; n_surf];
            shifts[n_surf - 1] = dz;
            let sys = nominal_system.with_thermal_structural(dt, &shifts, &no_fe, initial_housing_cte);
            sys.trace_pupil_grid([0.0, 0.0], wavelength_m, tk, pupil_grid, None)
                .map(|r| r.rms_wfe_waves)
                .unwrap_or(1e6)
        };

        let (dz_best, wfe_best) = golden_section_min(
            -focus_search_half_range_m,
            focus_search_half_range_m,
            1e-9,
            eval_shift,
        );
        optimal_defocus_shifts_m.push(dz_best);
        compensated_wfe_waves.push(wfe_best);
    }

    // Optimal effective housing CTE fitted by least squares: dz_opt ≈ L * (alpha_opt - alpha_0) * dT.
    let z_span = (nominal_system.surfaces[n_surf - 1].z_vertex - nominal_system.surfaces[0].z_vertex)
        .abs()
        .max(1e-6);
    let mut num = 0.0;
    let mut den = 0.0;
    for (&tk, &dz) in temperatures_k.iter().zip(optimal_defocus_shifts_m.iter()) {
        let ldt = z_span * (tk - t_ref_k);
        num += ldt * dz;
        den += ldt * ldt;
    }
    let optimal_housing_cte = if den > 1e-18 {
        initial_housing_cte + num / den
    } else {
        initial_housing_cte
    };

    Ok(AthermalizationResult {
        optimal_housing_cte,
        optimal_defocus_shifts_m,
        uncompensated_wfe_waves,
        compensated_wfe_waves,
    })
}

fn golden_section_min<F>(mut a: f64, mut b: f64, tol: f64, mut f: F) -> (f64, f64)
where
    F: FnMut(f64) -> f64,
{
    let inv_phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut c = b - inv_phi * (b - a);
    let mut d = a + inv_phi * (b - a);
    let mut fc = f(c);
    let mut fd = f(d);
    for _ in 0..64 {
        if (b - a).abs() < tol {
            break;
        }
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - inv_phi * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + inv_phi * (b - a);
            fd = f(d);
        }
    }
    let mid = 0.5 * (a + b);
    (mid, f(mid))
}

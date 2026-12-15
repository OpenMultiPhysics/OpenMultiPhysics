//! Orthonormal Zernike polynomial basis and wavefront fitting (OSA/ANSI & Noll).
//!
//! References:
//! - Thibos, L. N. et al., "Standards for reporting the optical aberrations of eyes",
//!   J. Refract. Surg. 18(5), S652-S660 (2002) [OSA/ANSI Z80.28 standard].
//! - Noll, R. J., "Zernike polynomials and atmospheric turbulence",
//!   J. Opt. Soc. Am. 66(3), 207-211 (1976).
//! - Born, M. & Wolf, E., *Principles of Optics*, 7th ed., Ch. 9 (Maréchal approximation).

use std::f64::consts::PI;

use crate::optics::raytrace::PupilSample;

/// Zernike single-index ordering convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZernikeConvention {
    /// OSA/ANSI 0-based indexing: `j = (n*(n + 2) + m) / 2` (`Z_0` = piston, `Z_4` = defocus).
    OsaAnsi,
    /// Noll 1-based indexing: `Z_1` = piston, `Z_4` = defocus, `Z_11` = primary spherical.
    Noll,
}

/// Metadata for a single Zernike mode.
#[derive(Debug, Clone, Copy)]
pub struct ZernikeMode {
    pub index: usize,
    pub radial_n: i32,
    pub azimuthal_m: i32,
    pub name: &'static str,
}

/// Result of least-squares Zernike wavefront decomposition over pupil samples.
#[derive(Debug, Clone)]
pub struct ZernikeFit {
    pub convention: ZernikeConvention,
    /// Ordered mode descriptors matching `coefficients`.
    pub modes: Vec<ZernikeMode>,
    /// Fitted orthonormal Zernike coefficients in the same units as input OPD (e.g., waves or meters).
    pub coefficients: Vec<f64>,
    /// RMS wavefront error of the fitted expansion excluding piston.
    pub rms_wfe_fit: f64,
    /// RMS wavefront error of the fitted expansion excluding piston and x/y tilt.
    pub rms_wfe_no_piston_tilt: f64,
    /// Residual RMS error between input samples and Zernike fit.
    pub residual_rms: f64,
    /// Sample RMS wavefront error (piston subtracted).
    pub sample_rms_wfe: f64,
    /// Sample Peak-to-Valley OPD.
    pub sample_pv: f64,
}

impl ZernikeFit {
    /// Evaluates the fitted Zernike expansion at normalized polar coordinates `(rho, theta)`.
    pub fn evaluate_polar(&self, rho: f64, theta: f64) -> f64 {
        let px = rho * theta.cos();
        let py = rho * theta.sin();
        self.evaluate_xy(px, py)
    }

    /// Evaluates the fitted Zernike expansion at normalized Cartesian pupil `(px, py)`.
    pub fn evaluate_xy(&self, px: f64, py: f64) -> f64 {
        let rho = (px * px + py * py).sqrt();
        let theta = py.atan2(px);
        self.modes
            .iter()
            .zip(self.coefficients.iter())
            .map(|(m, &c)| c * eval_zernike_nm(m.radial_n, m.azimuthal_m, rho, theta))
            .sum()
    }

    /// Looks up fitted coefficient by mode index (`0..=15` for OSA/ANSI or `1..=15` for Noll).
    pub fn coeff(&self, index: usize) -> Option<f64> {
        self.modes
            .iter()
            .position(|m| m.index == index)
            .map(|k| self.coefficients[k])
    }
}

/// OSA/ANSI modes `Z_0` through `Z_15`.
pub const OSA_MODES_0_15: [ZernikeMode; 16] = [
    ZernikeMode { index: 0, radial_n: 0, azimuthal_m: 0, name: "Piston" },
    ZernikeMode { index: 1, radial_n: 1, azimuthal_m: -1, name: "Vertical Tilt" },
    ZernikeMode { index: 2, radial_n: 1, azimuthal_m: 1, name: "Horizontal Tilt" },
    ZernikeMode { index: 3, radial_n: 2, azimuthal_m: -2, name: "Oblique Astigmatism" },
    ZernikeMode { index: 4, radial_n: 2, azimuthal_m: 0, name: "Defocus" },
    ZernikeMode { index: 5, radial_n: 2, azimuthal_m: 2, name: "Vertical Astigmatism" },
    ZernikeMode { index: 6, radial_n: 3, azimuthal_m: -3, name: "Vertical Trefoil" },
    ZernikeMode { index: 7, radial_n: 3, azimuthal_m: -1, name: "Vertical Coma" },
    ZernikeMode { index: 8, radial_n: 3, azimuthal_m: 1, name: "Horizontal Coma" },
    ZernikeMode { index: 9, radial_n: 3, azimuthal_m: 3, name: "Oblique Trefoil" },
    ZernikeMode { index: 10, radial_n: 4, azimuthal_m: -4, name: "Oblique Quadrafoil" },
    ZernikeMode { index: 11, radial_n: 4, azimuthal_m: -2, name: "Oblique Secondary Astigmatism" },
    ZernikeMode { index: 12, radial_n: 4, azimuthal_m: 0, name: "Primary Spherical" },
    ZernikeMode { index: 13, radial_n: 4, azimuthal_m: 2, name: "Vertical Secondary Astigmatism" },
    ZernikeMode { index: 14, radial_n: 4, azimuthal_m: 4, name: "Vertical Quadrafoil" },
    ZernikeMode { index: 15, radial_n: 5, azimuthal_m: -5, name: "Vertical Pentafoil" },
];

/// Noll modes `Z_1` through `Z_15` (`1`-based).
pub const NOLL_MODES_1_15: [ZernikeMode; 15] = [
    ZernikeMode { index: 1, radial_n: 0, azimuthal_m: 0, name: "Piston" },
    ZernikeMode { index: 2, radial_n: 1, azimuthal_m: 1, name: "Tip (X-Tilt)" },
    ZernikeMode { index: 3, radial_n: 1, azimuthal_m: -1, name: "Tilt (Y-Tilt)" },
    ZernikeMode { index: 4, radial_n: 2, azimuthal_m: 0, name: "Defocus" },
    ZernikeMode { index: 5, radial_n: 2, azimuthal_m: -2, name: "Oblique Astigmatism" },
    ZernikeMode { index: 6, radial_n: 2, azimuthal_m: 2, name: "Vertical Astigmatism" },
    ZernikeMode { index: 7, radial_n: 3, azimuthal_m: -1, name: "Vertical Coma" },
    ZernikeMode { index: 8, radial_n: 3, azimuthal_m: 1, name: "Horizontal Coma" },
    ZernikeMode { index: 9, radial_n: 3, azimuthal_m: -3, name: "Vertical Trefoil" },
    ZernikeMode { index: 10, radial_n: 3, azimuthal_m: 3, name: "Oblique Trefoil" },
    ZernikeMode { index: 11, radial_n: 4, azimuthal_m: 0, name: "Primary Spherical" },
    ZernikeMode { index: 12, radial_n: 4, azimuthal_m: 2, name: "Vertical Secondary Astigmatism" },
    ZernikeMode { index: 13, radial_n: 4, azimuthal_m: -2, name: "Oblique Secondary Astigmatism" },
    ZernikeMode { index: 14, radial_n: 4, azimuthal_m: 4, name: "Vertical Quadrafoil" },
    ZernikeMode { index: 15, radial_n: 4, azimuthal_m: -4, name: "Oblique Quadrafoil" },
];

/// Evaluates orthonormal Zernike polynomial `Z_n^m(rho, theta)` over unit disk (`RMS = 1`).
pub fn eval_zernike_nm(n: i32, m: i32, rho: f64, theta: f64) -> f64 {
    let m_abs = m.abs();
    if m_abs > n || (n - m_abs) % 2 != 0 {
        return 0.0;
    }
    let radial = radial_polynomial(n, m_abs, rho);
    let norm = if m == 0 {
        ((n + 1) as f64).sqrt()
    } else {
        (2.0 * (n + 1) as f64).sqrt()
    };
    let ang = if m > 0 {
        (m_abs as f64 * theta).cos()
    } else if m < 0 {
        (m_abs as f64 * theta).sin()
    } else {
        1.0
    };
    norm * radial * ang
}

fn radial_polynomial(n: i32, m_abs: i32, rho: f64) -> f64 {
    let k_max = (n - m_abs) / 2;
    let mut sum = 0.0;
    for s in 0..=k_max {
        let sign = if s % 2 == 0 { 1.0 } else { -1.0 };
        let num = factorial((n - s) as u32);
        let den = factorial(s as u32)
            * factorial(((n + m_abs) / 2 - s) as u32)
            * factorial(((n - m_abs) / 2 - s) as u32);
        let exp = (n - 2 * s) as i32;
        sum += sign * (num / den) * rho.powi(exp);
    }
    sum
}

#[inline]
fn factorial(k: u32) -> f64 {
    (1..=k).fold(1.0_f64, |acc, v| acc * v as f64)
}

/// Evaluates single-index Zernike polynomial `Z_index(px, py)` under the selected convention.
pub fn eval_zernike(convention: ZernikeConvention, index: usize, px: f64, py: f64) -> Option<f64> {
    let rho = (px * px + py * py).sqrt();
    let theta = py.atan2(px);
    let mode = match convention {
        ZernikeConvention::OsaAnsi => OSA_MODES_0_15.iter().find(|m| m.index == index)?,
        ZernikeConvention::Noll => NOLL_MODES_1_15.iter().find(|m| m.index == index)?,
    };
    Some(eval_zernike_nm(mode.radial_n, mode.azimuthal_m, rho, theta))
}

/// Fits Zernike coefficients via ordinary least squares onto the pupil samples (OPD in waves or meters).
///
/// Pass `use_waves = true` to fit `sample.opd_waves`, or `false` to fit `sample.opd_m`.
pub fn fit_zernike(
    samples: &[PupilSample],
    n_terms: usize,
    convention: ZernikeConvention,
    use_waves: bool,
) -> Result<ZernikeFit, String> {
    let max_terms = match convention {
        ZernikeConvention::OsaAnsi => OSA_MODES_0_15.len(),
        ZernikeConvention::Noll => NOLL_MODES_1_15.len(),
    };
    let p = n_terms.clamp(1, max_terms);
    if samples.len() < p {
        return Err(format!(
            "Need at least {} pupil samples to fit {} Zernike terms, got {}",
            p,
            p,
            samples.len()
        ));
    }

    let modes: Vec<ZernikeMode> = match convention {
        ZernikeConvention::OsaAnsi => OSA_MODES_0_15[..p].to_vec(),
        ZernikeConvention::Noll => NOLL_MODES_1_15[..p].to_vec(),
    };

    let y: Vec<f64> = samples
        .iter()
        .map(|s| if use_waves { s.opd_waves } else { s.opd_m })
        .collect();

    // Build A^T A and A^T y (size p x p <= 16 x 16).
    let mut ata = vec![0.0; p * p];
    let mut aty = vec![0.0; p];
    let mut row = vec![0.0; p];

    for (s, &yi) in samples.iter().zip(y.iter()) {
        let rho = (s.px * s.px + s.py * s.py).sqrt();
        let theta = s.py.atan2(s.px);
        for (j, m) in modes.iter().enumerate() {
            row[j] = eval_zernike_nm(m.radial_n, m.azimuthal_m, rho, theta);
        }
        for i in 0..p {
            aty[i] += row[i] * yi;
            for j in 0..p {
                ata[i * p + j] += row[i] * row[j];
            }
        }
    }

    // Solve dense linear system (A^T A) c = A^T y with partial pivoting.
    let coefficients = solve_dense_linear(p, &mut ata, &mut aty)?;

    // Residuals and RMS metrics.
    let m_f = samples.len() as f64;
    let mean_y = y.iter().sum::<f64>() / m_f;
    let sample_rms_wfe = (y.iter().map(|&v| (v - mean_y).powi(2)).sum::<f64>() / m_f).sqrt();
    let min_y = y.iter().copied().fold(f64::INFINITY, f64::min);
    let max_y = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    let mut res_sq = 0.0;
    for (s, &yi) in samples.iter().zip(y.iter()) {
        let rho = (s.px * s.px + s.py * s.py).sqrt();
        let theta = s.py.atan2(s.px);
        let y_hat: f64 = modes
            .iter()
            .zip(coefficients.iter())
            .map(|(m, &c)| c * eval_zernike_nm(m.radial_n, m.azimuthal_m, rho, theta))
            .sum();
        res_sq += (yi - y_hat).powi(2);
    }
    let residual_rms = (res_sq / m_f).sqrt();

    let rms_wfe_fit = modes
        .iter()
        .zip(coefficients.iter())
        .filter(|(m, _)| m.radial_n > 0)
        .map(|(_, &c)| c * c)
        .sum::<f64>()
        .sqrt();

    let rms_wfe_no_piston_tilt = modes
        .iter()
        .zip(coefficients.iter())
        .filter(|(m, _)| m.radial_n > 1)
        .map(|(_, &c)| c * c)
        .sum::<f64>()
        .sqrt();

    Ok(ZernikeFit {
        convention,
        modes,
        coefficients,
        rms_wfe_fit,
        rms_wfe_no_piston_tilt,
        residual_rms,
        sample_rms_wfe,
        sample_pv: max_y - min_y,
    })
}

/// Computes Maréchal Strehl ratio approximation `S ≈ exp(-(2 * pi * wfe_waves)^2)`.
///
/// Valid when `wfe_waves <= ~0.15` (Born & Wolf Ch. 9).
pub fn marechal_strehl(wfe_waves: f64) -> f64 {
    let phase = 2.0 * PI * wfe_waves;
    (-phase * phase).exp()
}

fn solve_dense_linear(n: usize, a: &mut [f64], b: &mut [f64]) -> Result<Vec<f64>, String> {
    for k in 0..n {
        let mut piv_row = k;
        let mut piv_val = a[k * n + k].abs();
        for i in (k + 1)..n {
            let v = a[i * n + k].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = i;
            }
        }
        if piv_val < 1e-14 {
            return Err("Singular Zernike normal equations (insufficient pupil coverage)".into());
        }
        if piv_row != k {
            for j in k..n {
                a.swap(k * n + j, piv_row * n + j);
            }
            b.swap(k, piv_row);
        }
        let diag = a[k * n + k];
        for i in (k + 1)..n {
            let factor = a[i * n + k] / diag;
            if factor.abs() > 0.0 {
                for j in k..n {
                    a[i * n + j] -= factor * a[k * n + j];
                }
                b[i] -= factor * b[k];
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= a[i * n + j] * x[j];
        }
        x[i] = s / a[i * n + i];
    }
    Ok(x)
}

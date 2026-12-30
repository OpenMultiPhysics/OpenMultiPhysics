//! Multi-port RF/microwave network analysis, Touchstone v1.1/v2.0 I/O, Loewner-AAA Adaptive
//! Frequency Sweep (AFS), Vector Fitting with passivity enforcement and SPICE `.subckt` synthesis,
//! and exact nodal-Y microwave circuit solvers under the $e^{+j\omega t}$ phasor convention.
//!
//! # Governing Equations & Conventions
//! - **Power-wave $N$-port conversions** with real positive per-port reference impedances
//!   $G_r = \operatorname{diag}(\sqrt{Z_{0,i}})$ (Kurokawa 1965; Marks & Williams 1992; Pozar 2011, Ch. 4):
//!   $$\bar{Z} = G_r^{-1} Z G_r^{-1}, \qquad \bar{Y} = G_r Y G_r,$$
//!   $$S = (\bar{Z} - I)(\bar{Z} + I)^{-1} = (I - \bar{Y})(I + \bar{Y})^{-1},$$
//!   $$Z = G_r (I + S)(I - S)^{-1} G_r, \qquad Y = G_r^{-1} (I - S)(I + S)^{-1} G_r^{-1}.$$
//! - **Port de-embedding** of transmission-line lead lengths $(\gamma_i \ell_i)$:
//!   $$S'_{ij} = S_{ij}\,\exp(\gamma_i \ell_i + \gamma_j \ell_j).$$
//! - **Passivity & stability**: passive iff $\sigma_{\max}(S) \le 1$; reciprocal iff $S = S^T$;
//!   2-port Rollett stability $K = \frac{1 - |S_{11}|^2 - |S_{22}|^2 + |\Delta|^2}{2 |S_{12} S_{21}|}$,
//!   $\Delta = S_{11} S_{22} - S_{12} S_{21}$.
//! - **Group delay**: $\tau_g(\omega) = -\frac{d\phi_{\text{unwrapped}}}{d\omega}$ [s].
//! - **Loewner-AAA rational interpolation** (Nakatsukasa, Sète & Trefethen 2018):
//!   barycentric rational approximation $r_c(x) = \frac{\sum_k w_k f_{c,k}/(x - z_k)}{\sum_k w_k/(x - z_k)}$
//!   with weights $w$ from the smallest right singular vector of the stacked vector-valued Loewner matrix.
//! - **Vector Fitting** (Gustavsen & Semlyen 1999): Sanathanan–Koerner pole-relocation iteration for
//!   $Y(s) = d + s e + \sum_{k=1}^N \frac{r_k}{s - a_k}$ with $\operatorname{Re}(a_k) < 0$, passivity
//!   condition $\operatorname{Re}(Y(j\omega)) \ge 0$, and Foster/RLC SPICE `.subckt` synthesis (Antonini 2003).
//!
//! # References
//! - D. M. Pozar, *Microwave Engineering*, 4th ed., Wiley, 2011, Ch. 4, 5, 7, 12.
//! - R. B. Marks & D. F. Williams, "A general waveguide circuit theory", *J. Res. Natl. Inst. Stand. Technol.*
//!   97(5):533–562, 1992.
//! - Y. Nakatsukasa, O. Sète & L. N. Trefethen, "The AAA algorithm for rational approximation",
//!   *SIAM J. Sci. Comput.* 40(3):A1494–A1522, 2018.
//! - B. Gustavsen & A. Semlyen, "Rational approximation of frequency domain responses by vector fitting",
//!   *IEEE Trans. Power Deliv.* 14(3):1052–1061, 1999.
//! - G. Antonini, "SPICE equivalent circuits of frequency-domain responses",
//!   *IEEE Trans. Electromagn. Compat.* 45(3):502–512, 2003.

use super::materials::C0;
pub use crate::io::export::{TouchstoneFormat, TouchstoneFreqUnit};
use faer::Mat;
use faer::linalg::solvers::{Solve, SolveLstsq};
use num_complex::Complex64 as C64;
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, SQRT_2};
use std::fmt::Write as _;

// =================================================================================================
// 1. Arbitrary N-Port Matrix Algebra & RF Diagnostics
// =================================================================================================

/// Multi-port complex network parameter matrix ($N \times N$, row-major) with per-port real
/// positive reference impedances $Z_{0,i} > 0$ [$\Omega$].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NPortMatrix {
    /// Number of network ports $N \ge 1$.
    pub n_ports: usize,
    /// Row-major $N \times N$ complex entries (`data[row * n_ports + col]`).
    pub data: Vec<C64>,
    /// Per-port real positive reference impedance $Z_{0,i}$ [$\Omega$] (length `n_ports`).
    pub z0: Vec<f64>,
}

impl NPortMatrix {
    /// Creates and validates an $N$-port matrix with per-port reference impedances `z0` [$\Omega$].
    pub fn new(n_ports: usize, data: Vec<C64>, z0: Vec<f64>) -> Result<Self, String> {
        if n_ports == 0 {
            return Err("NPortMatrix requires n_ports >= 1".into());
        }
        if data.len() != n_ports * n_ports {
            return Err(format!(
                "NPortMatrix data length {} does not match n_ports^2 = {}",
                data.len(),
                n_ports * n_ports
            ));
        }
        if z0.len() != n_ports {
            return Err(format!(
                "NPortMatrix z0 length {} does not match n_ports = {}",
                z0.len(),
                n_ports
            ));
        }
        if z0.iter().any(|&z| !z.is_finite() || z <= 0.0) {
            return Err("NPortMatrix reference impedances z0 must be finite and strictly positive".into());
        }
        Ok(Self { n_ports, data, z0 })
    }

    /// Creates a zero-filled $N$-port matrix with uniform reference impedance `z0_ohm` [$\Omega$].
    pub fn zeros(n_ports: usize, z0_ohm: f64) -> Self {
        Self {
            n_ports,
            data: vec![C64::new(0.0, 0.0); n_ports * n_ports],
            z0: vec![z0_ohm.max(1e-12); n_ports],
        }
    }

    /// Creates an $N \times N$ identity matrix with uniform reference impedance `z0_ohm` [$\Omega$].
    pub fn identity(n_ports: usize, z0_ohm: f64) -> Self {
        let mut m = Self::zeros(n_ports, z0_ohm);
        for i in 0..n_ports {
            m.set(i, i, C64::new(1.0, 0.0));
        }
        m
    }

    /// Returns entry $(r, c)$ (0-indexed).
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> C64 {
        self.data[row * self.n_ports + col]
    }

    /// Sets entry $(r, c)$ (0-indexed).
    #[inline]
    pub fn set(&mut self, row: usize, col: usize, val: C64) {
        self.data[row * self.n_ports + col] = val;
    }

    /// Converts to a `faer::Mat<C64>`.
    pub fn to_faer(&self) -> Mat<C64> {
        Mat::<C64>::from_fn(self.n_ports, self.n_ports, |i, j| self.get(i, j))
    }

    /// Constructs from a square `faer::Mat<C64>` and per-port reference impedances.
    pub fn from_faer(mat: &Mat<C64>, z0: Vec<f64>) -> Result<Self, String> {
        let n = mat.nrows();
        if mat.ncols() != n {
            return Err("from_faer requires a square matrix".into());
        }
        let mut data = Vec::with_capacity(n * n);
        for i in 0..n {
            for j in 0..n {
                data.push(mat[(i, j)]);
            }
        }
        Self::new(n, data, z0)
    }

    /// Converts scattering matrix $S$ to impedance matrix $Z = G_r (I + S)(I - S)^{-1} G_r$ [$\Omega$].
    pub fn s_to_z(&self) -> Result<Self, String> {
        let n = self.n_ports;
        let a = Mat::<C64>::from_fn(n, n, |i, j| {
            let id = if i == j { C64::new(1.0, 0.0) } else { C64::new(0.0, 0.0) };
            id + self.get(i, j)
        });
        let b = Mat::<C64>::from_fn(n, n, |i, j| {
            let id = if i == j { C64::new(1.0, 0.0) } else { C64::new(0.0, 0.0) };
            id - self.get(i, j)
        });
        let z_norm = mul_right_inv(&a, &b, "s_to_z: (I - S) is singular (open-circuit resonance)")?;
        let mut out = Self::zeros(n, 1.0);
        out.z0 = self.z0.clone();
        for i in 0..n {
            let si = self.z0[i].sqrt();
            for j in 0..n {
                let sj = self.z0[j].sqrt();
                out.set(i, j, z_norm[(i, j)] * (si * sj));
            }
        }
        Ok(out)
    }

    /// Converts impedance matrix $Z$ [$\Omega$] to scattering matrix $S = (\bar{Z} - I)(\bar{Z} + I)^{-1}$.
    pub fn z_to_s(&self) -> Result<Self, String> {
        let n = self.n_ports;
        let a = Mat::<C64>::from_fn(n, n, |i, j| {
            let zbar = self.get(i, j) / (self.z0[i] * self.z0[j]).sqrt();
            if i == j { zbar - C64::new(1.0, 0.0) } else { zbar }
        });
        let b = Mat::<C64>::from_fn(n, n, |i, j| {
            let zbar = self.get(i, j) / (self.z0[i] * self.z0[j]).sqrt();
            if i == j { zbar + C64::new(1.0, 0.0) } else { zbar }
        });
        let s = mul_right_inv(&a, &b, "z_to_s: (Z_norm + I) is singular")?;
        Self::from_faer(&s, self.z0.clone())
    }

    /// Converts scattering matrix $S$ to admittance matrix $Y = G_r^{-1} (I - S)(I + S)^{-1} G_r^{-1}$ [S].
    pub fn s_to_y(&self) -> Result<Self, String> {
        let n = self.n_ports;
        let a = Mat::<C64>::from_fn(n, n, |i, j| {
            let id = if i == j { C64::new(1.0, 0.0) } else { C64::new(0.0, 0.0) };
            id - self.get(i, j)
        });
        let b = Mat::<C64>::from_fn(n, n, |i, j| {
            let id = if i == j { C64::new(1.0, 0.0) } else { C64::new(0.0, 0.0) };
            id + self.get(i, j)
        });
        let y_norm = mul_right_inv(&a, &b, "s_to_y: (I + S) is singular (short-circuit resonance)")?;
        let mut out = Self::zeros(n, 1.0);
        out.z0 = self.z0.clone();
        for i in 0..n {
            let inv_si = 1.0 / self.z0[i].sqrt();
            for j in 0..n {
                let inv_sj = 1.0 / self.z0[j].sqrt();
                out.set(i, j, y_norm[(i, j)] * (inv_si * inv_sj));
            }
        }
        Ok(out)
    }

    /// Converts admittance matrix $Y$ [S] to scattering matrix $S = (I - \bar{Y})(I + \bar{Y})^{-1}$.
    pub fn y_to_s(&self) -> Result<Self, String> {
        let n = self.n_ports;
        let a = Mat::<C64>::from_fn(n, n, |i, j| {
            let ybar = self.get(i, j) * (self.z0[i] * self.z0[j]).sqrt();
            if i == j { C64::new(1.0, 0.0) - ybar } else { -ybar }
        });
        let b = Mat::<C64>::from_fn(n, n, |i, j| {
            let ybar = self.get(i, j) * (self.z0[i] * self.z0[j]).sqrt();
            if i == j { C64::new(1.0, 0.0) + ybar } else { ybar }
        });
        let s = mul_right_inv(&a, &b, "y_to_s: (I + Y_norm) is singular")?;
        Self::from_faer(&s, self.z0.clone())
    }

    /// Converts a 2-port $ABCD$ chain matrix (`[[A, B], [C, D]]`) into a 2-port scattering matrix
    /// with real positive port impedances `(z0_1, z0_2)` [$\Omega$].
    pub fn abcd_to_s(abcd: [[C64; 2]; 2], z0_1: f64, z0_2: f64) -> Result<Self, String> {
        if !z0_1.is_finite() || z0_1 <= 0.0 || !z0_2.is_finite() || z0_2 <= 0.0 {
            return Err("abcd_to_s requires positive finite port impedances".into());
        }
        let a = abcd[0][0];
        let b = abcd[0][1];
        let c = abcd[1][0];
        let d = abcd[1][1];
        let delta = a * z0_2 + b + c * (z0_1 * z0_2) + d * z0_1;
        if delta.norm() < 1e-30 {
            return Err("abcd_to_s: singular denominator".into());
        }
        let two_root = 2.0 * (z0_1 * z0_2).sqrt();
        let s11 = (a * z0_2 + b - c * (z0_1 * z0_2) - d * z0_1) / delta;
        let s12 = (a * d - b * c) * two_root / delta;
        let s21 = C64::new(two_root, 0.0) / delta;
        let s22 = (-a * z0_2 + b - c * (z0_1 * z0_2) + d * z0_1) / delta;
        Self::new(2, vec![s11, s12, s21, s22], vec![z0_1, z0_2])
    }

    /// Converts a 2-port scattering matrix $S$ into its $ABCD$ chain matrix `[[A, B], [C, D]]`.
    pub fn s_to_abcd(&self) -> Result<[[C64; 2]; 2], String> {
        if self.n_ports != 2 {
            return Err(format!("s_to_abcd requires a 2-port matrix, got {}-port", self.n_ports));
        }
        let s11 = self.get(0, 0);
        let s12 = self.get(0, 1);
        let s21 = self.get(1, 0);
        let s22 = self.get(1, 1);
        if s21.norm() < 1e-30 {
            return Err("s_to_abcd: S21 is zero (unilateral/isolated network has no finite ABCD)".into());
        }
        let z1 = self.z0[0];
        let z2 = self.z0[1];
        let denom = C64::new(2.0, 0.0) * s21;
        let one = C64::new(1.0, 0.0);
        let a = ((one + s11) * (one - s22) + s12 * s21) / denom * (z1 / z2).sqrt();
        let b = ((one + s11) * (one + s22) - s12 * s21) / denom * (z1 * z2).sqrt();
        let c = ((one - s11) * (one - s22) - s12 * s21) / denom / (z1 * z2).sqrt();
        let d = ((one - s11) * (one + s22) + s12 * s21) / denom * (z2 / z1).sqrt();
        Ok([[a, b], [c, d]])
    }

    /// Cascades two 2-port $ABCD$ chain matrices: $T_{\text{tot}} = T_a T_b$.
    #[inline]
    pub fn cascade_abcd(a: [[C64; 2]; 2], b: [[C64; 2]; 2]) -> [[C64; 2]; 2] {
        [
            [
                a[0][0] * b[0][0] + a[0][1] * b[1][0],
                a[0][0] * b[0][1] + a[0][1] * b[1][1],
            ],
            [
                a[1][0] * b[0][0] + a[1][1] * b[1][0],
                a[1][0] * b[0][1] + a[1][1] * b[1][1],
            ],
        ]
    }

    /// De-embeds transmission-line port extensions `gamma_l[i] = gamma_i * l_i` (dimensionless
    /// complex electrical length):
    /// $$S'_{ij} = S_{ij} \exp(\gamma_i \ell_i + \gamma_j \ell_j).$$
    pub fn deembed_ports(&self, gamma_l: &[C64]) -> Result<Self, String> {
        if gamma_l.len() != self.n_ports {
            return Err(format!(
                "deembed_ports: gamma_l length {} != n_ports {}",
                gamma_l.len(),
                self.n_ports
            ));
        }
        let factors: Vec<C64> = gamma_l.iter().map(|g| g.exp()).collect();
        let mut out = self.clone();
        for i in 0..self.n_ports {
            for j in 0..self.n_ports {
                out.set(i, j, self.get(i, j) * factors[i] * factors[j]);
            }
        }
        Ok(out)
    }

    /// Return loss at 0-indexed `port` [dB]: $\text{RL} = -20\log_{10}|S_{pp}|$.
    pub fn return_loss_db(&self, port: usize) -> f64 {
        -20.0 * self.get(port, port).norm().max(1e-15).log10()
    }

    /// Insertion loss from 0-indexed `p_in` to `p_out` [dB]: $\text{IL} = -20\log_{10}|S_{\text{out},\text{in}}|$.
    pub fn insertion_loss_db(&self, p_out: usize, p_in: usize) -> f64 {
        -20.0 * self.get(p_out, p_in).norm().max(1e-15).log10()
    }

    /// Voltage Standing Wave Ratio at 0-indexed `port`: $\text{VSWR} = \frac{1 + |S_{pp}|}{1 - |S_{pp}|}$.
    pub fn vswr(&self, port: usize) -> f64 {
        let g = self.get(port, port).norm();
        if g >= 1.0 - 1e-12 {
            f64::INFINITY
        } else {
            (1.0 + g) / (1.0 - g)
        }
    }

    /// Normalized Smith-chart impedance $z = \frac{1 + S_{pp}}{1 - S_{pp}}$ at 0-indexed `port`.
    pub fn smith_normalized_z(&self, port: usize) -> C64 {
        let gamma = self.get(port, port);
        let one = C64::new(1.0, 0.0);
        let denom = one - gamma;
        if denom.norm() < 1e-15 {
            C64::new(1e15, 0.0)
        } else {
            (one + gamma) / denom
        }
    }

    /// Normalized Smith-chart admittance $y = \frac{1 - S_{pp}}{1 + S_{pp}}$ at 0-indexed `port`.
    pub fn smith_normalized_y(&self, port: usize) -> C64 {
        let gamma = self.get(port, port);
        let one = C64::new(1.0, 0.0);
        let denom = one + gamma;
        if denom.norm() < 1e-15 {
            C64::new(1e15, 0.0)
        } else {
            (one - gamma) / denom
        }
    }

    /// Maximum singular value $\sigma_{\max}(S) = \|S\|_2$ computed via `faer` SVD.
    /// A passive network satisfies $\sigma_{\max}(S) \le 1$.
    pub fn passivity_max_singular_value(&self) -> Result<f64, String> {
        let m = self.to_faer();
        let svd = m.svd().map_err(|e| format!("passivity SVD failed: {e:?}"))?;
        let s = svd.S().column_vector();
        let mut max_sv = 0.0_f64;
        for i in 0..self.n_ports {
            let v = s[i].re.abs();
            if v > max_sv {
                max_sv = v;
            }
        }
        Ok(max_sv)
    }

    /// Returns `true` if $\sigma_{\max}(S) \le 1 + \text{tol}$.
    pub fn is_passive(&self, tol: f64) -> Result<bool, String> {
        Ok(self.passivity_max_singular_value()? <= 1.0 + tol.max(0.0))
    }

    /// Reciprocity error $\max_{i < j} |S_{ij} - S_{ji}|$ (zero for reciprocal networks).
    pub fn reciprocity_error(&self) -> f64 {
        let mut err = 0.0_f64;
        for i in 0..self.n_ports {
            for j in (i + 1)..self.n_ports {
                let d = (self.get(i, j) - self.get(j, i)).norm();
                if d > err {
                    err = d;
                }
            }
        }
        err
    }

    /// 2-port Rollett stability factor $(K, |\Delta|)$ (Pozar 2011, §12.2):
    /// $$\Delta = S_{11} S_{22} - S_{12} S_{21}, \qquad
    ///   K = \frac{1 - |S_{11}|^2 - |S_{22}|^2 + |\Delta|^2}{2 |S_{12} S_{21}|}.$$
    /// Unconditionally stable when $K > 1$ and $|\Delta| < 1$.
    pub fn rollett_stability(&self) -> Result<(f64, f64), String> {
        if self.n_ports != 2 {
            return Err(format!("rollett_stability requires a 2-port matrix, got {}-port", self.n_ports));
        }
        let s11 = self.get(0, 0);
        let s12 = self.get(0, 1);
        let s21 = self.get(1, 0);
        let s22 = self.get(1, 1);
        let delta = s11 * s22 - s12 * s21;
        let delta_mag = delta.norm();
        let denom = 2.0 * (s12 * s21).norm();
        let k = if denom < 1e-30 {
            f64::INFINITY
        } else {
            (1.0 - s11.norm_sqr() - s22.norm_sqr() + delta_mag * delta_mag) / denom
        };
        Ok((k, delta_mag))
    }
}

/// Computes group delay $\tau_g(f) = -\frac{1}{2\pi}\frac{d\phi_{\text{unwrapped}}}{df}$ [s]
/// from frequency samples `freqs_hz` [Hz] and transmission response `s21`.
pub fn group_delay_s(freqs_hz: &[f64], s21: &[C64]) -> Vec<f64> {
    let n = freqs_hz.len().min(s21.len());
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0.0];
    }
    // Unwrap phase continuously across frequency samples.
    let mut phi = Vec::with_capacity(n);
    phi.push(s21[0].arg());
    for i in 1..n {
        let mut p = s21[i].arg();
        let prev = phi[i - 1];
        let mut diff = p - prev;
        while diff > PI {
            p -= 2.0 * PI;
            diff -= 2.0 * PI;
        }
        while diff < -PI {
            p += 2.0 * PI;
            diff += 2.0 * PI;
        }
        phi.push(p);
    }

    let mut gd = vec![0.0; n];
    for i in 0..n {
        let dphi_df = if i == 0 {
            let df = (freqs_hz[1] - freqs_hz[0]).max(1e-30);
            (phi[1] - phi[0]) / df
        } else if i == n - 1 {
            let df = (freqs_hz[n - 1] - freqs_hz[n - 2]).max(1e-30);
            (phi[n - 1] - phi[n - 2]) / df
        } else {
            // Non-uniform 3-point Lagrange derivative at freqs_hz[i].
            let h1 = (freqs_hz[i] - freqs_hz[i - 1]).max(1e-30);
            let h2 = (freqs_hz[i + 1] - freqs_hz[i]).max(1e-30);
            let w0 = -h2 / (h1 * (h1 + h2));
            let w1 = (h2 - h1) / (h1 * h2);
            let w2 = h1 / (h2 * (h1 + h2));
            w0 * phi[i - 1] + w1 * phi[i] + w2 * phi[i + 1]
        };
        gd[i] = -dphi_df / (2.0 * PI);
    }
    gd
}

/// Computes `A * B^{-1}` for square `n x n` complex matrices via `faer` partial-pivoting LU.
fn mul_right_inv(a: &Mat<C64>, b: &Mat<C64>, err_msg: &str) -> Result<Mat<C64>, String> {
    let n = b.nrows();
    let scale = (0..n)
        .flat_map(|i| (0..n).map(move |j| b[(i, j)].norm()))
        .fold(0.0_f64, f64::max)
        .max(1e-300);
    let lu = b.partial_piv_lu();
    let u = lu.U();
    for k in 0..n {
        let piv = u[(k, k)].norm();
        if !piv.is_finite() || piv <= 1e-14 * scale {
            return Err(err_msg.to_string());
        }
    }
    let eye = Mat::<C64>::from_fn(n, n, |i, j| {
        if i == j { C64::new(1.0, 0.0) } else { C64::new(0.0, 0.0) }
    });
    let b_inv = Solve::solve(&lu, &eye);
    let mut out = Mat::<C64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let mut acc = C64::new(0.0, 0.0);
            for k in 0..n {
                acc += a[(i, k)] * b_inv[(k, j)];
            }
            out[(i, j)] = acc;
        }
    }
    Ok(out)
}

// =================================================================================================
// 2. Touchstone v1.1 & v2.0 `.sNp` Parser & Formatter
// =================================================================================================

/// Network parameter family stored in a Touchstone `.sNp` file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TouchstoneParamKind {
    #[default]
    S,
    Y,
    Z,
    G,
    H,
}

impl TouchstoneParamKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_uppercase().as_str() {
            "S" => Some(Self::S),
            "Y" => Some(Self::Y),
            "Z" => Some(Self::Z),
            "G" => Some(Self::G),
            "H" => Some(Self::H),
            _ => None,
        }
    }

    pub fn code(self) -> &'static str {
        match self {
            Self::S => "S",
            Self::Y => "Y",
            Self::Z => "Z",
            Self::G => "G",
            Self::H => "H",
        }
    }
}

/// Touchstone file format specification version.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TouchstoneVersion {
    #[default]
    V1_1,
    V2_0,
}

/// Multi-port Touchstone v1.1 / v2.0 network dataset.
#[derive(Clone, Debug, PartialEq)]
pub struct TouchstoneData {
    pub version: TouchstoneVersion,
    pub n_ports: usize,
    pub param: TouchstoneParamKind,
    pub format: TouchstoneFormat,
    pub freq_unit: TouchstoneFreqUnit,
    /// Per-port reference impedances $Z_{0,i}$ [$\Omega$] (length `n_ports`).
    pub z0: Vec<f64>,
    /// Frequency points in Hz.
    pub freqs_hz: Vec<f64>,
    /// Network matrices at each frequency point.
    pub matrices: Vec<NPortMatrix>,
    /// Optional header comment lines (stored without leading `!`).
    pub comments: Vec<String>,
}

fn c64_to_ts_pair(c: C64, fmt: TouchstoneFormat) -> (f64, f64) {
    match fmt {
        TouchstoneFormat::Ri => (c.re, c.im),
        TouchstoneFormat::Ma => (c.norm(), c.arg().to_degrees()),
        TouchstoneFormat::Db => (20.0 * c.norm().max(1e-300).log10(), c.arg().to_degrees()),
    }
}

fn ts_pair_to_c64(a: f64, b: f64, fmt: TouchstoneFormat) -> C64 {
    match fmt {
        TouchstoneFormat::Ri => C64::new(a, b),
        TouchstoneFormat::Ma => C64::from_polar(a, b.to_radians()),
        TouchstoneFormat::Db => C64::from_polar(10.0_f64.powf(a / 20.0), b.to_radians()),
    }
}

/// Formats a [`TouchstoneData`] dataset as a compliant Touchstone v1.1 or v2.0 `.sNp` string.
///
/// Follows the Touchstone specification column ordering:
/// - 1-port: `freq S11`
/// - 2-port: `freq S11 S21 S12 S22` (`21_12` order)
/// - 3-port / 4-port: row-major, one row per line
/// - $N \ge 5$-port: row-major, up to 4 complex pairs per line with each matrix row starting on a new line
pub fn format_touchstone_snp(data: &TouchstoneData) -> Result<String, String> {
    if data.n_ports == 0 {
        return Err("format_touchstone_snp: n_ports must be >= 1".into());
    }
    if data.freqs_hz.len() != data.matrices.len() {
        return Err("format_touchstone_snp: freqs_hz and matrices lengths differ".into());
    }
    if data.z0.len() != data.n_ports {
        return Err("format_touchstone_snp: z0 length must match n_ports".into());
    }
    let mut out = String::with_capacity(256 + data.freqs_hz.len() * data.n_ports * data.n_ports * 28);
    for c in &data.comments {
        let _ = writeln!(out, "! {}", c.trim());
    }
    let z0_opt = data.z0[0];
    if data.version == TouchstoneVersion::V2_0 {
        let _ = writeln!(out, "[Version] 2.0");
    }
    let _ = writeln!(
        out,
        "# {} {} {} R {}",
        data.freq_unit.code(),
        data.param.code(),
        data.format.code(),
        z0_opt
    );
    if data.version == TouchstoneVersion::V2_0 {
        let _ = writeln!(out, "[Number of Ports] {}", data.n_ports);
        if data.n_ports == 2 {
            let _ = writeln!(out, "[Two-Port Data Order] 21_12");
        }
        let _ = writeln!(out, "[Number of Frequencies] {}", data.freqs_hz.len());
        let has_per_port_z0 = data.z0.iter().any(|&z| (z - z0_opt).abs() > 1e-12);
        if has_per_port_z0 {
            let _ = write!(out, "[Reference]");
            for &z in &data.z0 {
                let _ = write!(out, " {z}");
            }
            let _ = writeln!(out);
        }
        let _ = writeln!(out, "[Matrix Format] Full");
        let _ = writeln!(out, "[Network Data]");
    }

    let scale = data.freq_unit.scale();
    let n = data.n_ports;
    for (idx, (&f_hz, mat)) in data.freqs_hz.iter().zip(data.matrices.iter()).enumerate() {
        if mat.n_ports != n {
            return Err(format!(
                "format_touchstone_snp: matrix at index {idx} has {} ports, expected {n}",
                mat.n_ports
            ));
        }
        let f_scaled = f_hz / scale;
        if n == 1 {
            let (a, b) = c64_to_ts_pair(mat.get(0, 0), data.format);
            let _ = writeln!(out, "{f_scaled:.10e} {a:.10e} {b:.10e}");
        } else if n == 2 {
            // Touchstone 2-port order: S11 S21 S12 S22
            let order = [(0, 0), (1, 0), (0, 1), (1, 1)];
            let _ = write!(out, "{f_scaled:.10e}");
            for &(r, c) in &order {
                let (a, b) = c64_to_ts_pair(mat.get(r, c), data.format);
                let _ = write!(out, " {a:.10e} {b:.10e}");
            }
            let _ = writeln!(out);
        } else {
            for r in 0..n {
                let mut col = 0;
                while col < n {
                    if r == 0 && col == 0 {
                        let _ = write!(out, "{f_scaled:.10e}");
                    } else {
                        let _ = write!(out, "                ");
                    }
                    let end = (col + 4).min(n);
                    for c in col..end {
                        let (a, b) = c64_to_ts_pair(mat.get(r, c), data.format);
                        let _ = write!(out, " {a:.10e} {b:.10e}");
                    }
                    let _ = writeln!(out);
                    col = end;
                }
            }
        }
    }

    if data.version == TouchstoneVersion::V2_0 {
        let _ = writeln!(out, "[End]");
    }
    Ok(out)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TsMatrixLayout {
    Full,
    Lower,
    Upper,
}

/// Parses a Touchstone v1.1 or v2.0 `.sNp` file into [`TouchstoneData`].
///
/// For Touchstone v1.1 files where port count is normally carried by the `.sNp` filename extension,
/// pass `n_ports_hint = Some(n)`. If `None`, v2.0 files read `[Number of Ports]`, and v1.1 files
/// attempt unambiguous inference from the first data line (`1`-port: 3 tokens, `2`-port: 9 tokens).
pub fn parse_touchstone_snp(text: &str, n_ports_hint: Option<usize>) -> Result<TouchstoneData, String> {
    let mut version = TouchstoneVersion::V1_1;
    let mut freq_unit = TouchstoneFreqUnit::Ghz;
    let mut param = TouchstoneParamKind::S;
    let mut format = TouchstoneFormat::Ma;
    let mut z0_default = 50.0_f64;
    let mut n_ports = n_ports_hint;
    let mut two_port_order_21_12 = true;
    let mut matrix_layout = TsMatrixLayout::Full;
    let mut ref_z0: Option<Vec<f64>> = None;
    let mut comments = Vec::new();
    let mut in_v2_data = false;
    let mut numbers: Vec<f64> = Vec::new();
    let mut first_data_line_tokens: Option<usize> = None;
    let mut collecting_ref = false;

    for raw_line in text.lines() {
        let (code_part, comment_part) = match raw_line.find('!') {
            Some(pos) => (&raw_line[..pos], Some(&raw_line[pos + 1..])),
            None => (raw_line, None),
        };
        if let Some(c) = comment_part {
            let trimmed = c.trim();
            if !trimmed.is_empty() && numbers.is_empty() {
                comments.push(trimmed.to_string());
            }
        }
        let line = code_part.trim();
        if line.is_empty() {
            continue;
        }

        // Option line (`# ...`)
        if let Some(rest) = line.strip_prefix('#') {
            collecting_ref = false;
            let tokens: Vec<&str> = rest.split_whitespace().collect();
            let mut i = 0;
            while i < tokens.len() {
                let tok = tokens[i];
                if let Some(u) = TouchstoneFreqUnit::parse(tok) {
                    freq_unit = u;
                } else if let Some(p) = TouchstoneParamKind::parse(tok) {
                    param = p;
                } else if let Some(f) = TouchstoneFormat::parse(tok) {
                    format = f;
                } else if tok.eq_ignore_ascii_case("R") {
                    if i + 1 < tokens.len() {
                        z0_default = tokens[i + 1]
                            .parse::<f64>()
                            .map_err(|_| format!("invalid R value in option line: '{}'", tokens[i + 1]))?;
                        i += 1;
                    }
                }
                i += 1;
            }
            continue;
        }

        // Touchstone v2.0 bracketed keyword
        if line.starts_with('[') {
            collecting_ref = false;
            let end_br = line
                .find(']')
                .ok_or_else(|| format!("unclosed Touchstone v2.0 keyword: '{line}'"))?;
            let kw = line[1..end_br].trim().to_ascii_lowercase();
            let val = line[end_br + 1..].trim();
            match kw.as_str() {
                "version" => {
                    if val.starts_with('2') {
                        version = TouchstoneVersion::V2_0;
                    }
                }
                "number of ports" => {
                    let np = val
                        .split_whitespace()
                        .next()
                        .ok_or("missing [Number of Ports] value")?
                        .parse::<usize>()
                        .map_err(|_| format!("invalid [Number of Ports]: '{val}'"))?;
                    n_ports = Some(np);
                }
                "two-port data order" => {
                    if val.eq_ignore_ascii_case("12_21") {
                        two_port_order_21_12 = false;
                    } else if val.eq_ignore_ascii_case("21_12") {
                        two_port_order_21_12 = true;
                    } else {
                        return Err(format!("unsupported [Two-Port Data Order]: '{val}'"));
                    }
                }
                "matrix format" => {
                    if val.eq_ignore_ascii_case("full") {
                        matrix_layout = TsMatrixLayout::Full;
                    } else if val.eq_ignore_ascii_case("lower") {
                        matrix_layout = TsMatrixLayout::Lower;
                    } else if val.eq_ignore_ascii_case("upper") {
                        matrix_layout = TsMatrixLayout::Upper;
                    } else {
                        return Err(format!("unsupported [Matrix Format]: '{val}'"));
                    }
                }
                "reference" => {
                    let mut zs = Vec::new();
                    for tok in val.split_whitespace() {
                        zs.push(
                            tok.parse::<f64>()
                                .map_err(|_| format!("invalid [Reference] value: '{tok}'"))?,
                        );
                    }
                    ref_z0 = Some(zs);
                    collecting_ref = true;
                }
                "network data" => {
                    in_v2_data = true;
                }
                "noise data" | "end" => {
                    break;
                }
                _ => {
                    // Other valid v2.0 metadata keywords ([Number of Frequencies], [Mixed-Mode Order], etc.)
                }
            }
            continue;
        }

        if collecting_ref {
            if let Some(ref mut zs) = ref_z0 {
                let mut all_ok = true;
                let mut parsed = Vec::new();
                for tok in line.split_whitespace() {
                    if let Ok(v) = tok.parse::<f64>() {
                        parsed.push(v);
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok && !parsed.is_empty() {
                    zs.extend(parsed);
                    continue;
                }
            }
            collecting_ref = false;
        }

        if version == TouchstoneVersion::V2_0 && !in_v2_data {
            continue;
        }

        // Numeric network data line
        let mut line_count = 0usize;
        for tok in line.split_whitespace() {
            let v = tok
                .parse::<f64>()
                .map_err(|_| format!("invalid numeric token in Touchstone data: '{tok}'"))?;
            numbers.push(v);
            line_count += 1;
        }
        if first_data_line_tokens.is_none() && line_count > 0 {
            first_data_line_tokens = Some(line_count);
        }
    }

    let n = match n_ports {
        Some(np) if np >= 1 => np,
        _ => match first_data_line_tokens {
            Some(3) => 1,
            Some(9) => 2,
            Some(7) => 3,
            _ => {
                return Err(
                    "parse_touchstone_snp: unable to infer port count; provide n_ports_hint or v2.0 [Number of Ports]"
                        .into(),
                );
            }
        },
    };

    let z0 = match ref_z0 {
        Some(v) if v.len() == n => v,
        Some(v) if !v.is_empty() => {
            return Err(format!(
                "parse_touchstone_snp: [Reference] count {} != n_ports {n}",
                v.len()
            ));
        }
        _ => vec![z0_default; n],
    };

    let entries_per_freq = match matrix_layout {
        TsMatrixLayout::Full => n * n,
        TsMatrixLayout::Lower | TsMatrixLayout::Upper => n * (n + 1) / 2,
    };
    let nums_per_freq = 1 + 2 * entries_per_freq;
    if numbers.is_empty() || numbers.len() % nums_per_freq != 0 {
        return Err(format!(
            "parse_touchstone_snp: {} numeric values is not a positive multiple of {} for {n}-port data",
            numbers.len(),
            nums_per_freq
        ));
    }

    let n_freq = numbers.len() / nums_per_freq;
    let scale = freq_unit.scale();
    let mut freqs_hz = Vec::with_capacity(n_freq);
    let mut matrices = Vec::with_capacity(n_freq);

    for k in 0..n_freq {
        let base = k * nums_per_freq;
        freqs_hz.push(numbers[base] * scale);
        let mut mat = NPortMatrix::zeros(n, z0[0]);
        mat.z0 = z0.clone();

        if n == 2 && matrix_layout == TsMatrixLayout::Full {
            let p0 = ts_pair_to_c64(numbers[base + 1], numbers[base + 2], format);
            let p1 = ts_pair_to_c64(numbers[base + 3], numbers[base + 4], format);
            let p2 = ts_pair_to_c64(numbers[base + 5], numbers[base + 6], format);
            let p3 = ts_pair_to_c64(numbers[base + 7], numbers[base + 8], format);
            mat.set(0, 0, p0);
            if two_port_order_21_12 {
                mat.set(1, 0, p1);
                mat.set(0, 1, p2);
            } else {
                mat.set(0, 1, p1);
                mat.set(1, 0, p2);
            }
            mat.set(1, 1, p3);
        } else {
            let mut offset = base + 1;
            match matrix_layout {
                TsMatrixLayout::Full => {
                    for r in 0..n {
                        for c in 0..n {
                            let val = ts_pair_to_c64(numbers[offset], numbers[offset + 1], format);
                            mat.set(r, c, val);
                            offset += 2;
                        }
                    }
                }
                TsMatrixLayout::Lower => {
                    for r in 0..n {
                        for c in 0..=r {
                            let val = ts_pair_to_c64(numbers[offset], numbers[offset + 1], format);
                            mat.set(r, c, val);
                            mat.set(c, r, val);
                            offset += 2;
                        }
                    }
                }
                TsMatrixLayout::Upper => {
                    for r in 0..n {
                        for c in r..n {
                            let val = ts_pair_to_c64(numbers[offset], numbers[offset + 1], format);
                            mat.set(r, c, val);
                            mat.set(c, r, val);
                            offset += 2;
                        }
                    }
                }
            }
        }
        matrices.push(mat);
    }

    Ok(TouchstoneData {
        version,
        n_ports: n,
        param,
        format,
        freq_unit,
        z0,
        freqs_hz,
        matrices,
        comments,
    })
}

// =================================================================================================
// 3. Loewner-AAA Adaptive Frequency Sweep (Nakatsukasa, Sète & Trefethen 2018)
// =================================================================================================

/// Configuration for the Loewner-AAA Adaptive Frequency Sweep (AFS).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AfsConfig {
    /// Sweep start frequency $f_{\text{start}}$ [Hz].
    pub f_start_hz: f64,
    /// Sweep stop frequency $f_{\text{stop}}$ [Hz].
    pub f_stop_hz: f64,
    /// Number of dense output frequency points (default `401`).
    pub n_dense: usize,
    /// Use logarithmic frequency spacing if `true`, linear spacing if `false`.
    pub log_spacing: bool,
    /// Initial seed full-wave evaluations across the band (minimum `3`, default `7`).
    pub min_samples: usize,
    /// Maximum full-wave evaluation budget (default `40`).
    pub max_samples: usize,
    /// Target relative convergence tolerance between consecutive rational models (default `1e-3`).
    pub tol: f64,
    /// Maximum rational order $m$ in the AAA barycentric representation (default `24`).
    pub max_order: usize,
}

impl Default for AfsConfig {
    fn default() -> Self {
        Self {
            f_start_hz: 1.0e9,
            f_stop_hz: 10.0e9,
            n_dense: 401,
            log_spacing: false,
            min_samples: 7,
            max_samples: 40,
            tol: 1e-3,
            max_order: 24,
        }
    }
}

/// Vector-valued barycentric rational approximant built by the AAA algorithm on normalized
/// coordinate $x \in [-1, 1]$:
/// $$r_c(x) = \frac{\sum_{j=1}^m \frac{w_j f_{c,j}}{x - z_j}}{\sum_{j=1}^m \frac{w_j}{x - z_j}}.$$
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AaaRational {
    /// Support coordinates $z_j \in [-1, 1]$ (length $m$).
    pub support_x: Vec<f64>,
    /// Shared complex barycentric weights $w_j$ (length $m$).
    pub weights: Vec<C64>,
    /// Function values at support points: `support_f[j][c]` for support $j$, channel $c$.
    pub support_f: Vec<Vec<C64>>,
    /// Number of complex channels $K$.
    pub n_channels: usize,
    /// Reference frequency span `[f_start_hz, f_stop_hz]` for coordinate un-normalization.
    pub f_start_hz: f64,
    pub f_stop_hz: f64,
    /// Maximum training error achieved on non-support sample points.
    pub fit_error: f64,
}

impl AaaRational {
    /// Fits a shared-pole vector-valued AAA rational model to samples `(xs, ys)` where
    /// `xs[i] in [-1, 1]` and `ys[i]` has length `n_channels`.
    pub fn fit(
        xs: &[f64],
        ys: &[Vec<C64>],
        f_start_hz: f64,
        f_stop_hz: f64,
        tol: f64,
        max_order: usize,
    ) -> Result<Self, String> {
        let n_pts = xs.len();
        if n_pts == 0 || ys.len() != n_pts {
            return Err("AaaRational::fit requires non-empty matching xs and ys".into());
        }
        let n_ch = ys[0].len();
        if n_ch == 0 || ys.iter().any(|v| v.len() != n_ch) {
            return Err("AaaRational::fit requires uniform non-zero channel count".into());
        }
        if n_pts == 1 {
            return Ok(Self {
                support_x: vec![xs[0]],
                weights: vec![C64::new(1.0, 0.0)],
                support_f: vec![ys[0].clone()],
                n_channels: n_ch,
                f_start_hz,
                f_stop_hz,
                fit_error: 0.0,
            });
        }

        let y_scale = ys
            .iter()
            .flat_map(|row| row.iter())
            .map(|c| c.norm())
            .fold(0.0_f64, f64::max)
            .max(1e-12);

        // Initial constant approximation = mean across sample points.
        let mut r_est: Vec<Vec<C64>> = vec![vec![C64::new(0.0, 0.0); n_ch]; n_pts];
        let mut mean_y = vec![C64::new(0.0, 0.0); n_ch];
        for row in ys {
            for c in 0..n_ch {
                mean_y[c] += row[c];
            }
        }
        for c in 0..n_ch {
            mean_y[c] /= n_pts as f64;
        }
        for row in &mut r_est {
            row.clone_from(&mean_y);
        }

        let mut is_support = vec![false; n_pts];
        let mut support_idx: Vec<usize> = Vec::new();
        let m_limit = max_order.min(n_pts - 1).max(1);

        let mut best_model: Option<Self> = None;
        let mut best_err = f64::INFINITY;

        for _step in 0..m_limit {
            // Greedy selection: pick remaining point with maximum error across channels.
            let mut next_idx = None;
            let mut max_err = -1.0_f64;
            for i in 0..n_pts {
                if is_support[i] {
                    continue;
                }
                let mut e_i = 0.0_f64;
                for c in 0..n_ch {
                    let d = (ys[i][c] - r_est[i][c]).norm();
                    if d > e_i {
                        e_i = d;
                    }
                }
                if e_i > max_err {
                    max_err = e_i;
                    next_idx = Some(i);
                }
            }
            let Some(j_star) = next_idx else {
                break;
            };
            is_support[j_star] = true;
            support_idx.push(j_star);
            let m = support_idx.len();

            let test_idx: Vec<usize> = (0..n_pts).filter(|&i| !is_support[i]).collect();
            if test_idx.is_empty() {
                break;
            }
            let n_test = test_idx.len();

            // Build stacked vector-valued Loewner matrix A of shape (n_ch * n_test) x m.
            let n_rows = n_ch * n_test;
            let mut loewner = Mat::<C64>::zeros(n_rows, m);
            for (ti, &i_pt) in test_idx.iter().enumerate() {
                for (k, &s_pt) in support_idx.iter().enumerate() {
                    let dx = xs[i_pt] - xs[s_pt];
                    let inv_dx = if dx.abs() < 1e-15 { 0.0 } else { 1.0 / dx };
                    for c in 0..n_ch {
                        loewner[(c * n_test + ti, k)] = (ys[i_pt][c] - ys[s_pt][c]) * inv_dx;
                    }
                }
            }

            // Full SVD guarantees V is m x m even when n_rows < m.
            let svd = loewner.svd().map_err(|e| format!("AAA Loewner SVD failed: {e:?}"))?;
            let v_mat = svd.V();
            let mut weights = Vec::with_capacity(m);
            for k in 0..m {
                weights.push(v_mat[(k, m - 1)]);
            }

            // Normalize weights to unit L2 norm.
            let w_norm = weights.iter().map(|w| w.norm_sqr()).sum::<f64>().sqrt();
            if w_norm > 0.0 {
                for w in &mut weights {
                    *w /= w_norm;
                }
            } else {
                weights.fill(C64::new(1.0 / (m as f64).sqrt(), 0.0));
            }

            // Evaluate rational approximant on test points and compute residual.
            let mut cur_err = 0.0_f64;
            let mut finite_ok = true;
            for &i_pt in &test_idx {
                let mut den = C64::new(0.0, 0.0);
                let mut nums = vec![C64::new(0.0, 0.0); n_ch];
                for (k, &s_pt) in support_idx.iter().enumerate() {
                    let inv_dx = 1.0 / (xs[i_pt] - xs[s_pt]);
                    let term = weights[k] * inv_dx;
                    den += term;
                    for c in 0..n_ch {
                        nums[c] += term * ys[s_pt][c];
                    }
                }
                if den.norm() < 1e-30 {
                    finite_ok = false;
                    break;
                }
                for c in 0..n_ch {
                    let val = nums[c] / den;
                    r_est[i_pt][c] = val;
                    let d = (ys[i_pt][c] - val).norm();
                    if !d.is_finite() {
                        finite_ok = false;
                    } else if d > cur_err {
                        cur_err = d;
                    }
                }
            }
            if !finite_ok {
                continue;
            }

            let candidate = Self {
                support_x: support_idx.iter().map(|&idx| xs[idx]).collect(),
                weights,
                support_f: support_idx.iter().map(|&idx| ys[idx].clone()).collect(),
                n_channels: n_ch,
                f_start_hz,
                f_stop_hz,
                fit_error: cur_err / y_scale,
            };

            if cur_err < best_err {
                best_err = cur_err;
                best_model = Some(candidate);
            }
            if cur_err <= tol * y_scale {
                break;
            }
        }

        best_model.ok_or_else(|| "AaaRational::fit failed to construct a valid rational model".into())
    }

    /// Evaluates the vector-valued rational approximant at normalized coordinate $x \in [-1, 1]$.
    pub fn eval_x(&self, x: f64) -> Vec<C64> {
        let m = self.support_x.len();
        for k in 0..m {
            if (x - self.support_x[k]).abs() < 1e-13 {
                return self.support_f[k].clone();
            }
        }
        let mut den = C64::new(0.0, 0.0);
        let mut nums = vec![C64::new(0.0, 0.0); self.n_channels];
        for k in 0..m {
            let term = self.weights[k] / (x - self.support_x[k]);
            den += term;
            for c in 0..self.n_channels {
                nums[c] += term * self.support_f[k][c];
            }
        }
        if den.norm() < 1e-30 {
            return self.support_f[0].clone();
        }
        for c in 0..self.n_channels {
            nums[c] /= den;
        }
        nums
    }

    /// Evaluates the rational approximant at physical frequency `freq_hz` [Hz].
    pub fn eval_freq(&self, freq_hz: f64) -> Vec<C64> {
        let span = (self.f_stop_hz - self.f_start_hz).max(1e-30);
        let x = 2.0 * (freq_hz - self.f_start_hz) / span - 1.0;
        self.eval_x(x)
    }

    /// Barycentric denominator magnitude $|D(x)|$ (small values indicate proximity to a pole).
    fn denom_norm_x(&self, x: f64) -> f64 {
        let m = self.support_x.len();
        for k in 0..m {
            if (x - self.support_x[k]).abs() < 1e-13 {
                return f64::INFINITY;
            }
        }
        let mut den = C64::new(0.0, 0.0);
        for k in 0..m {
            den += self.weights[k] / (x - self.support_x[k]);
        }
        den.norm()
    }

    /// Rational polynomial degree $m - 1$.
    pub fn order(&self) -> usize {
        self.support_x.len().saturating_sub(1)
    }
}

/// Output of the Loewner-AAA Adaptive Frequency Sweep.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AfsResult {
    /// Dense output frequencies [Hz] (length `n_dense`).
    pub freqs_hz: Vec<f64>,
    /// Interpolated complex multi-channel response at each dense frequency (`responses[i][c]`).
    pub responses: Vec<Vec<C64>>,
    /// Actual frequencies where the full-wave evaluator was invoked [Hz].
    pub sampled_freqs_hz: Vec<f64>,
    /// Total number of full-wave evaluations performed.
    pub n_evals: usize,
    /// Speedup factor `n_dense as f64 / n_evals as f64`.
    pub speedup: f64,
    /// Estimated maximum relative error across the dense grid.
    pub estimated_max_error: f64,
    /// Whether the adaptive sweep met `cfg.tol` within `cfg.max_samples`.
    pub converged: bool,
    /// Rational order (number of poles) of the final AAA model.
    pub n_poles: usize,
}

/// Runs a Loewner-AAA Adaptive Frequency Sweep over `[cfg.f_start_hz, cfg.f_stop_hz]`.
///
/// Calls the expensive full-wave evaluator `eval(freq_hz)` only at adaptively chosen frequencies,
/// constructing a vector-valued AAA barycentric rational surrogate and selecting each new sample
/// at the point of largest rational-model discrepancy (or spurious-pole proximity) until both the
/// dense surrogate change and the verified true residual drop below `cfg.tol`.
pub fn adaptive_frequency_sweep<F>(cfg: &AfsConfig, mut eval: F) -> Result<AfsResult, String>
where
    F: FnMut(f64) -> Result<Vec<C64>, String>,
{
    if !cfg.f_start_hz.is_finite() || !cfg.f_stop_hz.is_finite() || cfg.f_stop_hz < cfg.f_start_hz {
        return Err("adaptive_frequency_sweep: invalid frequency span".into());
    }
    let n_dense = cfg.n_dense.max(1);
    if n_dense == 1 || (cfg.f_stop_hz - cfg.f_start_hz).abs() < 1e-12 {
        let r = eval(cfg.f_start_hz)?;
        return Ok(AfsResult {
            freqs_hz: vec![cfg.f_start_hz],
            responses: vec![r],
            sampled_freqs_hz: vec![cfg.f_start_hz],
            n_evals: 1,
            speedup: 1.0,
            estimated_max_error: 0.0,
            converged: true,
            n_poles: 0,
        });
    }
    if cfg.log_spacing && cfg.f_start_hz <= 0.0 {
        return Err("adaptive_frequency_sweep: log_spacing requires f_start_hz > 0".into());
    }

    // Build dense output grid.
    let dense_freqs: Vec<f64> = (0..n_dense)
        .map(|i| {
            let t = i as f64 / (n_dense - 1) as f64;
            if cfg.log_spacing {
                cfg.f_start_hz * (cfg.f_stop_hz / cfg.f_start_hz).powf(t)
            } else {
                cfg.f_start_hz + t * (cfg.f_stop_hz - cfg.f_start_hz)
            }
        })
        .collect();

    let span = cfg.f_stop_hz - cfg.f_start_hz;
    let to_x = |f: f64| 2.0 * (f - cfg.f_start_hz) / span - 1.0;
    let dense_xs: Vec<f64> = dense_freqs.iter().map(|&f| to_x(f)).collect();

    let min_samples = cfg.min_samples.max(3).min(n_dense);
    let max_samples = cfg.max_samples.max(min_samples).min(n_dense);

    // If budget already covers the entire dense grid, evaluate directly.
    if n_dense <= min_samples {
        let mut responses = Vec::with_capacity(n_dense);
        for &f in &dense_freqs {
            responses.push(eval(f)?);
        }
        return Ok(AfsResult {
            freqs_hz: dense_freqs.clone(),
            responses,
            sampled_freqs_hz: dense_freqs,
            n_evals: n_dense,
            speedup: 1.0,
            estimated_max_error: 0.0,
            converged: true,
            n_poles: 0,
        });
    }

    // Seed with Chebyshev-Lobatto-distributed indices mapped onto the dense grid (endpoints included).
    let mut sampled_dense_mask = vec![false; n_dense];
    let mut sampled_freqs: Vec<f64> = Vec::with_capacity(max_samples);
    let mut sampled_xs: Vec<f64> = Vec::with_capacity(max_samples);
    let mut sampled_ys: Vec<Vec<C64>> = Vec::with_capacity(max_samples);

    for k in 0..min_samples {
        let u = 0.5 * (1.0 - (PI * k as f64 / (min_samples - 1) as f64).cos());
        let mut idx = (u * (n_dense - 1) as f64).round() as usize;
        idx = idx.min(n_dense - 1);
        while sampled_dense_mask[idx] {
            idx = (idx + 1) % n_dense;
        }
        sampled_dense_mask[idx] = true;
        let f = dense_freqs[idx];
        let y = eval(f)?;
        sampled_freqs.push(f);
        sampled_xs.push(dense_xs[idx]);
        sampled_ys.push(y);
    }

    let n_ch = sampled_ys[0].len();
    let inner_tol = (cfg.tol * 1e-3).clamp(1e-13, 1e-6);

    let mut prev_dense_eval: Option<Vec<Vec<C64>>> = None;
    let mut prev_model: Option<AaaRational> = None;
    let mut last_verified_err = f64::INFINITY;
    let mut est_err;
    let mut converged = false;
    let final_model;

    loop {
        let model = AaaRational::fit(
            &sampled_xs,
            &sampled_ys,
            cfg.f_start_hz,
            cfg.f_stop_hz,
            inner_tol,
            cfg.max_order,
        )?;
        let cur_dense: Vec<Vec<C64>> = dense_xs.iter().map(|&x| model.eval_x(x)).collect();

        // Also build a one-order-lower reference model when no previous iteration exists.
        let ref_dense: Vec<Vec<C64>> = match &prev_dense_eval {
            Some(prev) => prev.clone(),
            None => {
                let alt_order = model.order().saturating_sub(1).max(1);
                match AaaRational::fit(
                    &sampled_xs,
                    &sampled_ys,
                    cfg.f_start_hz,
                    cfg.f_stop_hz,
                    inner_tol,
                    alt_order,
                ) {
                    Ok(alt) => dense_xs.iter().map(|&x| alt.eval_x(x)).collect(),
                    Err(_) => cur_dense.clone(),
                }
            }
        };

        let y_scale = sampled_ys
            .iter()
            .flat_map(|row| row.iter())
            .map(|c| c.norm())
            .fold(0.0_f64, f64::max)
            .max(1.0);

        // Compute dense-grid discrepancy and detect any near-real-axis spurious poles.
        let mut best_idx = None;
        let mut max_diff = 0.0_f64;
        let mut min_denom = f64::INFINITY;
        let mut min_denom_idx = None;
        for i in 0..n_dense {
            if sampled_dense_mask[i] {
                continue;
            }
            let dn = model.denom_norm_x(dense_xs[i]);
            if dn < min_denom {
                min_denom = dn;
                min_denom_idx = Some(i);
            }
            let mut d_i = 0.0_f64;
            for c in 0..n_ch {
                let diff = (cur_dense[i][c] - ref_dense[i][c]).norm();
                if !diff.is_finite() {
                    d_i = f64::INFINITY;
                } else if diff > d_i {
                    d_i = diff;
                }
            }
            if d_i > max_diff || best_idx.is_none() {
                max_diff = d_i;
                best_idx = Some(i);
            }
        }

        est_err = max_diff / y_scale;

        // Convergence requires both dense model stability AND verified true residual at the last
        // newly sampled point to be within tolerance.
        if prev_model.is_some() && est_err <= cfg.tol && last_verified_err <= cfg.tol {
            converged = true;
            final_model = model;
            break;
        }
        if sampled_freqs.len() >= max_samples {
            final_model = model;
            break;
        }

        // Choose next sample: prioritize severe pole proximity (numerical spike), else max diff,
        // else midpoint of widest unsampled gap.
        let next_idx = if min_denom < 1e-6 {
            min_denom_idx.or(best_idx)
        } else if est_err <= cfg.tol {
            // Surrogate looks converged — probe the widest unsampled gap to verify no narrow resonance was missed.
            widest_gap_midpoint(&sampled_dense_mask).or(best_idx)
        } else {
            best_idx
        };

        let Some(pick) = next_idx else {
            converged = est_err <= cfg.tol;
            final_model = model;
            break;
        };

        let f_new = dense_freqs[pick];
        let pred_new = model.eval_x(dense_xs[pick]);
        let y_new = eval(f_new)?;

        let mut true_err = 0.0_f64;
        for c in 0..n_ch {
            let d = (y_new[c] - pred_new[c]).norm();
            if d > true_err {
                true_err = d;
            }
        }
        last_verified_err = true_err / y_scale;

        sampled_dense_mask[pick] = true;
        sampled_freqs.push(f_new);
        sampled_xs.push(dense_xs[pick]);
        sampled_ys.push(y_new);
        prev_dense_eval = Some(cur_dense);
        prev_model = Some(model);
    }

    // Evaluate final dense response, pinning exact values at evaluated sample points.
    let mut responses: Vec<Vec<C64>> = dense_xs.iter().map(|&x| final_model.eval_x(x)).collect();
    for (&f_s, y_s) in sampled_freqs.iter().zip(sampled_ys.iter()) {
        if let Some((idx, _)) = dense_freqs
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (*a - f_s).abs().total_cmp(&(*b - f_s).abs()))
        {
            if (dense_freqs[idx] - f_s).abs() < 1e-9 * span.max(1.0) {
                responses[idx] = y_s.clone();
            }
        }
    }

    let final_err = if last_verified_err.is_finite() {
        est_err.max(last_verified_err)
    } else {
        est_err
    };
    let n_evals = sampled_freqs.len();
    Ok(AfsResult {
        freqs_hz: dense_freqs,
        responses,
        sampled_freqs_hz: sampled_freqs,
        n_evals,
        speedup: n_dense as f64 / n_evals.max(1) as f64,
        estimated_max_error: final_err,
        converged,
        n_poles: final_model.order(),
    })
}

fn widest_gap_midpoint(mask: &[bool]) -> Option<usize> {
    let mut best_gap = 0usize;
    let mut best_mid = None;
    let mut prev: Option<usize> = None;
    for (i, &used) in mask.iter().enumerate() {
        if used {
            if let Some(p) = prev {
                if i > p + 1 {
                    let gap = i - p;
                    if gap > best_gap {
                        best_gap = gap;
                        best_mid = Some((p + i) / 2);
                    }
                }
            }
            prev = Some(i);
        }
    }
    best_mid
}

// =================================================================================================
// 4. Vector Fitting + Passivity Check/Enforcement + SPICE `.subckt` Generator
// =================================================================================================

/// Configuration for 1-port Vector Fitting (Gustavsen & Semlyen 1999).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VectorFitConfig {
    /// Total number of rational poles $N$ (counts complex conjugate pairs as 2 poles).
    pub n_poles: usize,
    /// Number of Sanathanan–Koerner pole-relocation iterations (default `8`).
    pub n_iters: usize,
    /// Include proportional term $s e$ (shunt capacitor) in $Y(s) = d + s e + \sum r_k/(s - a_k)$.
    pub fit_proportional: bool,
    /// Enforce strict passivity $\operatorname{Re}(Y(j\omega)) \ge 0$ after fitting.
    pub enforce_passivity: bool,
}

impl Default for VectorFitConfig {
    fn default() -> Self {
        Self {
            n_poles: 6,
            n_iters: 8,
            fit_proportional: true,
            enforce_passivity: true,
        }
    }
}

/// Real or complex-conjugate pole/residue pair in a strictly stable Vector Fitting model
/// ($\operatorname{Re}(a) < 0$).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum VectorFitPole {
    /// Single real pole $a < 0$ [rad/s] with real residue $r$ [S·rad/s]: $r / (s - a)$.
    Real { pole: f64, residue: f64 },
    /// Complex conjugate pole pair $a = \sigma \pm j\omega_p$ ($\sigma < 0, \omega_p > 0$)
    /// with conjugate residues $r = r_{\text{re}} \pm j r_{\text{im}}$:
    /// $\frac{r}{s - a} + \frac{r^*}{s - a^*}$.
    ConjugatePair {
        sigma: f64,
        omega: f64,
        res_re: f64,
        res_im: f64,
    },
}

/// 1-port strictly stable rational admittance model:
/// $$Y(s) = d + s e + \sum_k \frac{r_k}{s - a_k}, \qquad s = j 2\pi f.$$
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VectorFitModel {
    /// Constant conductance term $d$ [S].
    pub d: f64,
    /// High-frequency capacitive term $e$ [F].
    pub e: f64,
    /// Strictly stable real poles and complex-conjugate pole pairs ($\operatorname{Re}(a) < 0$).
    pub poles: Vec<VectorFitPole>,
    /// Relative RMS fitting error on the supplied frequency samples.
    pub rms_rel_error: f64,
    /// Minimum real admittance $\min_\omega \operatorname{Re}(Y(j\omega))$ [S] across the checked band.
    pub min_real_y: f64,
    /// `true` iff `min_real_y >= -1e-9` and `e >= -1e-18`.
    pub is_passive: bool,
}

impl VectorFitModel {
    /// Evaluates $Y(s)$ at complex Laplace frequency $s = \sigma + j\omega$ [rad/s].
    pub fn eval_s(&self, s: C64) -> C64 {
        let mut y = C64::new(self.d, 0.0) + s * self.e;
        for p in &self.poles {
            match *p {
                VectorFitPole::Real { pole, residue } => {
                    y += C64::new(residue, 0.0) / (s - C64::new(pole, 0.0));
                }
                VectorFitPole::ConjugatePair {
                    sigma,
                    omega,
                    res_re,
                    res_im,
                } => {
                    let a = C64::new(sigma, omega);
                    let r = C64::new(res_re, res_im);
                    y += r / (s - a) + r.conj() / (s - a.conj());
                }
            }
        }
        y
    }

    /// Evaluates $Y(j 2\pi f)$ [S] at physical frequency `freq_hz` [Hz].
    pub fn eval(&self, freq_hz: f64) -> C64 {
        self.eval_s(C64::new(0.0, 2.0 * PI * freq_hz))
    }

    /// Checks passivity $\operatorname{Re}(Y(j\omega)) \ge 0$ over `freqs_hz` plus DC and
    /// extrapolated high-frequency points up to $5 f_{\max}$. Returns `(is_passive, min_real_y)`.
    pub fn check_passivity(&self, freqs_hz: &[f64]) -> (bool, f64) {
        let f_max = freqs_hz.iter().copied().fold(0.0_f64, f64::max).max(1.0);
        let mut min_g = self.eval(0.0).re;
        for &f in freqs_hz {
            min_g = min_g.min(self.eval(f).re);
        }
        // Dense logarithmic and linear check up to 5 * f_max.
        let n_extra = 200;
        for i in 1..=n_extra {
            let f = f_max * (5.0 * i as f64 / n_extra as f64);
            min_g = min_g.min(self.eval(f).re);
        }
        let passive = min_g >= -1e-9 && self.e >= -1e-18;
        (passive, min_g)
    }

    /// Enforces passivity $\operatorname{Re}(Y(j\omega)) \ge 0$ by clamping $e \ge 0$ and applying
    /// the minimum positive conductance shift $\Delta d$ required so $\min_\omega \operatorname{Re}(Y) \ge 0$.
    /// Returns the new `min_real_y`.
    pub fn enforce_passivity(&mut self, freqs_hz: &[f64]) -> f64 {
        if self.e < 0.0 {
            self.e = 0.0;
        }
        let (passive, min_g) = self.check_passivity(freqs_hz);
        if !passive && min_g < 0.0 {
            self.d += -min_g + 1e-12;
        }
        let (p2, min_g2) = self.check_passivity(freqs_hz);
        self.min_real_y = min_g2;
        self.is_passive = p2;
        min_g2
    }
}

/// Internal pole structure during Vector Fitting (real pole or positive-frequency half of conjugate pair).
#[derive(Clone, Copy, Debug)]
enum VfPoleSpec {
    Real(f64),
    Pair(f64, f64), // (sigma < 0, omega > 0)
}

impl VfPoleSpec {
    fn dof(self) -> usize {
        match self {
            Self::Real(_) => 1,
            Self::Pair(_, _) => 2,
        }
    }
}

fn initial_vf_poles(n_poles: usize, w_min: f64, w_max: f64) -> Vec<VfPoleSpec> {
    let mut specs = Vec::new();
    let n_pairs = n_poles / 2;
    let has_real = n_poles % 2 == 1;
    if has_real {
        let wm = 0.5 * (w_min + w_max).max(0.1);
        specs.push(VfPoleSpec::Real(-wm));
    }
    if n_pairs > 0 {
        for k in 0..n_pairs {
            let t = if n_pairs == 1 {
                0.5
            } else {
                (k as f64 + 0.5) / (n_pairs as f64)
            };
            let beta = (w_min + t * (w_max - w_min)).max(1e-3);
            let alpha = (0.01 * beta).max(1e-4);
            specs.push(VfPoleSpec::Pair(-alpha, beta));
        }
    }
    specs
}

fn eval_vf_basis(s: C64, specs: &[VfPoleSpec]) -> Vec<C64> {
    let mut phi = Vec::new();
    let j = C64::new(0.0, 1.0);
    for &sp in specs {
        match sp {
            VfPoleSpec::Real(a) => {
                phi.push(C64::new(1.0, 0.0) / (s - C64::new(a, 0.0)));
            }
            VfPoleSpec::Pair(sig, omg) => {
                let a = C64::new(sig, omg);
                let ac = C64::new(sig, -omg);
                phi.push(C64::new(1.0, 0.0) / (s - a) + C64::new(1.0, 0.0) / (s - ac));
                phi.push(j / (s - a) - j / (s - ac));
            }
        }
    }
    phi
}

fn group_and_stabilize_poles(eigs: &[C64]) -> Vec<VfPoleSpec> {
    let mut specs = Vec::new();
    let mut used = vec![false; eigs.len()];
    for i in 0..eigs.len() {
        if used[i] {
            continue;
        }
        let lam = eigs[i];
        if lam.im.abs() < 1e-10 * lam.norm().max(1.0) {
            used[i] = true;
            let a = -lam.re.abs().max(1e-6);
            specs.push(VfPoleSpec::Real(a));
        } else {
            // Find conjugate partner.
            let mut best_j = None;
            let mut best_d = f64::INFINITY;
            for j in (i + 1)..eigs.len() {
                if used[j] {
                    continue;
                }
                let d = (eigs[j] - lam.conj()).norm();
                if d < best_d {
                    best_d = d;
                    best_j = Some(j);
                }
            }
            used[i] = true;
            if let Some(j) = best_j {
                used[j] = true;
                let sig = -0.5 * (lam.re + eigs[j].re).abs().max(1e-6 * lam.im.abs().max(1.0));
                let omg = 0.5 * (lam.im.abs() + eigs[j].im.abs()).max(1e-6);
                specs.push(VfPoleSpec::Pair(sig, omg));
            } else {
                let sig = -lam.re.abs().max(1e-6);
                specs.push(VfPoleSpec::Real(sig));
            }
        }
    }
    specs
}

/// Solves a real least-squares problem $\min_x \|A x - b\|_2$ with column norm equilibration via
/// `faer` column-pivoting QR.
fn solve_real_lstsq_scaled(a: &Mat<f64>, b: &Mat<f64>) -> Vec<f64> {
    let m = a.nrows();
    let n = a.ncols();
    let mut col_norms = vec![1.0_f64; n];
    for j in 0..n {
        let mut s2 = 0.0_f64;
        for i in 0..m {
            let v = a[(i, j)];
            s2 += v * v;
        }
        let norm = s2.sqrt();
        col_norms[j] = if norm > 1e-30 { norm } else { 1.0 };
    }
    let a_scaled = Mat::<f64>::from_fn(m, n, |i, j| a[(i, j)] / col_norms[j]);
    let qr = a_scaled.col_piv_qr();
    let x_scaled = qr.solve_lstsq(b);
    (0..n)
        .map(|j| {
            let v = x_scaled[(j, 0)] / col_norms[j];
            if v.is_finite() { v } else { 0.0 }
        })
        .collect()
}

/// Fits a strictly stable 1-port rational admittance model
/// $Y(s) = d + s e + \sum_{k=1}^N \frac{r_k}{s - a_k}$ to complex frequency-domain samples
/// `(freqs_hz, y_vals)` via Gustavsen & Semlyen (1999) Vector Fitting.
pub fn vector_fit_1port(
    freqs_hz: &[f64],
    y_vals: &[C64],
    cfg: &VectorFitConfig,
) -> Result<VectorFitModel, String> {
    let m = freqs_hz.len();
    if m < 2 || y_vals.len() != m {
        return Err("vector_fit_1port requires at least 2 matching frequency/admittance samples".into());
    }
    if cfg.n_poles == 0 {
        return Err("vector_fit_1port requires n_poles >= 1".into());
    }

    let omegas: Vec<f64> = freqs_hz.iter().map(|&f| 2.0 * PI * f).collect();
    let w_max = omegas.iter().copied().fold(0.0_f64, f64::max).max(1.0);
    let w_min = omegas.iter().copied().fold(f64::INFINITY, f64::min).max(0.0);
    let w_scale = w_max;
    let s_hat: Vec<C64> = omegas.iter().map(|&w| C64::new(0.0, w / w_scale)).collect();

    let y_rms = (y_vals.iter().map(|y| y.norm_sqr()).sum::<f64>() / m as f64)
        .sqrt()
        .max(1e-30);

    let mut specs = initial_vf_poles(cfg.n_poles, w_min / w_scale, w_max / w_scale);
    let extra_cols = if cfg.fit_proportional { 2 } else { 1 }; // d, optional e

    let mut best_model: Option<VectorFitModel> = None;

    let n_iters = cfg.n_iters.max(1);
    for _iter in 0..n_iters {
        let n_dof: usize = specs.iter().map(|sp| sp.dof()).sum();
        if n_dof == 0 {
            break;
        }

        // --- Stage 1: Pole relocation (Sanathanan–Koerner) ---
        // Unknowns: [c_1..c_N, d, (e), c_tilde_1..c_tilde_N]
        let n_cols = 2 * n_dof + extra_cols;
        let mut a_mat = Mat::<f64>::zeros(2 * m, n_cols);
        let mut b_vec = Mat::<f64>::zeros(2 * m, 1);

        for k in 0..m {
            let s = s_hat[k];
            let y = y_vals[k];
            let phi = eval_vf_basis(s, &specs);
            for j in 0..n_dof {
                a_mat[(2 * k, j)] = phi[j].re;
                a_mat[(2 * k + 1, j)] = phi[j].im;

                let term = -y * phi[j];
                let col_t = n_dof + extra_cols + j;
                a_mat[(2 * k, col_t)] = term.re;
                a_mat[(2 * k + 1, col_t)] = term.im;
            }
            // d column
            a_mat[(2 * k, n_dof)] = 1.0;
            a_mat[(2 * k + 1, n_dof)] = 0.0;
            // optional s*e column
            if cfg.fit_proportional {
                a_mat[(2 * k, n_dof + 1)] = s.re;
                a_mat[(2 * k + 1, n_dof + 1)] = s.im;
            }
            b_vec[(2 * k, 0)] = y.re;
            b_vec[(2 * k + 1, 0)] = y.im;
        }

        let x_pole = solve_real_lstsq_scaled(&a_mat, &b_vec);
        let c_tilde = &x_pole[(n_dof + extra_cols)..(2 * n_dof + extra_cols)];

        // Build real state matrix H = A_poles - b * c_tilde^T and find its eigenvalues = new poles.
        let mut h_mat = Mat::<f64>::zeros(n_dof, n_dof);
        let mut b_col = vec![0.0_f64; n_dof];
        let mut row_off = 0usize;
        for &sp in &specs {
            match sp {
                VfPoleSpec::Real(a) => {
                    h_mat[(row_off, row_off)] = a;
                    b_col[row_off] = 1.0;
                    row_off += 1;
                }
                VfPoleSpec::Pair(sig, omg) => {
                    h_mat[(row_off, row_off)] = sig;
                    h_mat[(row_off, row_off + 1)] = omg;
                    h_mat[(row_off + 1, row_off)] = -omg;
                    h_mat[(row_off + 1, row_off + 1)] = sig;
                    b_col[row_off] = 2.0;
                    b_col[row_off + 1] = 0.0;
                    row_off += 2;
                }
            }
        }
        for i in 0..n_dof {
            for j in 0..n_dof {
                h_mat[(i, j)] -= b_col[i] * c_tilde[j];
            }
        }

        if let Ok(evd) = h_mat.eigen() {
            let s_eig = evd.S().column_vector();
            let eigs: Vec<C64> = (0..n_dof).map(|i| C64::new(s_eig[i].re, s_eig[i].im)).collect();
            let next_specs = group_and_stabilize_poles(&eigs);
            if !next_specs.is_empty() {
                specs = next_specs;
            }
        }

        // --- Stage 2: Residue identification with strictly stable poles ---
        let n_dof2: usize = specs.iter().map(|sp| sp.dof()).sum();
        let n_cols2 = n_dof2 + extra_cols;
        let mut ar = Mat::<f64>::zeros(2 * m, n_cols2);
        let mut br = Mat::<f64>::zeros(2 * m, 1);
        for k in 0..m {
            let s = s_hat[k];
            let y = y_vals[k];
            let phi = eval_vf_basis(s, &specs);
            for j in 0..n_dof2 {
                ar[(2 * k, j)] = phi[j].re;
                ar[(2 * k + 1, j)] = phi[j].im;
            }
            ar[(2 * k, n_dof2)] = 1.0;
            if cfg.fit_proportional {
                ar[(2 * k, n_dof2 + 1)] = s.re;
                ar[(2 * k + 1, n_dof2 + 1)] = s.im;
            }
            br[(2 * k, 0)] = y.re;
            br[(2 * k + 1, 0)] = y.im;
        }
        let xr = solve_real_lstsq_scaled(&ar, &br);

        // Unscale back to physical rad/s.
        let d_val = xr[n_dof2];
        let e_val = if cfg.fit_proportional { xr[n_dof2 + 1] / w_scale } else { 0.0 };
        let mut vf_poles = Vec::with_capacity(specs.len());
        let mut off = 0usize;
        for &sp in &specs {
            match sp {
                VfPoleSpec::Real(a) => {
                    vf_poles.push(VectorFitPole::Real {
                        pole: a * w_scale,
                        residue: xr[off] * w_scale,
                    });
                    off += 1;
                }
                VfPoleSpec::Pair(sig, omg) => {
                    vf_poles.push(VectorFitPole::ConjugatePair {
                        sigma: sig * w_scale,
                        omega: omg * w_scale,
                        res_re: xr[off] * w_scale,
                        res_im: xr[off + 1] * w_scale,
                    });
                    off += 2;
                }
            }
        }

        let mut cand = VectorFitModel {
            d: d_val,
            e: e_val,
            poles: vf_poles,
            rms_rel_error: 0.0,
            min_real_y: 0.0,
            is_passive: false,
        };
        let err2: f64 = freqs_hz
            .iter()
            .zip(y_vals.iter())
            .map(|(&f, &y)| (cand.eval(f) - y).norm_sqr())
            .sum();
        cand.rms_rel_error = (err2 / m as f64).sqrt() / y_rms;

        let better = match &best_model {
            None => true,
            Some(prev) => cand.rms_rel_error < prev.rms_rel_error,
        };
        if better {
            best_model = Some(cand);
        }
    }

    let mut model = best_model.ok_or_else(|| "vector_fit_1port failed to produce a rational fit".to_string())?;
    if cfg.enforce_passivity {
        model.enforce_passivity(freqs_hz);
        // Recompute RMS error after passivity adjustment.
        let err2: f64 = freqs_hz
            .iter()
            .zip(y_vals.iter())
            .map(|(&f, &y)| (model.eval(f) - y).norm_sqr())
            .sum();
        model.rms_rel_error = (err2 / m as f64).sqrt() / y_rms;
    } else {
        let (p, mg) = model.check_passivity(freqs_hz);
        model.is_passive = p;
        model.min_real_y = mg;
    }

    Ok(model)
}

/// Synthesizes a standard SPICE `.subckt` netlist realizing a 1-port [`VectorFitModel`]
/// admittance between terminals `p1` and `p2` (Antonini 2003 Foster/RLC topology).
///
/// - Constant term $d \to$ shunt resistor $R_0 = 1/d$.
/// - Proportional term $s e \to$ shunt capacitor $C_0 = e$.
/// - Real pole $r / (s - a) \to$ series $R$-$L$ branch ($L = 1/r, R = -a/r$).
/// - Complex conjugate pole pair $\frac{b_1 s + b_0}{s^2 + \alpha_1 s + \alpha_0} \to$
///   series $L$-$R$ in series with parallel $C \parallel R_p$ (with exact state-space `G`/`C`/`R`
///   fallback when $b_1 \approx 0$ or the Foster denominator degenerates).
pub fn export_spice_subckt(model: &VectorFitModel, subckt_name: &str) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "* OpenMultiPhysics Vector-Fitted 1-Port Rational Admittance Macro-Model");
    let _ = writeln!(
        out,
        "* RMS rel error = {:.3e}, passive = {}, min Re(Y) = {:.3e} S",
        model.rms_rel_error, model.is_passive, model.min_real_y
    );
    let _ = writeln!(out, ".SUBCKT {subckt_name} p1 p2");

    if model.d.abs() > 1e-15 {
        let r0 = 1.0 / model.d;
        let _ = writeln!(out, "R_d p1 p2 {r0:.10e}");
    }
    if model.e.abs() > 1e-24 {
        let _ = writeln!(out, "C_e p1 p2 {:.10e}", model.e);
    }

    let mut node_id = 1usize;
    for (idx, p) in model.poles.iter().enumerate() {
        let k = idx + 1;
        match *p {
            VectorFitPole::Real { pole, residue } => {
                if residue.abs() < 1e-24 {
                    continue;
                }
                let l_k = 1.0 / residue;
                let r_k = -pole / residue;
                let n_mid = format!("n_r{node_id}");
                node_id += 1;
                let _ = writeln!(out, "R_real{k} p1 {n_mid} {r_k:.10e}");
                let _ = writeln!(out, "L_real{k} {n_mid} p2 {l_k:.10e}");
            }
            VectorFitPole::ConjugatePair {
                sigma,
                omega,
                res_re,
                res_im,
            } => {
                let b1 = 2.0 * res_re;
                let b0 = -2.0 * (res_re * sigma + res_im * omega);
                let a1 = -2.0 * sigma;
                let a0 = sigma * sigma + omega * omega;

                let mut emitted_rlc = false;
                if b1.abs() > 1e-15 * (b0.abs() / omega.max(1.0) + 1.0) {
                    let gamma = b0 / b1;
                    let denom_c = a0 - (a1 - gamma) * gamma;
                    if denom_c.abs() > 1e-12 * a0.max(1.0) {
                        let l_m = 1.0 / b1;
                        let r_m = l_m * (a1 - gamma);
                        let c_m = 1.0 / (l_m * denom_c);
                        let g_m = gamma * c_m;
                        let n1 = format!("n_c{node_id}_a");
                        let n2 = format!("n_c{node_id}_b");
                        node_id += 1;
                        let _ = writeln!(out, "L_pair{k} p1 {n1} {l_m:.10e}");
                        let _ = writeln!(out, "R_pair{k} {n1} {n2} {r_m:.10e}");
                        let _ = writeln!(out, "C_pair{k} {n2} p2 {c_m:.10e}");
                        if g_m.abs() > 1e-24 {
                            let rp_m = 1.0 / g_m;
                            let _ = writeln!(out, "Rp_pair{k} {n2} p2 {rp_m:.10e}");
                        }
                        emitted_rlc = true;
                    }
                }
                if !emitted_rlc {
                    // Exact 2-state real realization of (b1 s + b0)/(s^2 + a1 s + a0):
                    // dx1/dt = sigma*x1 + omega*x2 + 2*v,  dx2/dt = -omega*x1 + sigma*x2
                    // i = res_re*x1 + res_im*x2
                    let nx1 = format!("n_x{node_id}_1");
                    let nx2 = format!("n_x{node_id}_2");
                    node_id += 1;
                    let _ = writeln!(out, "C_st{k}_1 {nx1} 0 1.0");
                    let _ = writeln!(out, "C_st{k}_2 {nx2} 0 1.0");
                    let _ = writeln!(out, "R_st{k}_1 {nx1} 0 {:.10e}", -1.0 / sigma.min(-1e-12));
                    let _ = writeln!(out, "R_st{k}_2 {nx2} 0 {:.10e}", -1.0 / sigma.min(-1e-12));
                    let _ = writeln!(out, "G_st{k}_12 0 {nx1} {nx2} 0 {omega:.10e}");
                    let _ = writeln!(out, "G_st{k}_21 0 {nx2} {nx1} 0 {:.10e}", -omega);
                    let _ = writeln!(out, "G_st{k}_in 0 {nx1} p1 p2 2.0");
                    let _ = writeln!(out, "G_st{k}_o1 p1 p2 {nx1} 0 {res_re:.10e}");
                    let _ = writeln!(out, "G_st{k}_o2 p1 p2 {nx2} 0 {res_im:.10e}");
                }
            }
        }
    }

    let _ = writeln!(out, ".ENDS {subckt_name}");
    out
}

// =================================================================================================
// 5. Microwave Multi-Port Network Composer & Exact Circuit Solvers
// =================================================================================================

/// External RF port attached between `node_pos` and `node_neg` (node `0` is ground).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RfPort {
    pub node_pos: usize,
    pub node_neg: usize,
    pub z0_ohm: f64,
}

/// Linear frequency-domain RF circuit primitive for [`RfCircuitNetwork`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RfElement {
    /// Two-terminal resistor $R$ [$\Omega$].
    Resistor { n1: usize, n2: usize, r_ohm: f64 },
    /// Two-terminal conductance $G$ [S].
    Conductance { n1: usize, n2: usize, g_s: f64 },
    /// Two-terminal capacitor $C$ [F] ($Y = j\omega C$).
    Capacitor { n1: usize, n2: usize, c_f: f64 },
    /// Two-terminal inductor $L$ [H] ($Y = 1 / (j\omega L)$).
    Inductor { n1: usize, n2: usize, l_h: f64 },
    /// Two-terminal series $R$-$L$-$C$ branch ($Z = R + j\omega L + 1/(j\omega C)$).
    SeriesRlc { n1: usize, n2: usize, r_ohm: f64, l_h: f64, c_f: f64 },
    /// Uniform lossy transmission line between `(n1, 0)` and `(n2, 0)` with exact $\pi$-admittance
    /// matrix $Y_{11} = Y_{22} = Y_0 \coth(\gamma\ell)$, $Y_{12} = Y_{21} = -Y_0 \operatorname{csch}(\gamma\ell)$.
    LossyTline {
        n1: usize,
        n2: usize,
        z0_ohm: f64,
        length_m: f64,
        eps_eff: f64,
        alpha_np_m: f64,
    },
    /// Shunt open-circuited transmission-line stub at `node`: $Y = \frac{1}{Z_0}\tanh(\gamma\ell)$.
    OpenStub {
        node: usize,
        z0_ohm: f64,
        length_m: f64,
        eps_eff: f64,
        alpha_np_m: f64,
    },
    /// Shunt short-circuited transmission-line stub at `node`: $Y = \frac{1}{Z_0}\coth(\gamma\ell)$.
    ShortStub {
        node: usize,
        z0_ohm: f64,
        length_m: f64,
        eps_eff: f64,
        alpha_np_m: f64,
    },
    /// Shunt frequency-independent complex admittance $Y$ [S] from `node` to ground.
    ShuntAdmittance { node: usize, y: C64 },
}

/// General linear multi-port RF nodal-admittance network composer.
///
/// Node `0` is the ground reference; active nodes are `1..=n_nodes`.
/// Assembles the full nodal admittance matrix $Y(f)$ and extracts exact $P$-port scattering
/// parameters via Norton port-terminated linear solves with a single LU factorization per frequency.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RfCircuitNetwork {
    pub n_nodes: usize,
    pub ports: Vec<RfPort>,
    pub elements: Vec<RfElement>,
}

impl RfCircuitNetwork {
    pub fn new(n_nodes: usize) -> Self {
        Self {
            n_nodes,
            ports: Vec::new(),
            elements: Vec::new(),
        }
    }

    /// Adds a single-ended port between `node` and ground (`0`) with impedance `z0_ohm` [$\Omega$].
    pub fn add_port(&mut self, node: usize, z0_ohm: f64) -> usize {
        self.add_diff_port(node, 0, z0_ohm)
    }

    /// Adds a differential or single-ended port between `node_pos` and `node_neg`.
    pub fn add_diff_port(&mut self, node_pos: usize, node_neg: usize, z0_ohm: f64) -> usize {
        self.n_nodes = self.n_nodes.max(node_pos).max(node_neg);
        let idx = self.ports.len();
        self.ports.push(RfPort {
            node_pos,
            node_neg,
            z0_ohm,
        });
        idx
    }

    /// Adds an [`RfElement`] to the network, automatically expanding `n_nodes` as needed.
    pub fn add_element(&mut self, elem: RfElement) {
        let max_n = match &elem {
            RfElement::Resistor { n1, n2, .. }
            | RfElement::Conductance { n1, n2, .. }
            | RfElement::Capacitor { n1, n2, .. }
            | RfElement::Inductor { n1, n2, .. }
            | RfElement::SeriesRlc { n1, n2, .. }
            | RfElement::LossyTline { n1, n2, .. } => (*n1).max(*n2),
            RfElement::OpenStub { node, .. }
            | RfElement::ShortStub { node, .. }
            | RfElement::ShuntAdmittance { node, .. } => *node,
        };
        self.n_nodes = self.n_nodes.max(max_n);
        self.elements.push(elem);
    }

    /// Assembles the $N_{\text{node}} \times N_{\text{node}}$ nodal admittance matrix $Y(f)$ [S].
    pub fn assemble_y(&self, freq_hz: f64) -> Result<Mat<C64>, String> {
        let n = self.n_nodes;
        if n == 0 {
            return Err("RfCircuitNetwork has zero active nodes".into());
        }
        let omega = 2.0 * PI * freq_hz.max(0.0);
        let mut y = Mat::<C64>::zeros(n, n);

        let stamp_2term = |mat: &mut Mat<C64>, n1: usize, n2: usize, y_val: C64| {
            if n1 > 0 {
                mat[(n1 - 1, n1 - 1)] += y_val;
            }
            if n2 > 0 {
                mat[(n2 - 1, n2 - 1)] += y_val;
            }
            if n1 > 0 && n2 > 0 {
                mat[(n1 - 1, n2 - 1)] -= y_val;
                mat[(n2 - 1, n1 - 1)] -= y_val;
            }
        };

        for elem in &self.elements {
            match *elem {
                RfElement::Resistor { n1, n2, r_ohm } => {
                    if r_ohm.abs() < 1e-30 {
                        return Err("RfCircuitNetwork: zero-ohm resistor not allowed in nodal Y".into());
                    }
                    stamp_2term(&mut y, n1, n2, C64::new(1.0 / r_ohm, 0.0));
                }
                RfElement::Conductance { n1, n2, g_s } => {
                    stamp_2term(&mut y, n1, n2, C64::new(g_s, 0.0));
                }
                RfElement::Capacitor { n1, n2, c_f } => {
                    stamp_2term(&mut y, n1, n2, C64::new(0.0, omega * c_f));
                }
                RfElement::Inductor { n1, n2, l_h } => {
                    let wl = (omega * l_h).max(1e-30);
                    stamp_2term(&mut y, n1, n2, C64::new(0.0, -1.0 / wl));
                }
                RfElement::SeriesRlc { n1, n2, r_ohm, l_h, c_f } => {
                    let x_l = omega * l_h;
                    let x_c = if c_f > 0.0 && omega > 0.0 {
                        -1.0 / (omega * c_f)
                    } else {
                        0.0
                    };
                    let z = C64::new(r_ohm, x_l + x_c);
                    if z.norm() < 1e-30 {
                        return Err("RfCircuitNetwork: zero-impedance SeriesRlc resonance".into());
                    }
                    stamp_2term(&mut y, n1, n2, C64::new(1.0, 0.0) / z);
                }
                RfElement::LossyTline {
                    n1,
                    n2,
                    z0_ohm,
                    length_m,
                    eps_eff,
                    alpha_np_m,
                } => {
                    let beta = omega * eps_eff.max(1e-12).sqrt() / C0;
                    let gl = C64::new(alpha_np_m * length_m, beta * length_m);
                    let y0 = 1.0 / z0_ohm.max(1e-12);
                    let (y11, y12) = if gl.norm() < 1e-7 {
                        // Small electrical length expansion: coth(gl) ~ 1/gl + gl/3, csch(gl) ~ 1/gl - gl/6
                        let gl_safe = if gl.norm() < 1e-14 { C64::new(1e-14, 0.0) } else { gl };
                        let inv_gl = C64::new(1.0, 0.0) / gl_safe;
                        (y0 * (inv_gl + gl_safe / 3.0), -y0 * (inv_gl - gl_safe / 6.0))
                    } else {
                        let sh = gl.sinh();
                        let ch = gl.cosh();
                        (y0 * ch / sh, -y0 / sh)
                    };
                    if n1 > 0 {
                        y[(n1 - 1, n1 - 1)] += y11;
                    }
                    if n2 > 0 {
                        y[(n2 - 1, n2 - 1)] += y11;
                    }
                    if n1 > 0 && n2 > 0 {
                        y[(n1 - 1, n2 - 1)] += y12;
                        y[(n2 - 1, n1 - 1)] += y12;
                    }
                }
                RfElement::OpenStub {
                    node,
                    z0_ohm,
                    length_m,
                    eps_eff,
                    alpha_np_m,
                } => {
                    if node > 0 {
                        let beta = omega * eps_eff.max(1e-12).sqrt() / C0;
                        let gl = C64::new(alpha_np_m * length_m, beta * length_m);
                        let y_stub = gl.tanh() / z0_ohm.max(1e-12);
                        y[(node - 1, node - 1)] += y_stub;
                    }
                }
                RfElement::ShortStub {
                    node,
                    z0_ohm,
                    length_m,
                    eps_eff,
                    alpha_np_m,
                } => {
                    if node > 0 {
                        let beta = omega * eps_eff.max(1e-12).sqrt() / C0;
                        let gl = C64::new(alpha_np_m * length_m, beta * length_m);
                        let sh = gl.sinh();
                        let y_stub = if sh.norm() < 1e-14 {
                            C64::new(1e12, 0.0)
                        } else {
                            gl.cosh() / (sh * z0_ohm.max(1e-12))
                        };
                        y[(node - 1, node - 1)] += y_stub;
                    }
                }
                RfElement::ShuntAdmittance { node, y: y_val } => {
                    if node > 0 {
                        y[(node - 1, node - 1)] += y_val;
                    }
                }
            }
        }
        Ok(y)
    }

    /// Extracts the exact $P$-port scattering matrix at `freq_hz` [Hz].
    pub fn solve_s_at(&self, freq_hz: f64) -> Result<NPortMatrix, String> {
        let p = self.ports.len();
        if p == 0 {
            return Err("RfCircuitNetwork::solve_s_at requires at least 1 port".into());
        }
        let mut y_term = self.assemble_y(freq_hz)?;
        let n = self.n_nodes;
        let mut rhs = Mat::<C64>::zeros(n, p);
        let mut z0s = Vec::with_capacity(p);

        for (q, port) in self.ports.iter().enumerate() {
            if !port.z0_ohm.is_finite() || port.z0_ohm <= 0.0 {
                return Err(format!("port {q} has invalid z0_ohm = {}", port.z0_ohm));
            }
            z0s.push(port.z0_ohm);
            let y0 = C64::new(1.0 / port.z0_ohm, 0.0);
            let i_n = C64::new(2.0 / port.z0_ohm.sqrt(), 0.0);
            if port.node_pos > 0 {
                y_term[(port.node_pos - 1, port.node_pos - 1)] += y0;
                rhs[(port.node_pos - 1, q)] += i_n;
            }
            if port.node_neg > 0 {
                y_term[(port.node_neg - 1, port.node_neg - 1)] += y0;
                rhs[(port.node_neg - 1, q)] -= i_n;
            }
            if port.node_pos > 0 && port.node_neg > 0 {
                y_term[(port.node_pos - 1, port.node_neg - 1)] -= y0;
                y_term[(port.node_neg - 1, port.node_pos - 1)] -= y0;
            }
        }

        let lu = y_term.partial_piv_lu();
        let v_mat = Solve::solve(&lu, &rhs);

        let mut s = NPortMatrix::zeros(p, z0s[0]);
        s.z0 = z0s;
        for q in 0..p {
            for r in 0..p {
                let port_r = &self.ports[r];
                let v_pos = if port_r.node_pos > 0 {
                    v_mat[(port_r.node_pos - 1, q)]
                } else {
                    C64::new(0.0, 0.0)
                };
                let v_neg = if port_r.node_neg > 0 {
                    v_mat[(port_r.node_neg - 1, q)]
                } else {
                    C64::new(0.0, 0.0)
                };
                let v_port = v_pos - v_neg;
                let mut srq = v_port / port_r.z0_ohm.sqrt();
                if r == q {
                    srq -= C64::new(1.0, 0.0);
                }
                s.set(r, q, srq);
            }
        }
        Ok(s)
    }

    /// Evaluates the $P$-port scattering matrix over a frequency sweep `freqs_hz` [Hz].
    pub fn solve_s_sweep(&self, freqs_hz: &[f64]) -> Result<Vec<NPortMatrix>, String> {
        freqs_hz.iter().map(|&f| self.solve_s_at(f)).collect()
    }
}

/// Exact 3-port Wilkinson equal-split power divider (Pozar 2011, §7.1).
///
/// - Port 1: input ($Z_0$), Ports 2 & 3: output arms ($Z_0$).
/// - Quarter-wave branches of length $\ell = c_0 / (4 f_{\text{design}})$ and impedance
///   $Z_{\text{arm}} = \sqrt{2}\,Z_0$ with optional attenuation `loss_alpha_np_m` [Np/m].
/// - Isolation resistor $R_{\text{iso}} = 2 Z_0$ between ports 2 and 3.
/// - At $f = f_{\text{design}}$ (lossless): $S_{11} = S_{22} = S_{33} = 0$, $S_{21} = S_{31} = -j/\sqrt{2}$
///   ($-3.0103$ dB), $S_{23} = 0$ (infinite isolation).
pub fn solve_wilkinson_divider(
    f_design_hz: f64,
    z0_ohm: f64,
    freqs_hz: &[f64],
    loss_alpha_np_m: f64,
) -> Result<Vec<NPortMatrix>, String> {
    if f_design_hz <= 0.0 || z0_ohm <= 0.0 {
        return Err("solve_wilkinson_divider requires positive f_design_hz and z0_ohm".into());
    }
    let len_m = C0 / (4.0 * f_design_hz);
    let z_arm = SQRT_2 * z0_ohm;
    let mut net = RfCircuitNetwork::new(3);
    net.add_port(1, z0_ohm);
    net.add_port(2, z0_ohm);
    net.add_port(3, z0_ohm);
    net.add_element(RfElement::LossyTline {
        n1: 1,
        n2: 2,
        z0_ohm: z_arm,
        length_m: len_m,
        eps_eff: 1.0,
        alpha_np_m: loss_alpha_np_m.max(0.0),
    });
    net.add_element(RfElement::LossyTline {
        n1: 1,
        n2: 3,
        z0_ohm: z_arm,
        length_m: len_m,
        eps_eff: 1.0,
        alpha_np_m: loss_alpha_np_m.max(0.0),
    });
    net.add_element(RfElement::Resistor {
        n1: 2,
        n2: 3,
        r_ohm: 2.0 * z0_ohm,
    });
    net.solve_s_sweep(freqs_hz)
}

/// Exact 4-port 90° branch-line quadrature hybrid coupler (Pozar 2011, §7.5).
///
/// - Port 1: input, Port 2: through ($-3.01$ dB, $-90^\circ$), Port 3: coupled ($-3.01$ dB, $-180^\circ$),
///   Port 4: isolated ($S_{41} = 0$ at $f_{\text{design}}$).
/// - Series arms `(1, 2)` and `(4, 3)` have impedance $Z_0 / \sqrt{2}$; shunt arms `(1, 4)` and `(2, 3)`
///   have impedance $Z_0$; all four arms have length $\ell = c_0 / (4 f_{\text{design}})$.
pub fn solve_branch_line_coupler(
    f_design_hz: f64,
    z0_ohm: f64,
    freqs_hz: &[f64],
) -> Result<Vec<NPortMatrix>, String> {
    if f_design_hz <= 0.0 || z0_ohm <= 0.0 {
        return Err("solve_branch_line_coupler requires positive f_design_hz and z0_ohm".into());
    }
    let len_m = C0 / (4.0 * f_design_hz);
    let z_series = z0_ohm / SQRT_2;
    let mut net = RfCircuitNetwork::new(4);
    for node in 1..=4 {
        net.add_port(node, z0_ohm);
    }
    // Horizontal (series) quarter-wave arms: (1, 2) and (4, 3)
    net.add_element(RfElement::LossyTline {
        n1: 1,
        n2: 2,
        z0_ohm: z_series,
        length_m: len_m,
        eps_eff: 1.0,
        alpha_np_m: 0.0,
    });
    net.add_element(RfElement::LossyTline {
        n1: 4,
        n2: 3,
        z0_ohm: z_series,
        length_m: len_m,
        eps_eff: 1.0,
        alpha_np_m: 0.0,
    });
    // Vertical (shunt) quarter-wave arms: (1, 4) and (2, 3)
    net.add_element(RfElement::LossyTline {
        n1: 1,
        n2: 4,
        z0_ohm,
        length_m: len_m,
        eps_eff: 1.0,
        alpha_np_m: 0.0,
    });
    net.add_element(RfElement::LossyTline {
        n1: 2,
        n2: 3,
        z0_ohm,
        length_m: len_m,
        eps_eff: 1.0,
        alpha_np_m: 0.0,
    });
    net.solve_s_sweep(freqs_hz)
}

/// Design and frequency-sweep result for a quarter-wave impedance transformer (Pozar 2011, §5.5).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuarterWaveResult {
    /// Required quarter-wave section impedance $Z_T = \sqrt{Z_0 Z_L}$ [$\Omega$].
    pub z_transformer_ohm: f64,
    /// Quarter-wave electrical length $\ell = c_0 / (4 f_{\text{design}})$ [m].
    pub length_m: f64,
    pub freqs_hz: Vec<f64>,
    pub z_in: Vec<C64>,
    pub gamma_in: Vec<C64>,
    pub return_loss_db: Vec<f64>,
    pub vswr: Vec<f64>,
    /// 2-port scattering matrices with port impedances `[z0_ohm, z_load_ohm]`.
    pub s_params: Vec<NPortMatrix>,
}

/// Solves a single-section quarter-wave transformer matching real load `z_load_ohm` to `z0_ohm`
/// at `f_design_hz` across `freqs_hz` [Hz].
pub fn solve_quarter_wave_transformer(
    z0_ohm: f64,
    z_load_ohm: f64,
    f_design_hz: f64,
    freqs_hz: &[f64],
) -> Result<QuarterWaveResult, String> {
    if z0_ohm <= 0.0 || z_load_ohm <= 0.0 || f_design_hz <= 0.0 {
        return Err("solve_quarter_wave_transformer requires positive z0, z_load, f_design_hz".into());
    }
    let z_t = (z0_ohm * z_load_ohm).sqrt();
    let len_m = C0 / (4.0 * f_design_hz);
    let mut net = RfCircuitNetwork::new(2);
    net.add_port(1, z0_ohm);
    net.add_port(2, z_load_ohm);
    net.add_element(RfElement::LossyTline {
        n1: 1,
        n2: 2,
        z0_ohm: z_t,
        length_m: len_m,
        eps_eff: 1.0,
        alpha_np_m: 0.0,
    });
    let s_params = net.solve_s_sweep(freqs_hz)?;

    let mut z_in = Vec::with_capacity(freqs_hz.len());
    let mut gamma_in = Vec::with_capacity(freqs_hz.len());
    let mut return_loss_db = Vec::with_capacity(freqs_hz.len());
    let mut vswr = Vec::with_capacity(freqs_hz.len());
    for (&f, s) in freqs_hz.iter().zip(s_params.iter()) {
        let theta = 2.0 * PI * f * len_m / C0;
        let cos_t = theta.cos();
        let sin_t = theta.sin();
        let num = C64::new(z_load_ohm * cos_t, z_t * sin_t);
        let den = C64::new(z_t * cos_t, z_load_ohm * sin_t);
        let zin = z_t * num / den;
        let gam = (zin - C64::new(z0_ohm, 0.0)) / (zin + C64::new(z0_ohm, 0.0));
        z_in.push(zin);
        gamma_in.push(gam);
        return_loss_db.push(s.return_loss_db(0));
        vswr.push(s.vswr(0));
    }

    Ok(QuarterWaveResult {
        z_transformer_ohm: z_t,
        length_m: len_m,
        freqs_hz: freqs_hz.to_vec(),
        z_in,
        gamma_in,
        return_loss_db,
        vswr,
        s_params,
    })
}

/// Design and frequency-sweep result for a single-stub shunt open-circuit impedance matcher
/// (Pozar 2011, §5.2).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StubMatcherResult {
    /// Distance $d \in [0, \lambda/2)$ from the load to the shunt stub [m].
    pub distance_to_stub_m: f64,
    /// Open-circuit shunt stub length $\ell_s \in [0, \lambda/2)$ [m].
    pub open_stub_length_m: f64,
    pub freqs_hz: Vec<f64>,
    pub z_in: Vec<C64>,
    pub gamma_in: Vec<C64>,
    pub return_loss_db: Vec<f64>,
    pub vswr: Vec<f64>,
}

/// Designs and sweeps an exact single-stub shunt open-circuit matcher matching complex load
/// `z_load` ($\operatorname{Re}(Z_L) > 0$) to real line impedance `z0_ohm` at `f_design_hz`.
pub fn solve_stub_matcher(
    z0_ohm: f64,
    z_load: C64,
    f_design_hz: f64,
    freqs_hz: &[f64],
) -> Result<StubMatcherResult, String> {
    if z0_ohm <= 0.0 || f_design_hz <= 0.0 || z_load.re <= 0.0 {
        return Err("solve_stub_matcher requires positive z0_ohm, f_design_hz, and Re(z_load) > 0".into());
    }
    let lambda = C0 / f_design_hz;
    let r_l = z_load.re;
    let x_l = z_load.im;

    // Pozar (2011) Eq. (5.4): solve Re(Y(d)) = 1/Z0 for t = tan(beta * d).
    let t_candidates: Vec<f64> = if (r_l - z0_ohm).abs() < 1e-12 * z0_ohm {
        vec![-x_l / (2.0 * z0_ohm)]
    } else {
        let disc = (r_l * ((z0_ohm - r_l).powi(2) + x_l * x_l) / z0_ohm).max(0.0).sqrt();
        vec![(x_l + disc) / (r_l - z0_ohm), (x_l - disc) / (r_l - z0_ohm)]
    };

    // Pick shortest non-negative distance d in [0, lambda/2).
    let mut best_d = f64::INFINITY;
    for t in t_candidates {
        let mut bd = t.atan();
        if bd < 0.0 {
            bd += PI;
        }
        let d = bd * lambda / (2.0 * PI);
        if d < best_d {
            best_d = d;
        }
    }

    // Evaluate line admittance Y(d) at f_design_hz to find susceptance B to cancel.
    let eval_line_y = |f: f64, d: f64| -> C64 {
        let th = 2.0 * PI * f * d / C0;
        let cos_t = th.cos();
        let sin_t = th.sin();
        let z_d = C64::new(z0_ohm, 0.0) * (z_load * cos_t + C64::new(0.0, z0_ohm * sin_t))
            / (C64::new(z0_ohm * cos_t, 0.0) + C64::new(0.0, sin_t) * z_load);
        C64::new(1.0, 0.0) / z_d
    };

    let y_at_d = eval_line_y(f_design_hz, best_d);
    let b_suscept = y_at_d.im;
    // Open stub admittance Y_stub = j (1/Z0) tan(beta * l_s) = -j B => tan(beta * l_s) = -B * Z0.
    let mut bl_s = (-b_suscept * z0_ohm).atan();
    if bl_s < 0.0 {
        bl_s += PI;
    }
    let stub_len = bl_s * lambda / (2.0 * PI);

    let mut z_in = Vec::with_capacity(freqs_hz.len());
    let mut gamma_in = Vec::with_capacity(freqs_hz.len());
    let mut return_loss_db = Vec::with_capacity(freqs_hz.len());
    let mut vswr = Vec::with_capacity(freqs_hz.len());

    for &f in freqs_hz {
        let y_line = eval_line_y(f, best_d);
        let th_s = 2.0 * PI * f * stub_len / C0;
        let cos_s = th_s.cos();
        let y_stub = if cos_s.abs() < 1e-14 {
            C64::new(0.0, 1e14)
        } else {
            C64::new(0.0, th_s.tan() / z0_ohm)
        };
        let y_tot = y_line + y_stub;
        let zin = C64::new(1.0, 0.0) / y_tot;
        let gam = (zin - C64::new(z0_ohm, 0.0)) / (zin + C64::new(z0_ohm, 0.0));
        let gm = gam.norm();
        z_in.push(zin);
        gamma_in.push(gam);
        return_loss_db.push(-20.0 * gm.max(1e-15).log10());
        vswr.push(if gm >= 1.0 - 1e-12 {
            f64::INFINITY
        } else {
            (1.0 + gm) / (1.0 - gm)
        });
    }

    Ok(StubMatcherResult {
        distance_to_stub_m: best_d,
        open_stub_length_m: stub_len,
        freqs_hz: freqs_hz.to_vec(),
        z_in,
        gamma_in,
        return_loss_db,
        vswr,
    })
}

// =================================================================================================
// Unit Tests
// =================================================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nport_s_y_z_abcd_roundtrip_and_diagnostics() {
        // Lossy 2-port pi attenuator (6 dB pad in 50 ohm): R_shunt = 150.5, R_series = 37.35.
        let mut net = RfCircuitNetwork::new(2);
        net.add_port(1, 50.0);
        net.add_port(2, 50.0);
        net.add_element(RfElement::Resistor { n1: 1, n2: 0, r_ohm: 150.475 });
        net.add_element(RfElement::Resistor { n1: 2, n2: 0, r_ohm: 150.475 });
        net.add_element(RfElement::Resistor { n1: 1, n2: 2, r_ohm: 37.351 });

        let s = net.solve_s_at(1.0e9).unwrap();
        assert!(s.is_passive(1e-12).unwrap());
        assert!(s.reciprocity_error() < 1e-13);

        let z = s.s_to_z().unwrap();
        let s_from_z = z.z_to_s().unwrap();
        let y = s.s_to_y().unwrap();
        let s_from_y = y.y_to_s().unwrap();
        let abcd = s.s_to_abcd().unwrap();
        let s_from_abcd = NPortMatrix::abcd_to_s(abcd, 50.0, 50.0).unwrap();

        for i in 0..2 {
            for j in 0..2 {
                assert!((s.get(i, j) - s_from_z.get(i, j)).norm() < 1e-12);
                assert!((s.get(i, j) - s_from_y.get(i, j)).norm() < 1e-12);
                assert!((s.get(i, j) - s_from_abcd.get(i, j)).norm() < 1e-12);
            }
        }
        let (k, delta) = s.rollett_stability().unwrap();
        assert!(k > 1.0 && delta < 1.0);
    }

    #[test]
    fn touchstone_v1_and_v2_roundtrip() {
        let freqs = vec![1.0e9, 2.0e9, 3.0e9];
        let mats = solve_wilkinson_divider(2.0e9, 50.0, &freqs, 0.0).unwrap();
        let ts = TouchstoneData {
            version: TouchstoneVersion::V2_0,
            n_ports: 3,
            param: TouchstoneParamKind::S,
            format: TouchstoneFormat::Db,
            freq_unit: TouchstoneFreqUnit::Ghz,
            z0: vec![50.0; 3],
            freqs_hz: freqs.clone(),
            matrices: mats.clone(),
            comments: vec!["Wilkinson 3-port test".into()],
        };
        let txt = format_touchstone_snp(&ts).unwrap();
        let parsed = parse_touchstone_snp(&txt, None).unwrap();
        assert_eq!(parsed.n_ports, 3);
        assert_eq!(parsed.freqs_hz.len(), 3);
        for (a, b) in mats.iter().zip(parsed.matrices.iter()) {
            for r in 0..3 {
                for c in 0..3 {
                    assert!((a.get(r, c) - b.get(r, c)).norm() < 1e-7);
                }
            }
        }
    }

    #[test]
    fn wilkinson_and_branch_line_exact_at_design_freq() {
        let f0 = 2.4e9;
        let w = &solve_wilkinson_divider(f0, 50.0, &[f0], 0.0).unwrap()[0];
        assert!(w.get(0, 0).norm() < 1e-12);
        assert!((w.get(1, 0) - C64::new(0.0, -1.0 / SQRT_2)).norm() < 1e-12);
        assert!((w.get(2, 0) - C64::new(0.0, -1.0 / SQRT_2)).norm() < 1e-12);
        assert!(w.get(1, 2).norm() < 1e-12);

        let b = &solve_branch_line_coupler(f0, 50.0, &[f0]).unwrap()[0];
        assert!(b.get(0, 0).norm() < 1e-12);
        assert!((b.get(1, 0) - C64::new(0.0, -1.0 / SQRT_2)).norm() < 1e-12);
        assert!((b.get(2, 0) - C64::new(-1.0 / SQRT_2, 0.0)).norm() < 1e-12);
        assert!(b.get(3, 0).norm() < 1e-12);
    }

    #[test]
    fn stub_matcher_and_quarter_wave_exact_match() {
        let f0 = 1.0e9;
        let qw = solve_quarter_wave_transformer(50.0, 100.0, f0, &[f0]).unwrap();
        assert!(qw.gamma_in[0].norm() < 1e-12);
        assert!((qw.vswr[0] - 1.0).abs() < 1e-12);

        let sm = solve_stub_matcher(50.0, C64::new(60.0, -80.0), f0, &[f0]).unwrap();
        assert!(sm.gamma_in[0].norm() < 1e-12);
        assert!((sm.vswr[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn afs_loewner_aaa_converges_fast_on_resonant_filter() {
        // 2-pole resonant RLC bandpass response: rational function of order 2.
        let eval_fn = |f: f64| -> Result<Vec<C64>, String> {
            let s = C64::new(0.0, 2.0 * PI * f);
            let w0 = 2.0 * PI * 3.0e9;
            let bw = 2.0 * PI * 0.2e9;
            let h = (s * bw) / (s * s + s * bw + C64::new(w0 * w0, 0.0));
            Ok(vec![C64::new(1.0, 0.0) - h, h])
        };
        let cfg = AfsConfig {
            f_start_hz: 1.0e9,
            f_stop_hz: 5.0e9,
            n_dense: 401,
            min_samples: 7,
            max_samples: 25,
            tol: 1e-4,
            ..Default::default()
        };
        let res = adaptive_frequency_sweep(&cfg, eval_fn).unwrap();
        assert!(res.converged);
        assert!(res.speedup > 10.0);
        for (&f, resp) in res.freqs_hz.iter().zip(res.responses.iter()) {
            let truth = eval_fn(f).unwrap();
            assert!((resp[1] - truth[1]).norm() < 1e-3);
        }
    }

    #[test]
    fn vector_fitting_and_spice_export() {
        // Passive parallel RLC + series RL admittance.
        let freqs: Vec<f64> = (1..=80).map(|i| 0.1e9 * i as f64).collect();
        let r_p = 100.0;
        let l_p = 5.0e-9;
        let c_p = 1.0e-12;
        let y_true: Vec<C64> = freqs
            .iter()
            .map(|&f| {
                let s = C64::new(0.0, 2.0 * PI * f);
                C64::new(1.0 / r_p, 0.0) + s * c_p + C64::new(1.0, 0.0) / (C64::new(10.0, 0.0) + s * l_p)
            })
            .collect();
        let cfg = VectorFitConfig {
            n_poles: 4,
            n_iters: 8,
            fit_proportional: true,
            enforce_passivity: true,
        };
        let model = vector_fit_1port(&freqs, &y_true, &cfg).unwrap();
        assert!(model.rms_rel_error < 1e-3);
        assert!(model.is_passive);
        let spice = export_spice_subckt(&model, "RLC_PORT");
        assert!(spice.contains(".SUBCKT RLC_PORT p1 p2"));
        assert!(spice.contains(".ENDS RLC_PORT"));
    }
}

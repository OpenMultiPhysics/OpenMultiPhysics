//! 2D frequency-domain electromagnetic waveguide solver (`ewte` TE/TM Helmholtz and Nédélec
//! curl-curl) with Uniaxial Perfectly Matched Layer (UPML) terminations, discrete Total-Field /
//! Scattered-Field (TF/SF) wave-port excitation, modal scattering-parameter extraction
//! (`S_11`, `S_21`), and Touchstone v1.1 `.s2p` formatting.
//!
//! # Formulation
//!
//! Using the $e^{+j\omega t}$ phasor convention in the $(x, y)$ plane ($x$ propagation axis,
//! $y \in [0, a]$ transverse width):
//!
//! * **$\text{TE}_{m0}$ mode ($E_z$ polarization, Dirichlet $E_z = 0$ on PEC walls $y = 0, a$)**:
//!   $$\nabla \cdot \left(\frac{1}{\mu_r} \tilde{\mathbf{A}} \nabla E_z\right) + k_0^2 \varepsilon_{r,\text{eff}} s_x s_y E_z = 0$$
//! * **$\text{TM}_m$/TEM mode ($H_z$ polarization, homogeneous Neumann $\partial_n H_z = 0$ on PEC walls)**:
//!   $$\nabla \cdot \left(\frac{1}{\varepsilon_{r,\text{eff}}} \tilde{\mathbf{A}} \nabla H_z\right) + k_0^2 \mu_r s_x s_y H_z = 0$$
//!
//! where $\tilde{\mathbf{A}} = \operatorname{diag}(s_y / s_x,\; s_x / s_y)$, $k_0 = \omega / c_0$,
//! $\varepsilon_{r,\text{eff}} = \varepsilon_r - j \sigma / (\omega \varepsilon_0)$, and the UPML
//! stretched-coordinate factor along $x$ is (Gedney 1996, Eq. 11; Jin 2014, §9.4):
//! $$s_x(x) = \kappa_x + \frac{\sigma_x(\xi)}{j \omega \varepsilon_0}, \qquad \sigma_x(\xi) = \sigma_{\max}\left(\frac{\xi}{d_{\text{pml}}}\right)^p$$
//!
//! # References
//!
//! * J.-M. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed., Wiley, 2014, Ch. 8–9.
//! * S. D. Gedney, "An anisotropic perfectly matched layer-absorbing medium for the truncation of
//!   FDTD lattices", IEEE Trans. Antennas Propag. 44(12):1630–1639, 1996.
//! * D. M. Pozar, *Microwave Engineering*, 4th ed., Wiley, 2011, Ch. 3–4.

use super::assembly::Trip;
use super::maxwell::assemble_curl_curl;
use super::mesh::SimplexMesh;
use super::space::{Space, SpaceKind};
use super::sparse::{C64, CsrMatrix};
use super::weakform::Coef;
use crate::export::{TouchstoneFormat, TouchstoneFreqUnit};
use faer::Mat;
use faer::Side;
use std::f64::consts::PI;
use std::fmt::Write as _;

/// Speed of light in vacuum [m/s] (exact SI definition).
pub const C0: f64 = 299_792_458.0;
/// Vacuum permeability [H/m].
pub const MU0: f64 = 4.0e-7 * PI;
/// Vacuum permittivity [F/m].
pub const EPS0: f64 = 1.0 / (MU0 * C0 * C0);
/// Free-space intrinsic impedance $\eta_0 = \sqrt{\mu_0 / \varepsilon_0}$ [$\Omega$].
pub const ETA0: f64 = 376.730_313_668;
/// Standard WR-90 rectangular waveguide broad-wall width [m] ($0.900\text{ in} = 22.86\text{ mm}$).
pub const WR90_WIDTH_M: f64 = 0.02286;

/// Transverse field polarization of the 2D waveguide FEM solver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Polarization {
    /// $\text{TE}_{m0}$ waveguide mode ($E_z$ scalar field; PEC side walls have $E_z = 0$, $m \ge 1$).
    TeEz,
    /// $\text{TM}_m$/TEM parallel-plate mode ($H_z$ scalar field; PEC side walls have $\partial_n H_z = 0$, $m \ge 0$).
    TmHz,
}

/// Dielectric / lossy / magnetic obstacle or slab inside the physical waveguide region $[0, L] \times [0, a]$.
#[derive(Clone, Debug)]
pub struct WaveguideRegion {
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
    pub eps_r: f64,
    pub mu_r: f64,
    /// Electrical conductivity [S/m].
    pub sigma_e: f64,
}

impl Default for WaveguideRegion {
    fn default() -> Self {
        Self { x_min: 0.0, x_max: 0.0, y_min: 0.0, y_max: 0.0, eps_r: 1.0, mu_r: 1.0, sigma_e: 0.0 }
    }
}

/// Configuration of the 2D rectangular waveguide FEM + UPML domain.
#[derive(Clone, Debug)]
pub struct WaveguideConfig {
    /// Transverse waveguide width $a$ [m] (default WR-90: `0.02286` m).
    pub width: f64,
    /// Physical waveguide length $L$ between UPML interfaces [m].
    pub length: f64,
    /// Elements along $x$ in the physical region $[0, L]$.
    pub nx_phys: usize,
    /// Elements along $y$ across $[0, a]$.
    pub ny: usize,
    /// Number of UPML cells at both left ($x < 0$) and right ($x > L$) ends.
    pub pml_cells: usize,
    /// UPML polynomial grading order $p$ (typically 3 or 4).
    pub pml_order: u32,
    /// UPML real stretching $\kappa_x \ge 1$ (default `1.0`).
    pub pml_kappa: f64,
    /// Polarization (`TeEz` for $\text{TE}_{m0}$, `TmHz` for $\text{TM}_m$/TEM).
    pub polarization: Polarization,
    /// Transverse mode index $m$ ($\ge 1$ for `TeEz`, $\ge 0$ for `TmHz`).
    pub mode: usize,
    /// Cell index offset inside `[0, nx_phys)` for TF/SF port 1 excitation (default `5`).
    pub port1_offset_cells: usize,
    /// Cell index offset before `nx_phys` for port 2 projection (default `3`).
    pub port2_offset_cells: usize,
    /// Inhomogeneous dielectric/magnetic regions inside the guide.
    pub regions: Vec<WaveguideRegion>,
}

impl WaveguideConfig {
    /// Standard WR-90 waveguide ($a = 22.86\text{ mm}$) configuration.
    pub fn wr90(length: f64, nx_phys: usize, ny: usize) -> Self {
        Self {
            width: WR90_WIDTH_M,
            length,
            nx_phys,
            ny,
            pml_cells: 10,
            pml_order: 3,
            pml_kappa: 1.0,
            polarization: Polarization::TeEz,
            mode: 1,
            port1_offset_cells: 5,
            port2_offset_cells: 3,
            regions: Vec::new(),
        }
    }
}

/// Single-frequency S-parameter and field solution.
#[derive(Clone, Debug)]
pub struct WaveguideFieldResult {
    pub freq_hz: f64,
    pub cutoff_hz: f64,
    pub nx_total: usize,
    pub ny: usize,
    pub dx: f64,
    pub dy: f64,
    pub x_coords: Vec<f64>,
    pub y_coords: Vec<f64>,
    /// Nodal complex field values indexed as `ix * (ny + 1) + iy`.
    pub field: Vec<C64>,
    /// Reflection coefficient $S_{11}$ referenced to Port 1 plane.
    pub s11: C64,
    /// Transmission coefficient $S_{21}$ referenced to Port 1 $\to$ Port 2 air baseline.
    pub s21: C64,
    /// Analytic propagation constant $\beta_0$ [rad/m].
    pub beta_0: C64,
    /// Discrete mesh-dispersion propagation constant $\beta_h$ [rad/m].
    pub beta_h: C64,
    /// Port 1 axial coordinate [m].
    pub x_port1: f64,
    /// Port 2 axial coordinate [m].
    pub x_port2: f64,
}

/// Frequency-sweep S-parameter sample.
#[derive(Clone, Copy, Debug)]
pub struct SParamPoint {
    pub freq_hz: f64,
    pub s11: C64,
    pub s21: C64,
    pub s11_db: f64,
    pub s11_deg: f64,
    pub s21_db: f64,
    pub s21_deg: f64,
}

/// Analytical cutoff frequency $f_c = \frac{m c_0}{2 a \sqrt{\varepsilon_r \mu_r}}$ [Hz] for mode $m$
/// in a rectangular guide of broad wall $a$ [m].
pub fn cutoff_frequency(width_a: f64, mode_m: usize, eps_r: f64, mu_r: f64) -> f64 {
    if mode_m == 0 || width_a <= 0.0 || eps_r <= 0.0 || mu_r <= 0.0 {
        return 0.0;
    }
    (mode_m as f64) * C0 / (2.0 * width_a * (eps_r * mu_r).sqrt())
}

/// Analytical WR-90 $\text{TE}_{10}$ cutoff frequency $f_c = c_0 / (2 a) \approx 6.55714\text{ GHz}$.
pub fn wr90_te10_cutoff() -> f64 {
    cutoff_frequency(WR90_WIDTH_M, 1, 1.0, 1.0)
}

/// Exact analytical Fabry–Pérot scattering parameters $(S_{11}, S_{21})$ of a full-height lossless/lossy
/// dielectric slab of thickness `slab_len` [m] with permittivity `eps_r` and permeability `mu_r`
/// inside a waveguide of width `width_a` [m], referenced to the slab faces (Pozar 2011, Ch. 2–3).
pub fn slab_fabry_perot_exact(
    freq_hz: f64,
    width_a: f64,
    mode_m: usize,
    slab_len: f64,
    eps_r: f64,
    mu_r: f64,
    pol: Polarization,
) -> (C64, C64) {
    let omega = 2.0 * PI * freq_hz;
    let k0 = omega / C0;
    let kc = (mode_m as f64) * PI / width_a;
    let csqrt_prop =
        |k2: f64| -> C64 { if k2 >= 0.0 { C64::new(k2.sqrt(), 0.0) } else { C64::new(0.0, -(-k2).sqrt()) } };
    let beta0 = csqrt_prop(k0 * k0 - kc * kc);
    let beta_d = csqrt_prop(k0 * k0 * eps_r * mu_r - kc * kc);
    let (z0, zd) = match pol {
        Polarization::TeEz => (C64::new(omega * MU0, 0.0) / beta0, C64::new(omega * MU0 * mu_r, 0.0) / beta_d),
        Polarization::TmHz => (beta0 / C64::new(omega * EPS0, 0.0), beta_d / C64::new(omega * EPS0 * eps_r, 0.0)),
    };
    let gamma = (zd - z0) / (zd + z0);
    let exp_2 = (-C64::new(0.0, 2.0) * beta_d * slab_len).exp();
    let exp_1 = (-C64::new(0.0, 1.0) * beta_d * slab_len).exp();
    let denom = C64::new(1.0, 0.0) - gamma * gamma * exp_2;
    let s11 = gamma * (C64::new(1.0, 0.0) - exp_2) / denom;
    let s21 = (C64::new(1.0, 0.0) - gamma * gamma) * exp_1 / denom;
    (s11, s21)
}

/// De-embeds port-referenced $(S_{11}, S_{21})$ to the faces of a DUT of length `dut_len` located
/// `d_port1_to_dut` downstream of Port 1.
pub fn deembed_to_dut(s11_port: C64, s21_port: C64, beta_0: C64, d_port1_to_dut: f64, dut_len: f64) -> (C64, C64) {
    let s11 = s11_port * (C64::new(0.0, 2.0) * beta_0 * d_port1_to_dut).exp();
    let s21 = s21_port * (-C64::new(0.0, 1.0) * beta_0 * dut_len).exp();
    (s11, s21)
}

/// Solves 1D transverse FEM eigenproblem on `[0, a]` to get exact mesh-consistent mode shape `phi`
/// (normalized so $\phi^T M_{1y} \phi = 1$) and transverse eigenvalue $k_{y,h}^2$.
fn transverse_fem_mode(
    ny: usize,
    dy: f64,
    pol: Polarization,
    mode: usize,
) -> Result<(Vec<f64>, Vec<f64>, f64), String> {
    let nny = ny + 1;
    let mut k1 = vec![vec![0.0; nny]; nny];
    let mut m1 = vec![vec![0.0; nny]; nny];
    for iy in 0..ny {
        k1[iy][iy] += 1.0 / dy;
        k1[iy][iy + 1] -= 1.0 / dy;
        k1[iy + 1][iy] -= 1.0 / dy;
        k1[iy + 1][iy + 1] += 1.0 / dy;

        let w = dy / 6.0;
        m1[iy][iy] += 2.0 * w;
        m1[iy][iy + 1] += w;
        m1[iy + 1][iy] += w;
        m1[iy + 1][iy + 1] += 2.0 * w;
    }

    let (start, end, mode_idx) = match pol {
        Polarization::TeEz => {
            if mode == 0 || ny < 2 {
                return Err("TeEz waveguide mode requires mode >= 1 and ny >= 2".into());
            }
            (1usize, nny - 1, mode - 1)
        }
        Polarization::TmHz => (0usize, nny, mode),
    };
    let n_int = end - start;
    if mode_idx >= n_int {
        return Err(format!("transverse mode {mode} exceeds mesh resolution (ny = {ny})"));
    }

    // Cholesky reduction of symmetric tridiagonal M1: solve L C L^T = K1 via dense generalized symmetric eigensolve
    let mut l_mat = vec![vec![0.0; n_int]; n_int];
    for j in 0..n_int {
        let mut d = m1[start + j][start + j];
        for p in 0..j {
            d -= l_mat[j][p] * l_mat[j][p];
        }
        let dj = d.max(1e-30).sqrt();
        l_mat[j][j] = dj;
        for i in j + 1..n_int {
            let mut s = m1[start + i][start + j];
            for p in 0..j {
                s -= l_mat[i][p] * l_mat[j][p];
            }
            l_mat[i][j] = s / dj;
        }
    }
    let fwd = |rhs: &[f64]| -> Vec<f64> {
        let mut x = vec![0.0; n_int];
        for i in 0..n_int {
            let mut s = rhs[i];
            for p in 0..i {
                s -= l_mat[i][p] * x[p];
            }
            x[i] = s / l_mat[i][i];
        }
        x
    };
    let mut y_cols = vec![vec![0.0; n_int]; n_int];
    for j in 0..n_int {
        let col: Vec<f64> = (0..n_int).map(|i| k1[start + i][start + j]).collect();
        y_cols[j] = fwd(&col);
    }
    let mut c_mat = vec![vec![0.0; n_int]; n_int];
    for i in 0..n_int {
        let row: Vec<f64> = (0..n_int).map(|j| y_cols[j][i]).collect();
        let c_row = fwd(&row);
        c_mat[i] = c_row;
    }

    let mat = Mat::<f64>::from_fn(n_int, n_int, |i, j| 0.5 * (c_mat[i][j] + c_mat[j][i]));
    let evd = mat.self_adjoint_eigen(Side::Lower).map_err(|e| format!("transverse eigen failed: {e:?}"))?;
    let s_vals = evd.S().column_vector();
    let u_vecs = evd.U();
    let mut order: Vec<usize> = (0..n_int).collect();
    order.sort_by(|&a, &b| s_vals[a].total_cmp(&s_vals[b]));
    let pick = order[mode_idx];
    let ky2 = s_vals[pick].max(0.0);

    // Back-substitute L^T phi_int = z
    let mut phi_int = vec![0.0; n_int];
    for i in (0..n_int).rev() {
        let mut s = u_vecs[(i, pick)];
        for p in i + 1..n_int {
            s -= l_mat[p][i] * phi_int[p];
        }
        phi_int[i] = s / l_mat[i][i];
    }

    let mut phi = vec![0.0; nny];
    for i in 0..n_int {
        phi[start + i] = phi_int[i];
    }
    // Consistent sign convention: positive peak
    let peak = phi.iter().copied().fold(0.0_f64, |acc, v| if v.abs() > acc.abs() { v } else { acc });
    if peak < 0.0 {
        for v in &mut phi {
            *v = -*v;
        }
    }

    // M1y * phi and normalization phi^T M1y phi = 1
    let mut m_phi = vec![0.0; nny];
    for i in 0..nny {
        let mut s = 0.0;
        for j in 0..nny {
            s += m1[i][j] * phi[j];
        }
        m_phi[i] = s;
    }
    let norm2: f64 = phi.iter().zip(&m_phi).map(|(a, b)| a * b).sum();
    let inv_norm = 1.0 / norm2.max(1e-30).sqrt();
    for v in &mut phi {
        *v *= inv_norm;
    }
    for v in &mut m_phi {
        *v *= inv_norm;
    }

    Ok((phi, m_phi, ky2))
}

/// Solves the 2D waveguide FEM + UPML system at `freq_hz` using `faer` complex sparse LU.
pub fn solve_waveguide_single(cfg: &WaveguideConfig, freq_hz: f64) -> Result<WaveguideFieldResult, String> {
    if cfg.width <= 0.0 || cfg.length <= 0.0 || cfg.nx_phys < 8 || cfg.ny < 2 {
        return Err("invalid waveguide dimensions or mesh counts".into());
    }
    if !(freq_hz.is_finite() && freq_hz > 0.0) {
        return Err(format!("frequency must be positive (got {freq_hz})"));
    }
    if cfg.port1_offset_cells < 3 || cfg.port1_offset_cells + cfg.port2_offset_cells + 2 >= cfg.nx_phys {
        return Err("physical waveguide length has too few cells between ports".into());
    }

    let dx = cfg.length / cfg.nx_phys as f64;
    let dy = cfg.width / cfg.ny as f64;
    let nx = cfg.nx_phys + 2 * cfg.pml_cells;
    let ny = cfg.ny;
    let nnx = nx + 1;
    let nny = ny + 1;
    let ndof = nnx * nny;
    let d_pml = cfg.pml_cells as f64 * dx;

    let omega = 2.0 * PI * freq_hz;
    let k0 = omega / C0;
    let cutoff_hz = cutoff_frequency(cfg.width, cfg.mode, 1.0, 1.0);
    let kc = (cfg.mode as f64) * PI / cfg.width;
    let beta_0 = {
        let k2 = k0 * k0 - kc * kc;
        if k2 >= 0.0 { C64::new(k2.sqrt(), 0.0) } else { C64::new(0.0, -(-k2).sqrt()) }
    };

    let (phi, m_phi, ky_h2) = transverse_fem_mode(ny, dy, cfg.polarization, cfg.mode)?;
    let alpha_x = k0 * k0 - ky_h2;
    let beta_h = {
        let num = 1.0 - alpha_x * dx * dx / 3.0;
        let den = 1.0 + alpha_x * dx * dx / 6.0;
        let cos_bh = num / den;
        if cos_bh.abs() <= 1.0 {
            C64::new(cos_bh.acos() / dx, 0.0)
        } else if cos_bh > 1.0 {
            C64::new(0.0, -cos_bh.acosh() / dx)
        } else {
            beta_0
        }
    };

    // Physical-thickness polynomial UPML target (R0 = 1e-6) matched to mode propagation constant beta_0.
    // For s_x = kappa - j * sigma / (omega * eps0), round-trip attenuation across d_pml is
    // exp(-2 * beta_0 * sigma_max * d_pml / (omega * eps0 * (p + 1))) = R0.
    let p_ord = cfg.pml_order.max(1) as f64;
    let cos_wave = if beta_0.re > 0.0 && k0 > 0.0 {
        (beta_0.re / k0).clamp(0.2, 1.0)
    } else {
        1.0
    };
    let eta_wave = ETA0 * cos_wave;
    let sigma_max = if d_pml > 0.0 {
        -(p_ord + 1.0) * (1.0e-6_f64).ln() / (2.0 * eta_wave * d_pml)
    } else {
        0.0
    };
    let sx_at = |xc: f64| -> C64 {
        if d_pml <= 0.0 {
            return C64::new(1.0, 0.0);
        }
        let xi = if xc < 0.0 {
            (-xc / d_pml).clamp(0.0, 1.0)
        } else if xc > cfg.length {
            ((xc - cfg.length) / d_pml).clamp(0.0, 1.0)
        } else {
            return C64::new(1.0, 0.0);
        };
        let sig = sigma_max * xi.powf(p_ord);
        C64::new(cfg.pml_kappa, -sig / (omega * EPS0))
    };

    // Assemble global complex matrix A on Q4 bilinear grid
    let gp = [-1.0 / 3.0_f64.sqrt(), 1.0 / 3.0_f64.sqrt()];
    let mut n_shape = [[0.0_f64; 4]; 4];
    let mut dnx = [[0.0_f64; 4]; 4];
    let mut dny = [[0.0_f64; 4]; 4];
    let mut gp_idx = 0usize;
    for &xi in &gp {
        for &eta in &gp {
            n_shape[gp_idx] = [
                0.25 * (1.0 - xi) * (1.0 - eta),
                0.25 * (1.0 + xi) * (1.0 - eta),
                0.25 * (1.0 + xi) * (1.0 + eta),
                0.25 * (1.0 - xi) * (1.0 + eta),
            ];
            dnx[gp_idx] = [
                0.25 * -(1.0 - eta) * (2.0 / dx),
                0.25 * (1.0 - eta) * (2.0 / dx),
                0.25 * (1.0 + eta) * (2.0 / dx),
                0.25 * -(1.0 + eta) * (2.0 / dx),
            ];
            dny[gp_idx] = [
                0.25 * -(1.0 - xi) * (2.0 / dy),
                0.25 * -(1.0 + xi) * (2.0 / dy),
                0.25 * (1.0 + xi) * (2.0 / dy),
                0.25 * (1.0 - xi) * (2.0 / dy),
            ];
            gp_idx += 1;
        }
    }
    let det_j = 0.25 * dx * dy;

    let mut trips: Vec<(usize, usize, C64)> = Vec::with_capacity(nx * ny * 16);
    for ix in 0..nx {
        let xc = (ix as f64 - cfg.pml_cells as f64 + 0.5) * dx;
        let sx = sx_at(xc);
        let sy = C64::new(1.0, 0.0);
        for iy in 0..ny {
            let yc = (iy as f64 + 0.5) * dy;
            let (mut eps_r, mut mu_r, mut sigma_e) = (1.0, 1.0, 0.0);
            if xc >= 0.0 && xc <= cfg.length {
                for reg in &cfg.regions {
                    if xc >= reg.x_min && xc <= reg.x_max && yc >= reg.y_min && yc <= reg.y_max {
                        eps_r = reg.eps_r;
                        mu_r = reg.mu_r;
                        sigma_e = reg.sigma_e;
                    }
                }
            }
            let eps_eff = C64::new(eps_r, -sigma_e / (omega * EPS0));
            let (ax, ay, mc) = match cfg.polarization {
                Polarization::TeEz => {
                    let inv_mu = C64::new(1.0 / mu_r, 0.0);
                    (inv_mu * (sy / sx), inv_mu * (sx / sy), -eps_eff * (k0 * k0) * sx * sy)
                }
                Polarization::TmHz => {
                    let inv_eps = C64::new(1.0, 0.0) / eps_eff;
                    (inv_eps * (sy / sx), inv_eps * (sx / sy), -C64::new(mu_r * k0 * k0, 0.0) * sx * sy)
                }
            };
            let nodes = [ix * nny + iy, (ix + 1) * nny + iy, (ix + 1) * nny + (iy + 1), ix * nny + (iy + 1)];
            for r in 0..4 {
                for c in 0..4 {
                    let mut k_gx = 0.0;
                    let mut k_gy = 0.0;
                    let mut k_m = 0.0;
                    for g in 0..4 {
                        k_gx += dnx[g][r] * dnx[g][c];
                        k_gy += dny[g][r] * dny[g][c];
                        k_m += n_shape[g][r] * n_shape[g][c];
                    }
                    let val = (ax * k_gx + ay * k_gy + mc * k_m) * det_j;
                    trips.push((nodes[r], nodes[c], val));
                }
            }
        }
    }

    let mut mat = CsrMatrix::<C64>::from_triplets(ndof, ndof, &trips)?;

    // Discrete TF/SF excitation at Port 1 (homogeneous air slice ix_p1)
    let ix_p1 = cfg.pml_cells + cfg.port1_offset_cells;
    let x_p1 = (ix_p1 as f64 - cfg.pml_cells as f64) * dx;
    let ix_m1 = ix_p1 - 2;
    let x_m1 = (ix_m1 as f64 - cfg.pml_cells as f64) * dx;
    let ix_p2 = cfg.pml_cells + cfg.nx_phys - cfg.port2_offset_cells;
    let x_p2 = (ix_p2 as f64 - cfg.pml_cells as f64) * dx;

    let mut rhs = vec![C64::new(0.0, 0.0); ndof];
    for col_ix in (ix_p1 - 1)..=(ix_p1 + 1) {
        let x_col = (col_ix as f64 - cfg.pml_cells as f64) * dx;
        let phase = (-C64::new(0.0, 1.0) * beta_h * (x_col - x_p1)).exp();
        for col_iy in 0..nny {
            let j = col_ix * nny + col_iy;
            let e_inc = phase * phi[col_iy];
            if col_ix >= ix_p1 {
                // Contribute to rows i in S_I (i_ix < ix_p1)
                for i_ix in (ix_p1 - 1)..ix_p1 {
                    for i_iy in col_iy.saturating_sub(1)..=(col_iy + 1).min(ny) {
                        let i = i_ix * nny + i_iy;
                        rhs[i] += mat.get(i, j) * e_inc;
                    }
                }
            } else {
                // Contribute to rows i in S_II (i_ix >= ix_p1)
                for i_ix in ix_p1..=(ix_p1 + 1) {
                    for i_iy in col_iy.saturating_sub(1)..=(col_iy + 1).min(ny) {
                        let i = i_ix * nny + i_iy;
                        rhs[i] -= mat.get(i, j) * e_inc;
                    }
                }
            }
        }
    }

    // PEC Dirichlet BCs: outer PML ends always zero; side walls y=0, a zero for TeEz
    let mut fixed = Vec::new();
    for iy in 0..nny {
        fixed.push((iy, C64::new(0.0, 0.0)));
        fixed.push((nx * nny + iy, C64::new(0.0, 0.0)));
    }
    if cfg.polarization == Polarization::TeEz {
        for ix in 1..nx {
            fixed.push((ix * nny, C64::new(0.0, 0.0)));
            fixed.push((ix * nny + ny, C64::new(0.0, 0.0)));
        }
    }
    mat.apply_dirichlet(&mut rhs, &fixed);

    let field = mat.direct_solve(&rhs)?;

    // Two-slice directional modal wave separation at Port 1 (backward wave S11) and Port 2 (forward wave S21).
    let mut c_m1_a = C64::new(0.0, 0.0);
    let mut c_m1_b = C64::new(0.0, 0.0);
    let mut c_p2_a = C64::new(0.0, 0.0);
    let mut c_p2_b = C64::new(0.0, 0.0);
    for iy in 0..nny {
        c_m1_a += field[(ix_m1 - 1) * nny + iy] * m_phi[iy];
        c_m1_b += field[ix_m1 * nny + iy] * m_phi[iy];
        c_p2_a += field[(ix_p2 - 1) * nny + iy] * m_phi[iy];
        c_p2_b += field[ix_p2 * nny + iy] * m_phi[iy];
    }
    let e_p = (C64::new(0.0, 1.0) * beta_h * dx).exp();
    let e_m = (-C64::new(0.0, 1.0) * beta_h * dx).exp();
    let denom = e_p - e_m;
    let (s11, s21) = if denom.norm() > 1e-12 {
        let a_minus_m1a = (c_m1_b - c_m1_a * e_m) / denom;
        let a_plus_p2a = (c_p2_a * e_p - c_p2_b) / denom;
        let x_m1_a = x_m1 - dx;
        let x_p2_a = x_p2 - dx;
        (
            a_minus_m1a / (C64::new(0.0, 1.0) * beta_h * (x_m1_a - x_p1)).exp(),
            a_plus_p2a / (-C64::new(0.0, 1.0) * beta_h * (x_p2_a - x_p1)).exp(),
        )
    } else {
        (
            c_m1_b / (C64::new(0.0, 1.0) * beta_h * (x_m1 - x_p1)).exp(),
            c_p2_b / (-C64::new(0.0, 1.0) * beta_h * (x_p2 - x_p1)).exp(),
        )
    };

    let x_coords: Vec<f64> = (0..nnx).map(|ix| (ix as f64 - cfg.pml_cells as f64) * dx).collect();
    let y_coords: Vec<f64> = (0..nny).map(|iy| iy as f64 * dy).collect();

    Ok(WaveguideFieldResult {
        freq_hz,
        cutoff_hz,
        nx_total: nx,
        ny,
        dx,
        dy,
        x_coords,
        y_coords,
        field,
        s11,
        s21,
        beta_0,
        beta_h,
        x_port1: x_p1,
        x_port2: x_p2,
    })
}

/// Sweeps `freqs_hz` and returns Touchstone-ready S-parameters.
pub fn sweep_waveguide(cfg: &WaveguideConfig, freqs_hz: &[f64]) -> Result<Vec<SParamPoint>, String> {
    let mut out = Vec::with_capacity(freqs_hz.len());
    for &f in freqs_hz {
        let res = solve_waveguide_single(cfg, f)?;
        out.push(SParamPoint {
            freq_hz: f,
            s11: res.s11,
            s21: res.s21,
            s11_db: 20.0 * res.s11.norm().max(1e-300).log10(),
            s11_deg: res.s11.arg().to_degrees(),
            s21_db: 20.0 * res.s21.norm().max(1e-300).log10(),
            s21_deg: res.s21.arg().to_degrees(),
        });
    }
    Ok(out)
}

/// Formats S-parameter sweep points as a Touchstone v1.1 2-port `.s2p` string (symmetric reciprocal
/// 2-port assumed when $S_{12} = S_{21}$ and $S_{22} = S_{11}$).
pub fn format_touchstone_s2p(
    points: &[SParamPoint],
    z0: f64,
    freq_unit: TouchstoneFreqUnit,
    format: TouchstoneFormat,
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "! OpenMultiPhysics RF Waveguide Touchstone v1.1 export");
    let _ = writeln!(out, "# {} S {} R {z0}", freq_unit.code(), format.code());
    let f_scale = freq_unit.scale();
    let pair = |c: C64| -> (f64, f64) {
        match format {
            TouchstoneFormat::Ri => (c.re, c.im),
            TouchstoneFormat::Ma => (c.norm(), c.arg().to_degrees()),
            TouchstoneFormat::Db => (20.0 * c.norm().max(1e-300).log10(), c.arg().to_degrees()),
        }
    };
    for p in points {
        let (a11, b11) = pair(p.s11);
        let (a21, b21) = pair(p.s21);
        let (a12, b12) = pair(p.s21);
        let (a22, b22) = pair(p.s11);
        let _ = writeln!(
            out,
            "{:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e}",
            p.freq_hz / f_scale,
            a11,
            b11,
            a21,
            b21,
            a12,
            b12,
            a22,
            b22
        );
    }
    out
}

/// Complex vector curl-curl assembly & solve on a Nédélec H(curl) `SimplexMesh`:
/// solves $(K - \omega^2 M + j\omega \sigma M_\sigma) \mathbf{e} = \mathbf{b}$ with PEC edges fixed.
pub fn solve_curl_curl_2d(
    mesh: &SimplexMesh,
    freq_hz: f64,
    nu_rel: &Coef<f64>,
    eps_rel: &Coef<f64>,
    pec_tags: Option<&[u32]>,
    rhs_edges: &[C64],
) -> Result<Vec<C64>, String> {
    let space = Space::new(mesh, SpaceKind::Nedelec1);
    if rhs_edges.len() != space.ndof {
        return Err(format!("rhs_edges length {} != Nedelec ndof {}", rhs_edges.len(), space.ndof));
    }
    let sys = assemble_curl_curl(mesh, &space, nu_rel, eps_rel)?;
    let k0_sq = (2.0 * PI * freq_hz / C0).powi(2);
    let mut trips: Vec<(usize, usize, C64)> = Vec::with_capacity(sys.k.len() + sys.m.len());
    let push_scaled = |src: &[Trip<f64>], scale: C64, dst: &mut Vec<(usize, usize, C64)>| {
        for &(i, j, v) in src {
            dst.push((i as usize, j as usize, scale * v));
        }
    };
    push_scaled(&sys.k, C64::new(1.0, 0.0), &mut trips);
    push_scaled(&sys.m, C64::new(-k0_sq, 0.0), &mut trips);
    let mut mat = CsrMatrix::<C64>::from_triplets(space.ndof, space.ndof, &trips)?;
    let mask = mesh.boundary_edge_mask(pec_tags);
    let fixed: Vec<(usize, C64)> =
        mask.iter().enumerate().filter_map(|(i, &f)| f.then_some((i, C64::new(0.0, 0.0)))).collect();
    let mut b = rhs_edges.to_vec();
    mat.apply_dirichlet(&mut b, &fixed);
    mat.direct_solve(&b)
}

//! 2D full-wave frequency-domain RF finite-element solvers under the $e^{+j\omega t}$ phasor
//! convention:
//!
//! 1. **Bloch–Floquet periodic unit-cell Q4 FEM** ([`solve_floquet_2d`]): oblique TE ($E_z$) and
//!    TM ($H_z$) plane waves, arbitrary rectangular/circular dielectric/lossy/dispersive
//!    inclusions, thin-sheet Transition Boundary Conditions (TBC) and RLC admittance sheets
//!    (FSS, Salisbury screens, Jaumann absorbers), Leontovich Impedance Boundary Condition (IBC)
//!    backing walls, Uniaxial Perfectly Matched Layers (UPML), Floquet diffraction efficiencies
//!    ($m = 0, \pm 1, \dots$), and volumetric/surface RF loss $Q_{\text{rf}}$.
//! 2. **2D scattered-field Q4 FEM with Stratton–Chu near-to-far-field transform**
//!    ([`solve_scattered_2d`]): PEC, IBC, or inhomogeneous dielectric/lossy scatterers inside a
//!    4-sided UPML box, bistatic and monostatic 2D echo width $\sigma_{2\text{D}}(\phi)$ [m],
//!    and volumetric RF heating $Q_{\text{rf}}(x, y)$.
//! 3. **2.5D vector boundary-mode cross-section eigensolver** ([`solve_boundary_modes_2d`]):
//!    spurious-free mixed Nédélec $H(\text{curl}_t)$ + Lagrange $P_1$ $H^1$ formulation
//!    (Lee, Sun & Cendes 1991; Jin 2014, §8.2) on arbitrary 2D [`SimplexMesh`] cross-sections
//!    with PEC/PMC walls, supporting TE, TM, TEM, hybrid, and lossy complex modes.
//!
//! # References
//! - J.-M. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed., Wiley, 2014, Ch. 8–9.
//! - J.-F. Lee, D.-K. Sun & Z. J. Cendes, "Full-wave analysis of dielectric waveguides using
//!   tangential vector finite elements", *IEEE Trans. Microwave Theory Tech.* 39(8):1262–1271, 1991.
//! - S. D. Gedney, "An anisotropic perfectly matched layer-absorbing medium for the truncation of
//!   FDTD lattices", *IEEE Trans. Antennas Propag.* 44(12):1630–1639, 1996.
//! - T. B. A. Senior & J. L. Volakis, *Approximate Boundary Conditions in Electromagnetics*, IEE, 1995.
//! - C. A. Balanis, *Advanced Engineering Electromagnetics*, 2nd ed., Wiley, 2012, Ch. 11.
//! - D. M. Pozar, *Microwave Engineering*, 4th ed., Wiley, 2011, Ch. 3.

use super::materials::{C0, EPS0, ETA0, MU0, RfMaterial, TransitionSheet};
use crate::math::solve_dense_complex_tol;
use crate::pde::mesh::SimplexMesh;
use crate::pde::quad;
use crate::pde::space::{Space, SpaceKind, nedelec_basis};
use crate::pde::sparse::{CsrMatrix, Scalar};
use faer::Mat;
use num_complex::Complex64 as C64;
use rayon::prelude::*;
use std::f64::consts::PI;

const SQRT_3_INV: f64 = 0.577_350_269_189_625_8;
const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

// =================================================================================================
// Analytical Helpers
// =================================================================================================

/// Exact analytical reflection and transmission coefficients $(R, T)$ for an oblique plane wave
/// incident from vacuum onto a homogeneous dielectric/magnetic/lossy slab of thickness `thickness_m`
/// under the $e^{+j\omega t}$ convention (Pozar 2011, Ch. 2; Balanis 2012, Ch. 5).
///
/// The returned coefficients correspond to the transverse scalar field variable used by
/// [`solve_floquet_2d`]: $E_z$ for TE (`is_tm = false`) and $H_z$ for TM (`is_tm = true`),
/// referenced to the slab front ($x = 0$) and back ($x = d$) faces. At the TM Brewster angle
/// $\tan\theta_B = \sqrt{\varepsilon_r}$ (for lossless non-magnetic media, $\mu_r = 1$), $R = 0$
/// identically for any slab thickness.
pub fn fresnel_slab_oblique(
    freq_hz: f64,
    theta_deg: f64,
    thickness_m: f64,
    eps_r: C64,
    mu_r: C64,
    is_tm: bool,
) -> (C64, C64) {
    let omega = 2.0 * PI * freq_hz.max(1.0);
    let k0 = omega / C0;
    let th = theta_deg.to_radians();
    let ky = k0 * th.sin();
    let kx0 = (k0 * th.cos()).max(1e-30);
    let mut kx1 = (C64::new(k0 * k0, 0.0) * eps_r * mu_r - C64::new(ky * ky, 0.0)).sqrt();
    if kx1.im > 0.0 || (kx1.im.abs() < 1e-15 && kx1.re < 0.0) {
        kx1 = -kx1;
    }
    let gamma = if !is_tm {
        let z0 = C64::new(omega * MU0 / kx0, 0.0);
        let z1 = C64::new(omega * MU0, 0.0) * mu_r / kx1;
        (z1 - z0) / (z1 + z0)
    } else {
        let z0 = C64::new(kx0 / (omega * EPS0), 0.0);
        let z1 = kx1 / (C64::new(omega * EPS0, 0.0) * eps_r);
        (z0 - z1) / (z0 + z1)
    };
    let ph = (C64::new(0.0, -1.0) * kx1 * thickness_m.max(0.0)).exp();
    let ph2 = ph * ph;
    let denom = C64::new(1.0, 0.0) - gamma * gamma * ph2;
    let r = gamma * (C64::new(1.0, 0.0) - ph2) / denom;
    let t = (C64::new(1.0, 0.0) - gamma * gamma) * ph / denom;
    (r, t)
}

/// Evaluates ordinary Bessel functions $(J_n(x), Y_n(x))$ for real $x > 0$ and integer order $n \ge 0$.
fn bessel_jy(n: usize, x: f64) -> (f64, f64) {
    let x = x.max(1e-15);
    let (j0, j1, y0, y1) = if x <= 12.0 {
        let j_series = |order: usize| -> f64 {
            let half = 0.5 * x;
            let mut term = half.powi(order as i32);
            for m in 1..=order {
                term /= m as f64;
            }
            let mut sum = term;
            for k in 1..60 {
                term *= -(half * half) / ((k as f64) * ((k + order) as f64));
                sum += term;
                if term.abs() <= 1e-16 * sum.abs().max(1e-300) {
                    break;
                }
            }
            sum
        };
        let j0 = j_series(0);
        let j1 = j_series(1);
        let half = 0.5 * x;
        let ln_h = half.ln() + EULER_GAMMA;
        let mut y0 = (2.0 / PI) * ln_h * j0;
        let mut term0 = 1.0;
        let mut hk = 0.0;
        for k in 1..60 {
            term0 *= -(half * half) / ((k as f64) * (k as f64));
            hk += 1.0 / (k as f64);
            let add = -(2.0 / PI) * term0 * hk;
            y0 += add;
            if add.abs() <= 1e-16 * y0.abs().max(1e-300) {
                break;
            }
        }
        let mut y1 = (2.0 / PI) * ln_h * j1 - 2.0 / (PI * x);
        let mut term1 = half;
        let mut h = 0.0;
        for k in 0..60 {
            let hp = h + 1.0 / ((k + 1) as f64);
            let add = -(1.0 / PI) * term1 * (h + hp);
            y1 += add;
            if k > 2 && add.abs() <= 1e-16 * y1.abs().max(1e-300) {
                break;
            }
            h = hp;
            term1 *= -(half * half) / (((k + 1) as f64) * ((k + 2) as f64));
        }
        (j0, j1, y0, y1)
    } else {
        // Hankel asymptotic expansion (Abramowitz & Stegun 9.2.5-9.2.10)
        let hankel_pair = |nu: f64| -> (f64, f64) {
            let mu = 4.0 * nu * nu;
            let mut p = 1.0;
            let mut q = (mu - 1.0) / (8.0 * x);
            let mut term = q;
            let mut prev_abs = term.abs();
            for m in 2..=30 {
                let mf = m as f64;
                let num = mu - (2.0 * mf - 1.0).powi(2);
                term *= num / (mf * 8.0 * x);
                let cur_abs = term.abs();
                if cur_abs > prev_abs && m > 4 {
                    break;
                }
                prev_abs = cur_abs;
                if m % 2 == 0 {
                    let sgn = if (m / 2) % 2 == 0 { 1.0 } else { -1.0 };
                    p += sgn * term;
                } else {
                    let sgn = if ((m - 1) / 2) % 2 == 0 { 1.0 } else { -1.0 };
                    q += sgn * term;
                }
                if cur_abs < 1e-15 {
                    break;
                }
            }
            let chi = x - (0.5 * nu + 0.25) * PI;
            let amp = (2.0 / (PI * x)).sqrt();
            let (sc, cc) = chi.sin_cos();
            (amp * (p * cc - q * sc), amp * (p * sc + q * cc))
        };
        let (j0, y0) = hankel_pair(0.0);
        let (j1, y1) = hankel_pair(1.0);
        (j0, j1, y0, y1)
    };

    if n == 0 {
        return (j0, y0);
    }
    if n == 1 {
        return (j1, y1);
    }
    // Upward recurrence for Y_n (always stable)
    let mut ym = y0;
    let mut yv = y1;
    for m in 1..n {
        let yn = (2.0 * m as f64 / x) * yv - ym;
        ym = yv;
        yv = yn;
    }
    // Miller backward recurrence for J_n (always stable even for n > x)
    let n_start = n + (x as usize) + 30;
    let mut jm = 0.0;
    let mut jv = 1.0e-30;
    let mut jn_raw = 0.0;
    let mut j0_raw = 0.0;
    let mut j1_raw = 0.0;
    for m in (1..=n_start).rev() {
        let j_prev = (2.0 * m as f64 / x) * jv - jm;
        jm = jv;
        jv = j_prev;
        if m - 1 == n {
            jn_raw = jv;
        }
        if m - 1 == 1 {
            j1_raw = jv;
        }
        if m - 1 == 0 {
            j0_raw = jv;
        }
        if jv.abs() > 1e150 {
            jm *= 1e-150;
            jv *= 1e-150;
            jn_raw *= 1e-150;
            j1_raw *= 1e-150;
            j0_raw *= 1e-150;
        }
    }
    let scale = if j0.abs() >= j1.abs() { j0 / j0_raw } else { j1 / j1_raw };
    let jn = jn_raw * scale;
    (jn, yv)
}

/// Exact analytical 2D bistatic echo width $\sigma_{2\text{D}}(\phi)$ [m] of an infinite PEC
/// circular cylinder of radius `radius_m` illuminated along $+x$ ($\phi_{\text{inc}} = 0$),
/// using the cylindrical eigenfunction series (Balanis 2012, §11.5).
///
/// Here $\phi = 0$ is forward scattering and $\phi = \pi$ is monostatic backscattering.
pub fn pec_cylinder_echo_width(freq_hz: f64, radius_m: f64, phi_rad: f64, is_tm: bool) -> f64 {
    let k0 = 2.0 * PI * freq_hz.max(1.0) / C0;
    let ka = k0 * radius_m.max(1e-12);
    let n_max = (ka + 15.0 + 1.5 * ka.cbrt()).ceil() as usize;
    let n_max = n_max.clamp(12, 120);
    let mut sum = C64::new(0.0, 0.0);
    for n in 0..=n_max {
        let (jn, yn) = bessel_jy(n, ka);
        let coef = if !is_tm {
            C64::new(jn, 0.0) / C64::new(jn, -yn)
        } else {
            let (jp, yp) = if n == 0 {
                let (j1, y1) = bessel_jy(1, ka);
                (-j1, -y1)
            } else {
                let (jm, ym) = bessel_jy(n - 1, ka);
                (jm - (n as f64 / ka) * jn, ym - (n as f64 / ka) * yn)
            };
            C64::new(jp, 0.0) / C64::new(jp, -yp)
        };
        let eps_n = if n == 0 { 1.0 } else { 2.0 };
        sum += coef * (eps_n * (n as f64 * phi_rad).cos());
    }
    (4.0 / k0) * sum.norm_sqr()
}

// =================================================================================================
// Shared Q4 Bilinear Reference Element & UPML Helpers
// =================================================================================================

struct Q4Ref {
    kgx: [[f64; 4]; 4],
    kgy: [[f64; 4]; 4],
    kgxy: [[f64; 4]; 4],
    km: [[f64; 4]; 4],
    det_j: f64,
}

impl Q4Ref {
    fn new(dx: f64, dy: f64) -> Self {
        let gp = [-SQRT_3_INV, SQRT_3_INV];
        let mut kgx = [[0.0; 4]; 4];
        let mut kgy = [[0.0; 4]; 4];
        let mut kgxy = [[0.0; 4]; 4];
        let mut km = [[0.0; 4]; 4];
        let det_j = 0.25 * dx * dy;
        for &xi in &gp {
            for &eta in &gp {
                let n = [
                    0.25 * (1.0 - xi) * (1.0 - eta),
                    0.25 * (1.0 + xi) * (1.0 - eta),
                    0.25 * (1.0 + xi) * (1.0 + eta),
                    0.25 * (1.0 - xi) * (1.0 + eta),
                ];
                let dnx = [
                    -0.5 * (1.0 - eta) / dx,
                    0.5 * (1.0 - eta) / dx,
                    0.5 * (1.0 + eta) / dx,
                    -0.5 * (1.0 + eta) / dx,
                ];
                let dny = [
                    -0.5 * (1.0 - xi) / dy,
                    -0.5 * (1.0 + xi) / dy,
                    0.5 * (1.0 + xi) / dy,
                    0.5 * (1.0 - xi) / dy,
                ];
                for r in 0..4 {
                    for c in 0..4 {
                        kgx[r][c] += dnx[r] * dnx[c] * det_j;
                        kgy[r][c] += dny[r] * dny[c] * det_j;
                        kgxy[r][c] += (dnx[r] * dny[c] + dny[r] * dnx[c]) * det_j;
                        km[r][c] += n[r] * n[c] * det_j;
                    }
                }
            }
        }
        Self { kgx, kgy, kgxy, km, det_j }
    }
}

/// Computes the anisotropic subpixel-smoothed inverse constitutive tensor
/// $\overline{\overline{c}}_{\text{eff}}^{-1} = \mathbf{P}\langle c^{-1}\rangle + (\mathbf{I}-\mathbf{P})\langle c\rangle^{-1}$,
/// where $\mathbf{P} = \hat{\mathbf{n}}\hat{\mathbf{n}}^T$ projects onto the local interface normal
/// estimated from the subcell contrast gradient (Farjadpour et al., *Opt. Lett.* 31(20):2972–2974,
/// 2006; Oskooi et al., *Opt. Express* 17(22):20062–20073, 2009).
///
/// Returns `(inv_xx, inv_yy, inv_xy)` alongside the arithmetic mean `<c>`.
fn aniso_subcell_inv_tensor(vals: &[[C64; 4]; 4]) -> (C64, C64, C64, C64) {
    const N: usize = 4;
    let inv_n2 = 1.0 / ((N * N) as f64);
    let mut sum_c = C64::new(0.0, 0.0);
    let mut sum_inv = C64::new(0.0, 0.0);
    for row in vals {
        for &v in row {
            sum_c += v;
            sum_inv += C64::new(1.0, 0.0) / v;
        }
    }
    let avg_c = sum_c * inv_n2;
    let avg_inv = sum_inv * inv_n2;
    let inv_avg_c = C64::new(1.0, 0.0) / avg_c;

    let mut gx_re = 0.0_f64;
    let mut gy_re = 0.0_f64;
    let mut gx_im = 0.0_f64;
    let mut gy_im = 0.0_f64;
    let mut gx_abs = 0.0_f64;
    let mut gy_abs = 0.0_f64;
    for i in 0..N {
        for j in 0..N {
            if i + 1 < N {
                let d = vals[i + 1][j] - vals[i][j];
                gx_re += d.re;
                gx_im += d.im;
                gx_abs += d.norm();
            }
            if j + 1 < N {
                let d = vals[i][j + 1] - vals[i][j];
                gy_re += d.re;
                gy_im += d.im;
                gy_abs += d.norm();
            }
        }
    }
    let tv = gx_abs.hypot(gy_abs);
    if tv <= 1e-14 * avg_c.norm().max(1.0) {
        return (inv_avg_c, inv_avg_c, C64::new(0.0, 0.0), avg_c);
    }
    let r_nrm = gx_re.hypot(gy_re);
    let i_nrm = gx_im.hypot(gy_im);
    let (nx, ny) = if r_nrm.max(i_nrm) > 1e-6 * tv {
        if r_nrm >= i_nrm {
            (gx_re / r_nrm, gy_re / r_nrm)
        } else {
            (gx_im / i_nrm, gy_im / i_nrm)
        }
    } else {
        // Symmetric thin layer inside cell: signed jumps cancel, use unsigned variation direction.
        (gx_abs / tv, gy_abs / tv)
    };
    let nxx = nx * nx;
    let nyy = ny * ny;
    let nxy = nx * ny;
    let inv_xx = avg_inv * nxx + inv_avg_c * nyy;
    let inv_yy = avg_inv * nyy + inv_avg_c * nxx;
    let inv_xy = (avg_inv - inv_avg_c) * nxy;
    (inv_xx, inv_yy, inv_xy, avg_c)
}

#[inline]
fn upml_stretch(xi_norm: f64, sigma_max: f64, order: f64, kappa: f64, omega: f64) -> C64 {
    let xi = xi_norm.clamp(0.0, 1.0);
    let sig = sigma_max * xi.powf(order);
    C64::new(kappa, -sig / (omega * EPS0))
}

#[inline]
fn q4_eval_grad(dx: f64, dy: f64, xi: f64, eta: f64, u: [C64; 4]) -> (C64, C64, C64) {
    let n = [
        0.25 * (1.0 - xi) * (1.0 - eta),
        0.25 * (1.0 + xi) * (1.0 - eta),
        0.25 * (1.0 + xi) * (1.0 + eta),
        0.25 * (1.0 - xi) * (1.0 + eta),
    ];
    let dnx = [
        -0.5 * (1.0 - eta) / dx,
        0.5 * (1.0 - eta) / dx,
        0.5 * (1.0 + eta) / dx,
        -0.5 * (1.0 + eta) / dx,
    ];
    let dny = [
        -0.5 * (1.0 - xi) / dy,
        -0.5 * (1.0 + xi) / dy,
        0.5 * (1.0 + xi) / dy,
        0.5 * (1.0 - xi) / dy,
    ];
    let (mut val, mut gx, mut gy) = (C64::new(0.0, 0.0), C64::new(0.0, 0.0), C64::new(0.0, 0.0));
    for k in 0..4 {
        val += u[k] * n[k];
        gx += u[k] * dnx[k];
        gy += u[k] * dny[k];
    }
    (val, gx, gy)
}

#[inline]
fn periodic_dy(y: f64, cy: f64, period_y: f64) -> f64 {
    let mut dy = y - cy;
    if period_y > 0.0 {
        dy -= (dy / period_y).round() * period_y;
    }
    dy
}

// =================================================================================================
// 1. 2D Bloch–Floquet Periodic Unit-Cell FEM Solver
// =================================================================================================

/// Material inclusion inside the Floquet periodic unit cell $[0, L_x] \times [0, P_y]$.
#[derive(Clone, Debug)]
pub enum FloquetInclusion {
    /// Axis-aligned rectangle $[x_{\min}, x_{\max}] \times [y_{\min}, y_{\max}]$.
    Rect { x_min: f64, x_max: f64, y_min: f64, y_max: f64, material: RfMaterial },
    /// Circular cylinder (periodically wrapped along $y$ across unit-cell edges).
    Circle { cx: f64, cy: f64, radius: f64, material: RfMaterial },
}

impl FloquetInclusion {
    fn contains(&self, x: f64, y: f64, period_y: f64) -> bool {
        match self {
            Self::Rect { x_min, x_max, y_min, y_max, .. } => x >= *x_min && x <= *x_max && y >= *y_min && y <= *y_max,
            Self::Circle { cx, cy, radius, .. } => {
                let dy = periodic_dy(y, *cy, period_y);
                let dx = x - *cx;
                dx * dx + dy * dy <= radius * radius
            }
        }
    }

    fn material(&self) -> &RfMaterial {
        match self {
            Self::Rect { material, .. } | Self::Circle { material, .. } => material,
        }
    }
}

/// Thin-sheet boundary condition placed on a vertical plane $x = x_{\text{pos}}$ inside the
/// Floquet unit cell (FSS, Salisbury screen, Jaumann absorber, or thin dielectric/conductive film).
#[derive(Clone, Debug)]
pub enum TbcSheetKind {
    /// Zero-thickness shunt sheet admittance $Y_{\text{sheet}} = 1/R_s + j\omega C_s + 1/(j\omega L_s)$ [S].
    Admittance { y_sheet: C64 },
    /// Finite-thickness slab Transition Boundary Condition (Senior & Volakis 1995) with split DOFs.
    Transition(TransitionSheet),
}

impl TbcSheetKind {
    /// Purely resistive sheet $Y = 1 / R_s$ [S] (e.g., $R_s = \eta_0$ for a Salisbury screen).
    pub fn resistive(rs_ohm: f64) -> Self {
        let y = if rs_ohm.abs() < 1e-12 {
            C64::new(1e15, 0.0)
        } else {
            C64::new(1.0 / rs_ohm, 0.0)
        };
        Self::Admittance { y_sheet: y }
    }

    /// Parallel RLC frequency-selective sheet: $Y = 1/R_s + j\omega C_s + 1/(j\omega L_s)$ [S].
    pub fn rlc(rs_ohm: f64, l_h: f64, c_f: f64, freq_hz: f64) -> Self {
        let omega = 2.0 * PI * freq_hz.max(1.0);
        let g = if rs_ohm > 0.0 && rs_ohm.is_finite() { 1.0 / rs_ohm } else { 0.0 };
        let b_c = omega * c_f.max(0.0);
        let b_l = if l_h > 0.0 && l_h.is_finite() { -1.0 / (omega * l_h) } else { 0.0 };
        Self::Admittance { y_sheet: C64::new(g, b_c + b_l) }
    }
}

/// Placement of a [`TbcSheetKind`] inside the Floquet unit cell.
#[derive(Clone, Debug)]
pub struct TbcSheetSpec {
    /// Vertical sheet coordinate $x_{\text{pos}} \in (0, L_x)$ [m] (snapped to nearest grid line).
    pub x_pos: f64,
    pub kind: TbcSheetKind,
}

/// Optional backing termination at $x = L_x$ (replaces the right-hand UPML when present).
#[derive(Clone, Debug)]
pub enum FloquetBacking {
    /// Perfect Electric Conductor ($E_t = 0$).
    Pec,
    /// Leontovich surface impedance wall $Z_s$ [$\Omega$].
    Impedance(C64),
    /// Conductive backing wall evaluated via [`RfMaterial::surface_impedance`].
    Material(RfMaterial),
}

/// Configuration for the 2D Bloch–Floquet periodic unit-cell FEM solver.
#[derive(Clone, Debug)]
pub struct FloquetConfig {
    /// Physical unit-cell length along propagation axis $x$ [m].
    pub length_x: f64,
    /// Periodic lattice pitch along $y$ [m].
    pub period_y: f64,
    /// Elements along $x$ in $[0, L_x]$.
    pub nx_phys: usize,
    /// Elements along $y$ across $[0, P_y]$.
    pub ny: usize,
    /// UPML cells on left (and right when `backing` is `None`).
    pub pml_cells: usize,
    /// UPML polynomial grading order $p$ (default `3`).
    pub pml_order: u32,
    /// UPML real stretch factor $\kappa \ge 1$ (default `1.0`).
    pub pml_kappa: f64,
    /// Incidence angle $\theta_{\text{inc}}$ measured from $+x$ normal [deg] ($|\theta| < 89^\circ$).
    pub theta_inc_deg: f64,
    /// `false` = TE ($E_z$ scalar), `true` = TM ($H_z$ scalar).
    pub is_tm: bool,
    /// Operating temperature $T$ [K] for dispersive/temperature-dependent materials.
    pub temp_k: f64,
    /// Maximum diffraction order $|m| \le m_{\max}$ reported in [`FloquetResult::diffraction_orders`].
    pub max_order: usize,
    /// Dielectric, magnetic, or lossy inclusions inside $[0, L_x] \times [0, P_y]$.
    pub inclusions: Vec<FloquetInclusion>,
    /// Thin resistive/RLC/transition sheets placed on vertical planes inside $(0, L_x)$.
    pub tbc_sheets: Vec<TbcSheetSpec>,
    /// Optional PEC or IBC backing wall at $x = L_x$.
    pub backing: Option<FloquetBacking>,
}

impl Default for FloquetConfig {
    fn default() -> Self {
        Self {
            length_x: 0.04,
            period_y: 0.015,
            nx_phys: 40,
            ny: 16,
            pml_cells: 10,
            pml_order: 3,
            pml_kappa: 1.0,
            theta_inc_deg: 0.0,
            is_tm: false,
            temp_k: 293.15,
            max_order: 3,
            inclusions: Vec::new(),
            tbc_sheets: Vec::new(),
            backing: None,
        }
    }
}

/// Modal reflection, transmission, and diffraction efficiency of Floquet harmonic $m$.
#[derive(Clone, Debug)]
pub struct FloquetOrder {
    pub order_m: i32,
    pub ky: f64,
    pub kx: C64,
    pub r_m: C64,
    pub t_m: C64,
    pub eff_r: f64,
    pub eff_t: f64,
    pub propagating: bool,
}

/// Output of [`solve_floquet_2d`].
#[derive(Clone, Debug)]
pub struct FloquetResult {
    pub freq_hz: f64,
    pub theta_inc_deg: f64,
    pub is_tm: bool,
    pub nx_total: usize,
    pub ny: usize,
    pub dx: f64,
    pub dy: f64,
    pub x_coords: Vec<f64>,
    pub y_coords: Vec<f64>,
    /// Total scalar field ($E_z$ for TE, $H_z$ for TM) on the `(nx_total + 1) x (ny + 1)` grid,
    /// including the periodic upper boundary $u(x, P_y) = u(x, 0) e^{-j k_y P_y}$.
    pub field: Vec<C64>,
    /// Specular reflection coefficient $R_0$ referenced to $x = 0$.
    pub r_0: C64,
    /// Specular transmission coefficient $T_0$ referenced to $x = L_x$.
    pub t_0: C64,
    /// Total power absorption $A = 1 - \sum_{m\,\text{prop}} (\eta_{R,m} + \eta_{T,m})$.
    pub absorption: f64,
    pub diffraction_orders: Vec<FloquetOrder>,
    /// Element-averaged volumetric RF dissipation $Q_{\text{rf}}$ [W/m³] (`nx_total * ny`).
    pub q_rf_w_m3: Vec<f64>,
    /// Incident power per unit depth along $z$ across one lattice pitch $P_y$ [W/m].
    pub p_inc_w_m: f64,
    /// Total dissipated power (volume + sheets + IBC wall) per unit depth along $z$ [W/m].
    pub total_loss_w_m: f64,
    /// Power balance residual $|\sum \eta_R + \sum \eta_T + P_{\text{loss}} / P_{\text{inc}} - 1|$.
    pub power_balance_err: f64,
}

/// Computes the exact discrete Q4 propagation constant $k_{x,m,h}$ for Floquet order $m$ on a
/// uniform periodic grid with spacings `(dx, dy)`.
fn floquet_discrete_kx(k0: f64, ky_m: f64, dx: f64, dy: f64) -> C64 {
    let cos_ky = (ky_m * dy).cos();
    let ky_h2 = 6.0 * (1.0 - cos_ky) / (dy * dy * (2.0 + cos_ky));
    let ax = k0 * k0 - ky_h2;
    let cos_bh = (1.0 - ax * dx * dx / 3.0) / (1.0 + ax * dx * dx / 6.0);
    if cos_bh.abs() <= 1.0 {
        C64::new(cos_bh.acos() / dx, 0.0)
    } else if cos_bh > 1.0 {
        C64::new(0.0, -cos_bh.acosh() / dx)
    } else {
        let k2 = k0 * k0 - ky_m * ky_m;
        if k2 >= 0.0 { C64::new(k2.sqrt(), 0.0) } else { C64::new(0.0, -(-k2).sqrt()) }
    }
}

/// Solves the 2D Bloch–Floquet periodic unit-cell scattering problem using Q4 bilinear FEM with
/// exact periodic column/row reduction, UPML termination, TBC thin sheets, and IBC backing walls.
pub fn solve_floquet_2d(cfg: &FloquetConfig, freq_hz: f64) -> Result<FloquetResult, String> {
    if !(freq_hz > 0.0 && freq_hz.is_finite()) {
        return Err("floquet_2d: frequency must be positive and finite".into());
    }
    if !(cfg.length_x > 0.0 && cfg.period_y > 0.0) {
        return Err("floquet_2d: length_x and period_y must be positive".into());
    }
    if cfg.nx_phys < 8 || cfg.ny < 2 || cfg.pml_cells < 2 {
        return Err("floquet_2d: need nx_phys >= 8, ny >= 2, and pml_cells >= 2".into());
    }
    if cfg.theta_inc_deg.abs() >= 89.0 {
        return Err("floquet_2d: |theta_inc_deg| must be < 89 degrees".into());
    }

    let dx = cfg.length_x / cfg.nx_phys as f64;
    let dy = cfg.period_y / cfg.ny as f64;
    let has_backing = cfg.backing.is_some();
    let nx = cfg.nx_phys + if has_backing { cfg.pml_cells } else { 2 * cfg.pml_cells };
    let ny = cfg.ny;
    let nnx = nx + 1;
    let d_pml = cfg.pml_cells as f64 * dx;

    let omega = 2.0 * PI * freq_hz;
    let k0 = omega / C0;
    let th = cfg.theta_inc_deg.to_radians();
    let cos_inc = th.cos();
    let ky0 = k0 * th.sin();
    let alpha = C64::new(0.0, -ky0 * cfg.period_y).exp();
    let beta_h = floquet_discrete_kx(k0, ky0, dx, dy);

    // Precompute effective complex properties of each inclusion at (freq_hz, temp_k)
    let inc_props: Vec<(C64, C64)> = cfg
        .inclusions
        .iter()
        .map(|inc| {
            let m = inc.material();
            (m.eps_r_eff(freq_hz, cfg.temp_k), m.mu_r_eff(freq_hz))
        })
        .collect();

    // Determine split node columns for TBC sheets
    let mut split_flag = vec![false; nnx];
    let mut resolved_sheets: Vec<(usize, &TbcSheetKind)> = Vec::with_capacity(cfg.tbc_sheets.len());
    for s in &cfg.tbc_sheets {
        let rel = (s.x_pos / dx).round().clamp(1.0, (cfg.nx_phys - 1) as f64) as usize;
        let ix_s = cfg.pml_cells + rel;
        match &s.kind {
            TbcSheetKind::Admittance { y_sheet } => {
                if cfg.is_tm && y_sheet.norm() > 1e-18 {
                    split_flag[ix_s] = true;
                }
            }
            TbcSheetKind::Transition(_) => {
                split_flag[ix_s] = true;
            }
        }
        resolved_sheets.push((ix_s, &s.kind));
    }

    let mut col_left = vec![0usize; nnx];
    let mut col_right = vec![0usize; nnx];
    let mut cur_col = 0usize;
    for ix in 0..nnx {
        col_left[ix] = cur_col;
        if split_flag[ix] {
            cur_col += 1;
        }
        col_right[ix] = cur_col;
        cur_col += 1;
    }
    let ndof = cur_col * ny;

    let p_ord = cfg.pml_order.max(1) as f64;
    // Physical-thickness polynomial UPML target (R0 = 1e-6) matched to oblique k_x = k0 * cos(theta).
    // Round-trip attenuation is exp(-2 * k_x * sigma_max * d_pml / (omega * eps0 * (p + 1))) = R0.
    let eta_wave = ETA0 * cos_inc.abs().max(0.25);
    let sigma_max = if d_pml > 0.0 {
        -(p_ord + 1.0) * (1.0e-6_f64).ln() / (2.0 * eta_wave * d_pml)
    } else {
        0.0
    };
    let sx_at = |xc: f64| -> C64 {
        if xc < 0.0 {
            upml_stretch(-xc / d_pml, sigma_max, p_ord, cfg.pml_kappa, omega)
        } else if !has_backing && xc > cfg.length_x {
            upml_stretch((xc - cfg.length_x) / d_pml, sigma_max, p_ord, cfg.pml_kappa, omega)
        } else {
            C64::new(1.0, 0.0)
        }
    };

    let q4 = Q4Ref::new(dx, dy);
    let gp = [-SQRT_3_INV, SQRT_3_INV];
    let cell_mat_at = |x: f64, y: f64| -> (C64, C64, Option<usize>) {
        let mut er = C64::new(1.0, 0.0);
        let mut mr = C64::new(1.0, 0.0);
        let mut hit = None;
        for (idx, inc) in cfg.inclusions.iter().enumerate() {
            if inc.contains(x, y, cfg.period_y) {
                er = inc_props[idx].0;
                mr = inc_props[idx].1;
                hit = Some(idx);
            }
        }
        (er, mr, hit)
    };

    // Parallel element assembly by column ix
    let elem_trips: Vec<Vec<(usize, usize, C64)>> = (0..nx)
        .into_par_iter()
        .map(|ix| {
            let xc = (ix as f64 - cfg.pml_cells as f64 + 0.5) * dx;
            let x0 = (ix as f64 - cfg.pml_cells as f64) * dx;
            let sx = sx_at(xc);
            let cl = col_right[ix];
            let cr = col_left[ix + 1];
            let mut local = Vec::with_capacity(ny * 16);
            for iy in 0..ny {
                let y0 = iy as f64 * dy;
                let (ax, ay, axy, mc) = if xc >= 0.0 && xc <= cfg.length_x {
                    // Use anisotropic subpixel smoothing when an inclusion intersects the cell
                    let any_near = cfg.inclusions.iter().any(|inc| match inc {
                        FloquetInclusion::Rect { x_min, x_max, y_min, y_max, .. } => {
                            x0 + dx >= *x_min && x0 <= *x_max && y0 + dy >= *y_min && y0 <= *y_max
                        }
                        FloquetInclusion::Circle { cx, cy, radius, .. } => {
                            let dcx = (xc - *cx).abs();
                            let dcy = periodic_dy(y0 + 0.5 * dy, *cy, cfg.period_y).abs();
                            dcx <= radius + 0.6 * dx && dcy <= radius + 0.6 * dy
                        }
                    });
                    if any_near {
                        const N_G: usize = 4;
                        let mut er_grid = [[C64::new(1.0, 0.0); N_G]; N_G];
                        let mut mr_grid = [[C64::new(1.0, 0.0); N_G]; N_G];
                        for gx_i in 0..N_G {
                            let fx = (gx_i as f64 + 0.5) / N_G as f64;
                            for gy_i in 0..N_G {
                                let fy = (gy_i as f64 + 0.5) / N_G as f64;
                                let (e, m, _) = cell_mat_at(x0 + fx * dx, y0 + fy * dy);
                                er_grid[gx_i][gy_i] = e;
                                mr_grid[gx_i][gy_i] = m;
                            }
                        }
                        if !cfg.is_tm {
                            let (inv_xx, inv_yy, inv_xy, _) = aniso_subcell_inv_tensor(&mr_grid);
                            let mut er_sum = C64::new(0.0, 0.0);
                            for row in &er_grid {
                                for &v in row {
                                    er_sum += v;
                                }
                            }
                            let eps_avg = er_sum / ((N_G * N_G) as f64);
                            (inv_yy / sx, inv_xx * sx, -inv_xy, -eps_avg * (k0 * k0) * sx)
                        } else {
                            let (inv_xx, inv_yy, inv_xy, _) = aniso_subcell_inv_tensor(&er_grid);
                            let mut mr_sum = C64::new(0.0, 0.0);
                            for row in &mr_grid {
                                for &v in row {
                                    mr_sum += v;
                                }
                            }
                            let mu_avg = mr_sum / ((N_G * N_G) as f64);
                            (inv_yy / sx, inv_xx * sx, -inv_xy, -mu_avg * (k0 * k0) * sx)
                        }
                    } else {
                        (C64::new(1.0, 0.0) / sx, sx, C64::new(0.0, 0.0), -C64::new(k0 * k0, 0.0) * sx)
                    }
                } else {
                    (C64::new(1.0, 0.0) / sx, sx, C64::new(0.0, 0.0), -C64::new(k0 * k0, 0.0) * sx)
                };

                let iy_n = (iy + 1) % ny;
                let ph = [
                    C64::new(1.0, 0.0),
                    C64::new(1.0, 0.0),
                    if iy == ny - 1 { alpha } else { C64::new(1.0, 0.0) },
                    if iy == ny - 1 { alpha } else { C64::new(1.0, 0.0) },
                ];
                let nodes = [cl * ny + iy, cr * ny + iy, cr * ny + iy_n, cl * ny + iy_n];
                for r in 0..4 {
                    let pr = ph[r].conj();
                    for c in 0..4 {
                        let val = pr
                            * ph[c]
                            * (ax * q4.kgx[r][c] + ay * q4.kgy[r][c] + axy * q4.kgxy[r][c] + mc * q4.km[r][c]);
                        local.push((nodes[r], nodes[c], val));
                    }
                }
            }
            local
        })
        .collect();

    let mut trips: Vec<(usize, usize, C64)> =
        Vec::with_capacity(elem_trips.iter().map(Vec::len).sum::<usize>() + ny * 32);
    for chunk in elem_trips {
        trips.extend(chunk);
    }

    let push_line = |trips: &mut Vec<(usize, usize, C64)>, ca: usize, cb: usize, coef: C64| {
        let w = coef * (dy / 6.0);
        for iy in 0..ny {
            let iy_n = (iy + 1) % ny;
            let p1 = if iy == ny - 1 { alpha } else { C64::new(1.0, 0.0) };
            let i0 = ca * ny + iy;
            let i1 = ca * ny + iy_n;
            let j0 = cb * ny + iy;
            let j1 = cb * ny + iy_n;
            trips.push((i0, j0, w * 2.0));
            trips.push((i0, j1, w * p1));
            trips.push((i1, j0, w * p1.conj()));
            trips.push((i1, j1, w * 2.0));
        }
    };

    // Assemble TBC sheets & short-circuit flags
    let mut extra_fixed: Vec<(usize, C64)> = Vec::new();
    for &(ix_s, kind) in &resolved_sheets {
        let cl = col_left[ix_s];
        let cr = col_right[ix_s];
        match kind {
            TbcSheetKind::Admittance { y_sheet } => {
                if !cfg.is_tm {
                    if y_sheet.norm() > 1e12 {
                        for iy in 0..ny {
                            extra_fixed.push((cl * ny + iy, C64::new(0.0, 0.0)));
                        }
                    } else if y_sheet.norm() > 1e-18 {
                        push_line(&mut trips, cl, cl, C64::new(0.0, k0 * ETA0) * *y_sheet);
                    }
                } else if y_sheet.norm() > 1e-18 && y_sheet.norm() <= 1e12 {
                    // Split-node TM shunt sheet: Z_s = 1 / Y_s
                    let zs = C64::new(1.0, 0.0) / *y_sheet;
                    let c = C64::new(0.0, k0 / ETA0) * zs;
                    push_line(&mut trips, cl, cl, c);
                    push_line(&mut trips, cr, cr, c);
                    push_line(&mut trips, cl, cr, -c);
                    push_line(&mut trips, cr, cl, -c);
                }
                // TM PEC limit (|Y| > 1e12) leaves split nodes uncoupled (two Neumann walls)
            }
            TbcSheetKind::Transition(ts) => {
                let (ys, yt) = ts.admittances(freq_hz, cfg.temp_k);
                let (cs, ct) = if !cfg.is_tm {
                    (C64::new(0.0, k0 * ETA0) * ys, C64::new(0.0, k0 * ETA0) * yt)
                } else {
                    let det = ys * ys - yt * yt;
                    if det.norm() < 1e-30 {
                        (C64::new(0.0, 0.0), C64::new(0.0, 0.0))
                    } else {
                        let zs = ys / det;
                        let zt = yt / det;
                        (C64::new(0.0, k0 / ETA0) * zs, C64::new(0.0, k0 / ETA0) * zt)
                    }
                };
                push_line(&mut trips, cl, cl, cs);
                push_line(&mut trips, cr, cr, cs);
                push_line(&mut trips, cl, cr, -ct);
                push_line(&mut trips, cr, cl, -ct);
            }
        }
    }

    // Backing IBC wall at x = L_x
    let backing_zs: Option<C64> = match &cfg.backing {
        None => None,
        Some(FloquetBacking::Pec) => Some(C64::new(0.0, 0.0)),
        Some(FloquetBacking::Impedance(z)) => Some(*z),
        Some(FloquetBacking::Material(m)) => Some(m.surface_impedance(freq_hz, cfg.temp_k)),
    };
    if let Some(zs) = backing_zs {
        if zs.norm() > 1e-12 {
            let coef = if !cfg.is_tm {
                C64::new(0.0, k0 * ETA0) / zs
            } else {
                C64::new(0.0, k0 / ETA0) * zs
            };
            push_line(&mut trips, col_left[nx], col_left[nx], coef);
        }
    }

    let mut mat = CsrMatrix::<C64>::from_triplets(ndof, ndof, &trips)?;

    // Discrete TF/SF plane-wave source at ix_p1 (in free space, strictly before inclusions/sheets)
    let ix_p1 = cfg.pml_cells + 3;
    if ix_p1 + 2 >= cfg.pml_cells + cfg.nx_phys {
        return Err("floquet_2d: nx_phys too small for TF/SF port separation".into());
    }
    let mut rhs = vec![C64::new(0.0, 0.0); ndof];
    for col_ix in (ix_p1 - 1)..=(ix_p1 + 1) {
        let x_col = (col_ix as f64 - cfg.pml_cells as f64) * dx;
        let ph_x = (C64::new(0.0, -1.0) * beta_h * x_col).exp();
        let cdof = col_left[col_ix];
        for col_iy in 0..ny {
            let j = cdof * ny + col_iy;
            let u_inc = ph_x * C64::new(0.0, -ky0 * col_iy as f64 * dy).exp();
            if col_ix >= ix_p1 {
                let ic = col_right[ix_p1 - 1];
                for i_iy in 0..ny {
                    rhs[ic * ny + i_iy] += mat.get(ic * ny + i_iy, j) * u_inc;
                }
            } else {
                for i_ix in ix_p1..=(ix_p1 + 1) {
                    let ic = col_left[i_ix];
                    for i_iy in 0..ny {
                        rhs[ic * ny + i_iy] -= mat.get(ic * ny + i_iy, j) * u_inc;
                    }
                }
            }
        }
    }

    // Dirichlet BCs on outer PML ends (and TE PEC backing)
    let mut fixed = extra_fixed;
    for iy in 0..ny {
        fixed.push((col_left[0] * ny + iy, C64::new(0.0, 0.0)));
    }
    match &backing_zs {
        None => {
            for iy in 0..ny {
                fixed.push((col_right[nx] * ny + iy, C64::new(0.0, 0.0)));
            }
        }
        Some(zs) if zs.norm() <= 1e-12 && !cfg.is_tm => {
            for iy in 0..ny {
                fixed.push((col_left[nx] * ny + iy, C64::new(0.0, 0.0)));
            }
        }
        _ => {}
    }
    mat.apply_dirichlet(&mut rhs, &fixed);
    let sol = mat.direct_solve(&rhs)?;

    // Two-slice Floquet harmonic projection for m in -max_order..=max_order
    let ix_m1 = ix_p1 - 2;
    let x_m1_a = (ix_m1 as f64 - 1.0 - cfg.pml_cells as f64) * dx;
    let ix_p2 = cfg.pml_cells + cfg.nx_phys - 2;
    let x_p2_a = (ix_p2 as f64 - 1.0 - cfg.pml_cells as f64) * dx;

    let project_slice = |ix: usize, ky_m: f64| -> C64 {
        let base = col_left[ix] * ny;
        let mut s = C64::new(0.0, 0.0);
        for iy in 0..ny {
            s += sol[base + iy] * C64::new(0.0, ky_m * iy as f64 * dy).exp();
        }
        s / (ny as f64)
    };

    let m_lim = cfg.max_order as i32;
    let mut orders = Vec::with_capacity((2 * cfg.max_order + 1) as usize);
    let mut r_0 = C64::new(0.0, 0.0);
    let mut t_0 = C64::new(0.0, 0.0);
    let mut sum_eff = 0.0;
    let kx0_cont = k0 * cos_inc;

    for m in -m_lim..=m_lim {
        let ky_m = ky0 + 2.0 * PI * (m as f64) / cfg.period_y;
        let kx_c_sq = k0 * k0 - ky_m * ky_m;
        let propagating = kx_c_sq > 0.0;
        let kx_m = if propagating {
            C64::new(kx_c_sq.sqrt(), 0.0)
        } else {
            C64::new(0.0, -(-kx_c_sq).sqrt())
        };
        let kxm_h = floquet_discrete_kx(k0, ky_m, dx, dy);
        let ep = (C64::new(0.0, 1.0) * kxm_h * dx).exp();
        let em = (C64::new(0.0, -1.0) * kxm_h * dx).exp();
        let denom = ep - em;
        let (r_m, t_m) = if denom.norm() > 1e-12 && propagating {
            let ca = project_slice(ix_m1 - 1, ky_m);
            let cb = project_slice(ix_m1, ky_m);
            let a_minus = (cb - ca * em) / denom;
            let rm = a_minus / (C64::new(0.0, 1.0) * kxm_h * x_m1_a).exp();
            let tm = if !has_backing {
                let ta = project_slice(ix_p2 - 1, ky_m);
                let tb = project_slice(ix_p2, ky_m);
                let a_plus = (ta * ep - tb) / denom;
                // Referenced to x = L_x
                a_plus * (C64::new(0.0, 1.0) * kxm_h * (x_p2_a - cfg.length_x)).exp()
            } else {
                C64::new(0.0, 0.0)
            };
            (rm, tm)
        } else {
            (C64::new(0.0, 0.0), C64::new(0.0, 0.0))
        };
        let (eff_r, eff_t) = if propagating {
            let ratio = kx_m.re / kx0_cont;
            (r_m.norm_sqr() * ratio, t_m.norm_sqr() * ratio)
        } else {
            (0.0, 0.0)
        };
        if m == 0 {
            r_0 = r_m;
            t_0 = t_m;
        }
        sum_eff += eff_r + eff_t;
        orders.push(FloquetOrder { order_m: m, ky: ky_m, kx: kx_m, r_m, t_m, eff_r, eff_t, propagating });
    }
    let absorption = 1.0 - sum_eff;

    // Volumetric RF loss Q_rf [W/m^3] on physical elements
    let mut q_rf_w_m3 = vec![0.0; nx * ny];
    let mut vol_loss = 0.0;
    for ix in 0..nx {
        let xc = (ix as f64 - cfg.pml_cells as f64 + 0.5) * dx;
        if xc < 0.0 || xc > cfg.length_x {
            continue;
        }
        let cl = col_right[ix];
        let cr = col_left[ix + 1];
        for iy in 0..ny {
            let y0 = iy as f64 * dy;
            let yc = y0 + 0.5 * dy;
            let Some(inc_idx) = cfg.inclusions.iter().rposition(|inc| inc.contains(xc, yc, cfg.period_y)) else {
                continue;
            };
            let mat_inc = cfg.inclusions[inc_idx].material();
            let er = inc_props[inc_idx].0;
            let iy_n = (iy + 1) % ny;
            let ph_top = if iy == ny - 1 { alpha } else { C64::new(1.0, 0.0) };
            let u = [
                sol[cl * ny + iy],
                sol[cr * ny + iy],
                sol[cr * ny + iy_n] * ph_top,
                sol[cl * ny + iy_n] * ph_top,
            ];
            let mut e_sq_avg = 0.0;
            for &xi in &gp {
                for &eta in &gp {
                    let (val, gx, gy) = q4_eval_grad(dx, dy, xi, eta, u);
                    let e_sq = if !cfg.is_tm {
                        val.norm_sqr()
                    } else {
                        let denom = C64::new(0.0, omega * EPS0) * er;
                        (gy / denom).norm_sqr() + (-gx / denom).norm_sqr()
                    };
                    e_sq_avg += 0.25 * e_sq;
                }
            }
            let q = mat_inc.volumetric_loss_w_m3(freq_hz, cfg.temp_k, e_sq_avg);
            q_rf_w_m3[ix * ny + iy] = q;
            vol_loss += q * dx * dy;
        }
    }

    // Surface losses on TBC sheets and IBC backing wall
    let mut surf_loss = 0.0;
    let line_norm2 = |ca: usize| -> f64 {
        let mut acc = 0.0;
        for iy in 0..ny {
            let iy_n = (iy + 1) % ny;
            let p1 = if iy == ny - 1 { alpha } else { C64::new(1.0, 0.0) };
            let u0 = sol[ca * ny + iy];
            let u1 = sol[ca * ny + iy_n] * p1;
            acc += (dy / 6.0) * (2.0 * u0.norm_sqr() + 2.0 * u1.norm_sqr() + 2.0 * (u0.conj() * u1).re);
        }
        acc
    };
    let line_pair_loss = |ca: usize, cb: usize, m_s: C64, m_t: C64| -> f64 {
        let mut acc = 0.0;
        for iy in 0..ny {
            let iy_n = (iy + 1) % ny;
            let p1 = if iy == ny - 1 { alpha } else { C64::new(1.0, 0.0) };
            for &(frac, w) in &[(0.5 * (1.0 - SQRT_3_INV), 0.5 * dy), (0.5 * (1.0 + SQRT_3_INV), 0.5 * dy)] {
                let u1 = sol[ca * ny + iy] * (1.0 - frac) + sol[ca * ny + iy_n] * p1 * frac;
                let u2 = sol[cb * ny + iy] * (1.0 - frac) + sol[cb * ny + iy_n] * p1 * frac;
                let j1 = m_s * u1 - m_t * u2;
                let j2 = m_s * u2 - m_t * u1;
                acc += 0.5 * w * ((u1.conj() * j1).re + (u2.conj() * j2).re);
            }
        }
        acc
    };

    for &(ix_s, kind) in &resolved_sheets {
        let cl = col_left[ix_s];
        let cr = col_right[ix_s];
        match kind {
            TbcSheetKind::Admittance { y_sheet } => {
                if y_sheet.norm() > 1e-18 && y_sheet.norm() <= 1e12 {
                    if !cfg.is_tm {
                        surf_loss += 0.5 * y_sheet.re.max(0.0) * line_norm2(cl);
                    } else {
                        let zs = C64::new(1.0, 0.0) / *y_sheet;
                        surf_loss += line_pair_loss(cl, cr, zs, zs);
                    }
                }
            }
            TbcSheetKind::Transition(ts) => {
                let (ys, yt) = ts.admittances(freq_hz, cfg.temp_k);
                if !cfg.is_tm {
                    surf_loss += line_pair_loss(cl, cr, ys, yt);
                } else {
                    let det = ys * ys - yt * yt;
                    if det.norm() > 1e-30 {
                        surf_loss += line_pair_loss(cl, cr, ys / det, yt / det);
                    }
                }
            }
        }
    }
    if let Some(zs) = backing_zs {
        if zs.norm() > 1e-12 {
            let re_factor = if !cfg.is_tm { (C64::new(1.0, 0.0) / zs).re } else { zs.re };
            surf_loss += 0.5 * re_factor.max(0.0) * line_norm2(col_left[nx]);
        }
    }

    let p_inc_w_m = if !cfg.is_tm {
        0.5 * (1.0 / ETA0) * cos_inc * cfg.period_y
    } else {
        0.5 * ETA0 * cos_inc * cfg.period_y
    };
    let total_loss_w_m = vol_loss + surf_loss;
    let power_balance_err = (sum_eff + total_loss_w_m / p_inc_w_m.max(1e-300) - 1.0).abs();

    // Unpack display field onto (nx+1) x (ny+1) including periodic wrap row
    let nny = ny + 1;
    let mut field = vec![C64::new(0.0, 0.0); nnx * nny];
    for ix in 0..nnx {
        let base = col_right[ix] * ny;
        for iy in 0..ny {
            field[ix * nny + iy] = sol[base + iy];
        }
        field[ix * nny + ny] = sol[base] * alpha;
    }

    let x_coords = (0..nnx).map(|ix| (ix as f64 - cfg.pml_cells as f64) * dx).collect();
    let y_coords = (0..nny).map(|iy| iy as f64 * dy).collect();

    Ok(FloquetResult {
        freq_hz,
        theta_inc_deg: cfg.theta_inc_deg,
        is_tm: cfg.is_tm,
        nx_total: nx,
        ny,
        dx,
        dy,
        x_coords,
        y_coords,
        field,
        r_0,
        t_0,
        absorption,
        diffraction_orders: orders,
        q_rf_w_m3,
        p_inc_w_m,
        total_loss_w_m,
        power_balance_err,
    })
}

// =================================================================================================
// 2. 2D Scattered-Field Plane-Wave Scattering FEM + 2D Stratton–Chu Far-Field
// =================================================================================================

/// Scatterer geometry and boundary model inside the 2D scattered-field box.
#[derive(Clone, Debug)]
pub enum Scatterer2d {
    /// Circular cylinder of radius `radius` centered at `(cx, cy)`.
    Circle { cx: f64, cy: f64, radius: f64, kind: ScattererMaterial },
    /// Axis-aligned rectangle $[x_{\min}, x_{\max}] \times [y_{\min}, y_{\max}]$.
    Rect { x_min: f64, x_max: f64, y_min: f64, y_max: f64, kind: ScattererMaterial },
}

/// Constitutive or surface boundary model for a [`Scatterer2d`].
#[derive(Clone, Debug)]
pub enum ScattererMaterial {
    /// Perfect Electric Conductor (Dirichlet $E_s = -E_{\text{inc}}$ for TE; Neumann for TM).
    Pec,
    /// Leontovich Impedance Boundary Condition with surface impedance $Z_s$ [$\Omega$].
    Ibc { z_s: C64 },
    /// Penetrable dielectric, magnetic, or lossy material (possibly inhomogeneous if stacked).
    Volume(RfMaterial),
}

impl Scatterer2d {
    fn contains(&self, x: f64, y: f64) -> bool {
        match self {
            Self::Circle { cx, cy, radius, .. } => (x - *cx).powi(2) + (y - *cy).powi(2) <= radius * radius,
            Self::Rect { x_min, x_max, y_min, y_max, .. } => x >= *x_min && x <= *x_max && y >= *y_min && y <= *y_max,
        }
    }

    fn contains_strict(&self, x: f64, y: f64) -> bool {
        match self {
            Self::Circle { cx, cy, radius, .. } => (x - *cx).powi(2) + (y - *cy).powi(2) < radius * radius,
            Self::Rect { x_min, x_max, y_min, y_max, .. } => x > *x_min && x < *x_max && y > *y_min && y < *y_max,
        }
    }

    /// Exit parameter $t \in [0, 1]$ where the segment from interior point `(px, py)` to
    /// exterior point `(qx, qy)` intersects the scatterer boundary.
    fn ray_exit_fraction(&self, px: f64, py: f64, qx: f64, qy: f64) -> Option<f64> {
        let ddx = qx - px;
        let ddy = qy - py;
        match self {
            Self::Circle { cx, cy, radius, .. } => {
                let ox = px - *cx;
                let oy = py - *cy;
                let a = ddx * ddx + ddy * ddy;
                if a <= 0.0 {
                    return None;
                }
                let b = 2.0 * (ox * ddx + oy * ddy);
                let c = ox * ox + oy * oy - radius * radius;
                let disc = (b * b - 4.0 * a * c).max(0.0);
                let t = (-b + disc.sqrt()) / (2.0 * a);
                if (0.0..=1.0).contains(&t) { Some(t) } else { None }
            }
            Self::Rect { x_min, x_max, y_min, y_max, .. } => {
                let mut t_exit = 1.0_f64;
                if ddx > 0.0 {
                    t_exit = t_exit.min((*x_max - px) / ddx);
                } else if ddx < 0.0 {
                    t_exit = t_exit.min((*x_min - px) / ddx);
                }
                if ddy > 0.0 {
                    t_exit = t_exit.min((*y_max - py) / ddy);
                } else if ddy < 0.0 {
                    t_exit = t_exit.min((*y_min - py) / ddy);
                }
                if (0.0..=1.0).contains(&t_exit) { Some(t_exit) } else { None }
            }
        }
    }

    fn bbox_intersects(&self, x0: f64, y0: f64, dx: f64, dy: f64) -> bool {
        match self {
            Self::Circle { cx, cy, radius, .. } => {
                let nx = (*cx).clamp(x0, x0 + dx);
                let ny = (*cy).clamp(y0, y0 + dy);
                (nx - *cx).powi(2) + (ny - *cy).powi(2) <= radius * radius
            }
            Self::Rect { x_min, x_max, y_min, y_max, .. } => {
                x0 + dx >= *x_min && x0 <= *x_max && y0 + dy >= *y_min && y0 <= *y_max
            }
        }
    }

    fn kind(&self) -> &ScattererMaterial {
        match self {
            Self::Circle { kind, .. } | Self::Rect { kind, .. } => kind,
        }
    }
}

/// Configuration for the 2D scattered-field Q4 FEM + Stratton–Chu far-field solver.
#[derive(Clone, Debug)]
pub struct Scattered2dConfig {
    /// Physical domain width along $x$ (centered at `x = 0`, spanning $[-L_x/2, L_x/2]$) [m].
    pub lx: f64,
    /// Physical domain height along $y$ (centered at `y = 0`, spanning $[-L_y/2, L_y/2]$) [m].
    pub ly: f64,
    /// Elements along $x$ in the physical box.
    pub nx_phys: usize,
    /// Elements along $y$ in the physical box.
    pub ny_phys: usize,
    /// UPML layers on all four outer sides.
    pub pml_cells: usize,
    pub pml_order: u32,
    pub pml_kappa: f64,
    /// Incident plane-wave propagation angle $\phi_{\text{inc}}$ [deg] ($0$ = traveling toward $+x$).
    pub phi_inc_deg: f64,
    /// `false` = TE ($E_z$), `true` = TM ($H_z$).
    pub is_tm: bool,
    /// Number of evenly spaced far-field observation angles $\phi \in [0, 2\pi)$.
    pub n_far_angles: usize,
    /// Inset of the rectangular Stratton–Chu Huygens contour inside the physical box [cells].
    pub nff_inset_cells: usize,
    /// Operating temperature [K].
    pub temp_k: f64,
    /// One or more scatterers (later entries override earlier ones where overlapping).
    pub scatterers: Vec<Scatterer2d>,
}

impl Default for Scattered2dConfig {
    fn default() -> Self {
        Self {
            lx: 0.4,
            ly: 0.4,
            nx_phys: 48,
            ny_phys: 48,
            pml_cells: 8,
            pml_order: 3,
            pml_kappa: 1.0,
            phi_inc_deg: 0.0,
            is_tm: false,
            n_far_angles: 72,
            nff_inset_cells: 3,
            temp_k: 293.15,
            scatterers: Vec::new(),
        }
    }
}

/// Output of [`solve_scattered_2d`].
#[derive(Clone, Debug)]
pub struct Scattered2dResult {
    pub freq_hz: f64,
    pub is_tm: bool,
    pub nx_total: usize,
    pub ny_total: usize,
    pub dx: f64,
    pub dy: f64,
    pub x_coords: Vec<f64>,
    pub y_coords: Vec<f64>,
    /// Scattered field $u_s$ on `(nx_total + 1) x (ny_total + 1)`.
    pub u_scattered: Vec<C64>,
    /// Total field $u_{\text{tot}} = u_{\text{inc}} + u_s$ (physical box; zeroed inside PEC).
    pub u_total: Vec<C64>,
    /// Observation angles $\phi$ [rad] over $[0, 2\pi)$.
    pub phi_rad: Vec<f64>,
    /// Complex far-field scattering pattern $F(\phi)$ such that $u_s \sim F(\phi) e^{-j k_0 \rho}/\sqrt{\rho}$.
    pub far_field: Vec<C64>,
    /// Bistatic 2D echo width $\sigma_{2\text{D}}(\phi) = 2\pi |F(\phi)|^2$ [m].
    pub sigma_2d_m: Vec<f64>,
    /// Monostatic backscatter echo width $\sigma_{2\text{D}}(\phi_{\text{inc}} + \pi)$ [m].
    pub monostatic_sigma_2d_m: f64,
    /// Volumetric RF loss density $Q_{\text{rf}}$ [W/m³] on elements (`nx_total * ny_total`).
    pub q_rf_w_m3: Vec<f64>,
    /// Total absorbed power per unit depth along $z$ [W/m].
    pub absorbed_power_w_m: f64,
}

/// Solves 2D plane-wave scattering in the scattered-field formulation with 4-sided UPML and
/// computes the 2D Stratton–Chu bistatic and monostatic echo width $\sigma_{2\text{D}}(\phi)$ [m].
pub fn solve_scattered_2d(cfg: &Scattered2dConfig, freq_hz: f64) -> Result<Scattered2dResult, String> {
    if !(freq_hz > 0.0 && freq_hz.is_finite()) {
        return Err("scattered_2d: frequency must be positive and finite".into());
    }
    if !(cfg.lx > 0.0 && cfg.ly > 0.0) || cfg.nx_phys < 8 || cfg.ny_phys < 8 || cfg.pml_cells < 2 {
        return Err("scattered_2d: invalid domain size or mesh resolution".into());
    }
    let inset = cfg.nff_inset_cells.clamp(2, (cfg.nx_phys.min(cfg.ny_phys) / 2).saturating_sub(1));
    let dx = cfg.lx / cfg.nx_phys as f64;
    let dy = cfg.ly / cfg.ny_phys as f64;
    let nx = cfg.nx_phys + 2 * cfg.pml_cells;
    let ny = cfg.ny_phys + 2 * cfg.pml_cells;
    let nnx = nx + 1;
    let nny = ny + 1;
    let ndof = nnx * nny;
    let d_pml_x = cfg.pml_cells as f64 * dx;
    let d_pml_y = cfg.pml_cells as f64 * dy;

    let omega = 2.0 * PI * freq_hz;
    let k0 = omega / C0;
    let phi_inc = cfg.phi_inc_deg.to_radians();
    let (s_inc, c_inc) = phi_inc.sin_cos();
    let u_inc_at = |x: f64, y: f64| -> C64 { C64::new(0.0, -k0 * (x * c_inc + y * s_inc)).exp() };
    let grad_inc_at = |x: f64, y: f64| -> (C64, C64) {
        let u = u_inc_at(x, y);
        let j = C64::new(0.0, -k0);
        (j * c_inc * u, j * s_inc * u)
    };

    let p_ord = cfg.pml_order.max(1) as f64;
    // Physical-thickness polynomial UPML target (R0 = 1e-6) for open-region scattered field.
    let sig_max_x = if d_pml_x > 0.0 {
        -(p_ord + 1.0) * (1.0e-6_f64).ln() / (2.0 * ETA0 * d_pml_x)
    } else {
        0.0
    };
    let sig_max_y = if d_pml_y > 0.0 {
        -(p_ord + 1.0) * (1.0e-6_f64).ln() / (2.0 * ETA0 * d_pml_y)
    } else {
        0.0
    };
    let sx_at = |xc: f64| -> C64 {
        if xc < -0.5 * cfg.lx {
            upml_stretch((-0.5 * cfg.lx - xc) / d_pml_x, sig_max_x, p_ord, cfg.pml_kappa, omega)
        } else if xc > 0.5 * cfg.lx {
            upml_stretch((xc - 0.5 * cfg.lx) / d_pml_x, sig_max_x, p_ord, cfg.pml_kappa, omega)
        } else {
            C64::new(1.0, 0.0)
        }
    };
    let sy_at = |yc: f64| -> C64 {
        if yc < -0.5 * cfg.ly {
            upml_stretch((-0.5 * cfg.ly - yc) / d_pml_y, sig_max_y, p_ord, cfg.pml_kappa, omega)
        } else if yc > 0.5 * cfg.ly {
            upml_stretch((yc - 0.5 * cfg.ly) / d_pml_y, sig_max_y, p_ord, cfg.pml_kappa, omega)
        } else {
            C64::new(1.0, 0.0)
        }
    };

    let x_node = |ix: usize| -0.5 * cfg.lx + (ix as f64 - cfg.pml_cells as f64) * dx;
    let y_node = |iy: usize| -0.5 * cfg.ly + (iy as f64 - cfg.pml_cells as f64) * dy;

    let vol_props: Vec<Option<(C64, C64)>> = cfg
        .scatterers
        .iter()
        .map(|s| match s.kind() {
            ScattererMaterial::Volume(m) => Some((m.eps_r_eff(freq_hz, cfg.temp_k), m.mu_r_eff(freq_hz))),
            _ => None,
        })
        .collect();

    // Classify impenetrable (PEC / IBC) cells. For TE PEC, only cells with all four corners
    // strictly inside the scatterer are excluded; boundary-crossing cells remain active and are
    // closed by linear ghost-node Dirichlet constraints on the exact scatterer contour so no
    // exterior corner receives a spurious Neumann condition.
    let mut is_opaque = vec![false; nx * ny];
    let mut opaque_zs: Vec<Option<C64>> = vec![None; nx * ny];
    for ix in 0..nx {
        let x0 = x_node(ix);
        let xc = x0 + 0.5 * dx;
        for iy in 0..ny {
            let y0 = y_node(iy);
            let yc = y0 + 0.5 * dy;
            let corners = [(x0, y0), (x0 + dx, y0), (x0 + dx, y0 + dy), (x0, y0 + dy)];
            for s in &cfg.scatterers {
                match s.kind() {
                    ScattererMaterial::Pec => {
                        let inside = if !cfg.is_tm {
                            corners.iter().all(|&(cx, cy)| s.contains_strict(cx, cy))
                        } else {
                            s.contains(xc, yc)
                        };
                        if inside {
                            is_opaque[ix * ny + iy] = true;
                            opaque_zs[ix * ny + iy] = Some(C64::new(0.0, 0.0));
                        }
                    }
                    ScattererMaterial::Ibc { z_s } => {
                        if s.contains(xc, yc) {
                            is_opaque[ix * ny + iy] = true;
                            opaque_zs[ix * ny + iy] = Some(*z_s);
                        }
                    }
                    ScattererMaterial::Volume(_) => {
                        if s.contains(xc, yc) {
                            is_opaque[ix * ny + iy] = false;
                            opaque_zs[ix * ny + iy] = None;
                        }
                    }
                }
            }
        }
    }

    let q4 = Q4Ref::new(dx, dy);
    let gp = [-SQRT_3_INV, SQRT_3_INV];
    let mut rhs = vec![C64::new(0.0, 0.0); ndof];

    // Assemble matrix and scattered-field volumetric RHS
    let elem_data: Vec<(Vec<(usize, usize, C64)>, Vec<(usize, C64)>)> = (0..nx)
        .into_par_iter()
        .map(|ix| {
            let x0 = x_node(ix);
            let xc = x0 + 0.5 * dx;
            let sx = sx_at(xc);
            let mut lt = Vec::with_capacity(ny * 16);
            let mut lr = Vec::new();
            for iy in 0..ny {
                let y0 = y_node(iy);
                let yc = y0 + 0.5 * dy;
                let sy = sy_at(yc);
                let nodes = [ix * nny + iy, (ix + 1) * nny + iy, (ix + 1) * nny + iy + 1, ix * nny + iy + 1];

                if is_opaque[ix * ny + iy] {
                    // Decouple interior opaque cells (exterior BCs enforce PEC/IBC on interface edges)
                    continue;
                }

                let intersects_vol = cfg.scatterers.iter().enumerate().any(|(idx, s)| {
                    vol_props[idx].is_some() && s.bbox_intersects(x0, y0, dx, dy)
                });
                let (a_val, b_val) = if intersects_vol {
                    let n_sub = 4usize;
                    let mut a_sum = C64::new(0.0, 0.0);
                    let mut b_sum = C64::new(0.0, 0.0);
                    for i_s in 0..n_sub {
                        let px = x0 + ((i_s as f64 + 0.5) / n_sub as f64) * dx;
                        for j_s in 0..n_sub {
                            let py = y0 + ((j_s as f64 + 0.5) / n_sub as f64) * dy;
                            let mut er = C64::new(1.0, 0.0);
                            let mut mr = C64::new(1.0, 0.0);
                            for (idx, s) in cfg.scatterers.iter().enumerate() {
                                if let Some((e, m)) = vol_props[idx] {
                                    if s.contains(px, py) {
                                        er = e;
                                        mr = m;
                                    }
                                }
                            }
                            if !cfg.is_tm {
                                a_sum += C64::new(1.0, 0.0) / mr;
                                b_sum += er;
                            } else {
                                a_sum += C64::new(1.0, 0.0) / er;
                                b_sum += mr;
                            }
                        }
                    }
                    let inv = 1.0 / ((n_sub * n_sub) as f64);
                    (a_sum * inv, b_sum * inv)
                } else {
                    (C64::new(1.0, 0.0), C64::new(1.0, 0.0))
                };

                let ax = a_val * (sy / sx);
                let ay = a_val * (sx / sy);
                let mc = -b_val * (k0 * k0) * sx * sy;
                for r in 0..4 {
                    for c in 0..4 {
                        lt.push((nodes[r], nodes[c], ax * q4.kgx[r][c] + ay * q4.kgy[r][c] + mc * q4.km[r][c]));
                    }
                }

                // Scattered-field RHS: only nonzero where (a, b) != (1, 1)
                let da = a_val - C64::new(1.0, 0.0);
                let db = b_val - C64::new(1.0, 0.0);
                if da.norm() > 1e-14 || db.norm() > 1e-14 {
                    for &xi in &gp {
                        let px = x0 + 0.5 * (1.0 + xi) * dx;
                        for &eta in &gp {
                            let py = y0 + 0.5 * (1.0 + eta) * dy;
                            let ui = u_inc_at(px, py);
                            let (gx_i, gy_i) = grad_inc_at(px, py);
                            let n_sh = [
                                0.25 * (1.0 - xi) * (1.0 - eta),
                                0.25 * (1.0 + xi) * (1.0 - eta),
                                0.25 * (1.0 + xi) * (1.0 + eta),
                                0.25 * (1.0 - xi) * (1.0 + eta),
                            ];
                            let dnx = [
                                -0.5 * (1.0 - eta) / dx,
                                0.5 * (1.0 - eta) / dx,
                                0.5 * (1.0 + eta) / dx,
                                -0.5 * (1.0 + eta) / dx,
                            ];
                            let dny = [
                                -0.5 * (1.0 - xi) / dy,
                                -0.5 * (1.0 + xi) / dy,
                                0.5 * (1.0 + xi) / dy,
                                0.5 * (1.0 - xi) / dy,
                            ];
                            for r in 0..4 {
                                let contrib =
                                    (-da * (gx_i * dnx[r] + gy_i * dny[r]) + db * (k0 * k0) * ui * n_sh[r]) * q4.det_j;
                                lr.push((nodes[r], contrib));
                            }
                        }
                    }
                }
            }
            (lt, lr)
        })
        .collect();

    let mut trips: Vec<(usize, usize, C64)> =
        Vec::with_capacity(elem_data.iter().map(|d| d.0.len()).sum::<usize>() + ndof);
    for (lt, lr) in elem_data {
        trips.extend(lt);
        for (idx, val) in lr {
            rhs[idx] += val;
        }
    }

    // Interface BCs on edges shared between air and opaque (TM PEC or TE/TM IBC) cells
    let mut ibc_edges: Vec<(usize, usize, f64, f64, f64, C64)> = Vec::new();
    let add_edge_bc = |trips: &mut Vec<(usize, usize, C64)>,
                       rhs: &mut [C64],
                       n0: usize,
                       n1: usize,
                       x0: f64,
                       y0: f64,
                       x1: f64,
                       y1: f64,
                       nx_in: f64,
                       ny_in: f64,
                       zs: C64| {
        let len = (x1 - x0).hypot(y1 - y0);
        let is_pec_wall = zs.norm() <= 1e-12;
        if is_pec_wall && !cfg.is_tm {
            // TE PEC enforced strongly via Dirichlet below
            return;
        }
        let gamma_bc = if is_pec_wall {
            // TM PEC: homogeneous Neumann on total H_z -> zero LHS robin term
            C64::new(0.0, 0.0)
        } else if !cfg.is_tm {
            C64::new(0.0, k0 * ETA0) / zs
        } else {
            C64::new(0.0, k0 / ETA0) * zs
        };
        if gamma_bc.norm() > 0.0 {
            let w = gamma_bc * (len / 6.0);
            trips.push((n0, n0, w * 2.0));
            trips.push((n0, n1, w));
            trips.push((n1, n0, w));
            trips.push((n1, n1, w * 2.0));
        }
        for &g in &gp {
            let t = 0.5 * (1.0 + g);
            let px = x0 + t * (x1 - x0);
            let py = y0 + t * (y1 - y0);
            let ui = u_inc_at(px, py);
            let (gx_i, gy_i) = grad_inc_at(px, py);
            let dnu = gx_i * nx_in + gy_i * ny_in;
            let f_val = -(dnu + gamma_bc * ui) * (0.5 * len);
            rhs[n0] += f_val * (1.0 - t);
            rhs[n1] += f_val * t;
        }
    };

    for ix in 0..nx {
        for iy in 0..ny {
            if is_opaque[ix * ny + iy] {
                continue;
            }
            let x_l = x_node(ix);
            let y_b = y_node(iy);
            let neighbors = [
                (ix.wrapping_add(1), iy, (ix + 1) * nny + iy, (ix + 1) * nny + iy + 1, x_l + dx, y_b, x_l + dx, y_b + dy, 1.0, 0.0),
                (ix.wrapping_sub(1), iy, ix * nny + iy, ix * nny + iy + 1, x_l, y_b, x_l, y_b + dy, -1.0, 0.0),
                (ix, iy.wrapping_add(1), ix * nny + iy + 1, (ix + 1) * nny + iy + 1, x_l, y_b + dy, x_l + dx, y_b + dy, 0.0, 1.0),
                (ix, iy.wrapping_sub(1), ix * nny + iy, (ix + 1) * nny + iy, x_l, y_b, x_l + dx, y_b, 0.0, -1.0),
            ];
            for (nix, niy, n0, n1, px0, py0, px1, py1, nx_in, ny_in) in neighbors {
                if nix < nx && niy < ny && is_opaque[nix * ny + niy] {
                    if let Some(zs) = opaque_zs[nix * ny + niy] {
                        add_edge_bc(&mut trips, &mut rhs, n0, n1, px0, py0, px1, py1, nx_in, ny_in, zs);
                        if zs.norm() > 1e-12 {
                            ibc_edges.push((n0, n1, px0, py0, px1 - px0, zs));
                        }
                    }
                }
            }
        }
    }

    // Track nodes touched by active (non-opaque) cells
    let mut node_active = vec![false; ndof];
    for ix in 0..nx {
        for iy in 0..ny {
            if !is_opaque[ix * ny + iy] {
                node_active[ix * nny + iy] = true;
                node_active[(ix + 1) * nny + iy] = true;
                node_active[(ix + 1) * nny + iy + 1] = true;
                node_active[ix * nny + iy + 1] = true;
            }
        }
    }
    let mut fixed = Vec::new();
    let mut is_outer = vec![false; ndof];
    // Outer UPML boundary u_s = 0
    for iy in 0..nny {
        is_outer[iy] = true;
        is_outer[nx * nny + iy] = true;
        fixed.push((iy, C64::new(0.0, 0.0)));
        fixed.push((nx * nny + iy, C64::new(0.0, 0.0)));
    }
    for ix in 1..nx {
        is_outer[ix * nny] = true;
        is_outer[ix * nny + ny] = true;
        fixed.push((ix * nny, C64::new(0.0, 0.0)));
        fixed.push((ix * nny + ny, C64::new(0.0, 0.0)));
    }
    let pec_scatterer_at = |x: f64, y: f64| -> Option<&Scatterer2d> {
        let mut hit = None;
        for s in &cfg.scatterers {
            if s.contains(x, y) {
                hit = match s.kind() {
                    ScattererMaterial::Pec => Some(s),
                    _ => None,
                };
            }
        }
        hit
    };
    // Opaque interior nodes & TE PEC immersed-boundary linear Dirichlet constraints
    let mut ghost_row: Vec<Option<(usize, f64, C64)>> = vec![None; ndof];
    for ix in 0..nnx {
        let px = x_node(ix);
        for iy in 0..nny {
            let idx = ix * nny + iy;
            let py = y_node(iy);
            if !node_active[idx] {
                trips.push((idx, idx, C64::new(1.0, 0.0)));
                fixed.push((idx, C64::new(0.0, 0.0)));
                continue;
            }
            if !cfg.is_tm && !is_outer[idx] {
                if let Some(s) = pec_scatterer_at(px, py) {
                    // Find closest boundary crossing to an exterior active neighbor.
                    let mut best: Option<(usize, f64, f64, f64)> = None;
                    for dirs in [
                        &[(1isize, 0isize), (-1, 0), (0, 1), (0, -1)][..],
                        &[(1, 1), (1, -1), (-1, 1), (-1, -1)][..],
                    ] {
                        for &(di, dj) in dirs {
                            let nix = ix as isize + di;
                            let niy = iy as isize + dj;
                            if nix < 0 || nix >= nnx as isize || niy < 0 || niy >= nny as isize {
                                continue;
                            }
                            let nidx = nix as usize * nny + niy as usize;
                            let qx = x_node(nix as usize);
                            let qy = y_node(niy as usize);
                            if !node_active[nidx] || pec_scatterer_at(qx, qy).is_some() {
                                continue;
                            }
                            if let Some(t) = s.ray_exit_fraction(px, py, qx, qy) {
                                if best.is_none_or(|b| t < b.1) {
                                    best = Some((nidx, t, px + t * (qx - px), py + t * (qy - py)));
                                }
                            }
                        }
                        if best.is_some() {
                            break;
                        }
                    }
                    match best {
                        Some((nidx, t, wx, wy)) if t > 1e-6 => {
                            ghost_row[idx] = Some((nidx, t, -u_inc_at(wx, wy)));
                        }
                        Some((_, _, wx, wy)) => {
                            fixed.push((idx, -u_inc_at(wx, wy)));
                        }
                        None => {
                            fixed.push((idx, -u_inc_at(px, py)));
                        }
                    }
                }
            }
        }
    }
    if ghost_row.iter().any(Option::is_some) {
        trips.retain(|&(r, _, _)| ghost_row[r].is_none());
        for (r, entry) in ghost_row.iter().enumerate() {
            if let Some((nidx, t, gval)) = *entry {
                trips.push((r, r, C64::new(1.0 - t, 0.0)));
                trips.push((r, nidx, C64::new(t, 0.0)));
                rhs[r] = gval;
            }
        }
    }

    let mut mat = CsrMatrix::<C64>::from_triplets(ndof, ndof, &trips)?;
    mat.apply_dirichlet(&mut rhs, &fixed);
    let u_s = mat.direct_solve(&rhs)?;

    // Build total field
    let mut u_total = vec![C64::new(0.0, 0.0); ndof];
    for ix in 0..nnx {
        let px = x_node(ix);
        for iy in 0..nny {
            let idx = ix * nny + iy;
            let py = y_node(iy);
            let is_pec_pt = cfg.scatterers.iter().any(|s| {
                matches!(s.kind(), ScattererMaterial::Pec) && s.contains(px, py)
            });
            u_total[idx] = if is_pec_pt && !cfg.is_tm {
                C64::new(0.0, 0.0)
            } else if !node_active[idx] {
                C64::new(0.0, 0.0)
            } else {
                u_s[idx] + u_inc_at(px, py)
            };
        }
    }

    // 2D Stratton–Chu (Huygens equivalence) near-to-far-field contour inside physical box
    let ix0 = cfg.pml_cells + inset;
    let ix1 = cfg.pml_cells + cfg.nx_phys - inset;
    let iy0 = cfg.pml_cells + inset;
    let iy1 = cfg.pml_cells + cfg.ny_phys - inset;
    let mut segs: Vec<(f64, f64, f64, f64, f64, C64, C64)> = Vec::new();
    let push_seg = |segs: &mut Vec<(f64, f64, f64, f64, f64, C64, C64)>,
                    i0: usize,
                    j0: usize,
                    i1: usize,
                    j1: usize,
                    nx_o: f64,
                    ny_o: f64,
                    dl: f64| {
        let xm = 0.5 * (x_node(i0) + x_node(i1));
        let ym = 0.5 * (y_node(j0) + y_node(j1));
        let u = 0.5 * (u_s[i0 * nny + j0] + u_s[i1 * nny + j1]);
        let ni = nx_o.round() as isize;
        let nj = ny_o.round() as isize;
        let ip = (i0 as isize + ni) as usize;
        let jp = (j0 as isize + nj) as usize;
        let ip1 = (i1 as isize + ni) as usize;
        let jp1 = (j1 as isize + nj) as usize;
        let im = (i0 as isize - ni) as usize;
        let jm = (j0 as isize - nj) as usize;
        let im1 = (i1 as isize - ni) as usize;
        let jm1 = (j1 as isize - nj) as usize;
        let u_p = 0.5 * (u_s[ip * nny + jp] + u_s[ip1 * nny + jp1]);
        let u_m = 0.5 * (u_s[im * nny + jm] + u_s[im1 * nny + jm1]);
        let dn = (u_p - u_m) / (2.0 * if ni != 0 { dx } else { dy });
        segs.push((xm, ym, nx_o, ny_o, dl, u, dn));
    };
    for iy in iy0..iy1 {
        push_seg(&mut segs, ix1, iy, ix1, iy + 1, 1.0, 0.0, dy);
        push_seg(&mut segs, ix0, iy, ix0, iy + 1, -1.0, 0.0, dy);
    }
    for ix in ix0..ix1 {
        push_seg(&mut segs, ix, iy1, ix + 1, iy1, 0.0, 1.0, dx);
        push_seg(&mut segs, ix, iy0, ix + 1, iy0, 0.0, -1.0, dx);
    }

    let n_ang = cfg.n_far_angles.max(4);
    let pre = C64::new(0.0, -0.25 * PI).exp() / (8.0 * PI * k0).sqrt();
    let phi_rad: Vec<f64> = (0..n_ang).map(|k| 2.0 * PI * (k as f64) / (n_ang as f64)).collect();
    let (far_field, sigma_2d_m): (Vec<C64>, Vec<f64>) = phi_rad
        .par_iter()
        .map(|&phi| {
            let (sp, cp) = phi.sin_cos();
            let mut acc = C64::new(0.0, 0.0);
            for &(xm, ym, nxo, nyo, dl, u, dn) in &segs {
                let nr = nxo * cp + nyo * sp;
                let phase = C64::new(0.0, k0 * (xm * cp + ym * sp)).exp();
                acc += (C64::new(0.0, k0 * nr) * u - dn) * phase * dl;
            }
            let f_val = pre * acc;
            let sig = 2.0 * PI * f_val.norm_sqr();
            (f_val, sig)
        })
        .unzip();

    // Monostatic echo width at phi_back = phi_inc + pi
    let phi_back = phi_inc + PI;
    let monostatic_sigma_2d_m = {
        let (sp, cp) = phi_back.sin_cos();
        let mut acc = C64::new(0.0, 0.0);
        for &(xm, ym, nxo, nyo, dl, u, dn) in &segs {
            let nr = nxo * cp + nyo * sp;
            let phase = C64::new(0.0, k0 * (xm * cp + ym * sp)).exp();
            acc += (C64::new(0.0, k0 * nr) * u - dn) * phase * dl;
        }
        acc.norm_sqr() / (4.0 * k0)
    };

    // Volumetric RF loss Q_rf [W/m^3] inside penetrable lossy scatterers
    let mut q_rf_w_m3 = vec![0.0; nx * ny];
    let mut absorbed_power_w_m = 0.0;
    for ix in 0..nx {
        let xc = x_node(ix) + 0.5 * dx;
        for iy in 0..ny {
            let yc = y_node(iy) + 0.5 * dy;
            if is_opaque[ix * ny + iy] {
                continue;
            }
            let Some(s_idx) = cfg.scatterers.iter().rposition(|s| {
                matches!(s.kind(), ScattererMaterial::Volume(_)) && s.contains(xc, yc)
            }) else {
                continue;
            };
            let ScattererMaterial::Volume(mat_s) = cfg.scatterers[s_idx].kind() else { continue };
            let er = mat_s.eps_r_eff(freq_hz, cfg.temp_k);
            let ut = [
                u_total[ix * nny + iy],
                u_total[(ix + 1) * nny + iy],
                u_total[(ix + 1) * nny + iy + 1],
                u_total[ix * nny + iy + 1],
            ];
            let mut e_sq_avg = 0.0;
            for &xi in &gp {
                for &eta in &gp {
                    let (val, gx, gy) = q4_eval_grad(dx, dy, xi, eta, ut);
                    let e_sq = if !cfg.is_tm {
                        val.norm_sqr()
                    } else {
                        let denom = C64::new(0.0, omega * EPS0) * er;
                        (gy / denom).norm_sqr() + (-gx / denom).norm_sqr()
                    };
                    e_sq_avg += 0.25 * e_sq;
                }
            }
            let q = mat_s.volumetric_loss_w_m3(freq_hz, cfg.temp_k, e_sq_avg);
            q_rf_w_m3[ix * ny + iy] = q;
            absorbed_power_w_m += q * dx * dy;
        }
    }
    for (n0, n1, _px0, _py0, d_x, zs) in ibc_edges {
        let len = if d_x.abs() > 0.0 { dx } else { dy };
        let u0 = u_total[n0];
        let u1 = u_total[n1];
        let norm2 = (len / 6.0) * (2.0 * u0.norm_sqr() + 2.0 * u1.norm_sqr() + 2.0 * (u0.conj() * u1).re);
        let re_f = if !cfg.is_tm { (C64::new(1.0, 0.0) / zs).re } else { zs.re };
        absorbed_power_w_m += 0.5 * re_f.max(0.0) * norm2;
    }

    let x_coords = (0..nnx).map(x_node).collect();
    let y_coords = (0..nny).map(y_node).collect();

    Ok(Scattered2dResult {
        freq_hz,
        is_tm: cfg.is_tm,
        nx_total: nx,
        ny_total: ny,
        dx,
        dy,
        x_coords,
        y_coords,
        u_scattered: u_s,
        u_total,
        phi_rad,
        far_field,
        sigma_2d_m,
        monostatic_sigma_2d_m,
        q_rf_w_m3,
        absorbed_power_w_m,
    })
}

// =================================================================================================
// 3. 2.5D Vector Boundary-Mode Cross-Section Eigensolver (Lee, Sun & Cendes 1991)
// =================================================================================================

/// Wall boundary condition on a tagged cross-section boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundaryModeWall {
    /// Perfect Electric Conductor ($\hat{\mathbf{n}} \times \mathbf{E}_t = 0$, $E_z = 0$).
    Pec,
    /// Perfect Magnetic Conductor ($\hat{\mathbf{n}} \times \mathbf{H}_t = 0$, natural Neumann).
    Pmc,
}

/// Mode polarization classification based on longitudinal electric and magnetic energy ratios.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModeKind {
    /// Quasi-TEM / pure TEM mode ($E_z \approx 0$ and $H_z \approx 0$, e.g., coaxial cable).
    Tem,
    /// Transverse Electric mode ($E_z \approx 0$, $H_z \ne 0$).
    Te,
    /// Transverse Magnetic mode ($H_z \approx 0$, $E_z \ne 0$).
    Tm,
    /// Hybrid HE/EH mode (both $E_z$ and $H_z$ significant, e.g., partially filled waveguide).
    Hybrid,
}

/// Configuration for [`solve_boundary_modes_2d`].
#[derive(Clone, Debug)]
pub struct BoundaryModeConfig {
    /// Number of modes requested (sorted by descending $\operatorname{Re}(\beta^2)$).
    pub num_modes: usize,
    /// Material assigned to each `mesh.region[c]` (defaults to vacuum if index out of bounds).
    pub region_materials: Vec<RfMaterial>,
    /// Boundary condition `(tag, wall_bc)` pairs; unlisted tags default to [`BoundaryModeWall::Pec`].
    pub wall_bcs: Vec<(u32, BoundaryModeWall)>,
    /// Operating temperature [K] for material property evaluation.
    pub temp_k: f64,
    /// Optional target effective index $n_{\text{eff,guess}}$ used to set shift $\sigma = k_0^2 n_{\text{guess}}^2$.
    pub n_eff_guess: Option<f64>,
    /// Maximum subspace iterations for sparse cross-sections (`nt + nz > 280`).
    pub max_iter: usize,
    /// Relative eigenvalue residual tolerance.
    pub tol: f64,
}

impl Default for BoundaryModeConfig {
    fn default() -> Self {
        Self {
            num_modes: 6,
            region_materials: vec![RfMaterial::vacuum()],
            wall_bcs: Vec::new(),
            temp_k: 293.15,
            n_eff_guess: None,
            max_iter: 40,
            tol: 1e-9,
        }
    }
}

/// One eigenmode returned by [`solve_boundary_modes_2d`], normalized to 1 W time-averaged modal
/// power along $+z$ for propagating modes.
#[derive(Clone, Debug)]
pub struct WaveguideMode {
    /// Complex propagation constant squared $\beta^2 = -\gamma^2$ [1/m²].
    pub beta_sq: C64,
    /// Complex propagation constant $\beta$ [rad/m] ($\operatorname{Re}(\beta) \ge 0$, $\operatorname{Im}(\beta) \le 0$).
    pub beta: C64,
    /// Complex effective refractive index $n_{\text{eff}} = \beta / k_0$.
    pub n_eff: C64,
    /// Estimated cutoff frequency $f_c$ [Hz] (exact for homogeneous guides; `0.0` for TEM).
    pub cutoff_hz: f64,
    /// Polarization classification (TE / TM / TEM / Hybrid).
    pub kind: ModeKind,
    /// Longitudinal electric field energy fraction $\|E_z\|_\varepsilon / \|E\|_\varepsilon$.
    pub ez_ratio: f64,
    /// Longitudinal magnetic field energy fraction $\|H_z\|_\mu / \|H\|_\mu$.
    pub hz_ratio: f64,
    /// Time-averaged axial Poynting power $P_z$ [W] (equals `1.0` for normalized propagating modes).
    pub power_w: f64,
    /// Transverse electric field edge DOFs (`SpaceKind::Nedelec1`, length `mesh.edges.len()`).
    pub e_transverse_dofs: Vec<C64>,
    /// Physical cell-centroid transverse field $(E_x, E_y)$ [V/m] per triangle.
    pub e_xy_cells: Vec<[C64; 2]>,
    /// Longitudinal electric field $E_z = j\beta e_z$ [V/m] at mesh vertices (`mesh.nodes.len()`).
    pub e_z_nodes: Vec<C64>,
}

/// Deterministic PRNG in $[-1, 1)$ for reproducible subspace initialization.
struct DetRng(u64);
impl DetRng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

#[inline]
fn cdot(a: &[C64], b: &[C64]) -> C64 {
    a.iter().zip(b).fold(C64::new(0.0, 0.0), |s, (&x, &y)| s + x.conj() * y)
}

#[inline]
fn cdotu(a: &[C64], b: &[C64]) -> C64 {
    a.iter().zip(b).fold(C64::new(0.0, 0.0), |s, (&x, &y)| s + x * y)
}

#[inline]
fn cnorm(a: &[C64]) -> f64 {
    a.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt()
}

/// Solves the 2.5D vector waveguide cross-section eigenproblem on a 2D triangle [`SimplexMesh`]
/// using the spurious-free mixed Nédélec $H(\text{curl}_t)$ + Lagrange $P_1$ $H^1$ formulation
/// of Lee, Sun & Cendes (1991) (Jin 2014, §8.2):
///
/// $$\begin{pmatrix} -A_{tt} & 0 \\ 0 & 0 \end{pmatrix}
///   \begin{pmatrix} \mathbf{e}_t \\ e_z \end{pmatrix}
///   = \beta^2
///   \begin{pmatrix} B_{tt} & B_{tz} \\ B_{zt} & B_{zz} \end{pmatrix}
///   \begin{pmatrix} \mathbf{e}_t \\ e_z \end{pmatrix}$$
///
/// Shift-invert subspace iteration operates strictly on the divergence-consistent subspace
/// $B_{zt}\mathbf{e}_t + B_{zz} e_z = 0$ without inverting $B_{zz}$ directly, eliminating the
/// $N_v$ spurious $\beta^2 = 0$ longitudinal modes while remaining nonsingular right at exact
/// TE/TM cutoff frequencies and supporting arbitrary complex lossy media.
pub fn solve_boundary_modes_2d(
    mesh: &SimplexMesh,
    freq_hz: f64,
    cfg: &BoundaryModeConfig,
) -> Result<Vec<WaveguideMode>, String> {
    if mesh.dim != 2 {
        return Err("boundary_modes_2d: requires a 2D triangle SimplexMesh".into());
    }
    if !(freq_hz > 0.0 && freq_hz.is_finite()) {
        return Err("boundary_modes_2d: frequency must be positive and finite".into());
    }
    if cfg.num_modes == 0 {
        return Ok(Vec::new());
    }

    let omega = 2.0 * PI * freq_hz;
    let k0 = omega / C0;
    let k0_sq = k0 * k0;
    let ned = Space::new(mesh, SpaceKind::Nedelec1);

    // Per-region complex constitutive properties
    let mut reg_props: Vec<(C64, C64, C64, C64)> = Vec::with_capacity(cfg.region_materials.len().max(1));
    if cfg.region_materials.is_empty() {
        reg_props.push((C64::new(1.0, 0.0), C64::new(1.0, 0.0), C64::new(1.0, 0.0), C64::new(1.0, 0.0)));
    } else {
        for m in &cfg.region_materials {
            let e_diag = m.eps_r_diag(freq_hz, cfg.temp_k);
            let e_t = (e_diag[0] + e_diag[1]) * 0.5;
            let e_z = e_diag[2];
            let mu = m.mu_tensor_3x3(freq_hz);
            let m_t = (mu[0][0] + mu[1][1]) * 0.5;
            let m_z = mu[2][2];
            reg_props.push((e_t, e_z, m_t, m_z));
        }
    }
    let mut max_n2 = 1.0_f64;
    for &(et, ez, mt, mz) in &reg_props {
        max_n2 = max_n2.max((et * mt).re).max((ez * mz).re);
    }
    let first_p = reg_props[0];
    let is_homogeneous = reg_props.iter().all(|p| {
        (p.0 - first_p.0).norm() < 1e-6 && (p.1 - first_p.1).norm() < 1e-6
            && (p.2 - first_p.2).norm() < 1e-6 && (p.3 - first_p.3).norm() < 1e-6
    });

    // Determine PEC boundary edges & vertices
    let wall_is_pec = |tag: u32| -> bool {
        cfg.wall_bcs
            .iter()
            .find(|(t, _)| *t == tag)
            .map(|(_, bc)| *bc == BoundaryModeWall::Pec)
            .unwrap_or(true)
    };
    let mut is_pec_edge = vec![false; mesh.edges.len()];
    let mut is_pec_vert = vec![false; mesh.nodes.len()];
    for b in &mesh.bnd {
        if wall_is_pec(b.tag) {
            let e = b.facet as usize;
            is_pec_edge[e] = true;
            is_pec_vert[mesh.edges[e][0] as usize] = true;
            is_pec_vert[mesh.edges[e][1] as usize] = true;
        }
    }

    let mut map_e = vec![usize::MAX; mesh.edges.len()];
    let mut free_e = Vec::new();
    for (e, &pec) in is_pec_edge.iter().enumerate() {
        if !pec {
            map_e[e] = free_e.len();
            free_e.push(e);
        }
    }
    let mut map_v = vec![usize::MAX; mesh.nodes.len()];
    let mut free_v = Vec::new();
    for (v, &pec) in is_pec_vert.iter().enumerate() {
        if !pec {
            map_v[v] = free_v.len();
            free_v.push(v);
        }
    }
    let nt = free_e.len();
    let nz = free_v.len();
    if nt == 0 {
        return Err("boundary_modes_2d: no free transverse edge DOFs (refine mesh)".into());
    }

    // Shift sigma strictly above highest propagating beta^2 (or user guess)
    let sigma = cfg
        .n_eff_guess
        .map(|ne| k0_sq * ne * ne)
        .unwrap_or(1.05 * k0_sq * max_n2.max(1.0));
    let sig_c = C64::new(sigma, 0.0);

    let rule = quad::triangle(2);
    let mut t_m_att = Vec::<(usize, usize, C64)>::with_capacity(mesh.n_cells() * 9);
    let mut t_btt = Vec::<(usize, usize, C64)>::with_capacity(mesh.n_cells() * 9);
    let mut t_btz = Vec::<(usize, usize, C64)>::with_capacity(mesh.n_cells() * 9);
    let mut t_bzz = Vec::<(usize, usize, C64)>::with_capacity(mesh.n_cells() * 9);
    let mut t_ktt = Vec::<(usize, usize, C64)>::with_capacity(mesh.n_cells() * 9);
    let mut t_me_t = Vec::<(usize, usize, C64)>::with_capacity(mesh.n_cells() * 9);
    let mut t_me_z = Vec::<(usize, usize, C64)>::with_capacity(mesh.n_cells() * 9);

    for c in 0..mesh.n_cells() {
        let r_idx = (mesh.region[c] as usize).min(reg_props.len() - 1);
        let (eps_t, eps_z, mu_t, mu_z) = reg_props[r_idx];
        let inv_mu_t = C64::new(1.0, 0.0) / mu_t;
        let inv_mu_z = C64::new(1.0, 0.0) / mu_z;
        let (g, area) = mesh.bary_grads(c);
        let dofs_e = ned.cell_dofs(c);
        let cell_v = mesh.cells[c];

        for (xi, &w) in rule.pts.iter().zip(&rule.w) {
            let lam = [1.0 - xi[0] - xi[1], xi[0], xi[1], 0.0];
            let wd = w * 2.0 * area;
            let b = nedelec_basis(mesh, &ned, c, lam, &g);

            for i in 0..3 {
                let gi = map_e[dofs_e[i] as usize];
                if gi == usize::MAX {
                    continue;
                }
                for j in 0..3 {
                    let gj = map_e[dofs_e[j] as usize];
                    if gj != usize::MAX {
                        let cc = b.dval[i][2] * b.dval[j][2];
                        let nn = b.val[i][0] * b.val[j][0] + b.val[i][1] * b.val[j][1];
                        let att = (inv_mu_z * cc - eps_t * k0_sq * nn) * wd;
                        t_m_att.push((gi, gj, -att));
                        t_btt.push((gi, gj, inv_mu_t * nn * wd));
                        t_ktt.push((gi, gj, inv_mu_z * cc * wd));
                        t_me_t.push((gi, gj, eps_t * nn * wd));
                    }
                }
                for j in 0..3 {
                    let vj = map_v[cell_v[j] as usize];
                    if vj != usize::MAX {
                        let ng = b.val[i][0] * g[j][0] + b.val[i][1] * g[j][1];
                        t_btz.push((gi, vj, inv_mu_t * ng * wd));
                    }
                }
            }
            for i in 0..3 {
                let vi = map_v[cell_v[i] as usize];
                if vi == usize::MAX {
                    continue;
                }
                for j in 0..3 {
                    let vj = map_v[cell_v[j] as usize];
                    if vj != usize::MAX {
                        let gg = g[i][0] * g[j][0] + g[i][1] * g[j][1];
                        let ll = lam[i] * lam[j];
                        t_bzz.push((vi, vj, (inv_mu_t * gg - eps_z * k0_sq * ll) * wd));
                        t_me_z.push((vi, vj, eps_z * ll * wd));
                    }
                }
            }
        }
    }

    let m_att = CsrMatrix::<C64>::from_triplets(nt, nt, &t_m_att)?;
    let btt = CsrMatrix::<C64>::from_triplets(nt, nt, &t_btt)?;
    let btz = if nz > 0 { CsrMatrix::<C64>::from_triplets(nt, nz, &t_btz)? } else { CsrMatrix::from_triplets(nt, 0, &[])? };
    let ktt = CsrMatrix::<C64>::from_triplets(nt, nt, &t_ktt)?;
    let me_t = CsrMatrix::<C64>::from_triplets(nt, nt, &t_me_t)?;
    let me_z = if nz > 0 { CsrMatrix::<C64>::from_triplets(nz, nz, &t_me_z)? } else { CsrMatrix::from_triplets(0, 0, &[])? };

    // Build shifted block operator P(sigma) = [[ -Att - sigma Btt, -sigma Btz ], [ -sigma Bzt, -sigma Bzz ]]
    let n_big = nt + nz;
    let mut p_trips = Vec::with_capacity(t_m_att.len() + t_btt.len() + 2 * t_btz.len() + t_bzz.len());
    for &(i, j, v) in &t_m_att {
        p_trips.push((i, j, v));
    }
    for &(i, j, v) in &t_btt {
        p_trips.push((i, j, -sig_c * v));
    }
    for &(i, j, v) in &t_btz {
        p_trips.push((i, nt + j, -sig_c * v));
        p_trips.push((nt + j, i, -sig_c * v));
    }
    for &(i, j, v) in &t_bzz {
        p_trips.push((nt + i, nt + j, -sig_c * v));
    }
    let p_csr = CsrMatrix::<C64>::from_triplets(n_big, n_big, &p_trips)?;
    let p_lu = C64::direct_lu(&p_csr)?;

    let nev = cfg.num_modes.min(nt);
    let p_blk = (nev + nev.max(8)).min(nt);
    let mut rng = DetRng(0x517C_C1B7_2722_0A95);
    let mut et_cols: Vec<Vec<C64>> = (0..p_blk).map(|_| (0..nt).map(|_| C64::new(rng.next(), 0.0)).collect()).collect();
    let mut ez_cols: Vec<Vec<C64>> = (0..p_blk).map(|_| vec![C64::new(0.0, 0.0); nz]).collect();
    let mut eig_vals = vec![C64::new(0.0, 0.0); p_blk];
    let mut eig_et = Vec::new();
    let mut eig_ez = Vec::new();

    // Divergence-consistent shift-invert subspace iteration
    let n_iter = cfg.max_iter.max(6);
    for it in 0..n_iter {
        // Solve P(sigma) [et'; ez'] = [Btt et + Btz ez; 0] for each column
        for j in 0..p_blk {
            let mut rhs_col = vec![C64::new(0.0, 0.0); n_big];
            btt.spmv(&et_cols[j], &mut rhs_col[..nt]);
            if nz > 0 && it > 0 {
                let mut bz = vec![C64::new(0.0, 0.0); nt];
                btz.spmv(&ez_cols[j], &mut bz);
                for i in 0..nt {
                    rhs_col[i] += bz[i];
                }
            }
            C64::direct_lu_solve(&p_lu, &mut rhs_col);
            et_cols[j].copy_from_slice(&rhs_col[..nt]);
            if nz > 0 {
                ez_cols[j].copy_from_slice(&rhs_col[nt..]);
            }
        }

        // Two-pass modified Gram-Schmidt on et_cols; apply identical transform to ez_cols
        for j in 0..p_blk {
            let n0 = cnorm(&et_cols[j]);
            for _pass in 0..2 {
                for i in 0..j {
                    let h = cdot(&et_cols[i], &et_cols[j]);
                    let (left_t, right_t) = et_cols.split_at_mut(j);
                    for k in 0..nt {
                        right_t[0][k] -= h * left_t[i][k];
                    }
                    if nz > 0 {
                        let (left_z, right_z) = ez_cols.split_at_mut(j);
                        for k in 0..nz {
                            right_z[0][k] -= h * left_z[i][k];
                        }
                    }
                }
            }
            let nrm = cnorm(&et_cols[j]);
            if !(n0 > 0.0) || nrm < 1e-11 * n0 || !nrm.is_finite() {
                let mut rhs_col = vec![C64::new(0.0, 0.0); n_big];
                let rand_v: Vec<C64> = (0..nt).map(|_| C64::new(rng.next(), 0.0)).collect();
                btt.spmv(&rand_v, &mut rhs_col[..nt]);
                C64::direct_lu_solve(&p_lu, &mut rhs_col);
                et_cols[j].copy_from_slice(&rhs_col[..nt]);
                if nz > 0 {
                    ez_cols[j].copy_from_slice(&rhs_col[nt..]);
                }
                for i in 0..j {
                    let h = cdot(&et_cols[i], &et_cols[j]);
                    let (left_t, right_t) = et_cols.split_at_mut(j);
                    for k in 0..nt {
                        right_t[0][k] -= h * left_t[i][k];
                    }
                    if nz > 0 {
                        let (left_z, right_z) = ez_cols.split_at_mut(j);
                        for k in 0..nz {
                            right_z[0][k] -= h * left_z[i][k];
                        }
                    }
                }
                let nr2 = cnorm(&et_cols[j]).max(1e-300);
                for v in &mut et_cols[j] {
                    *v /= nr2;
                }
                for v in &mut ez_cols[j] {
                    *v /= nr2;
                }
            } else {
                let inv = 1.0 / nrm;
                for v in &mut et_cols[j] {
                    *v *= inv;
                }
                for v in &mut ez_cols[j] {
                    *v *= inv;
                }
            }
        }

        // Rayleigh-Ritz projection: Hk = Et^T (-Att) Et, Hm = Et^T (Btt Et + Btz Ez)
        let ket: Vec<Vec<C64>> = et_cols.iter().map(|v| m_att.mul_vec(v)).collect();
        let met: Vec<Vec<C64>> = (0..p_blk)
            .map(|j| {
                let mut r = btt.mul_vec(&et_cols[j]);
                if nz > 0 {
                    let bz = btz.mul_vec(&ez_cols[j]);
                    for i in 0..nt {
                        r[i] += bz[i];
                    }
                }
                r
            })
            .collect();

        let mut hk_flat = vec![C64::new(0.0, 0.0); p_blk * p_blk];
        let mut hm_flat = vec![C64::new(0.0, 0.0); p_blk * p_blk];
        for i in 0..p_blk {
            for j in 0..p_blk {
                hk_flat[i * p_blk + j] = cdotu(&et_cols[i], &ket[j]);
                hm_flat[i * p_blk + j] = cdotu(&et_cols[i], &met[j]);
            }
        }

        // Reduce to standard problem C = Hm^{-1} Hk
        let mut c_mat = Mat::<C64>::zeros(p_blk, p_blk);
        let mut ok_red = true;
        for j in 0..p_blk {
            let rhs_j: Vec<C64> = (0..p_blk).map(|i| hk_flat[i * p_blk + j]).collect();
            match solve_dense_complex_tol(&hm_flat, &rhs_j, p_blk, 1e-14) {
                Ok(col) => {
                    for i in 0..p_blk {
                        c_mat[(i, j)] = col[i];
                    }
                }
                Err(_) => {
                    ok_red = false;
                    break;
                }
            }
        }
        if !ok_red {
            break;
        }
        let evd = c_mat.eigen().map_err(|e| format!("boundary_modes_2d: Rayleigh-Ritz EVD failed: {e:?}"))?;
        let s_diag = evd.S().column_vector();
        let u_eig = evd.U();

        let mut order: Vec<usize> = (0..p_blk).collect();
        order.sort_by(|&a, &b| {
            let da = (C64::new(s_diag[a].re, s_diag[a].im) - sig_c).norm();
            let db = (C64::new(s_diag[b].re, s_diag[b].im) - sig_c).norm();
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut new_et = Vec::with_capacity(p_blk);
        let mut new_ez = Vec::with_capacity(p_blk);
        let mut new_vals = Vec::with_capacity(p_blk);
        for &c_idx in &order {
            let mut vt = vec![C64::new(0.0, 0.0); nt];
            let mut vz = vec![C64::new(0.0, 0.0); nz];
            for r in 0..p_blk {
                let w = C64::new(u_eig[(r, c_idx)].re, u_eig[(r, c_idx)].im);
                for k in 0..nt {
                    vt[k] += w * et_cols[r][k];
                }
                for k in 0..nz {
                    vz[k] += w * ez_cols[r][k];
                }
            }
            new_et.push(vt);
            new_ez.push(vz);
            new_vals.push(C64::new(s_diag[c_idx].re, s_diag[c_idx].im));
        }

        // Check relative residual of the requested nev modes
        let mut worst = 0.0_f64;
        for m in 0..nev {
            let lam = new_vals[m];
            let lhs = m_att.mul_vec(&new_et[m]);
            let mut rhs_m = btt.mul_vec(&new_et[m]);
            if nz > 0 {
                let bz = btz.mul_vec(&new_ez[m]);
                for i in 0..nt {
                    rhs_m[i] += bz[i];
                }
            }
            let r_nrm: f64 = lhs.iter().zip(&rhs_m).map(|(a, b)| (*a - lam * *b).norm_sqr()).sum::<f64>().sqrt();
            let scale = (lam.norm() + sigma.abs() + 1e-6 * k0_sq) * cnorm(&rhs_m).max(1e-300);
            worst = worst.max(r_nrm / scale);
        }

        et_cols = new_et;
        ez_cols = new_ez;
        eig_vals = new_vals;
        eig_et = et_cols.clone();
        eig_ez = ez_cols.clone();
        if worst < cfg.tol && it >= 2 {
            break;
        }
    }

    // Filter out any near-zero residual spurious modes and sort descending by Re(beta^2)
    let mut modes = Vec::with_capacity(nev);
    let mut picked: Vec<usize> = (0..eig_vals.len().min(eig_et.len())).collect();
    picked.sort_by(|&a, &b| eig_vals[b].re.partial_cmp(&eig_vals[a].re).unwrap_or(std::cmp::Ordering::Equal));

    for idx in picked.into_iter().take(nev) {
        let beta_sq = eig_vals[idx];
        let mut beta = beta_sq.sqrt();
        if beta.re < 0.0 || (beta.re.abs() < 1e-12 && beta.im > 0.0) {
            beta = -beta;
        }
        let n_eff = beta / k0;

        let mut et = eig_et[idx].clone();
        let mut ez_s = eig_ez[idx].clone();

        // Time-averaged Poynting power P_z = 0.5 * Re(beta^* / (w*mu0) * et^H (Btt et + Btz ez))
        let mut b_tot = btt.mul_vec(&et);
        if nz > 0 {
            let bz = btz.mul_vec(&ez_s);
            for i in 0..nt {
                b_tot[i] += bz[i];
            }
        }
        let p_raw = 0.5 * ((beta.conj() / (omega * MU0)) * cdot(&et, &b_tot)).re;
        let power_w = if p_raw.abs() > 1e-24 {
            let sc = 1.0 / p_raw.abs().sqrt();
            for v in &mut et {
                *v *= sc;
            }
            for v in &mut ez_s {
                *v *= sc;
            }
            1.0
        } else {
            p_raw.abs()
        };

        // Energy ratios for mode classification (E_z = j * beta * e_z)
        let wt_e = cdot(&et, &me_t.mul_vec(&et)).re.abs();
        let wz_e = if nz > 0 {
            beta_sq.norm() * cdot(&ez_s, &me_z.mul_vec(&ez_s)).re.abs()
        } else {
            0.0
        };
        let ez_ratio = wz_e.sqrt() / (wt_e + wz_e).max(1e-300).sqrt();

        // H_z energy ~ (1 / (w*mu0)^2) * et^H Ktt et; H_t energy ~ (|beta|^2 / (w*mu0)^2) * et^H Btt et
        let wt_h = beta_sq.norm() * cdot(&et, &btt.mul_vec(&et)).re.abs();
        let wz_h = cdot(&et, &ktt.mul_vec(&et)).re.abs();
        let hz_ratio = wz_h.sqrt() / (wt_h + wz_h).max(1e-300).sqrt();

        let kind = if ez_ratio < 1e-2 && hz_ratio < 1e-2 {
            ModeKind::Tem
        } else if ez_ratio < 5e-2 {
            ModeKind::Te
        } else if hz_ratio < 5e-2 {
            ModeKind::Tm
        } else {
            ModeKind::Hybrid
        };

        let ref_er_mr = if is_homogeneous {
            (first_p.0 * first_p.2).re.max(1e-6)
        } else {
            // Mode-averaged effective background n^2
            let mut n2_num = 0.0;
            let mut n2_den = 0.0;
            for c in 0..mesh.n_cells() {
                let r_idx = (mesh.region[c] as usize).min(reg_props.len() - 1);
                let p = reg_props[r_idx];
                let (g, area) = mesh.bary_grads(c);
                let b = nedelec_basis(mesh, &ned, c, [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0], &g);
                let dofs = ned.cell_dofs(c);
                let mut ex = C64::new(0.0, 0.0);
                let mut ey = C64::new(0.0, 0.0);
                for k in 0..3 {
                    let gi = map_e[dofs[k] as usize];
                    if gi != usize::MAX {
                        ex += et[gi] * b.val[k][0];
                        ey += et[gi] * b.val[k][1];
                    }
                }
                let e2 = (ex.norm_sqr() + ey.norm_sqr()) * area;
                n2_num += e2 * (p.0 * p.2).re;
                n2_den += e2;
            }
            if n2_den > 1e-300 { (n2_num / n2_den).max(1e-6) } else { max_n2 }
        };
        let kc_sq = k0_sq * ref_er_mr - beta_sq.re;
        let cutoff_hz = if kind == ModeKind::Tem && kc_sq.abs() < 1e-3 * k0_sq * ref_er_mr {
            0.0
        } else {
            C0 * kc_sq.max(0.0).sqrt() / (2.0 * PI * ref_er_mr.sqrt())
        };

        // Unpack edge DOFs, node E_z = j * beta * e_z, and cell-centroid (Ex, Ey)
        let mut e_transverse_dofs = vec![C64::new(0.0, 0.0); mesh.edges.len()];
        for (i, &ge) in free_e.iter().enumerate() {
            e_transverse_dofs[ge] = et[i];
        }
        let mut e_z_nodes = vec![C64::new(0.0, 0.0); mesh.nodes.len()];
        let jb = C64::new(0.0, 1.0) * beta;
        for (i, &gv) in free_v.iter().enumerate() {
            e_z_nodes[gv] = jb * ez_s[i];
        }
        let mut e_xy_cells = Vec::with_capacity(mesh.n_cells());
        for c in 0..mesh.n_cells() {
            let (g, _) = mesh.bary_grads(c);
            let b = nedelec_basis(mesh, &ned, c, [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0], &g);
            let dofs = ned.cell_dofs(c);
            let mut ex = C64::new(0.0, 0.0);
            let mut ey = C64::new(0.0, 0.0);
            for k in 0..3 {
                let v = e_transverse_dofs[dofs[k] as usize];
                ex += v * b.val[k][0];
                ey += v * b.val[k][1];
            }
            e_xy_cells.push([ex, ey]);
        }

        modes.push(WaveguideMode {
            beta_sq,
            beta,
            n_eff,
            cutoff_hz,
            kind,
            ez_ratio,
            hz_ratio,
            power_w,
            e_transverse_dofs,
            e_xy_cells,
            e_z_nodes,
        });
    }

    Ok(modes)
}

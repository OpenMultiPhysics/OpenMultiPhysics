//! 2D cross-section transmission-line parameter extraction (`tlp`), 1D frequency-domain
//! multi-section/tapered transmission-line solver (`tl`), and 1D transient transmission-line
//! solvers (`tlt`: exact Bergeron Method-of-Characteristics with circuit Norton companion +
//! staggered leapfrog Telegrapher FDTD) under the $e^{+j\omega t}$ phasor convention.
//!
//! # Governing Equations & Conventions
//! - **2D Quasi-TEM Cross-Section Parameter Extraction**:
//!   - Electrostatic Laplace PDE in the transverse plane: $\nabla\cdot(\varepsilon\nabla\phi) = 0$,
//!     with variational capacitance $C = \int_\Omega \varepsilon |\nabla\phi|^2\,dA$ [F/m],
//!     vacuum capacitance $C_0$, and exact external inductance $L_{\text{ext}} = \mu_0 \varepsilon_0 / C_0$ [H/m].
//!   - Wideband conductor resistance $R(f) = \sqrt{R_{\text{dc}}^2 + R_{\text{hf}}(f)^2}$ [$\Omega$/m]
//!     and internal skin inductance $L_{\text{int}}(f)$ smoothly bridging DC to high-frequency skin effect
//!     ($\delta_s = \sqrt{2/(\omega\mu_0\sigma)}$, $R_s = \sqrt{\omega\mu_0/(2\sigma)}$).
//!   - Dielectric conductance $G(f) = \omega C \tan\delta_{\text{eff}}$ [S/m].
//!   - Complex propagation constant and characteristic impedance (Pozar 2011, Ch. 2):
//!     $$\gamma(f) = \alpha + j\beta = \sqrt{(R + j\omega L)(G + j\omega C)}, \qquad
//!       Z_0(f) = \sqrt{\frac{R + j\omega L}{G + j\omega C}}, \qquad
//!       v_p = \frac{\omega}{\beta}, \quad \varepsilon_{\text{eff}} = \left(\frac{c_0}{v_p}\right)^2.$$
//! - **1D Frequency-Domain Multi-Section Line**:
//!   - Cascaded exact ABCD chain matrices $T_k = \begin{pmatrix} \cosh\gamma_k\ell_k & Z_{0,k}\sinh\gamma_k\ell_k \\ Z_{0,k}^{-1}\sinh\gamma_k\ell_k & \cosh\gamma_k\ell_k \end{pmatrix}$,
//!     backward-marched spatial profiles $V(z), I(z)$ (free of hyperbolic cancellation), and exact
//!     active power balance $P_{\text{loss}} = P_{\text{in}} - P_{\text{load}} = \int_0^L \frac{1}{2}(R|I|^2 + G|V|^2)\,dz$.
//! - **1D Transient Transmission Lines**:
//!   - **Bergeron / Method of Characteristics** (Dommel 1969; Paul 2008, Ch. 6):
//!     Norton companion at ports A and B (currents $I_a, I_b$ entering line):
//!     $$I_a(t) = G_{\text{eq}} V_a(t) + I_{\text{hist},a}(t), \qquad
//!       I_b(t) = G_{\text{eq}} V_b(t) + I_{\text{hist},b}(t),$$
//!     with $G_{\text{eq}} = 1/Z_0$ and
//!     $I_{\text{hist},a}(t) = -e^{-\alpha\ell}(G_{\text{eq}} V_b(t-\tau) + I_b(t-\tau))$,
//!     $I_{\text{hist},b}(t) = -e^{-\alpha\ell}(G_{\text{eq}} V_a(t-\tau) + I_a(t-\tau))$.
//!   - **1D Telegrapher FDTD**: staggered leapfrog $(V_k^n, I_{k+1/2}^{n+1/2})$ with semi-implicit
//!     loss terms $(R_k, G_k)$, stability $\Delta t \le \Delta z / v_{\max}$, and linear/nonlinear
//!     boundary terminations (open, short, R, C, L, Shockley diode).
//!
//! # References
//! - D. M. Pozar, *Microwave Engineering*, 4th ed., Wiley, 2011, Ch. 2–3.
//! - E. Hammerstad & Ø. Jensen, "Accurate models for microstrip computer-aided design",
//!   *IEEE MTT-S Int. Microw. Symp. Dig.*, pp. 407–409, 1980.
//! - M. Kirschning & R. H. Jansen, "Accurate model for effective dielectric constant of microstrip
//!   with validity up to millimetre-wave frequencies", *Electron. Lett.* 18(6):272–273, 1982.
//! - S. B. Cohn, "Characteristic impedance of the shielded-strip transmission line",
//!   *IRE Trans. Microw. Theory Tech.* 2(2):52–57, 1954.
//! - G. Ghione & C. Naldi, "Analytical formulas for coplanar lines in hybrid and monolithic MICs",
//!   *Electron. Lett.* 20(4):179–181, 1984.
//! - C. R. Paul, *Analysis of Multiconductor Transmission Lines*, 2nd ed., Wiley, 2008, Ch. 6.
//! - H. W. Dommel, "Digital computer solution of electromagnetic transients in single- and
//!   multiphase networks", *IEEE Trans. Power Appar. Syst.* PAS-88(4):388–399, 1969.

use super::materials::{C0, EPS0, ETA0, MU0};
use super::network::NPortMatrix;
use faer::Mat;
use faer::linalg::solvers::Solve;
use faer::sparse::linalg::solvers::{Lu, SymbolicLu};
use faer::sparse::{SparseColMat, Triplet};
use num_complex::Complex64 as C64;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::f64::consts::{E, PI};

const NP_TO_DB: f64 = 8.685_889_638_065_035; // 20 / ln(10)

// =================================================================================================
// 1. 2D Cross-Section Transmission-Line Parameter Extractor (`tlp`)
// =================================================================================================

/// 2D transmission-line cross-section geometry in SI units (meters, dimensionless, S/m).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TlineCrossSection {
    /// Circular coaxial transmission line (`0 < r_inner < r_outer`).
    Coaxial {
        r_inner: f64,
        r_outer: f64,
        eps_r: f64,
        tan_d: f64,
        sigma_cond: f64,
    },
    /// Single microstrip trace of width `w`, thickness `t` over substrate height `h`
    /// (Hammerstad & Jensen 1980 + Kirschning & Jansen 1982 dispersion).
    Microstrip {
        w: f64,
        h: f64,
        t: f64,
        eps_r: f64,
        tan_d: f64,
        sigma_cond: f64,
    },
    /// Centered stripline of width `w`, thickness `t` between ground planes spaced by `b`
    /// (Cohn 1954 exact elliptic-integral conformal mapping).
    Stripline {
        w: f64,
        b: f64,
        t: f64,
        eps_r: f64,
        tan_d: f64,
        sigma_cond: f64,
    },
    /// Coplanar waveguide (CPW) of signal width `w`, slot gap `gap`, substrate thickness `h`
    /// (Ghione & Naldi 1984 elliptic-integral conformal mapping).
    CoplanarWaveguide {
        w: f64,
        gap: f64,
        h: f64,
        eps_r: f64,
        tan_d: f64,
        sigma_cond: f64,
    },
    /// Parallel two-wire twin-lead line of wire radius `wire_r` and center-to-center `spacing > 2*wire_r`.
    TwinLead {
        wire_r: f64,
        spacing: f64,
        eps_r: f64,
        tan_d: f64,
        sigma_cond: f64,
    },
    /// 2D P1 Finite-Element Laplace solver on a structured annular coaxial cross-section mesh
    /// computing exact variational capacitance $C = \int \varepsilon |\nabla\phi|^2\,dA$, $C_0$, and $L$.
    CoaxialFem2d {
        r_inner: f64,
        r_outer: f64,
        eps_r: f64,
        tan_d: f64,
        sigma_cond: f64,
        n_radial: usize,
        n_theta: usize,
    },
}

/// Extracted per-unit-length RLGC and propagation parameters of a transmission line at `freq_hz`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TlineParams {
    pub freq_hz: f64,
    /// Per-unit-length series resistance $R(f)$ [$\Omega$/m].
    pub r_ohm_m: f64,
    /// Per-unit-length series inductance $L(f) = L_{\text{ext}} + L_{\text{int}}(f)$ [H/m].
    pub l_h_m: f64,
    /// Per-unit-length shunt conductance $G(f)$ [S/m].
    pub g_s_m: f64,
    /// Per-unit-length shunt capacitance $C(f)$ [F/m].
    pub c_f_m: f64,
    /// Vacuum capacitance $C_0$ [F/m] (with $\varepsilon_r = 1$).
    pub c0_f_m: f64,
    /// Complex characteristic impedance $Z_0(f) = \sqrt{(R + j\omega L)/(G + j\omega C)}$ [$\Omega$].
    pub z0: C64,
    /// Complex propagation constant $\gamma(f) = \alpha + j\beta$ [1/m].
    pub gamma: C64,
    /// Attenuation constant $\alpha = \operatorname{Re}(\gamma)$ [Np/m].
    pub alpha_np_m: f64,
    /// Attenuation constant in dB/m ($8.68589\,\alpha$).
    pub alpha_db_m: f64,
    /// Phase constant $\beta = \operatorname{Im}(\gamma)$ [rad/m].
    pub beta_rad_m: f64,
    /// Effective relative permittivity $\varepsilon_{\text{eff}}(f)$.
    pub eps_eff: f64,
    /// Phase velocity $v_p = \omega / \beta$ [m/s].
    pub v_phase_m_s: f64,
    /// Electromagnetic skin depth $\delta_s$ [m].
    pub skin_depth_m: f64,
}

/// Complete elliptic integral of the first kind $K(k)$ via Arithmetic–Geometric Mean (16-digit accuracy).
fn elliptic_k(k: f64) -> f64 {
    let k_clamped = k.abs().min(1.0 - 1e-15);
    let mut a = 1.0_f64;
    let mut b = (1.0 - k_clamped * k_clamped).sqrt();
    for _ in 0..32 {
        let an = 0.5 * (a + b);
        let bn = (a * b).sqrt();
        if (an - bn).abs() <= 1e-15 * an {
            a = an;
            break;
        }
        a = an;
        b = bn;
    }
    0.5 * PI / a
}

/// Ratio $K(k) / K(k')$ computed accurately across $k \in (0, 1)$ including $k \to 0$ and $k \to 1$.
fn elliptic_k_ratio(k: f64) -> f64 {
    let k = k.clamp(1e-15, 1.0 - 1e-15);
    let kp = (1.0 - k * k).sqrt();
    if k < 1e-7 {
        PI / (2.0 * (4.0 / k).ln())
    } else if kp < 1e-7 {
        2.0 * (4.0 / kp).ln() / PI
    } else {
        elliptic_k(k) / elliptic_k(kp)
    }
}

/// Assembles [`TlineParams`] from RLGC components with consistent principal branches
/// ($\operatorname{Re}(\gamma) \ge 0$, $\operatorname{Im}(\gamma) \ge 0$, $\operatorname{Re}(Z_0) \ge 0$).
fn build_tline_params(
    freq_hz: f64,
    r_ohm_m: f64,
    l_h_m: f64,
    g_s_m: f64,
    c_f_m: f64,
    c0_f_m: f64,
    skin_depth_m: f64,
) -> TlineParams {
    let omega = 2.0 * PI * freq_hz.max(0.0);
    let z_s = C64::new(r_ohm_m.max(0.0), omega * l_h_m.max(0.0));
    let y_p = C64::new(g_s_m.max(0.0), omega * c_f_m.max(0.0));

    let mut gamma = (z_s * y_p).sqrt();
    if gamma.re < 0.0 || (gamma.re == 0.0 && gamma.im < 0.0) {
        gamma = -gamma;
    }

    let mut z0 = if y_p.norm() > 1e-30 {
        (z_s / y_p).sqrt()
    } else {
        C64::new((l_h_m / c_f_m.max(1e-30)).sqrt(), 0.0)
    };
    if z0.re < 0.0 {
        z0 = -z0;
    }

    let alpha_np_m = gamma.re.max(0.0);
    let beta_rad_m = gamma.im.max(0.0);
    let (v_phase_m_s, eps_eff) = if omega > 0.0 && beta_rad_m > 0.0 {
        let vp = omega / beta_rad_m;
        (vp, (C0 / vp).powi(2))
    } else {
        let vp = 1.0 / (l_h_m * c_f_m).max(1e-30).sqrt();
        (vp, (c_f_m / c0_f_m.max(1e-30)).max(1.0))
    };

    TlineParams {
        freq_hz,
        r_ohm_m,
        l_h_m,
        g_s_m,
        c_f_m,
        c0_f_m,
        z0,
        gamma,
        alpha_np_m,
        alpha_db_m: alpha_np_m * NP_TO_DB,
        beta_rad_m,
        eps_eff,
        v_phase_m_s,
        skin_depth_m,
    }
}

/// Solves the 2D electrostatic Laplace PDE $\nabla\cdot(\varepsilon\nabla\phi) = 0$ on a structured
/// log-spaced annular coaxial mesh using P1 triangular finite elements and `faer` sparse LU.
///
/// Returns `(c_f_m, c0_f_m)` via the exact variational energy identity $C = \int_\Omega \varepsilon |\nabla\phi|^2\,dA$.
pub fn coaxial_fem2d_capacitance(
    r_inner: f64,
    r_outer: f64,
    eps_r: f64,
    n_radial: usize,
    n_theta: usize,
) -> Result<(f64, f64), String> {
    if r_inner <= 0.0 || r_outer <= r_inner || eps_r <= 0.0 {
        return Err("coaxial_fem2d_capacitance requires 0 < r_inner < r_outer and eps_r > 0".into());
    }
    let nr = n_radial.max(8);
    let nt = n_theta.max(24);
    let n_nodes = (nr + 1) * nt;
    let idx = |ir: usize, it: usize| ir * nt + (it % nt);

    // Log-spaced radial rings match the exact 1/r radial electric-field decay.
    let rs: Vec<f64> = (0..=nr)
        .map(|i| r_inner * (r_outer / r_inner).powf(i as f64 / nr as f64))
        .collect();
    let mut px = vec![0.0_f64; n_nodes];
    let mut py = vec![0.0_f64; n_nodes];
    for ir in 0..=nr {
        for it in 0..nt {
            let th = 2.0 * PI * (it as f64) / (nt as f64);
            let id = idx(ir, it);
            px[id] = rs[ir] * th.cos();
            py[id] = rs[ir] * th.sin();
        }
    }

    // Inner ring (ir = 0): phi = 1 V; outer ring (ir = nr): phi = 0 V; interior rings free.
    let mut free_map = vec![usize::MAX; n_nodes];
    let mut n_free = 0usize;
    for ir in 1..nr {
        for it in 0..nt {
            free_map[idx(ir, it)] = n_free;
            n_free += 1;
        }
    }

    let mut tris = Vec::with_capacity(2 * nr * nt);
    for ir in 0..nr {
        for it in 0..nt {
            let a = idx(ir, it);
            let b = idx(ir + 1, it);
            let c = idx(ir + 1, it + 1);
            let d = idx(ir, it + 1);
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }

    let solve_for_er = |er_val: f64| -> Result<f64, String> {
        let eps = EPS0 * er_val;
        let mut trips = Vec::with_capacity(tris.len() * 9);
        let mut rhs = Mat::<f64>::zeros(n_free, 1);
        let mut elem_ke = Vec::with_capacity(tris.len());

        for &n in &tris {
            let area = 0.5
                * ((px[n[1]] - px[n[0]]) * (py[n[2]] - py[n[0]])
                    - (px[n[2]] - px[n[0]]) * (py[n[1]] - py[n[0]]))
                .abs();
            let b = [py[n[1]] - py[n[2]], py[n[2]] - py[n[0]], py[n[0]] - py[n[1]]];
            let c = [px[n[2]] - px[n[1]], px[n[0]] - px[n[2]], px[n[1]] - px[n[0]]];
            let inv4a = eps / (4.0 * area).max(1e-30);
            let mut ke = [[0.0_f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    ke[i][j] = (b[i] * b[j] + c[i] * c[j]) * inv4a;
                }
            }
            elem_ke.push((n, ke));
            for i in 0..3 {
                let fi = free_map[n[i]];
                if fi == usize::MAX {
                    continue;
                }
                for j in 0..3 {
                    let fj = free_map[n[j]];
                    if fj != usize::MAX {
                        trips.push(Triplet::new(fi, fj, ke[i][j]));
                    } else if n[j] < nt {
                        // Inner Dirichlet boundary phi = 1 V.
                        rhs[(fi, 0)] -= ke[i][j];
                    }
                }
            }
        }

        let a_mat = SparseColMat::<usize, f64>::try_new_from_triplets(n_free, n_free, &trips)
            .map_err(|e| format!("coaxial FEM sparse assembly failed: {e:?}"))?;
        let sym = SymbolicLu::try_new(a_mat.symbolic())
            .map_err(|e| format!("coaxial FEM symbolic LU failed: {e:?}"))?;
        let lu = Lu::try_new_with_symbolic(sym, a_mat.as_ref())
            .map_err(|e| format!("coaxial FEM numeric LU failed: {e:?}"))?;
        let sol = Solve::solve(&lu, &rhs);

        let mut phi = vec![0.0_f64; n_nodes];
        for it in 0..nt {
            phi[idx(0, it)] = 1.0;
        }
        for id in 0..n_nodes {
            if free_map[id] != usize::MAX {
                phi[id] = sol[(free_map[id], 0)];
            }
        }

        let mut cap = 0.0_f64;
        for &(n, ke) in &elem_ke {
            for i in 0..3 {
                for j in 0..3 {
                    cap += phi[n[i]] * ke[i][j] * phi[n[j]];
                }
            }
        }
        Ok(cap)
    };

    let c0 = solve_for_er(1.0)?;
    let c = if (eps_r - 1.0).abs() < 1e-15 { c0 } else { solve_for_er(eps_r)? };
    Ok((c, c0))
}

fn skin_depth_and_rs(freq_hz: f64, sigma_cond: f64) -> (f64, f64) {
    if sigma_cond <= 0.0 || !sigma_cond.is_finite() {
        return (f64::INFINITY, 0.0);
    }
    let omega = 2.0 * PI * freq_hz.max(0.0);
    if omega <= 0.0 {
        return (f64::INFINITY, 0.0);
    }
    let delta = (2.0 / (omega * MU0 * sigma_cond)).sqrt();
    let rs = (omega * MU0 / (2.0 * sigma_cond)).sqrt();
    (delta, rs)
}

/// Extracts frequency-dependent RLGC and propagation parameters (`Z0`, `gamma`, `eps_eff`, `v_phase`)
/// for a 2D transmission-line cross section at `freq_hz` [Hz].
pub fn extract_tline_params(xsec: &TlineCrossSection, freq_hz: f64) -> Result<TlineParams, String> {
    if !freq_hz.is_finite() || freq_hz < 0.0 {
        return Err("extract_tline_params requires finite non-negative freq_hz".into());
    }
    let omega = 2.0 * PI * freq_hz;

    match *xsec {
        TlineCrossSection::Coaxial {
            r_inner,
            r_outer,
            eps_r,
            tan_d,
            sigma_cond,
        } => {
            if r_inner <= 0.0 || r_outer <= r_inner || eps_r <= 0.0 {
                return Err("Coaxial requires 0 < r_inner < r_outer and eps_r > 0".into());
            }
            let ln_ba = (r_outer / r_inner).ln();
            let c0 = 2.0 * PI * EPS0 / ln_ba;
            let c = eps_r * c0;
            let l_ext = MU0 * EPS0 / c0;
            let (delta, rs) = skin_depth_and_rs(freq_hz, sigma_cond);
            let r_dc = if sigma_cond > 0.0 {
                1.0 / (sigma_cond * PI * r_inner * r_inner)
            } else {
                0.0
            };
            let r_hf = rs / (2.0 * PI) * (1.0 / r_inner + 1.0 / r_outer);
            let r = (r_dc * r_dc + r_hf * r_hf).sqrt();
            let l_dc_int = MU0 / (8.0 * PI);
            let l_int = if sigma_cond > 0.0 && omega > 0.0 && r_hf > 0.0 {
                1.0 / ((1.0 / l_dc_int).powi(2) + (omega / r_hf).powi(2)).sqrt()
            } else if sigma_cond > 0.0 {
                l_dc_int
            } else {
                0.0
            };
            let g = omega * c * tan_d.max(0.0);
            Ok(build_tline_params(freq_hz, r, l_ext + l_int, g, c, c0, delta))
        }

        TlineCrossSection::CoaxialFem2d {
            r_inner,
            r_outer,
            eps_r,
            tan_d,
            sigma_cond,
            n_radial,
            n_theta,
        } => {
            let (c, c0) = coaxial_fem2d_capacitance(r_inner, r_outer, eps_r, n_radial, n_theta)?;
            let l_ext = MU0 * EPS0 / c0;
            let (delta, rs) = skin_depth_and_rs(freq_hz, sigma_cond);
            let r_dc = if sigma_cond > 0.0 {
                1.0 / (sigma_cond * PI * r_inner * r_inner)
            } else {
                0.0
            };
            let r_hf = rs / (2.0 * PI) * (1.0 / r_inner + 1.0 / r_outer);
            let r = (r_dc * r_dc + r_hf * r_hf).sqrt();
            let l_dc_int = MU0 / (8.0 * PI);
            let l_int = if sigma_cond > 0.0 && omega > 0.0 && r_hf > 0.0 {
                1.0 / ((1.0 / l_dc_int).powi(2) + (omega / r_hf).powi(2)).sqrt()
            } else if sigma_cond > 0.0 {
                l_dc_int
            } else {
                0.0
            };
            let g = omega * c * tan_d.max(0.0);
            Ok(build_tline_params(freq_hz, r, l_ext + l_int, g, c, c0, delta))
        }

        TlineCrossSection::Microstrip {
            w,
            h,
            t,
            eps_r,
            tan_d,
            sigma_cond,
        } => {
            if w <= 0.0 || h <= 0.0 || t < 0.0 || eps_r < 1.0 {
                return Err("Microstrip requires w > 0, h > 0, t >= 0, eps_r >= 1".into());
            }
            let u = w / h;
            let th = t / h;
            let (u1, ur) = if th > 1e-9 {
                let coth_arg = (6.517 * u).sqrt();
                let coth_v = coth_arg.cosh() / coth_arg.sinh().max(1e-12);
                let du1 = (th / PI) * (1.0 + 4.0 * E / (th * coth_v * coth_v)).ln();
                let dur = 0.5 * (1.0 + 1.0 / (eps_r - 1.0).max(0.0).sqrt().cosh()) * du1;
                (u + du1, u + dur)
            } else {
                (u, u)
            };

            let z01_fn = |ux: f64| -> f64 {
                let fu = 6.0 + (2.0 * PI - 6.0) * (-(30.666 / ux).powf(0.7528)).exp();
                (ETA0 / (2.0 * PI)) * (fu / ux + (1.0 + (2.0 / ux).powi(2)).sqrt()).ln()
            };
            let z01_1 = z01_fn(u1);
            let z01_r = z01_fn(ur);

            // Hammerstad & Jensen (1980) static effective permittivity.
            let a_u = 1.0
                + (1.0 / 49.0) * ((ur.powi(4) + (ur / 52.0).powi(2)) / (ur.powi(4) + 0.432)).ln()
                + (1.0 / 18.7) * (1.0 + (ur / 18.1).powi(3)).ln();
            let b_er = 0.564 * ((eps_r - 0.9) / (eps_r + 3.0)).powf(0.053);
            let eps_eff_0 =
                0.5 * (eps_r + 1.0) + 0.5 * (eps_r - 1.0) * (1.0 + 10.0 / ur).powf(-a_u * b_er);
            let eps_eff_static = (eps_eff_0 * (z01_1 / z01_r).powi(2)).max(1.0);

            // Kirschning & Jansen (1982) frequency dispersion.
            let f_hat = (freq_hz * 1e-9) * (h * 1e2); // GHz * cm
            let eps_eff_f = if f_hat > 0.0 && eps_r > 1.0 {
                let p1 = 0.27488
                    + (0.6315 + 0.525 / (1.0 + 0.157 * f_hat).powi(20)) * ur
                    - 0.065683 * (-8.7513 * ur).exp();
                let p2 = 0.33622 * (1.0 - (-0.03442 * eps_r).exp());
                let p3 = 0.0363 * (-4.6 * ur).exp() * (1.0 - (-(f_hat / 3.87).powf(4.97)).exp());
                let p4 = 1.0 + 2.751 * (1.0 - (-(eps_r / 15.916).powi(8)).exp());
                let p = p1 * p2 * ((0.1844 + p3 * p4) * 10.0 * f_hat).powf(1.5763);
                eps_r - (eps_r - eps_eff_static) / (1.0 + p)
            } else {
                eps_eff_static
            };

            let c0 = 1.0 / (C0 * z01_r);
            let l_ext = MU0 * EPS0 / c0;
            let c = eps_eff_f * c0;

            let (delta, rs) = skin_depth_and_rs(freq_hz, sigma_cond);
            let t_eff = t.max(1e-9);
            let r_dc = if sigma_cond > 0.0 {
                1.0 / (sigma_cond * w * t_eff)
            } else {
                0.0
            };
            // Pozar (2011) Eq. (3.199): alpha_c ~ R_s / (Z0 * W) => R_hf = 2 R_s / W.
            let r_hf = 2.0 * rs / w;
            let r = (r_dc * r_dc + r_hf * r_hf).sqrt();
            let l_int = if omega > 0.0 && r_hf > 0.0 { r_hf / omega } else { 0.0 };

            // Effective dielectric loss tangent including air/substrate filling factor (Pozar Eq. 3.198).
            let tan_d_eff = if eps_r > 1.0 + 1e-12 {
                tan_d.max(0.0) * eps_r * (eps_eff_f - 1.0) / (eps_eff_f * (eps_r - 1.0))
            } else {
                tan_d.max(0.0)
            };
            let g = omega * c * tan_d_eff;
            Ok(build_tline_params(freq_hz, r, l_ext + l_int, g, c, c0, delta))
        }

        TlineCrossSection::Stripline {
            w,
            b,
            t,
            eps_r,
            tan_d,
            sigma_cond,
        } => {
            if w <= 0.0 || b <= 0.0 || t < 0.0 || t >= b || eps_r <= 0.0 {
                return Err("Stripline requires w > 0, 0 <= t < b, eps_r > 0".into());
            }
            // Cohn (1954/1955) exact conformal mapping with smooth finite-thickness correction.
            let arg = 0.5 * PI * w / b;
            let k = arg.tanh();
            let c0_zero_t_over_eps = 4.0 * elliptic_k_ratio(k);
            let c0_over_eps = if t <= 1e-9 * b {
                c0_zero_t_over_eps
            } else {
                let x = t / b;
                let cf_t = (2.0 / PI) * (1.0 / (1.0 - x) + 1.0).ln()
                    - (x / PI) * (1.0 / ((1.0 - x) * (1.0 - x)) - 1.0).max(1e-12).ln();
                let cf_0 = (2.0 / PI) * 2.0_f64.ln();
                let delta_pp = 4.0 * w * t / (b * (b - t));
                let delta_fringe = 4.0 * (cf_t - cf_0);
                c0_zero_t_over_eps + delta_pp + delta_fringe
            };
            let z0_air = ETA0 / c0_over_eps.max(1e-12);

            let c0 = 1.0 / (C0 * z0_air);
            let l_ext = MU0 * EPS0 / c0;
            let c = eps_r * c0;

            let (delta, rs) = skin_depth_and_rs(freq_hz, sigma_cond);
            let t_eff = t.max(1e-9);
            let r_dc = if sigma_cond > 0.0 {
                1.0 / (sigma_cond * w * t_eff)
            } else {
                0.0
            };
            // Dual ground planes carry return current equally (strip + both ground planes).
            let r_hf = 2.0 * rs / w;
            let r = (r_dc * r_dc + r_hf * r_hf).sqrt();
            let l_int = if omega > 0.0 && r_hf > 0.0 { r_hf / omega } else { 0.0 };
            let g = omega * c * tan_d.max(0.0);
            Ok(build_tline_params(freq_hz, r, l_ext + l_int, g, c, c0, delta))
        }

        TlineCrossSection::CoplanarWaveguide {
            w,
            gap,
            h,
            eps_r,
            tan_d,
            sigma_cond,
        } => {
            if w <= 0.0 || gap <= 0.0 || h <= 0.0 || eps_r < 1.0 {
                return Err("CoplanarWaveguide requires w > 0, gap > 0, h > 0, eps_r >= 1".into());
            }
            let a = 0.5 * w;
            let b = 0.5 * w + gap;
            let k0 = a / b;
            let ratio0 = elliptic_k_ratio(k0);

            // Ghione & Naldi (1984) finite-substrate conformal mapping modulus k1.
            let arg_a = PI * a / (2.0 * h);
            let arg_b = PI * b / (2.0 * h);
            let k1 = if arg_b > 50.0 {
                (-(arg_b - arg_a)).exp()
            } else {
                arg_a.sinh() / arg_b.sinh()
            };
            let ratio1 = elliptic_k_ratio(k1);
            let q = (0.5 * ratio1 / ratio0).clamp(0.0, 0.5);
            let eps_eff = 1.0 + q * (eps_r - 1.0);

            let c0 = 4.0 * EPS0 * ratio0;
            let l_ext = MU0 * EPS0 / c0;
            let c = eps_eff * c0;

            let (delta, rs) = skin_depth_and_rs(freq_hz, sigma_cond);
            let r_hf = rs / w * (1.0 + w / (w + 2.0 * gap));
            let r = r_hf;
            let l_int = if omega > 0.0 && r_hf > 0.0 { r_hf / omega } else { 0.0 };
            let tan_d_eff = if eps_r > 1.0 + 1e-12 {
                tan_d.max(0.0) * q * eps_r / eps_eff
            } else {
                tan_d.max(0.0)
            };
            let g = omega * c * tan_d_eff;
            Ok(build_tline_params(freq_hz, r, l_ext + l_int, g, c, c0, delta))
        }

        TlineCrossSection::TwinLead {
            wire_r,
            spacing,
            eps_r,
            tan_d,
            sigma_cond,
        } => {
            if wire_r <= 0.0 || spacing <= 2.0 * wire_r || eps_r <= 0.0 {
                return Err("TwinLead requires wire_r > 0, spacing > 2*wire_r, eps_r > 0".into());
            }
            let ratio = spacing / (2.0 * wire_r);
            let ac = ratio.acosh();
            let c0 = PI * EPS0 / ac;
            let c = eps_r * c0;
            let l_ext = MU0 * EPS0 / c0;

            let (delta, rs) = skin_depth_and_rs(freq_hz, sigma_cond);
            let r_dc = if sigma_cond > 0.0 {
                2.0 / (sigma_cond * PI * wire_r * wire_r)
            } else {
                0.0
            };
            // High-frequency surface resistance with proximity-effect factor.
            let prox = ratio / (ratio * ratio - 1.0).sqrt();
            let r_hf = (rs / (PI * wire_r)) * prox;
            let r = (r_dc * r_dc + r_hf * r_hf).sqrt();
            let l_dc_int = MU0 / (4.0 * PI);
            let l_int = if sigma_cond > 0.0 && omega > 0.0 && r_hf > 0.0 {
                1.0 / ((1.0 / l_dc_int).powi(2) + (omega / r_hf).powi(2)).sqrt()
            } else if sigma_cond > 0.0 {
                l_dc_int
            } else {
                0.0
            };
            let g = omega * c * tan_d.max(0.0);
            Ok(build_tline_params(freq_hz, r, l_ext + l_int, g, c, c0, delta))
        }
    }
}

/// Extracts [`TlineParams`] across a frequency sweep `freqs_hz` [Hz].
pub fn extract_tline_params_sweep(
    xsec: &TlineCrossSection,
    freqs_hz: &[f64],
) -> Result<Vec<TlineParams>, String> {
    freqs_hz.iter().map(|&f| extract_tline_params(xsec, f)).collect()
}

// =================================================================================================
// 2. 1D Frequency-Domain Multi-Section / Tapered Transmission Line (`tl`)
// =================================================================================================

/// Constitutive model of a uniform segment in a cascaded 1D transmission line.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TlineSectionModel {
    /// Frequency-dependent dispersive RLGC extracted from a 2D cross section at every frequency.
    CrossSection(TlineCrossSection),
    /// Direct per-unit-length RLGC parameters ($R$ [$\Omega$/m], $L$ [H/m], $G$ [S/m], $C$ [F/m]).
    Rlgc {
        r_ohm_m: f64,
        l_h_m: f64,
        g_s_m: f64,
        c_f_m: f64,
    },
    /// Specified directly by real characteristic impedance $Z_0$ [$\Omega$], $\varepsilon_{\text{eff}}$,
    /// and attenuation constant $\alpha$ [Np/m].
    Impedance {
        z0_ohm: f64,
        eps_eff: f64,
        alpha_np_m: f64,
    },
}

/// One uniform section of a multi-section or tapered 1D transmission line.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TlineSection {
    /// Physical length $\ell$ [m].
    pub length_m: f64,
    pub model: TlineSectionModel,
}

impl TlineSection {
    /// Evaluates `(z0, gamma, r_ohm_m, g_s_m)` for this section at `freq_hz` [Hz].
    fn eval_at(&self, freq_hz: f64) -> Result<(C64, C64, f64, f64), String> {
        match &self.model {
            TlineSectionModel::CrossSection(xs) => {
                let p = extract_tline_params(xs, freq_hz)?;
                Ok((p.z0, p.gamma, p.r_ohm_m, p.g_s_m))
            }
            TlineSectionModel::Rlgc {
                r_ohm_m,
                l_h_m,
                g_s_m,
                c_f_m,
            } => {
                let p = build_tline_params(freq_hz, *r_ohm_m, *l_h_m, *g_s_m, *c_f_m, *c_f_m, f64::INFINITY);
                Ok((p.z0, p.gamma, *r_ohm_m, *g_s_m))
            }
            TlineSectionModel::Impedance {
                z0_ohm,
                eps_eff,
                alpha_np_m,
            } => {
                let beta = 2.0 * PI * freq_hz * eps_eff.max(1e-12).sqrt() / C0;
                let a = alpha_np_m.max(0.0);
                let z0 = C64::new(z0_ohm.max(1e-12), 0.0);
                let gamma = C64::new(a, beta);
                // Match R/Z0 = G*Z0 = alpha (distortionless partitioning for loss profile).
                Ok((z0, gamma, a * z0.re, a / z0.re))
            }
        }
    }
}

/// Generates `n_sections` uniform stepped segments approximating an exponential impedance taper
/// from `z0_start` to `z0_end` over `total_length_m` [m] (Pozar 2011, §5.8).
pub fn exponential_taper_sections(
    z0_start: f64,
    z0_end: f64,
    total_length_m: f64,
    eps_eff: f64,
    alpha_np_m: f64,
    n_sections: usize,
) -> Vec<TlineSection> {
    let n = n_sections.max(1);
    let dz = total_length_m / n as f64;
    let ln_ratio = (z0_end / z0_start).ln();
    (0..n)
        .map(|k| {
            let frac = (k as f64 + 0.5) / n as f64;
            let zk = z0_start * (frac * ln_ratio).exp();
            TlineSection {
                length_m: dz,
                model: TlineSectionModel::Impedance {
                    z0_ohm: zk,
                    eps_eff,
                    alpha_np_m,
                },
            }
        })
        .collect()
}

/// Configuration for the 1D frequency-domain transmission-line solver (`solve_tline_fd`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TlineFdConfig {
    pub sections: Vec<TlineSection>,
    /// Peak open-circuit source voltage phasor $V_s$ [V] (time-averaged powers use $\frac{1}{2}\operatorname{Re}(V I^*)$).
    pub v_source: C64,
    /// Source internal impedance $Z_s$ [$\Omega$].
    pub z_source: C64,
    /// Load termination impedance $Z_L$ [$\Omega$].
    pub z_load: C64,
    /// Reference impedance $Z_{0,\text{ref}}$ [$\Omega$] for 2-port S-parameter extraction (default `50.0`).
    pub z0_ref_ohm: f64,
    /// Spatial sampling points per section for $V(z), I(z)$ and loss profile $q'(z)$ (at the last sweep frequency).
    pub n_spatial_per_section: usize,
}

/// Solution of the 1D frequency-domain transmission-line sweep.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TlineFdResult {
    pub freqs_hz: Vec<f64>,
    /// 2-port scattering matrices referenced to `z0_ref_ohm`.
    pub s_params: Vec<NPortMatrix>,
    /// Input impedance $Z_{\text{in}}(f)$ [$\Omega$] looking into the terminated line.
    pub z_in: Vec<C64>,
    /// Input reflection coefficient $\Gamma_{\text{in}}(f) = (Z_{\text{in}} - Z_{0,\text{ref}})/(Z_{\text{in}} + Z_{0,\text{ref}})$.
    pub gamma_in: Vec<C64>,
    pub vswr_in: Vec<f64>,
    /// Active power entering the line $P_{\text{in}} = \frac{1}{2}\operatorname{Re}(V_{\text{in}} I_{\text{in}}^*)$ [W].
    pub p_in_w: Vec<f64>,
    /// Active power delivered to the load $P_{\text{load}} = \frac{1}{2}\operatorname{Re}(V_L I_L^*)$ [W].
    pub p_load_w: Vec<f64>,
    /// Active power dissipated inside the line $P_{\text{loss}} = P_{\text{in}} - P_{\text{load}}$ [W] (for thermal coupling).
    pub p_loss_w: Vec<f64>,
    /// Spatial coordinate $z$ [m] along the cascade at `profile_freq_hz`.
    pub profile_z_m: Vec<f64>,
    /// Voltage phasor $V(z)$ [V] at `profile_freq_hz`.
    pub profile_v: Vec<C64>,
    /// Current phasor $I(z)$ [A] at `profile_freq_hz`.
    pub profile_i: Vec<C64>,
    /// Per-unit-length thermal dissipation $q'(z) = \frac{1}{2}(R|I(z)|^2 + G|V(z)|^2)$ [W/m].
    pub profile_loss_w_m: Vec<f64>,
    pub profile_freq_hz: f64,
}

fn section_abcd(z0: C64, gamma: C64, length_m: f64) -> [[C64; 2]; 2] {
    let gl = gamma * length_m;
    let ch = gl.cosh();
    let sh = gl.sinh();
    [[ch, z0 * sh], [sh / z0, ch]]
}

/// Solves a 1D frequency-domain multi-section / tapered lossy transmission line across `freqs_hz`.
pub fn solve_tline_fd(cfg: &TlineFdConfig, freqs_hz: &[f64]) -> Result<TlineFdResult, String> {
    if cfg.sections.is_empty() {
        return Err("solve_tline_fd requires at least one TlineSection".into());
    }
    if freqs_hz.is_empty() {
        return Err("solve_tline_fd requires at least one frequency".into());
    }
    if cfg.z0_ref_ohm <= 0.0 || !cfg.z0_ref_ohm.is_finite() {
        return Err("solve_tline_fd requires positive finite z0_ref_ohm".into());
    }

    let nf = freqs_hz.len();
    let mut s_params = Vec::with_capacity(nf);
    let mut z_in_vec = Vec::with_capacity(nf);
    let mut gamma_in_vec = Vec::with_capacity(nf);
    let mut vswr_in_vec = Vec::with_capacity(nf);
    let mut p_in_w = Vec::with_capacity(nf);
    let mut p_load_w = Vec::with_capacity(nf);
    let mut p_loss_w = Vec::with_capacity(nf);

    let mut profile_z_m = Vec::new();
    let mut profile_v = Vec::new();
    let mut profile_i = Vec::new();
    let mut profile_loss_w_m = Vec::new();
    let profile_freq_hz = *freqs_hz.last().unwrap_or(&0.0);

    for (fi, &f_hz) in freqs_hz.iter().enumerate() {
        let mut sec_props = Vec::with_capacity(cfg.sections.len());
        let mut abcd_tot = [
            [C64::new(1.0, 0.0), C64::new(0.0, 0.0)],
            [C64::new(0.0, 0.0), C64::new(1.0, 0.0)],
        ];
        for sec in &cfg.sections {
            if sec.length_m < 0.0 || !sec.length_m.is_finite() {
                return Err("solve_tline_fd: section length_m must be finite and >= 0".into());
            }
            let (z0, gamma, r_m, g_m) = sec.eval_at(f_hz)?;
            let abcd_k = section_abcd(z0, gamma, sec.length_m);
            abcd_tot = NPortMatrix::cascade_abcd(abcd_tot, abcd_k);
            sec_props.push((z0, gamma, r_m, g_m, sec.length_m));
        }

        let s_mat = NPortMatrix::abcd_to_s(abcd_tot, cfg.z0_ref_ohm, cfg.z0_ref_ohm)?;
        s_params.push(s_mat);

        let a = abcd_tot[0][0];
        let b = abcd_tot[0][1];
        let c = abcd_tot[1][0];
        let d = abcd_tot[1][1];

        let (zin, v_in, i_in, v_l, i_l) = if cfg.z_load.norm() > 1e12 {
            // Open-circuit load limit (I_L = 0, V_in = A V_L, I_in = C V_L).
            let zin = if c.norm() < 1e-30 {
                C64::new(1e15, 0.0)
            } else {
                a / c
            };
            let v_l = cfg.v_source / (a + cfg.z_source * c);
            let i_l = C64::new(0.0, 0.0);
            let v_in = a * v_l;
            let i_in = c * v_l;
            (zin, v_in, i_in, v_l, i_l)
        } else {
            let num = a * cfg.z_load + b;
            let den = c * cfg.z_load + d;
            let zin = if den.norm() < 1e-30 {
                C64::new(1e15, 0.0)
            } else {
                num / den
            };
            // Cancellation-free solve directly for load current I_L:
            // V_s = V_in + Z_s I_in = ((A + Z_s C) Z_L + (B + Z_s D)) I_L.
            let denom_il = (a + cfg.z_source * c) * cfg.z_load + (b + cfg.z_source * d);
            let i_l = cfg.v_source / denom_il;
            let v_l = cfg.z_load * i_l;
            let v_in = a * v_l + b * i_l;
            let i_in = c * v_l + d * i_l;
            (zin, v_in, i_in, v_l, i_l)
        };

        let zref = C64::new(cfg.z0_ref_ohm, 0.0);
        let gam = (zin - zref) / (zin + zref);
        let gm = gam.norm();
        let vswr = if gm >= 1.0 - 1e-12 {
            f64::INFINITY
        } else {
            (1.0 + gm) / (1.0 - gm)
        };

        let pin = 0.5 * (v_in * i_in.conj()).re;
        let pload = 0.5 * (v_l * i_l.conj()).re;
        let ploss = (pin - pload).max(0.0);

        z_in_vec.push(zin);
        gamma_in_vec.push(gam);
        vswr_in_vec.push(vswr);
        p_in_w.push(pin);
        p_load_w.push(pload);
        p_loss_w.push(ploss);

        // Compute spatial profiles V(z), I(z), q'(z) at the final sweep frequency by marching
        // backward from the load (V_L, I_L) through each section to avoid hyperbolic cancellation.
        if fi + 1 == nf {
            let n_sub = cfg.n_spatial_per_section.max(4);
            let total_len: f64 = sec_props.iter().map(|p| p.4).sum();
            let mut z_rev = Vec::new();
            let mut v_rev = Vec::new();
            let mut i_rev = Vec::new();
            let mut q_rev = Vec::new();

            let mut z_end = total_len;
            let mut v_right = v_l;
            let mut i_right = i_l;

            for (sec_idx, &(z0, gamma, r_m, g_m, len_k)) in sec_props.iter().enumerate().rev() {
                let start_j = if sec_idx + 1 == sec_props.len() { 0 } else { 1 };
                for j in start_j..=n_sub {
                    let dist_from_right = len_k * (j as f64 / n_sub as f64);
                    let ab = section_abcd(z0, gamma, dist_from_right);
                    let v_pt = ab[0][0] * v_right + ab[0][1] * i_right;
                    let i_pt = ab[1][0] * v_right + ab[1][1] * i_right;
                    let q_pt = 0.5 * (r_m * i_pt.norm_sqr() + g_m * v_pt.norm_sqr());
                    z_rev.push(z_end - dist_from_right);
                    v_rev.push(v_pt);
                    i_rev.push(i_pt);
                    q_rev.push(q_pt);
                }
                let ab_full = section_abcd(z0, gamma, len_k);
                let v_next = ab_full[0][0] * v_right + ab_full[0][1] * i_right;
                let i_next = ab_full[1][0] * v_right + ab_full[1][1] * i_right;
                v_right = v_next;
                i_right = i_next;
                z_end -= len_k;
            }
            z_rev.reverse();
            v_rev.reverse();
            i_rev.reverse();
            q_rev.reverse();
            profile_z_m = z_rev;
            profile_v = v_rev;
            profile_i = i_rev;
            profile_loss_w_m = q_rev;
        }
    }

    Ok(TlineFdResult {
        freqs_hz: freqs_hz.to_vec(),
        s_params,
        z_in: z_in_vec,
        gamma_in: gamma_in_vec,
        vswr_in: vswr_in_vec,
        p_in_w,
        p_load_w,
        p_loss_w,
        profile_z_m,
        profile_v,
        profile_i,
        profile_loss_w_m,
        profile_freq_hz,
    })
}

// =================================================================================================
// 3. 1D Transient Transmission Line (`tlt`): Bergeron MoC + Telegrapher FDTD
// =================================================================================================

/// Source excitation waveform for 1D transient transmission-line simulation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TlineWaveform {
    /// Smooth raised-cosine step from `0` to `amplitude_v` over `[t_delay_s, t_delay_s + t_rise_s]`.
    Step {
        amplitude_v: f64,
        t_delay_s: f64,
        t_rise_s: f64,
    },
    /// Gaussian pulse $A \exp\left(-\frac{(t - t_c)^2}{2\sigma^2}\right)$.
    GaussianPulse {
        amplitude_v: f64,
        t_center_s: f64,
        sigma_s: f64,
    },
    /// Gaussian-enveloped RF sine burst $A \exp\left(-\frac{(t - t_c)^2}{2\sigma^2}\right) \sin(2\pi f (t - t_c))$.
    ModulatedSine {
        amplitude_v: f64,
        freq_hz: f64,
        t_center_s: f64,
        sigma_s: f64,
    },
    /// Non-return-to-zero pseudo-random binary sequence with smooth edge transitions `t_rise_s`.
    Prbs {
        amplitude_v: f64,
        bit_rate_bps: f64,
        t_rise_s: f64,
        /// Sequence of `0`/`1` bits (defaults to a 15-bit PRBS-4 pattern if empty).
        bits: Vec<u8>,
    },
}

const DEFAULT_PRBS4: [u8; 15] = [1, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0];

impl TlineWaveform {
    /// Evaluates open-circuit source voltage $V_s(t)$ [V] at time `t_s` [s].
    pub fn eval(&self, t_s: f64) -> f64 {
        match self {
            Self::Step {
                amplitude_v,
                t_delay_s,
                t_rise_s,
            } => {
                if t_s <= *t_delay_s {
                    0.0
                } else if *t_rise_s <= 1e-18 || t_s >= t_delay_s + t_rise_s {
                    *amplitude_v
                } else {
                    let u = (t_s - t_delay_s) / t_rise_s;
                    amplitude_v * 0.5 * (1.0 - (PI * u).cos())
                }
            }
            Self::GaussianPulse {
                amplitude_v,
                t_center_s,
                sigma_s,
            } => {
                let s = sigma_s.max(1e-18);
                let u = (t_s - t_center_s) / s;
                amplitude_v * (-0.5 * u * u).exp()
            }
            Self::ModulatedSine {
                amplitude_v,
                freq_hz,
                t_center_s,
                sigma_s,
            } => {
                let s = sigma_s.max(1e-18);
                let dt = t_s - t_center_s;
                let u = dt / s;
                amplitude_v * (-0.5 * u * u).exp() * (2.0 * PI * freq_hz * dt).sin()
            }
            Self::Prbs {
                amplitude_v,
                bit_rate_bps,
                t_rise_s,
                bits,
            } => {
                if t_s < 0.0 || *bit_rate_bps <= 0.0 {
                    return 0.0;
                }
                let seq: &[u8] = if bits.is_empty() { &DEFAULT_PRBS4 } else { bits.as_slice() };
                let t_bit = 1.0 / bit_rate_bps;
                let idx_f = (t_s / t_bit).floor();
                let idx = (idx_f as usize) % seq.len();
                let prev_val = if idx_f < 1.0 {
                    0.0
                } else if seq[((idx_f as usize) - 1) % seq.len()] != 0 {
                    *amplitude_v
                } else {
                    0.0
                };
                let cur_val = if seq[idx] != 0 { *amplitude_v } else { 0.0 };
                let t_local = t_s - idx_f * t_bit;
                let tr = t_rise_s.min(0.5 * t_bit);
                if tr <= 1e-18 || t_local >= tr {
                    cur_val
                } else {
                    let u = t_local / tr;
                    prev_val + (cur_val - prev_val) * 0.5 * (1.0 - (PI * u).cos())
                }
            }
        }
    }
}

/// Linear or nonlinear termination load at the far end ($z = \ell$) of a transient transmission line.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum TlineTransientLoad {
    Open,
    Short,
    Resistor {
        r_ohm: f64,
    },
    Capacitor {
        c_f: f64,
    },
    Inductor {
        l_h: f64,
    },
    /// Nonlinear Shockley diode termination $I_D = I_s (\exp((V - R_s I_D)/(n V_T)) - 1)$.
    Diode {
        i_sat_a: f64,
        n_ideality: f64,
        v_thermal_v: f64,
        r_series_ohm: f64,
    },
}

/// Evaluates Shockley diode `(I_D(V), dI_D/dV)` with overflow-safe linear continuation above $40 n V_T$.
fn eval_shockley_diode(v: f64, i_sat: f64, n_id: f64, v_t: f64, r_series: f64) -> (f64, f64) {
    let nvt = (n_id.max(0.1) * v_t.max(1e-4)).max(1e-4);
    let i_s = i_sat.max(1e-18);
    let exp_lim = 40.0_f64;

    let intrinsic = |vd: f64| -> (f64, f64) {
        let x = vd / nvt;
        if x > exp_lim {
            let e_max = exp_lim.exp();
            let g_max = (i_s / nvt) * e_max;
            let i_max = i_s * (e_max - 1.0);
            (i_max + g_max * (vd - exp_lim * nvt), g_max)
        } else if x < -exp_lim {
            (-i_s, 1e-15)
        } else {
            let ex = x.exp();
            (i_s * (ex - 1.0), (i_s / nvt) * ex)
        }
    };

    if r_series <= 1e-12 {
        return intrinsic(v);
    }
    // Solve implicit vd + r_series * I_intr(vd) = v via safeguarded Newton iteration.
    let mut vd = v.clamp(-10.0, exp_lim * nvt);
    for _ in 0..30 {
        let (id, gd) = intrinsic(vd);
        let f = vd + r_series * id - v;
        let df = 1.0 + r_series * gd;
        let step = f / df;
        vd -= step.clamp(-5.0 * nvt, 5.0 * nvt);
        if step.abs() < 1e-13 * (1.0 + vd.abs()) {
            break;
        }
    }
    let (id, gd) = intrinsic(vd);
    let g_eff = gd / (1.0 + r_series * gd);
    (id, g_eff)
}

/// Output of a 1D transient transmission-line simulation (Bergeron or Telegrapher FDTD).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TlineTransientResult {
    pub times_s: Vec<f64>,
    /// Near-end (TDR) port voltage $V(0, t)$ [V].
    pub v_in_v: Vec<f64>,
    /// Far-end load voltage $V(\ell, t)$ [V].
    pub v_load_v: Vec<f64>,
    /// Current entering port A $I(0, t)$ [A].
    pub i_in_a: Vec<f64>,
    /// Current delivered into the load at port B $I_{\text{load}}(t)$ [A].
    pub i_load_a: Vec<f64>,
    /// Spatial coordinate grid $z$ [m] (populated for FDTD; `[0, length]` for Bergeron).
    pub z_m: Vec<f64>,
    /// Final spatial voltage profile $V(z, t_{\text{end}})$ [V].
    pub final_v_v: Vec<f64>,
    /// Final spatial current profile $I(z, t_{\text{end}})$ [A].
    pub final_i_a: Vec<f64>,
    /// Time step $\Delta t$ [s].
    pub dt_s: f64,
    /// CFL Courant number $v_{\max}\Delta t / \Delta z$ (`1.0` for exact Bergeron).
    pub cfl: f64,
}

// -------------------------------------------------------------------------------------------------
// Solver A: Exact Bergeron / Method of Characteristics (`BergeronLine`)
// -------------------------------------------------------------------------------------------------

/// Exact Bergeron / Method-of-Characteristics transmission-line transient model with fractional-step
/// linear history interpolation and circuit-ready Norton companion interface.
///
/// Couples directly to linear/nonlinear MNA circuit engines (`el_*`) via [`Self::norton_companion`]:
/// $$I_a(t) = G_{\text{eq}} V_a(t) + I_{\text{hist},a}(t), \qquad
///   I_b(t) = G_{\text{eq}} V_b(t) + I_{\text{hist},b}(t),$$
/// where both $I_a$ and $I_b$ are defined positive *entering* the transmission line.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BergeronLine {
    /// Characteristic impedance $Z_0$ [$\Omega$].
    pub z0_ohm: f64,
    /// One-way propagation delay $\tau = \ell / v$ [s].
    pub delay_s: f64,
    /// One-way amplitude attenuation factor $k_{\text{att}} = e^{-\alpha\ell} \in (0, 1]$.
    pub atten_factor: f64,
    /// Time-ordered history of `(t_s, w_a, w_b)` where $w = G_{\text{eq}} V + I$.
    history: VecDeque<(f64, f64, f64)>,
}

impl BergeronLine {
    /// Creates a lossless (`attenuation_np = 0`) or distortionless (`attenuation_np = alpha * length`)
    /// Bergeron line with characteristic impedance `z0_ohm` [$\Omega$] and one-way delay `delay_s` [s].
    pub fn new(z0_ohm: f64, delay_s: f64, attenuation_np: f64) -> Result<Self, String> {
        if !z0_ohm.is_finite() || z0_ohm <= 0.0 {
            return Err("BergeronLine requires positive finite z0_ohm".into());
        }
        if !delay_s.is_finite() || delay_s <= 0.0 {
            return Err("BergeronLine requires positive finite delay_s".into());
        }
        if !attenuation_np.is_finite() || attenuation_np < 0.0 {
            return Err("BergeronLine requires non-negative finite attenuation_np".into());
        }
        Ok(Self {
            z0_ohm,
            delay_s,
            atten_factor: (-attenuation_np).exp(),
            history: VecDeque::new(),
        })
    }

    /// Constructs a Bergeron line from physical length $\ell$ [m], $L$ [H/m], $C$ [F/m], and
    /// distortionless attenuation constant $\alpha$ [Np/m].
    pub fn from_rlgc_distortionless(
        length_m: f64,
        l_h_m: f64,
        c_f_m: f64,
        alpha_np_m: f64,
    ) -> Result<Self, String> {
        if length_m <= 0.0 || l_h_m <= 0.0 || c_f_m <= 0.0 {
            return Err("from_rlgc_distortionless requires positive length_m, l_h_m, c_f_m".into());
        }
        let z0 = (l_h_m / c_f_m).sqrt();
        let delay = length_m * (l_h_m * c_f_m).sqrt();
        Self::new(z0, delay, alpha_np_m.max(0.0) * length_m)
    }

    /// Clears the traveling-wave history buffer.
    pub fn reset(&mut self) {
        self.history.clear();
    }

    /// Equivalent Norton conductance $G_{\text{eq}} = 1 / Z_0$ [S] seen at each port.
    #[inline]
    pub fn g_eq(&self) -> f64 {
        1.0 / self.z0_ohm
    }

    /// Linearly interpolates `(w_a, w_b)` at delayed time `t_query = t_s - delay_s`.
    fn sample_history(&self, t_query: f64) -> (f64, f64) {
        let Some(&(t_first, wa_first, wb_first)) = self.history.front() else {
            return (0.0, 0.0);
        };
        if t_query < t_first {
            // Line is quiescent prior to the first committed timestamp.
            return (0.0, 0.0);
        }
        if (t_query - t_first).abs() <= 1e-18 || self.history.len() == 1 {
            return (wa_first, wb_first);
        }
        let Some(&(t_last, wa_last, wb_last)) = self.history.back() else {
            return (0.0, 0.0);
        };
        if t_query >= t_last {
            return (wa_last, wb_last);
        }
        // Binary search in time-ordered VecDeque.
        let mut lo = 0usize;
        let mut hi = self.history.len() - 1;
        while lo + 1 < hi {
            let mid = (lo + hi) / 2;
            if self.history[mid].0 <= t_query {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let (t0, wa0, wb0) = self.history[lo];
        let (t1, wa1, wb1) = self.history[hi];
        let dt = (t1 - t0).max(1e-30);
        let alpha = ((t_query - t0) / dt).clamp(0.0, 1.0);
        (wa0 + alpha * (wa1 - wa0), wb0 + alpha * (wb1 - wb0))
    }

    /// Returns the exact Norton companion `(g_eq, i_hist_a, i_hist_b)` at simulation time `t_s` [s].
    ///
    /// Stamp into an MNA circuit as:
    /// - Port A: conductance `g_eq` to reference + current source `i_hist_a` leaving port A into reference
    ///   (so current entering line is $I_a = g_{\text{eq}} V_a + I_{\text{hist},a}$).
    /// - Port B: conductance `g_eq` to reference + current source `i_hist_b` leaving port B into reference
    ///   (so current entering line is $I_b = g_{\text{eq}} V_b + I_{\text{hist},b}$).
    pub fn norton_companion(&self, t_s: f64) -> (f64, f64, f64) {
        let t_query = t_s - self.delay_s;
        let (wa_delayed, wb_delayed) = self.sample_history(t_query);
        let i_hist_a = -self.atten_factor * wb_delayed;
        let i_hist_b = -self.atten_factor * wa_delayed;
        (self.g_eq(), i_hist_a, i_hist_b)
    }

    /// Commits accepted port voltages and currents (`i_a`, `i_b` positive *entering* the line) at
    /// time `t_s` [s] and prunes expired history entries.
    pub fn commit_step(&mut self, t_s: f64, v_a: f64, i_a: f64, v_b: f64, i_b: f64) {
        let g = self.g_eq();
        let wa = g * v_a + i_a;
        let wb = g * v_b + i_b;
        if let Some(back) = self.history.back_mut() {
            if (back.0 - t_s).abs() < 1e-18 {
                *back = (t_s, wa, wb);
                return;
            }
        }
        self.history.push_back((t_s, wa, wb));
        // Keep one sample older than (t_s - delay_s) for exact fractional-step interpolation.
        let cutoff = t_s - self.delay_s;
        while self.history.len() > 2 && self.history[1].0 < cutoff {
            self.history.pop_front();
        }
    }
}

/// Simulates a [`BergeronLine`] driven by `(waveform, r_source_ohm)` into a linear or nonlinear
/// [`TlineTransientLoad`] over `[0, t_end_s]` with fixed step `dt_s < line.delay_s`.
pub fn run_bergeron_transient(
    line: &mut BergeronLine,
    waveform: &TlineWaveform,
    r_source_ohm: f64,
    load: &TlineTransientLoad,
    t_end_s: f64,
    dt_s: f64,
) -> Result<TlineTransientResult, String> {
    if dt_s <= 0.0 || !dt_s.is_finite() || t_end_s <= 0.0 || !t_end_s.is_finite() {
        return Err("run_bergeron_transient requires positive finite dt_s and t_end_s".into());
    }
    if dt_s >= line.delay_s {
        return Err(format!(
            "run_bergeron_transient requires dt_s ({dt_s:.3e}) < delay_s ({:.3e})",
            line.delay_s
        ));
    }
    line.reset();
    let n_steps = (t_end_s / dt_s).ceil() as usize;
    let mut times_s = Vec::with_capacity(n_steps + 1);
    let mut v_in_v = Vec::with_capacity(n_steps + 1);
    let mut v_load_v = Vec::with_capacity(n_steps + 1);
    let mut i_in_a = Vec::with_capacity(n_steps + 1);
    let mut i_load_a = Vec::with_capacity(n_steps + 1);

    let mut v_b_prev = 0.0_f64;
    let mut i_load_prev = 0.0_f64;

    for step in 0..=n_steps {
        let t = step as f64 * dt_s;
        let (g_eq, i_hist_a, i_hist_b) = line.norton_companion(t);

        // Port A: Thevenin source (V_s(t), R_s) connected to Norton (g_eq, i_hist_a).
        let vs = waveform.eval(t);
        let (v_a, i_a) = if r_source_ohm <= 1e-12 {
            let va = vs;
            let ia = g_eq * va + i_hist_a;
            (va, ia)
        } else {
            let g_s = 1.0 / r_source_ohm;
            let va = (g_s * vs - i_hist_a) / (g_eq + g_s);
            let ia = g_s * (vs - va);
            (va, ia)
        };

        // Port B: Load KCL: I_load(V_b) + g_eq * V_b + i_hist_b = 0, with I_b = -I_load.
        let (v_b, i_load) = match *load {
            TlineTransientLoad::Open => (-i_hist_b / g_eq, 0.0),
            TlineTransientLoad::Short => (0.0, -i_hist_b),
            TlineTransientLoad::Resistor { r_ohm } => {
                let g_l = 1.0 / r_ohm.max(1e-12);
                let vb = -i_hist_b / (g_eq + g_l);
                (vb, vb * g_l)
            }
            TlineTransientLoad::Capacitor { c_f } => {
                let g_c = 2.0 * c_f.max(0.0) / dt_s;
                let vb = (-i_hist_b + g_c * v_b_prev + i_load_prev) / (g_eq + g_c);
                let il = g_c * (vb - v_b_prev) - i_load_prev;
                (vb, il)
            }
            TlineTransientLoad::Inductor { l_h } => {
                let g_ind = dt_s / (2.0 * l_h.max(1e-18));
                let vb = (-i_hist_b - i_load_prev - g_ind * v_b_prev) / (g_eq + g_ind);
                let il = i_load_prev + g_ind * (vb + v_b_prev);
                (vb, il)
            }
            TlineTransientLoad::Diode {
                i_sat_a,
                n_ideality,
                v_thermal_v,
                r_series_ohm,
            } => {
                let mut vb = v_b_prev;
                let nvt = (n_ideality.max(0.1) * v_thermal_v.max(1e-4)).max(1e-4);
                for _ in 0..40 {
                    let (id, gd) =
                        eval_shockley_diode(vb, i_sat_a, n_ideality, v_thermal_v, r_series_ohm);
                    let f = g_eq * vb + i_hist_b + id;
                    let df = g_eq + gd;
                    let step_v = f / df;
                    vb -= step_v.clamp(-5.0 * nvt, 5.0 * nvt);
                    if step_v.abs() < 1e-13 * (1.0 + vb.abs()) {
                        break;
                    }
                }
                let (id, _) = eval_shockley_diode(vb, i_sat_a, n_ideality, v_thermal_v, r_series_ohm);
                (vb, id)
            }
        };

        let i_b = -i_load;
        line.commit_step(t, v_a, i_a, v_b, i_b);
        v_b_prev = v_b;
        i_load_prev = i_load;

        times_s.push(t);
        v_in_v.push(v_a);
        v_load_v.push(v_b);
        i_in_a.push(i_a);
        i_load_a.push(i_load);
    }

    let v_a_end = *v_in_v.last().unwrap_or(&0.0);
    let v_b_end = *v_load_v.last().unwrap_or(&0.0);
    let i_a_end = *i_in_a.last().unwrap_or(&0.0);
    let i_b_end = *i_load_a.last().unwrap_or(&0.0);
    Ok(TlineTransientResult {
        times_s,
        v_in_v,
        v_load_v,
        i_in_a,
        i_load_a,
        z_m: vec![0.0, line.delay_s * C0],
        final_v_v: vec![v_a_end, v_b_end],
        final_i_a: vec![i_a_end, i_b_end],
        dt_s,
        cfl: 1.0,
    })
}

// -------------------------------------------------------------------------------------------------
// Solver B: 1D Telegrapher FDTD (`run_tline_fdtd_transient`)
// -------------------------------------------------------------------------------------------------

/// Per-unit-length RLGC properties of one spatial cell in the 1D Telegrapher FDTD solver.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TlineFdtdCell {
    pub r_ohm_m: f64,
    pub l_h_m: f64,
    pub g_s_m: f64,
    pub c_f_m: f64,
}

/// Configuration for the 1D Telegrapher FDTD leapfrog transient solver.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TlineFdtdConfig {
    /// Total transmission-line length $\ell$ [m].
    pub length_m: f64,
    /// Spatially varying cell parameters (length `n_cells >= 2`).
    pub cells: Vec<TlineFdtdCell>,
    pub waveform: TlineWaveform,
    /// Source internal series resistance $R_s$ [$\Omega$] (`0.0` for ideal voltage source).
    pub r_source_ohm: f64,
    pub load: TlineTransientLoad,
    /// Total simulation duration $t_{\text{end}}$ [s].
    pub t_end_s: f64,
    /// Courant stability factor $\in (0, 1]$ (default `0.95`; `1.0` is magic time step for lossless uniform lines).
    pub cfl_factor: f64,
}

impl TlineFdtdConfig {
    /// Creates a uniform 1D Telegrapher FDTD configuration with `n_cells` cells.
    pub fn uniform(
        length_m: f64,
        n_cells: usize,
        r_ohm_m: f64,
        l_h_m: f64,
        g_s_m: f64,
        c_f_m: f64,
        waveform: TlineWaveform,
        r_source_ohm: f64,
        load: TlineTransientLoad,
        t_end_s: f64,
    ) -> Self {
        Self {
            length_m,
            cells: vec![
                TlineFdtdCell {
                    r_ohm_m,
                    l_h_m,
                    g_s_m,
                    c_f_m,
                };
                n_cells.max(4)
            ],
            waveform,
            r_source_ohm,
            load,
            t_end_s,
            cfl_factor: 0.98,
        }
    }
}

/// Runs the 1D staggered leapfrog Telegrapher FDTD solver with spatially varying $(R, L, G, C)$,
/// arbitrary source waveform, and linear/nonlinear load termination.
///
/// Returns time-domain TDR reflection $V(0, t)$, far-end load voltage $V(\ell, t)$, terminal
/// currents, and final spatial profiles $V(z, t_{\text{end}}), I(z, t_{\text{end}})$.
pub fn run_tline_fdtd_transient(cfg: &TlineFdtdConfig) -> Result<TlineTransientResult, String> {
    let nz = cfg.cells.len();
    if nz < 2 || cfg.length_m <= 0.0 || !cfg.length_m.is_finite() {
        return Err("run_tline_fdtd_transient requires length_m > 0 and at least 2 cells".into());
    }
    if cfg.t_end_s <= 0.0 || !cfg.t_end_s.is_finite() {
        return Err("run_tline_fdtd_transient requires positive finite t_end_s".into());
    }
    let cfl = cfg.cfl_factor.clamp(0.05, 1.0);
    let dz = cfg.length_m / nz as f64;

    let mut v_max = 0.0_f64;
    for (k, cell) in cfg.cells.iter().enumerate() {
        if cell.l_h_m <= 0.0 || cell.c_f_m <= 0.0 || cell.r_ohm_m < 0.0 || cell.g_s_m < 0.0 {
            return Err(format!("FDTD cell {k} has invalid RLGC parameters"));
        }
        let v_cell = 1.0 / (cell.l_h_m * cell.c_f_m).sqrt();
        if v_cell > v_max {
            v_max = v_cell;
        }
    }
    let dt = cfl * dz / v_max;
    let n_steps = (cfg.t_end_s / dt).ceil() as usize;

    // Precompute semi-implicit update coefficients for currents (cells 0..nz) and nodes (0..=nz).
    let mut c_i1 = vec![0.0_f64; nz];
    let mut c_i2 = vec![0.0_f64; nz];
    for k in 0..nz {
        let d_i = cfg.cells[k].l_h_m / dt + 0.5 * cfg.cells[k].r_ohm_m;
        c_i1[k] = (cfg.cells[k].l_h_m / dt - 0.5 * cfg.cells[k].r_ohm_m) / d_i;
        c_i2[k] = 1.0 / (dz * d_i);
    }

    // Node capacitance/conductance averaged from neighboring half-cells.
    let mut c_node = vec![0.0_f64; nz + 1];
    let mut g_node = vec![0.0_f64; nz + 1];
    c_node[0] = cfg.cells[0].c_f_m;
    g_node[0] = cfg.cells[0].g_s_m;
    for k in 1..nz {
        c_node[k] = 0.5 * (cfg.cells[k - 1].c_f_m + cfg.cells[k].c_f_m);
        g_node[k] = 0.5 * (cfg.cells[k - 1].g_s_m + cfg.cells[k].g_s_m);
    }
    c_node[nz] = cfg.cells[nz - 1].c_f_m;
    g_node[nz] = cfg.cells[nz - 1].g_s_m;

    let mut c_v1 = vec![0.0_f64; nz + 1];
    let mut c_v2 = vec![0.0_f64; nz + 1];
    for k in 1..nz {
        let d_v = c_node[k] / dt + 0.5 * g_node[k];
        c_v1[k] = (c_node[k] / dt - 0.5 * g_node[k]) / d_v;
        c_v2[k] = 1.0 / (dz * d_v);
    }

    let c_half_0 = 0.5 * c_node[0] * dz;
    let g_half_0 = 0.5 * g_node[0] * dz;
    let c_half_n = 0.5 * c_node[nz] * dz;
    let g_half_n = 0.5 * g_node[nz] * dz;

    let mut v = vec![0.0_f64; nz + 1];
    let mut i_half = vec![0.0_f64; nz];
    let mut i_load_state = 0.0_f64;

    let mut times_s = Vec::with_capacity(n_steps + 1);
    let mut v_in_v = Vec::with_capacity(n_steps + 1);
    let mut v_load_v = Vec::with_capacity(n_steps + 1);
    let mut i_in_a = Vec::with_capacity(n_steps + 1);
    let mut i_load_a = Vec::with_capacity(n_steps + 1);

    times_s.push(0.0);
    v_in_v.push(0.0);
    v_load_v.push(0.0);
    i_in_a.push(0.0);
    i_load_a.push(0.0);

    for n in 0..n_steps {
        let t_half = (n as f64 + 0.5) * dt;
        let t_next = (n as f64 + 1.0) * dt;

        // 1. Update staggered currents I_{k+1/2}^{n+1/2} from V^n.
        for k in 0..nz {
            i_half[k] = c_i1[k] * i_half[k] - c_i2[k] * (v[k + 1] - v[k]);
        }

        // 2. Update interior node voltages V_k^{n+1} from I^{n+1/2}.
        for k in 1..nz {
            v[k] = c_v1[k] * v[k] - c_v2[k] * (i_half[k] - i_half[k - 1]);
        }

        // 3. Source boundary at node 0.
        let v0_old = v[0];
        let i_in_cur;
        if cfg.r_source_ohm <= 1e-12 {
            v[0] = cfg.waveform.eval(t_next);
            i_in_cur = i_half[0] + c_half_0 * (v[0] - v0_old) / dt + g_half_0 * 0.5 * (v[0] + v0_old);
        } else {
            let g_s = 1.0 / cfg.r_source_ohm;
            let vs_half = cfg.waveform.eval(t_half);
            let lhs = c_half_0 / dt + 0.5 * (g_half_0 + g_s);
            let rhs = (c_half_0 / dt - 0.5 * (g_half_0 + g_s)) * v0_old + g_s * vs_half - i_half[0];
            v[0] = rhs / lhs;
            i_in_cur = g_s * (vs_half - 0.5 * (v[0] + v0_old));
        }

        // 4. Load boundary at node nz.
        let vn_old = v[nz];
        let i_arr = i_half[nz - 1];
        let i_load_cur = match cfg.load {
            TlineTransientLoad::Open => {
                let lhs = c_half_n / dt + 0.5 * g_half_n;
                let rhs = (c_half_n / dt - 0.5 * g_half_n) * vn_old + i_arr;
                v[nz] = rhs / lhs;
                0.0
            }
            TlineTransientLoad::Short => {
                v[nz] = 0.0;
                i_arr
            }
            TlineTransientLoad::Resistor { r_ohm } => {
                let g_l = 1.0 / r_ohm.max(1e-12);
                let lhs = c_half_n / dt + 0.5 * (g_half_n + g_l);
                let rhs = (c_half_n / dt - 0.5 * (g_half_n + g_l)) * vn_old + i_arr;
                v[nz] = rhs / lhs;
                0.5 * (v[nz] + vn_old) * g_l
            }
            TlineTransientLoad::Capacitor { c_f } => {
                let c_tot = c_half_n + c_f.max(0.0);
                let lhs = c_tot / dt + 0.5 * g_half_n;
                let rhs = (c_tot / dt - 0.5 * g_half_n) * vn_old + i_arr;
                v[nz] = rhs / lhs;
                c_f.max(0.0) * (v[nz] - vn_old) / dt
            }
            TlineTransientLoad::Inductor { l_h } => {
                // Trapezoidal companion: I_L^{n+1} = I_L^n + dt/(2L)*(V^{n+1} + V^n),
                // I_load^{n+1/2} = I_L^n + dt/(4L)*(V^{n+1} + V^n).
                let g_l_half = dt / (4.0 * l_h.max(1e-18));
                let lhs = c_half_n / dt + 0.5 * g_half_n + g_l_half;
                let rhs = (c_half_n / dt - 0.5 * g_half_n - g_l_half) * vn_old + i_arr - i_load_state;
                v[nz] = rhs / lhs;
                let i_l_next = i_load_state + 2.0 * g_l_half * (v[nz] + vn_old);
                let i_mid = 0.5 * (i_load_state + i_l_next);
                i_load_state = i_l_next;
                i_mid
            }
            TlineTransientLoad::Diode {
                i_sat_a,
                n_ideality,
                v_thermal_v,
                r_series_ohm,
            } => {
                // L-stable implicit backward-Euler diode evaluation I_D(V_N^{n+1}) solved by Newton–Raphson.
                let a_coeff = c_half_n / dt + 0.5 * g_half_n;
                let b_rhs = (c_half_n / dt - 0.5 * g_half_n) * vn_old + i_arr;
                let nvt = (n_ideality.max(0.1) * v_thermal_v.max(1e-4)).max(1e-4);
                let mut vn_new = vn_old;
                for _ in 0..40 {
                    let (id, gd) =
                        eval_shockley_diode(vn_new, i_sat_a, n_ideality, v_thermal_v, r_series_ohm);
                    let f = a_coeff * vn_new + id - b_rhs;
                    let df = a_coeff + gd;
                    let step_v = f / df;
                    vn_new -= step_v.clamp(-5.0 * nvt, 5.0 * nvt);
                    if step_v.abs() < 1e-13 * (1.0 + vn_new.abs()) {
                        break;
                    }
                }
                v[nz] = vn_new;
                let (id, _) =
                    eval_shockley_diode(vn_new, i_sat_a, n_ideality, v_thermal_v, r_series_ohm);
                id
            }
        };

        times_s.push(t_next);
        v_in_v.push(v[0]);
        v_load_v.push(v[nz]);
        i_in_a.push(i_in_cur);
        i_load_a.push(i_load_cur);
    }

    let z_m: Vec<f64> = (0..=nz).map(|k| k as f64 * dz).collect();
    // Interpolate staggered currents to nodes for clean spatial profile output.
    let mut final_i_a = vec![0.0_f64; nz + 1];
    final_i_a[0] = i_half[0];
    for k in 1..nz {
        final_i_a[k] = 0.5 * (i_half[k - 1] + i_half[k]);
    }
    final_i_a[nz] = i_half[nz - 1];

    Ok(TlineTransientResult {
        times_s,
        v_in_v,
        v_load_v,
        i_in_a,
        i_load_a,
        z_m,
        final_v_v: v,
        final_i_a,
        dt_s: dt,
        cfl,
    })
}

// =================================================================================================
// Unit Tests
// =================================================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coax_analytic_and_fem2d_agree_on_50_ohm() {
        let r_in = 1.0e-3;
        let r_out = r_in * (50.0 * 2.0 * PI / ETA0).exp(); // exact 50 ohm in vacuum
        let p_an = extract_tline_params(
            &TlineCrossSection::Coaxial {
                r_inner: r_in,
                r_outer: r_out,
                eps_r: 1.0,
                tan_d: 0.0,
                sigma_cond: 0.0,
            },
            1.0e9,
        )
        .unwrap();
        assert!((p_an.z0.re - 50.0).abs() < 1e-6);

        let p_fem = extract_tline_params(
            &TlineCrossSection::CoaxialFem2d {
                r_inner: r_in,
                r_outer: r_out,
                eps_r: 2.25,
                tan_d: 0.001,
                sigma_cond: 5.8e7,
                n_radial: 24,
                n_theta: 72,
            },
            2.0e9,
        )
        .unwrap();
        let z0_exact = 50.0 / 2.25_f64.sqrt();
        assert!((p_fem.z0.re - z0_exact).abs() / z0_exact < 0.01);
        assert!((p_fem.eps_eff - 2.25).abs() < 0.02);
    }

    #[test]
    fn microstrip_stripline_cpw_twinlead_sanity() {
        // 50-ohm microstrip on FR-4 (eps_r=4.4, h=1.6 mm, w=3.06 mm)
        let ms = extract_tline_params(
            &TlineCrossSection::Microstrip {
                w: 3.06e-3,
                h: 1.6e-3,
                t: 35e-6,
                eps_r: 4.4,
                tan_d: 0.02,
                sigma_cond: 5.8e7,
            },
            1.0e9,
        )
        .unwrap();
        assert!((ms.z0.re - 50.0).abs() < 2.0);
        assert!(ms.eps_eff > 3.0 && ms.eps_eff < 4.4);
        assert!(ms.alpha_np_m > 0.0);

        // 50-ohm stripline (eps_r=4.0, w/b = 0.5)
        let sl = extract_tline_params(
            &TlineCrossSection::Stripline {
                w: 1.0e-3,
                b: 2.0e-3,
                t: 0.0,
                eps_r: 4.0,
                tan_d: 0.0,
                sigma_cond: 0.0,
            },
            1.0e9,
        )
        .unwrap();
        assert!((sl.z0.re - 50.1).abs() < 0.5);

        // CPW on thick substrate
        let cpw = extract_tline_params(
            &TlineCrossSection::CoplanarWaveguide {
                w: 1.0e-3,
                gap: 0.4e-3,
                h: 10.0e-3,
                eps_r: 9.8,
                tan_d: 0.0002,
                sigma_cond: 5.8e7,
            },
            2.0e9,
        )
        .unwrap();
        assert!(cpw.z0.re > 35.0 && cpw.z0.re < 75.0);
        assert!((cpw.eps_eff - 5.4).abs() < 0.2);

        // 300-ohm twin-lead
        let tl = extract_tline_params(
            &TlineCrossSection::TwinLead {
                wire_r: 0.5e-3,
                spacing: 6.132e-3,
                eps_r: 1.0,
                tan_d: 0.0,
                sigma_cond: 0.0,
            },
            100.0e6,
        )
        .unwrap();
        assert!((tl.z0.re - 300.0).abs() < 1.0);
    }

    #[test]
    fn tline_fd_power_balance_and_quarter_wave() {
        let f0 = 1.0e9;
        let lam_4 = C0 / (4.0 * f0);
        let cfg = TlineFdConfig {
            sections: vec![TlineSection {
                length_m: lam_4,
                model: TlineSectionModel::Impedance {
                    z0_ohm: 70.710_678_118_654_76,
                    eps_eff: 1.0,
                    alpha_np_m: 0.0,
                },
            }],
            v_source: C64::new(10.0, 0.0),
            z_source: C64::new(50.0, 0.0),
            z_load: C64::new(100.0, 0.0),
            z0_ref_ohm: 50.0,
            n_spatial_per_section: 16,
        };
        let res = solve_tline_fd(&cfg, &[f0]).unwrap();
        assert!((res.z_in[0] - C64::new(50.0, 0.0)).norm() < 1e-10);
        assert!(res.p_loss_w[0].abs() < 1e-12);
        // Matched source (10 V peak, 50 ohm): available power = V^2 / (8 R_s) = 100 / 400 = 0.25 W.
        assert!((res.p_load_w[0] - 0.25).abs() < 1e-12);
    }

    #[test]
    fn bergeron_and_fdtd_agree_on_tdr_step_reflection() {
        // 50-ohm lossless line, delay tau = 1 ns (length = 0.3 m in air), open load, matched source.
        // V_s = 2 V step => V_in = 1 V for 0 < t < 2 ns, jumps to 2 V at t = 2 ns; V_load jumps to 2 V at t = 1 ns.
        let z0 = 50.0;
        let len = 0.3;
        let c_m = 1.0 / (C0 * z0);
        let l_m = z0 / C0;
        let wf = TlineWaveform::Step {
            amplitude_v: 2.0,
            t_delay_s: 0.1e-9,
            t_rise_s: 0.15e-9,
        };

        let mut berg = BergeronLine::from_rlgc_distortionless(len, l_m, c_m, 0.0).unwrap();
        let rb = run_bergeron_transient(
            &mut berg,
            &wf,
            50.0,
            &TlineTransientLoad::Open,
            3.5e-9,
            0.01e-9,
        )
        .unwrap();

        let fdtd_cfg = TlineFdtdConfig::uniform(
            len,
            100,
            0.0,
            l_m,
            0.0,
            c_m,
            wf,
            50.0,
            TlineTransientLoad::Open,
            3.5e-9,
        );
        let rf = run_tline_fdtd_transient(&fdtd_cfg).unwrap();

        // At t = 3.0 ns (well after round trip 2*tau = 2.0 ns), both V_in and V_load settle to 2.0 V.
        assert!((rb.v_in_v.last().unwrap() - 2.0).abs() < 1e-3);
        assert!((rb.v_load_v.last().unwrap() - 2.0).abs() < 1e-3);
        assert!((rf.v_in_v.last().unwrap() - 2.0).abs() < 1e-2);
        assert!((rf.v_load_v.last().unwrap() - 2.0).abs() < 1e-2);
    }
}

//! Explicit 1D/2D/3D Yee-grid FDTD electromagnetic wave solver with Convolutional PML (CPML),
//! Auxiliary Differential Equation (ADE) dispersive media (Debye, Drude, Lorentz), PEC thin
//! sheets, lumped ports and elements (R, C, L, nonlinear Shockley diode), a live circuit
//! co-simulation Norton port hook, wideband TE10 waveguide S-parameters, volumetric RF heating
//! extraction, and 3D near-to-far-field (NTFF) radiation patterns.
//!
//! All quantities use SI units under the $e^{+j\omega t}$ phasor convention (matching
//! [`super::materials`]). Running DFTs multiply time samples by $e^{-j\omega t}$ with explicit
//! half-step phase alignment between $\mathbf{E}^n$ ($t = n\Delta t$) and $\mathbf{H}^{n+1/2}$
//! ($t = (n + 1/2)\Delta t$).
//!
//! # References
//! - A. Taflove & S. C. Hagness, *Computational Electrodynamics: The Finite-Difference Time-Domain
//!   Method*, 3rd ed., Artech House, 2005, Ch. 3, 7, 8, and 9.
//! - J. A. Roden & S. D. Gedney, "Convolution PML (CPML): An efficient FDTD implementation of the
//!   CFS-PML for arbitrary media", *Microw. Opt. Technol. Lett.* 27(5):334–339, 2000.
//! - M. Piket-May, A. Taflove & J. Baron, "FD-TD modeling of digital signal propagation in 3-D
//!   circuits with passive and active loads", *IEEE Trans. Microw. Theory Tech.* 42(8):1454–1462,
//!   1994.
//! - R. J. Luebbers, K. S. Kunz, M. Schneider & F. Hunsberger, "A finite-difference time-domain
//!   near zone to far zone transformation", *IEEE Trans. Antennas Propag.* 39(4):429–433, 1991.
//! - D. M. Pozar, *Microwave Engineering*, 4th ed., Wiley, 2011, Ch. 3–4.
//! - C. A. Balanis, *Antenna Theory: Analysis and Design*, 3rd ed., Wiley, 2005, Ch. 12 & 14.

use super::materials::{DispersionModel, RfMaterial, C0, EPS0, ETA0, MU0};
use crate::acoustics::audio::fft;
use num_complex::Complex64 as C64;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Minimum cell count before enabling Rayon row-parallel updates in the 3D Yee stepping loops.
const RAYON_CELL_THRESHOLD: usize = 32_768;

/// Cartesian coordinate axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FdtdAxis {
    X,
    Y,
    Z,
}

/// Boundary condition applied to one face of the FDTD computational box.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum FdtdBoundary {
    /// Perfect electric conductor ($\mathbf{E}_t = 0$).
    Pec,
    /// Perfect magnetic conductor ($\mathbf{H}_t = 0$).
    Pmc,
    /// Complex-frequency-shifted Convolutional PML (Roden & Gedney 2000).
    Cpml {
        /// Number of CPML absorber cells (typically 6–12).
        cells: usize,
        /// Polynomial grading exponent for $\sigma$ and $\kappa$ (typically 3.0–4.0).
        m: f64,
        /// Maximum coordinate-stretching factor $\kappa_{\max} \ge 1$ (typically 5.0–15.0).
        kappa_max: f64,
        /// Maximum complex frequency shift $\alpha_{\max} \ge 0$ [S/m] (typically 0.02–0.2).
        alpha_max: f64,
    },
}

impl FdtdBoundary {
    /// Standard 8-cell CFS-CPML configuration for open-region radiation and scattering.
    pub fn default_cpml() -> Self {
        Self::Cpml {
            cells: 8,
            m: 3.0,
            kappa_max: 7.0,
            alpha_max: 0.05,
        }
    }

    fn is_pmc(self) -> bool {
        matches!(self, Self::Pmc)
    }

    fn cpml_params(self) -> Option<(usize, f64, f64, f64)> {
        match self {
            Self::Cpml {
                cells,
                m,
                kappa_max,
                alpha_max,
            } if cells >= 2 => Some((cells, m.max(1.0), kappa_max.max(1.0), alpha_max.max(0.0))),
            _ => None,
        }
    }
}

/// Boundary conditions on all six faces of the 3D Yee grid.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FdtdBoundaries {
    pub x_min: FdtdBoundary,
    pub x_max: FdtdBoundary,
    pub y_min: FdtdBoundary,
    pub y_max: FdtdBoundary,
    pub z_min: FdtdBoundary,
    pub z_max: FdtdBoundary,
}

impl Default for FdtdBoundaries {
    fn default() -> Self {
        Self::all_cpml()
    }
}

impl FdtdBoundaries {
    /// Open-region CPML on all six faces.
    pub fn all_cpml() -> Self {
        let b = FdtdBoundary::default_cpml();
        Self {
            x_min: b,
            x_max: b,
            y_min: b,
            y_max: b,
            z_min: b,
            z_max: b,
        }
    }

    /// Closed PEC resonant cavity on all six faces.
    pub fn all_pec() -> Self {
        Self {
            x_min: FdtdBoundary::Pec,
            x_max: FdtdBoundary::Pec,
            y_min: FdtdBoundary::Pec,
            y_max: FdtdBoundary::Pec,
            z_min: FdtdBoundary::Pec,
            z_max: FdtdBoundary::Pec,
        }
    }

    /// Rectangular waveguide propagating along $\pm x$: CPML at $x_{\min}/x_{\max}$, PEC walls on $y/z$.
    pub fn waveguide_x(cpml_cells: usize) -> Self {
        let end = FdtdBoundary::Cpml {
            cells: cpml_cells.max(4),
            m: 3.0,
            kappa_max: 7.0,
            alpha_max: 0.08,
        };
        Self {
            x_min: end,
            x_max: end,
            y_min: FdtdBoundary::Pec,
            y_max: FdtdBoundary::Pec,
            z_min: FdtdBoundary::Pec,
            z_max: FdtdBoundary::Pec,
        }
    }
}

/// Single-pole ADE dispersion law matching [`super::materials::DispersionModel`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum AdePole {
    /// Debye relaxation pole $\Delta\varepsilon / (1 + j\omega\tau)$.
    Debye { delta_eps: f64, tau_s: f64 },
    /// Drude free-electron pole $-\omega_p^2 / (\omega(\omega - j\gamma))$.
    Drude { omega_p_rad_s: f64, gamma_rad_s: f64 },
    /// Lorentz oscillator pole $\Delta\varepsilon\,\omega_0^2 / (\omega_0^2 - \omega^2 + j\gamma\omega)$.
    Lorentz {
        delta_eps: f64,
        omega0_rad_s: f64,
        gamma_rad_s: f64,
    },
}

/// Isotropic FDTD cell material with optional multi-pole ADE electric dispersion.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FdtdMaterial {
    pub name: String,
    /// Optical / high-frequency relative permittivity $\varepsilon_\infty$ (or static $\varepsilon_r$ if non-dispersive).
    pub eps_r: f64,
    /// Relative permeability $\mu_r$.
    pub mu_r: f64,
    /// Electric conductivity $\sigma_e$ [S/m].
    pub sigma_e: f64,
    /// Equivalent magnetic loss conductivity $\sigma_m$ [$\Omega$/m].
    pub sigma_m: f64,
    /// Optional ADE electric polarization poles (Debye, Drude, and/or Lorentz).
    pub ade_poles: Vec<AdePole>,
    /// Marks the cell as bulk perfect electric conductor (all bounding E-edges held at zero).
    pub is_pec: bool,
}

impl Default for FdtdMaterial {
    fn default() -> Self {
        Self::vacuum()
    }
}

impl FdtdMaterial {
    /// Vacuum / air ($\varepsilon_r = 1$, $\mu_r = 1$, lossless).
    pub fn vacuum() -> Self {
        Self {
            name: "Vacuum".into(),
            eps_r: 1.0,
            mu_r: 1.0,
            sigma_e: 0.0,
            sigma_m: 0.0,
            ade_poles: Vec::new(),
            is_pec: false,
        }
    }

    /// Bulk perfect electric conductor.
    pub fn pec() -> Self {
        Self {
            name: "PEC".into(),
            eps_r: 1.0,
            mu_r: 1.0,
            sigma_e: 0.0,
            sigma_m: 0.0,
            ade_poles: Vec::new(),
            is_pec: true,
        }
    }

    /// Non-dispersive dielectric with explicit bulk conductivity $\sigma_e$ [S/m].
    pub fn dielectric(name: &str, eps_r: f64, sigma_e: f64) -> Self {
        Self {
            name: name.into(),
            eps_r: eps_r.max(1.0e-6),
            mu_r: 1.0,
            sigma_e: sigma_e.max(0.0),
            sigma_m: 0.0,
            ade_poles: Vec::new(),
            is_pec: false,
        }
    }

    /// Lossy dielectric converting $\tan\delta$ at `freq_hz` to $\sigma_e = \omega\varepsilon_0\varepsilon_r\tan\delta$.
    pub fn dielectric_tan_d(name: &str, eps_r: f64, tan_delta: f64, freq_hz: f64) -> Self {
        let er = eps_r.max(1.0e-6);
        let sigma_e = 2.0 * PI * freq_hz.max(1.0) * EPS0 * er * tan_delta.max(0.0);
        Self::dielectric(name, er, sigma_e)
    }

    /// Converts a shared [`RfMaterial`] at reference `(freq_hz, temp_k)` into an [`FdtdMaterial`].
    ///
    /// Debye, Drude, Lorentz, and Kaatze water models map directly to exact ADE poles.
    /// `Constant` and `DjordjevicSarkar` evaluate equivalent $(\varepsilon_r, \sigma_e)$ at `freq_hz`.
    pub fn from_rf_material(mat: &RfMaterial, freq_hz: f64, temp_k: f64) -> Self {
        let omega0 = 2.0 * PI * freq_hz.max(1.0);
        let sigma_dc = mat.sigma_at(temp_k).max(0.0);
        let mu_r = mat.mu_r_eff(freq_hz).re.max(1.0e-6);
        let sigma_m = (-mat.mu_r_eff(freq_hz).im * omega0 * MU0).max(0.0);
        let dt_t = temp_k - mat.temp_law.t_ref_k;
        match &mat.dispersion {
            DispersionModel::Constant { eps_r, tan_delta } => {
                let er = (*eps_r * (1.0 + mat.temp_law.alpha_eps * dt_t)).max(1.0e-6);
                let td = (*tan_delta * (1.0 + mat.temp_law.alpha_tan_d * dt_t)).max(0.0);
                Self {
                    name: mat.name.clone(),
                    eps_r: er,
                    mu_r,
                    sigma_e: sigma_dc + omega0 * EPS0 * er * td,
                    sigma_m,
                    ade_poles: Vec::new(),
                    is_pec: false,
                }
            }
            DispersionModel::Debye { eps_inf, poles } => {
                let scale = (1.0 + mat.temp_law.alpha_eps * dt_t).max(0.1);
                let ade_poles = poles
                    .iter()
                    .map(|p| AdePole::Debye {
                        delta_eps: p.delta_eps * scale,
                        tau_s: p.tau_s.max(1.0e-18),
                    })
                    .collect();
                Self {
                    name: mat.name.clone(),
                    eps_r: (*eps_inf * scale).max(1.0e-6),
                    mu_r,
                    sigma_e: sigma_dc,
                    sigma_m,
                    ade_poles,
                    is_pec: false,
                }
            }
            DispersionModel::Drude {
                eps_inf,
                omega_p_rad_s,
                gamma_rad_s,
            } => Self {
                name: mat.name.clone(),
                eps_r: (*eps_inf).max(1.0e-6),
                mu_r,
                sigma_e: sigma_dc,
                sigma_m,
                ade_poles: vec![AdePole::Drude {
                    omega_p_rad_s: *omega_p_rad_s,
                    gamma_rad_s: gamma_rad_s.max(0.0),
                }],
                is_pec: false,
            },
            DispersionModel::Lorentz { eps_inf, poles } => {
                let ade_poles = poles
                    .iter()
                    .map(|p| AdePole::Lorentz {
                        delta_eps: p.delta_eps,
                        omega0_rad_s: p.omega0_rad_s,
                        gamma_rad_s: p.gamma_rad_s.max(0.0),
                    })
                    .collect();
                Self {
                    name: mat.name.clone(),
                    eps_r: (*eps_inf).max(1.0e-6),
                    mu_r,
                    sigma_e: sigma_dc,
                    sigma_m,
                    ade_poles,
                    is_pec: false,
                }
            }
            DispersionModel::DjordjevicSarkar { .. } => {
                let e_eff = mat.eps_r_eff(freq_hz, temp_k);
                Self {
                    name: mat.name.clone(),
                    eps_r: e_eff.re.max(1.0e-6),
                    mu_r,
                    sigma_e: (-e_eff.im * omega0 * EPS0).max(0.0),
                    sigma_m,
                    ade_poles: Vec::new(),
                    is_pec: false,
                }
            }
            DispersionModel::WaterKaatze => {
                let tc = (temp_k - 273.15).clamp(0.0, 100.0);
                let eps_s = 88.045 - 0.4147 * tc + 6.295e-4 * tc * tc + 1.075e-5 * tc * tc * tc;
                let eps_inf = 5.2;
                let tau_2pi =
                    (1.1109e-10 - 3.824e-12 * tc + 6.938e-14 * tc * tc - 5.096e-16 * tc * tc * tc)
                        .max(1.2e-11);
                Self {
                    name: mat.name.clone(),
                    eps_r: eps_inf,
                    mu_r,
                    sigma_e: sigma_dc,
                    sigma_m,
                    ade_poles: vec![AdePole::Debye {
                        delta_eps: eps_s - eps_inf,
                        tau_s: tau_2pi / (2.0 * PI),
                    }],
                    is_pec: false,
                }
            }
        }
    }

    /// Complex effective relative permittivity $\tilde{\varepsilon}_{r,\text{eff}}(\omega)$
    /// under $e^{+j\omega t}$ convention ($\operatorname{Im} \le 0$ for passive media).
    pub fn eps_r_eff(&self, freq_hz: f64) -> C64 {
        let omega = 2.0 * PI * freq_hz.max(1.0);
        let mut e = C64::new(self.eps_r, 0.0);
        for pole in &self.ade_poles {
            match *pole {
                AdePole::Debye { delta_eps, tau_s } => {
                    e += C64::new(delta_eps, 0.0) / C64::new(1.0, omega * tau_s);
                }
                AdePole::Drude {
                    omega_p_rad_s,
                    gamma_rad_s,
                } => {
                    let wp2 = omega_p_rad_s * omega_p_rad_s;
                    e -= C64::new(wp2, 0.0) / C64::new(omega * omega, -omega * gamma_rad_s);
                }
                AdePole::Lorentz {
                    delta_eps,
                    omega0_rad_s,
                    gamma_rad_s,
                } => {
                    let w02 = omega0_rad_s * omega0_rad_s;
                    e += C64::new(delta_eps * w02, 0.0)
                        / C64::new(w02 - omega * omega, gamma_rad_s * omega);
                }
            }
        }
        e - C64::new(0.0, self.sigma_e / (omega * EPS0))
    }

    /// Effective total loss conductivity $\sigma_{\text{eff}}(\omega) = \omega\varepsilon_0(-\operatorname{Im}\tilde{\varepsilon}_{r,\text{eff}})$ [S/m].
    pub fn sigma_eff_at(&self, freq_hz: f64) -> f64 {
        let omega = 2.0 * PI * freq_hz.max(1.0);
        let e_eff = self.eps_r_eff(freq_hz);
        (omega * EPS0 * (-e_eff.im)).max(0.0)
    }
}

/// Zero-thickness rectangular PEC thin sheet aligned to a Cartesian grid plane.
///
/// For `axis_normal = Z` at plane `k = k0`, zeroes `Ex(i, j, k0)` for `i in i0..i1`, `j in j0..=j1`
/// and `Ey(i, j, k0)` for `i in i0..=i1`, `j in j0..j1`. Analogous rules apply for `X` and `Y`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PecSheet {
    pub axis_normal: FdtdAxis,
    pub i0: usize,
    pub i1: usize,
    pub j0: usize,
    pub j1: usize,
    pub k0: usize,
    pub k1: usize,
}

/// Time-domain excitation waveform for lumped ports and soft sources.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Waveform {
    /// Baseband Gaussian pulse $A \exp(-((t - t_0)/\tau)^2)$.
    Gaussian { t0_s: f64, tau_s: f64, amp: f64 },
    /// Carrier-modulated Gaussian pulse $A \exp(-((t - t_0)/\tau)^2) \cos(2\pi f_c (t - t_0))$.
    ModulatedGaussian {
        f_center_hz: f64,
        t0_s: f64,
        tau_s: f64,
        amp: f64,
    },
    /// Smoothly ramped sinusoidal continuous wave (CW).
    Sinusoid {
        freq_hz: f64,
        ramp_periods: f64,
        amp: f64,
    },
    /// Smooth hyperbolic-tangent step $0.5 A (1 + \tanh((t - t_0) / t_{\text{rise}}))$.
    Step { t0_s: f64, rise_s: f64, amp: f64 },
}

impl Waveform {
    /// Evaluates the waveform value at time `t_s` [s].
    pub fn eval(&self, t_s: f64) -> f64 {
        match *self {
            Self::Gaussian { t0_s, tau_s, amp } => {
                let u = (t_s - t0_s) / tau_s.max(1.0e-18);
                amp * (-u * u).exp()
            }
            Self::ModulatedGaussian {
                f_center_hz,
                t0_s,
                tau_s,
                amp,
            } => {
                let dt = t_s - t0_s;
                let u = dt / tau_s.max(1.0e-18);
                amp * (-u * u).exp() * (2.0 * PI * f_center_hz * dt).cos()
            }
            Self::Sinusoid {
                freq_hz,
                ramp_periods,
                amp,
            } => {
                if t_s <= 0.0 {
                    return 0.0;
                }
                let t_ramp = ramp_periods.max(0.0) / freq_hz.max(1.0);
                let env = if t_ramp > 0.0 && t_s < t_ramp {
                    0.5 * (1.0 - (PI * t_s / t_ramp).cos())
                } else {
                    1.0
                };
                amp * env * (2.0 * PI * freq_hz * t_s).sin()
            }
            Self::Step { t0_s, rise_s, amp } => {
                let u = (t_s - t0_s) / rise_s.max(1.0e-18);
                0.5 * amp * (1.0 + u.tanh())
            }
        }
    }

    /// Characteristic peak amplitude of the waveform.
    pub fn peak_amp(&self) -> f64 {
        match *self {
            Self::Gaussian { amp, .. }
            | Self::ModulatedGaussian { amp, .. }
            | Self::Sinusoid { amp, .. }
            | Self::Step { amp, .. } => amp.abs(),
        }
    }
}

/// Resistive voltage-source (or passive matched load) lumped port spanning `n_series` Yee edges
/// along `axis` starting at `(i, j, k)`.
///
/// Sign convention: `+` terminal is at the upper index along `axis`, so $V = -\sum E\,\Delta l$
/// and positive port current $I_{\text{port}} = (v_{\text{src}} - V)/R_s$ flows from `-` to `+`
/// into the electromagnetic domain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LumpedPort {
    pub id: usize,
    pub axis: FdtdAxis,
    pub i: usize,
    pub j: usize,
    pub k: usize,
    /// Number of consecutive edges connected in series along `axis` (`>= 1`).
    pub n_series: usize,
    /// Reference characteristic impedance $Z_0$ [$\Omega$] for power-wave S-parameters.
    pub z0_ohm: f64,
    /// Source / termination resistance $R_s$ [$\Omega$] (typically equal to `z0_ohm`).
    pub r_source_ohm: f64,
    /// Optional open-circuit voltage source $v_{\text{src}}(t)$ [V]; `None` for passive load port.
    pub waveform: Option<Waveform>,
}

/// Live circuit co-simulation port exchanging a Norton equivalent `(g_eq, i_eq)` with the Yee
/// cell at every time step.
///
/// The attached circuit enforces $I_{\text{into\_em}}(t) = i_{\text{eq}}(t) - g_{\text{eq}}(t)\,V_{\text{port}}(t)$
/// where $V_{\text{port}} = -\sum E\,\Delta l$ and $I_{\text{into\_em}}$ flows from `-` to `+`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CircuitPort {
    pub id: usize,
    pub axis: FdtdAxis,
    pub i: usize,
    pub j: usize,
    pub k: usize,
    pub n_series: usize,
}

/// Trait implemented by an external MNA circuit engine coupled to [`CircuitPort`] edges.
pub trait CircuitPortStep {
    /// Returns the Norton equivalent `(g_eq_s, i_eq_a)` for `port_id` at step midpoint `time_s`.
    fn step(&mut self, port_id: usize, time_s: f64, dt_s: f64, v_prev_v: f64) -> (f64, f64);

    /// Optional callback receiving finalized port voltage `v_v` and current entering the EM grid.
    fn record(&mut self, _port_id: usize, _time_s: f64, _v_v: f64, _i_into_em_a: f64) {}
}

/// Passive or nonlinear lumped circuit element placed on Yee cell edge(s) (Piket-May et al. 1994).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum LumpedElementKind {
    /// Linear resistor $R$ [$\Omega$].
    Resistor { r_ohm: f64 },
    /// Linear capacitor $C$ [F], folded directly into effective edge permittivity.
    Capacitor { c_f: f64 },
    /// Linear inductor $L$ [H], integrated with unconditionally stable trapezoidal rule.
    Inductor { l_h: f64 },
    /// Nonlinear Shockley diode $I_d = I_s (\exp(V_d / (n V_t)) - 1)$ with series resistance $R_s$.
    Diode {
        i_sat_a: f64,
        n_vt_v: f64,
        r_series_ohm: f64,
        /// `true` if anode connects to `+` (upper index) and cathode to `-` (lower index).
        anode_plus: bool,
    },
}

/// Lumped element descriptor spanning `n_series` consecutive edges along `axis` from `(i, j, k)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LumpedElement {
    pub axis: FdtdAxis,
    pub i: usize,
    pub j: usize,
    pub k: usize,
    pub n_series: usize,
    pub kind: LumpedElementKind,
}

/// Closed 6-face Huygens equivalence box (in cell indices) for frequency-domain NTFF projection.
///
/// Requires `1 <= i0 < i1 < nx`, `1 <= j0 < j1 < ny`, `1 <= k0 < k1 < nz`, lying in homogeneous
/// free space outside the antenna/scatterer and inside the CPML region.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NtffBox {
    pub i0: usize,
    pub i1: usize,
    pub j0: usize,
    pub j1: usize,
    pub k0: usize,
    pub k1: usize,
}

/// Configuration for [`Fdtd3dGrid`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fdtd3dConfig {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub dx: f64,
    pub dy: f64,
    pub dz: f64,
    /// Courant number in `(0, 1]` (default `0.95`).
    pub cfl: f64,
    pub n_steps: usize,
    pub boundaries: FdtdBoundaries,
    /// Frequencies [Hz] for on-the-fly DFT port S-parameters, heating, and NTFF extraction.
    pub dft_freqs_hz: Vec<f64>,
    pub ntff_box: Option<NtffBox>,
    /// Index into `dft_freqs_hz` at which to accumulate 3D volumetric RF heating $Q_{\text{rf}}$.
    pub record_heating_freq_idx: Option<usize>,
    /// Optional adaptive stop threshold (`final_energy <= ratio * peak_energy` after ring-up).
    pub stop_energy_ratio: Option<f64>,
    /// Number of polar angles $\theta \in [0^\circ, 180^\circ]$ for full 3D NTFF sphere output.
    pub ntff_n_theta: usize,
    /// Number of azimuth angles $\phi \in [0^\circ, 360^\circ)$ for full 3D NTFF sphere output.
    pub ntff_n_phi: usize,
    /// Reference peak CW port voltage [V] used to calibrate `q_rf_w_m3` from a pulse DFT.
    pub heating_ref_v_peak: f64,
}

impl Fdtd3dConfig {
    /// Creates a standard open-region 3D configuration with `cfl = 0.95`.
    pub fn new(nx: usize, ny: usize, nz: usize, dx: f64, dy: f64, dz: f64, n_steps: usize) -> Self {
        Self {
            nx,
            ny,
            nz,
            dx,
            dy,
            dz,
            cfl: 0.95,
            n_steps,
            boundaries: FdtdBoundaries::all_cpml(),
            dft_freqs_hz: Vec::new(),
            ntff_box: None,
            record_heating_freq_idx: None,
            stop_energy_ratio: None,
            ntff_n_theta: 37,
            ntff_n_phi: 72,
            heating_ref_v_peak: 1.0,
        }
    }

    /// CFL-safe explicit Yee time step $\Delta t$ [s].
    pub fn dt_s(&self) -> f64 {
        let inv2 = 1.0 / (self.dx * self.dx)
            + 1.0 / (self.dy * self.dy)
            + 1.0 / (self.dz * self.dz);
        self.cfl.clamp(0.05, 0.999) / (C0 * inv2.sqrt())
    }
}

/// Time-domain waveform trace recorded at one lumped or circuit port.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PortTimeTrace {
    pub port_id: usize,
    pub voltage_v: Vec<f64>,
    pub current_a: Vec<f64>,
    /// Ampere loop current $\oint \mathbf{H}\cdot d\mathbf{l}$ [A] around the port edge.
    pub loop_current_a: Vec<f64>,
}

/// Principal-plane far-field radiation pattern cut.
#[derive(Clone, Debug, PartialEq)]
pub struct FieldCut {
    /// Angle sample [deg] spanning `[-180, 180]`.
    pub angles_deg: Vec<f64>,
    pub e_theta: Vec<C64>,
    pub e_phi: Vec<C64>,
    pub directivity_linear: Vec<f64>,
    pub directivity_dbi: Vec<f64>,
    pub realized_gain_dbi: Vec<f64>,
}

/// Frequency-domain 3D NTFF radiation pattern summary.
#[derive(Clone, Debug, PartialEq)]
pub struct NtffResult {
    pub freq_hz: f64,
    pub radiated_power_w: f64,
    pub accepted_power_w: f64,
    pub radiation_efficiency: f64,
    pub peak_directivity_linear: f64,
    pub peak_directivity_dbi: f64,
    pub peak_realized_gain_dbi: f64,
    /// Principal cut at $\phi = 0^\circ$ ($xz$-plane).
    pub e_plane_cut: FieldCut,
    /// Principal cut at $\phi = 90^\circ$ ($yz$-plane).
    pub h_plane_cut: FieldCut,
    pub theta_deg: Vec<f64>,
    pub phi_deg: Vec<f64>,
    /// Directivity [dBi] over the full sphere, row-major `[ntff_n_theta * ntff_n_phi]`.
    pub directivity_grid_dbi: Vec<f64>,
}

/// Results returned by [`Fdtd3dGrid::run`] or [`Fdtd3dGrid::run_with_circuit`].
#[derive(Clone, Debug, PartialEq)]
pub struct Fdtd3dResult {
    pub dt_s: f64,
    pub steps_run: usize,
    pub time_s: Vec<f64>,
    pub dft_freqs_hz: Vec<f64>,
    pub ports: Vec<PortTimeTrace>,
    /// Complex port voltage spectra `[port_idx][freq_idx]` [V·s].
    pub port_v_dft: Vec<Vec<C64>>,
    /// Complex port current spectra entering EM domain `[port_idx][freq_idx]` [A·s].
    pub port_i_dft: Vec<Vec<C64>>,
    /// Input impedance $Z_{\text{in}}(f) = V(f)/I(f)$ `[port_idx][freq_idx]` [$\Omega$].
    pub z_in_ohm: Vec<Vec<C64>>,
    /// Power-wave S-parameters $S_{k,\text{exc}}(f) = b_k / a_{\text{exc}}$ `[port_idx][freq_idx]`.
    pub s_params: Vec<Vec<C64>>,
    /// Steady-state volumetric RF heating power density $Q_{\text{rf}}$ [W/m³], size `nx*ny*nz`.
    pub q_rf_w_m3: Option<Vec<f64>>,
    pub ntff: Vec<NtffResult>,
    pub peak_energy: f64,
    pub final_energy: f64,
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Cpml1d {
    b_e: Vec<f64>,
    a_e: Vec<f64>,
    ik_e_m1: Vec<f64>,
    b_h: Vec<f64>,
    a_h: Vec<f64>,
    ik_h_m1: Vec<f64>,
}

impl Cpml1d {
    fn build(cells: usize, d_axis: f64, dt: f64, m: f64, kappa_max: f64, alpha_max: f64, max_side: bool) -> Self {
        let m_a = 1.0;
        let sigma_max = 0.8 * (m + 1.0) / (ETA0 * d_axis);
        let nc = cells as f64;
        let calc = |u: f64| -> (f64, f64, f64) {
            let sig = sigma_max * u.powf(m);
            let kap = 1.0 + (kappa_max - 1.0) * u.powf(m);
            let alp = alpha_max * (1.0 - u).powf(m_a);
            let b = (-(sig / kap + alp) * dt / EPS0).exp();
            let a = if sig == 0.0 {
                0.0
            } else {
                sig / (sig * kap + kap * kap * alp) * (b - 1.0)
            };
            (b, a, 1.0 / kap - 1.0)
        };
        let mut b_e = Vec::with_capacity(cells.saturating_sub(1));
        let mut a_e = Vec::with_capacity(cells.saturating_sub(1));
        let mut ik_e_m1 = Vec::with_capacity(cells.saturating_sub(1));
        for s in 0..cells.saturating_sub(1) {
            let u = if max_side {
                (s + 1) as f64 / nc
            } else {
                (cells - 1 - s) as f64 / nc
            };
            let (b, a, ik) = calc(u);
            b_e.push(b);
            a_e.push(a);
            ik_e_m1.push(ik);
        }
        let mut b_h = Vec::with_capacity(cells);
        let mut a_h = Vec::with_capacity(cells);
        let mut ik_h_m1 = Vec::with_capacity(cells);
        for s in 0..cells {
            let u = if max_side {
                (s as f64 + 0.5) / nc
            } else {
                (cells as f64 - s as f64 - 0.5) / nc
            };
            let (b, a, ik) = calc(u);
            b_h.push(b);
            a_h.push(a);
            ik_h_m1.push(ik);
        }
        Self {
            b_e,
            a_e,
            ik_e_m1,
            b_h,
            a_h,
            ik_h_m1,
        }
    }
}

#[derive(Clone)]
struct AdePoleCoeff {
    kj: f64,
    kp: f64,
    be1: f64,
    be0: f64,
    alpha_j: f64,
    alpha_p: f64,
    g_ade: f64,
    h_ade: f64,
    has_p: bool,
}

impl AdePoleCoeff {
    fn from_pole(pole: AdePole, dt: f64, frac: f64) -> Self {
        match pole {
            AdePole::Debye { delta_eps, tau_s } => {
                let tau = tau_s.max(1.0e-18);
                let kp = (2.0 * tau - dt) / (2.0 * tau + dt);
                let bp = frac * 2.0 * EPS0 * delta_eps * dt / (2.0 * tau + dt);
                Self {
                    kj: kp,
                    kp: 0.0,
                    be1: bp / dt,
                    be0: -bp / dt,
                    alpha_j: 0.5 * (1.0 + kp),
                    alpha_p: 0.0,
                    g_ade: bp / (2.0 * dt),
                    h_ade: -bp / (2.0 * dt),
                    has_p: false,
                }
            }
            AdePole::Drude {
                omega_p_rad_s,
                gamma_rad_s,
            } => {
                // Exact time-averaged exponential ADE: accurate and smooth across all gamma*dt.
                let gam = gamma_rad_s.max(0.0);
                let gdt = gam * dt;
                if gdt < 1.0e-6 {
                    let kp = (1.0 - 0.5 * gdt) / (1.0 + 0.5 * gdt);
                    let bp = frac * EPS0 * omega_p_rad_s * omega_p_rad_s * dt / (1.0 + 0.5 * gdt);
                    Self {
                        kj: kp,
                        kp: 0.0,
                        be1: 0.5 * bp,
                        be0: 0.5 * bp,
                        alpha_j: 0.5 * (1.0 + kp),
                        alpha_p: 0.0,
                        g_ade: 0.25 * bp,
                        h_ade: 0.25 * bp,
                        has_p: false,
                    }
                } else {
                    let e_g = (-gdt).exp();
                    let phi = (1.0 - e_g) / gdt;
                    let sig_dc = frac * EPS0 * omega_p_rad_s * omega_p_rad_s / gam;
                    let bp = sig_dc * (1.0 - e_g);
                    Self {
                        kj: e_g,
                        kp: 0.0,
                        be1: 0.5 * bp,
                        be0: 0.5 * bp,
                        alpha_j: phi,
                        alpha_p: 0.0,
                        g_ade: 0.5 * sig_dc * (1.0 - phi),
                        h_ade: 0.5 * sig_dc * (1.0 - phi),
                        has_p: false,
                    }
                }
            }
            AdePole::Lorentz {
                delta_eps,
                omega0_rad_s,
                gamma_rad_s,
            } => {
                let w02 = omega0_rad_s * omega0_rad_s;
                let denom = 1.0 / dt + 0.5 * gamma_rad_s.max(0.0) + 0.25 * w02 * dt;
                let kj = (1.0 / dt - 0.5 * gamma_rad_s.max(0.0) - 0.25 * w02 * dt) / denom;
                let kp_st = -w02 / denom;
                let bp = frac * EPS0 * delta_eps * w02 / denom;
                Self {
                    kj,
                    kp: kp_st,
                    be1: 0.5 * bp,
                    be0: 0.5 * bp,
                    alpha_j: 0.5 * (1.0 + kj),
                    alpha_p: 0.5 * kp_st,
                    g_ade: 0.25 * bp,
                    h_ade: 0.25 * bp,
                    has_p: true,
                }
            }
        }
    }
}

#[derive(Clone)]
struct AdePoleState {
    coeff: AdePoleCoeff,
    j_p: f64,
    p_pol: f64,
}

#[derive(Clone)]
struct AdeEdge {
    axis: FdtdAxis,
    idx: usize,
    inv_a: f64,
    e_old: f64,
    pole_start: usize,
    pole_end: usize,
}

#[derive(Clone)]
struct SoftPointSource {
    axis: FdtdAxis,
    idx: usize,
    waveform: Waveform,
    /// Scale multiplier applied to `waveform.eval(t)` before adding to E (e.g., `cb` or `1.0`).
    scale: f64,
}

#[derive(Clone)]
struct SoftPlaneTe10Source {
    i_plane: usize,
    waveform: Waveform,
    sin_y: Vec<f64>,
    scale: f64,
}

#[derive(Clone)]
struct RuntimePortEdge {
    idx: usize,
    dl: f64,
    da: f64,
    i: usize,
    j: usize,
    k: usize,
    e_old: f64,
    cb_e: f64,
}

#[derive(Clone)]
struct RuntimeLumpedPort {
    spec: LumpedPort,
    edges: Vec<RuntimePortEdge>,
    r_eff: f64,
    v_dft: Vec<C64>,
    i_dft: Vec<C64>,
    trace_v: Vec<f64>,
    trace_i: Vec<f64>,
    trace_i_loop: Vec<f64>,
}

#[derive(Clone)]
struct RuntimeCircuitPort {
    spec: CircuitPort,
    edges: Vec<RuntimePortEdge>,
    v_prev: f64,
    i_last: f64,
    v_dft: Vec<C64>,
    i_dft: Vec<C64>,
    trace_v: Vec<f64>,
    trace_i: Vec<f64>,
    trace_i_loop: Vec<f64>,
}

#[derive(Clone)]
struct RuntimeInductor {
    axis: FdtdAxis,
    edges: Vec<RuntimePortEdge>,
    l_edge: f64,
    i_state: Vec<f64>,
}

#[derive(Clone)]
struct RuntimeDiode {
    axis: FdtdAxis,
    edges: Vec<RuntimePortEdge>,
    i_sat: f64,
    n_vt: f64,
    r_series: f64,
    sign: f64,
}

/// Shockley diode current and differential conductance $dI/dV$ with smooth linear continuation
/// above $V_d / (n V_t) = 40$ to prevent floating-point overflow during Newton iterations.
fn shockley_iv_g(v: f64, i_sat: f64, n_vt: f64, r_series: f64) -> (f64, f64) {
    let nvt = n_vt.max(1.0e-4);
    let eval_ideal = |vd: f64| -> (f64, f64) {
        let x = vd / nvt;
        if x > 40.0 {
            let e40 = 40.0_f64.exp();
            let id = i_sat * (e40 * (1.0 + (x - 40.0)) - 1.0);
            let gd = i_sat * e40 / nvt;
            (id, gd)
        } else if x < -40.0 {
            (-i_sat, 0.0)
        } else {
            let ex = x.exp();
            (i_sat * (ex - 1.0), i_sat * ex / nvt)
        }
    };
    if r_series <= 0.0 {
        return eval_ideal(v);
    }
    let mut vd = v.min(40.0 * nvt);
    for _ in 0..24 {
        let (id, gd) = eval_ideal(vd);
        let f = vd + r_series * id - v;
        let df = 1.0 + r_series * gd;
        let step = f / df;
        vd -= step;
        if step.abs() <= 1.0e-12 * (1.0 + vd.abs()) {
            break;
        }
    }
    let (id, gd) = eval_ideal(vd);
    (id, gd / (1.0 + r_series * gd))
}

#[derive(Clone)]
struct NtffFaceDft {
    /// `[freq_idx][cell_u * nv + cell_v]`
    e1: Vec<Vec<C64>>,
    e2: Vec<Vec<C64>>,
    h1: Vec<Vec<C64>>,
    h2: Vec<Vec<C64>>,
}

impl NtffFaceDft {
    fn new(n_freq: usize, nu: usize, nv: usize) -> Self {
        let m = nu * nv;
        Self {
            e1: vec![vec![C64::new(0.0, 0.0); m]; n_freq],
            e2: vec![vec![C64::new(0.0, 0.0); m]; n_freq],
            h1: vec![vec![C64::new(0.0, 0.0); m]; n_freq],
            h2: vec![vec![C64::new(0.0, 0.0); m]; n_freq],
        }
    }
}

#[derive(Clone)]
struct NtffAccum {
    b: NtffBox,
    xm: NtffFaceDft,
    xp: NtffFaceDft,
    ym: NtffFaceDft,
    yp: NtffFaceDft,
    zm: NtffFaceDft,
    zp: NtffFaceDft,
}

impl NtffAccum {
    fn new(b: NtffBox, n_freq: usize) -> Self {
        let nx = b.i1 - b.i0;
        let ny = b.j1 - b.j0;
        let nz = b.k1 - b.k0;
        Self {
            b,
            xm: NtffFaceDft::new(n_freq, ny, nz),
            xp: NtffFaceDft::new(n_freq, ny, nz),
            ym: NtffFaceDft::new(n_freq, nx, nz),
            yp: NtffFaceDft::new(n_freq, nx, nz),
            zm: NtffFaceDft::new(n_freq, nx, ny),
            zp: NtffFaceDft::new(n_freq, nx, ny),
        }
    }
}

/// 3D (also 1D/2D via `PMC`/`PEC` symmetry) explicit Yee-grid FDTD solver.
pub struct Fdtd3dGrid {
    pub config: Fdtd3dConfig,
    pub dt_s: f64,
    pub step_idx: usize,
    materials: Vec<FdtdMaterial>,
    cell_mat: Vec<u16>,
    pec_sheets: Vec<PecSheet>,
    lumped_ports: Vec<RuntimeLumpedPort>,
    circuit_ports: Vec<RuntimeCircuitPort>,
    lumped_elements: Vec<LumpedElement>,
    inductors: Vec<RuntimeInductor>,
    diodes: Vec<RuntimeDiode>,
    soft_points: Vec<SoftPointSource>,
    soft_te10: Option<SoftPlaneTe10Source>,
    // Yee staggered fields
    ex: Vec<f64>,
    ey: Vec<f64>,
    ez: Vec<f64>,
    hx: Vec<f64>,
    hy: Vec<f64>,
    hz: Vec<f64>,
    // Precomputed edge update coefficients
    ca_ex: Vec<f64>,
    cb_ex: Vec<f64>,
    ca_ey: Vec<f64>,
    cb_ey: Vec<f64>,
    ca_ez: Vec<f64>,
    cb_ez: Vec<f64>,
    all_nonmagnetic: bool,
    da_hx: Vec<f64>,
    db_hx: Vec<f64>,
    da_hy: Vec<f64>,
    db_hy: Vec<f64>,
    da_hz: Vec<f64>,
    db_hz: Vec<f64>,
    db_vac: f64,
    // Sparse ADE state
    ade_edges: Vec<AdeEdge>,
    ade_poles: Vec<AdePoleState>,
    // PEC zeroing lists (used as final safety guard)
    pec_ex: Vec<usize>,
    pec_ey: Vec<usize>,
    pec_ez: Vec<usize>,
    // CPML 1D coefficients and thin boundary slabs
    cx_min: Option<Cpml1d>,
    cx_max: Option<Cpml1d>,
    cy_min: Option<Cpml1d>,
    cy_max: Option<Cpml1d>,
    cz_min: Option<Cpml1d>,
    cz_max: Option<Cpml1d>,
    psi_hyx_0: Vec<f64>,
    psi_hyx_1: Vec<f64>,
    psi_hzx_0: Vec<f64>,
    psi_hzx_1: Vec<f64>,
    psi_eyx_0: Vec<f64>,
    psi_eyx_1: Vec<f64>,
    psi_ezx_0: Vec<f64>,
    psi_ezx_1: Vec<f64>,
    psi_hxy_0: Vec<f64>,
    psi_hxy_1: Vec<f64>,
    psi_hzy_0: Vec<f64>,
    psi_hzy_1: Vec<f64>,
    psi_exy_0: Vec<f64>,
    psi_exy_1: Vec<f64>,
    psi_ezy_0: Vec<f64>,
    psi_ezy_1: Vec<f64>,
    psi_hxz_0: Vec<f64>,
    psi_hxz_1: Vec<f64>,
    psi_hyz_0: Vec<f64>,
    psi_hyz_1: Vec<f64>,
    psi_exz_0: Vec<f64>,
    psi_exz_1: Vec<f64>,
    psi_eyz_0: Vec<f64>,
    psi_eyz_1: Vec<f64>,
    // Frequency-domain accumulators
    omega_dft: Vec<f64>,
    src_v_dft: Vec<C64>,
    ntff: Option<NtffAccum>,
    heat_ex: Vec<C64>,
    heat_ey: Vec<C64>,
    heat_ez: Vec<C64>,
    time_s: Vec<f64>,
    peak_energy: f64,
    last_energy: f64,
    prepared: bool,
}

impl Fdtd3dGrid {
    /// Creates a new Yee grid filled initially with vacuum (material index `0`).
    pub fn new(config: Fdtd3dConfig) -> Self {
        let nx = config.nx.max(1);
        let ny = config.ny.max(1);
        let nz = config.nz.max(1);
        let mut cfg = config;
        cfg.nx = nx;
        cfg.ny = ny;
        cfg.nz = nz;
        let dt_s = cfg.dt_s();
        let n_cells = nx * ny * nz;
        let omega_dft = cfg.dft_freqs_hz.iter().map(|f| 2.0 * PI * f).collect();
        Self {
            config: cfg,
            dt_s,
            step_idx: 0,
            materials: vec![FdtdMaterial::vacuum()],
            cell_mat: vec![0; n_cells],
            pec_sheets: Vec::new(),
            lumped_ports: Vec::new(),
            circuit_ports: Vec::new(),
            lumped_elements: Vec::new(),
            inductors: Vec::new(),
            diodes: Vec::new(),
            soft_points: Vec::new(),
            soft_te10: None,
            ex: vec![0.0; nx * (ny + 1) * (nz + 1)],
            ey: vec![0.0; (nx + 1) * ny * (nz + 1)],
            ez: vec![0.0; (nx + 1) * (ny + 1) * nz],
            hx: vec![0.0; (nx + 1) * ny * nz],
            hy: vec![0.0; nx * (ny + 1) * nz],
            hz: vec![0.0; nx * ny * (nz + 1)],
            ca_ex: Vec::new(),
            cb_ex: Vec::new(),
            ca_ey: Vec::new(),
            cb_ey: Vec::new(),
            ca_ez: Vec::new(),
            cb_ez: Vec::new(),
            all_nonmagnetic: true,
            da_hx: Vec::new(),
            db_hx: Vec::new(),
            da_hy: Vec::new(),
            db_hy: Vec::new(),
            da_hz: Vec::new(),
            db_hz: Vec::new(),
            db_vac: dt_s / MU0,
            ade_edges: Vec::new(),
            ade_poles: Vec::new(),
            pec_ex: Vec::new(),
            pec_ey: Vec::new(),
            pec_ez: Vec::new(),
            cx_min: None,
            cx_max: None,
            cy_min: None,
            cy_max: None,
            cz_min: None,
            cz_max: None,
            psi_hyx_0: Vec::new(),
            psi_hyx_1: Vec::new(),
            psi_hzx_0: Vec::new(),
            psi_hzx_1: Vec::new(),
            psi_eyx_0: Vec::new(),
            psi_eyx_1: Vec::new(),
            psi_ezx_0: Vec::new(),
            psi_ezx_1: Vec::new(),
            psi_hxy_0: Vec::new(),
            psi_hxy_1: Vec::new(),
            psi_hzy_0: Vec::new(),
            psi_hzy_1: Vec::new(),
            psi_exy_0: Vec::new(),
            psi_exy_1: Vec::new(),
            psi_ezy_0: Vec::new(),
            psi_ezy_1: Vec::new(),
            psi_hxz_0: Vec::new(),
            psi_hxz_1: Vec::new(),
            psi_hyz_0: Vec::new(),
            psi_hyz_1: Vec::new(),
            psi_exz_0: Vec::new(),
            psi_exz_1: Vec::new(),
            psi_eyz_0: Vec::new(),
            psi_eyz_1: Vec::new(),
            omega_dft,
            src_v_dft: Vec::new(),
            ntff: None,
            heat_ex: Vec::new(),
            heat_ey: Vec::new(),
            heat_ez: Vec::new(),
            time_s: Vec::new(),
            peak_energy: 0.0,
            last_energy: 0.0,
            prepared: false,
        }
    }

    #[inline]
    fn ex_idx(&self, i: usize, j: usize, k: usize) -> usize {
        (i * (self.config.ny + 1) + j) * (self.config.nz + 1) + k
    }
    #[inline]
    fn ey_idx(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.config.ny + j) * (self.config.nz + 1) + k
    }
    #[inline]
    fn ez_idx(&self, i: usize, j: usize, k: usize) -> usize {
        (i * (self.config.ny + 1) + j) * self.config.nz + k
    }
    #[inline]
    fn hx_idx(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.config.ny + j) * self.config.nz + k
    }
    #[inline]
    fn hy_idx(&self, i: usize, j: usize, k: usize) -> usize {
        (i * (self.config.ny + 1) + j) * self.config.nz + k
    }
    #[inline]
    fn hz_idx(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.config.ny + j) * (self.config.nz + 1) + k
    }

    /// Registers a material and returns its index (`u16`).
    pub fn add_material(&mut self, mat: FdtdMaterial) -> u16 {
        let idx = self.materials.len();
        assert!(idx < u16::MAX as usize, "too many FDTD materials");
        self.materials.push(mat);
        self.prepared = false;
        idx as u16
    }

    /// Assigns `mat_id` to all cells in `[i0..i1, j0..j1, k0..k1]`.
    pub fn fill_box(
        &mut self,
        i0: usize,
        i1: usize,
        j0: usize,
        j1: usize,
        k0: usize,
        k1: usize,
        mat_id: u16,
    ) {
        let (nx, ny, nz) = (self.config.nx, self.config.ny, self.config.nz);
        for i in i0.min(nx)..i1.min(nx) {
            for j in j0.min(ny)..j1.min(ny) {
                let base = (i * ny + j) * nz;
                for k in k0.min(nz)..k1.min(nz) {
                    self.cell_mat[base + k] = mat_id;
                }
            }
        }
        self.prepared = false;
    }

    /// Adds a zero-thickness rectangular PEC thin sheet.
    pub fn add_pec_sheet(&mut self, sheet: PecSheet) {
        self.pec_sheets.push(sheet);
        self.prepared = false;
    }

    /// Adds a lumped resistive voltage-source or passive load port.
    pub fn add_lumped_port(&mut self, port: LumpedPort) {
        let nf = self.config.dft_freqs_hz.len();
        self.lumped_ports.push(RuntimeLumpedPort {
            spec: port,
            edges: Vec::new(),
            r_eff: 50.0,
            v_dft: vec![C64::new(0.0, 0.0); nf],
            i_dft: vec![C64::new(0.0, 0.0); nf],
            trace_v: Vec::new(),
            trace_i: Vec::new(),
            trace_i_loop: Vec::new(),
        });
        self.prepared = false;
    }

    /// Adds a live circuit co-simulation Norton port.
    pub fn add_circuit_port(&mut self, port: CircuitPort) {
        let nf = self.config.dft_freqs_hz.len();
        self.circuit_ports.push(RuntimeCircuitPort {
            spec: port,
            edges: Vec::new(),
            v_prev: 0.0,
            i_last: 0.0,
            v_dft: vec![C64::new(0.0, 0.0); nf],
            i_dft: vec![C64::new(0.0, 0.0); nf],
            trace_v: Vec::new(),
            trace_i: Vec::new(),
            trace_i_loop: Vec::new(),
        });
        self.prepared = false;
    }

    /// Adds a passive or nonlinear lumped element (R, C, L, or Shockley diode).
    pub fn add_lumped_element(&mut self, elem: LumpedElement) {
        self.lumped_elements.push(elem);
        self.prepared = false;
    }

    /// Adds an additive soft electric-field source at a single Yee edge.
    pub fn add_soft_point_source(
        &mut self,
        axis: FdtdAxis,
        i: usize,
        j: usize,
        k: usize,
        waveform: Waveform,
        scale: f64,
    ) {
        let idx = match axis {
            FdtdAxis::X => self.ex_idx(
                i.min(self.config.nx - 1),
                j.min(self.config.ny),
                k.min(self.config.nz),
            ),
            FdtdAxis::Y => self.ey_idx(
                i.min(self.config.nx),
                j.min(self.config.ny - 1),
                k.min(self.config.nz),
            ),
            FdtdAxis::Z => self.ez_idx(
                i.min(self.config.nx),
                j.min(self.config.ny),
                k.min(self.config.nz - 1),
            ),
        };
        self.soft_points.push(SoftPointSource {
            axis,
            idx,
            waveform,
            scale,
        });
    }

    /// Adds a soft TE10 modal excitation plane on `Ez(i_plane, 1..ny, 0..nz)` for `+x` waveguides.
    pub fn set_te10_soft_source(&mut self, i_plane: usize, waveform: Waveform, scale: f64) {
        let ny = self.config.ny;
        let sin_y = (1..ny).map(|j| (PI * j as f64 / ny as f64).sin()).collect();
        self.soft_te10 = Some(SoftPlaneTe10Source {
            i_plane: i_plane.min(self.config.nx - 1),
            waveform,
            sin_y,
            scale,
        });
    }

    /// Precomputes edge-averaged update coefficients, ADE pole tables, CPML slabs, and port maps.
    pub fn prepare(&mut self) {
        let (nx, ny, nz) = (self.config.nx, self.config.ny, self.config.nz);
        let (dx, dy, dz) = (self.config.dx, self.config.dy, self.config.dz);
        let dt = self.dt_s;
        let nf = self.config.dft_freqs_hz.len();
        self.omega_dft = self.config.dft_freqs_hz.iter().map(|f| 2.0 * PI * f).collect();
        self.src_v_dft = vec![C64::new(0.0, 0.0); nf];

        // Allocate E update coefficient arrays
        let nex = self.ex.len();
        let ney = self.ey.len();
        let nez = self.ez.len();
        let mut eps_ex = vec![EPS0; nex];
        let mut sig_ex = vec![0.0; nex];
        let mut pec_ex_flag = vec![false; nex];
        let mut eps_ey = vec![EPS0; ney];
        let mut sig_ey = vec![0.0; ney];
        let mut pec_ey_flag = vec![false; ney];
        let mut eps_ez = vec![EPS0; nez];
        let mut sig_ez = vec![0.0; nez];
        let mut pec_ez_flag = vec![false; nez];
        let mut g_ex = vec![0.0; nex];
        let mut h_ex = vec![0.0; nex];
        let mut g_ey = vec![0.0; ney];
        let mut h_ey = vec![0.0; ney];
        let mut g_ez = vec![0.0; nez];
        let mut h_ez = vec![0.0; nez];

        self.ade_edges.clear();
        self.ade_poles.clear();

        let has_ade_any = self.materials.iter().any(|m| !m.ade_poles.is_empty());

        // Helper closure to compute averaged properties over up to 4 neighboring cells
        let avg_edge = |axis: FdtdAxis,
                        idx: usize,
                        cells: &[(usize, usize, usize)],
                        eps_arr: &mut [f64],
                        sig_arr: &mut [f64],
                        pec_arr: &mut [bool],
                        g_arr: &mut [f64],
                        h_arr: &mut [f64],
                        ade_edges: &mut Vec<AdeEdge>,
                        ade_poles: &mut Vec<AdePoleState>,
                        materials: &[FdtdMaterial],
                        cell_mat: &[u16]| {
            let mut sum_eps = 0.0;
            let mut sum_sig = 0.0;
            let mut is_pec = false;
            let mut cnt = 0usize;
            for &(ci, cj, ck) in cells {
                let m = &materials[cell_mat[(ci * ny + cj) * nz + ck] as usize];
                if m.is_pec {
                    is_pec = true;
                }
                sum_eps += m.eps_r;
                sum_sig += m.sigma_e;
                cnt += 1;
            }
            if is_pec || cnt == 0 {
                pec_arr[idx] = true;
                eps_arr[idx] = EPS0;
                sig_arr[idx] = 0.0;
                return;
            }
            let inv_cnt = 1.0 / cnt as f64;
            eps_arr[idx] = EPS0 * sum_eps * inv_cnt;
            sig_arr[idx] = sum_sig * inv_cnt;
            if has_ade_any {
                let mut counts: Vec<(u16, usize)> = Vec::new();
                for &(ci, cj, ck) in cells {
                    let mid = cell_mat[(ci * ny + cj) * nz + ck];
                    if !materials[mid as usize].ade_poles.is_empty() {
                        if let Some(entry) = counts.iter_mut().find(|(id, _)| *id == mid) {
                            entry.1 += 1;
                        } else {
                            counts.push((mid, 1));
                        }
                    }
                }
                if !counts.is_empty() {
                    let p_start = ade_poles.len();
                    let mut g_tot = 0.0;
                    let mut h_tot = 0.0;
                    for (mid, c) in counts {
                        let frac = c as f64 * inv_cnt;
                        for &pole in &materials[mid as usize].ade_poles {
                            let coeff = AdePoleCoeff::from_pole(pole, dt, frac);
                            g_tot += coeff.g_ade;
                            h_tot += coeff.h_ade;
                            ade_poles.push(AdePoleState {
                                coeff,
                                j_p: 0.0,
                                p_pol: 0.0,
                            });
                        }
                    }
                    g_arr[idx] = g_tot;
                    h_arr[idx] = h_tot;
                    ade_edges.push(AdeEdge {
                        axis,
                        idx,
                        inv_a: 0.0,
                        e_old: 0.0,
                        pole_start: p_start,
                        pole_end: ade_poles.len(),
                    });
                }
            }
        };

        // Populate Ex edge averages (shares up to 4 cells in y-z)
        for i in 0..nx {
            for j in 0..=ny {
                let jl = if j == 0 { 0 } else { j - 1 };
                let jr = if j == ny { ny - 1 } else { j };
                for k in 0..=nz {
                    let kl = if k == 0 { 0 } else { k - 1 };
                    let kr = if k == nz { nz - 1 } else { k };
                    let idx = (i * (ny + 1) + j) * (nz + 1) + k;
                    let mut buf = [(0, 0, 0); 4];
                    let mut n = 0;
                    buf[n] = (i, jl, kl); n += 1;
                    if kr != kl { buf[n] = (i, jl, kr); n += 1; }
                    if jr != jl { buf[n] = (i, jr, kl); n += 1; }
                    if jr != jl && kr != kl { buf[n] = (i, jr, kr); n += 1; }
                    avg_edge(
                        FdtdAxis::X, idx, &buf[..n],
                        &mut eps_ex, &mut sig_ex, &mut pec_ex_flag,
                        &mut g_ex, &mut h_ex,
                        &mut self.ade_edges, &mut self.ade_poles,
                        &self.materials, &self.cell_mat,
                    );
                }
            }
        }
        // Populate Ey edge averages (shares up to 4 cells in x-z)
        for i in 0..=nx {
            let il = if i == 0 { 0 } else { i - 1 };
            let ir = if i == nx { nx - 1 } else { i };
            for j in 0..ny {
                for k in 0..=nz {
                    let kl = if k == 0 { 0 } else { k - 1 };
                    let kr = if k == nz { nz - 1 } else { k };
                    let idx = (i * ny + j) * (nz + 1) + k;
                    let mut buf = [(0, 0, 0); 4];
                    let mut n = 0;
                    buf[n] = (il, j, kl); n += 1;
                    if kr != kl { buf[n] = (il, j, kr); n += 1; }
                    if ir != il { buf[n] = (ir, j, kl); n += 1; }
                    if ir != il && kr != kl { buf[n] = (ir, j, kr); n += 1; }
                    avg_edge(
                        FdtdAxis::Y, idx, &buf[..n],
                        &mut eps_ey, &mut sig_ey, &mut pec_ey_flag,
                        &mut g_ey, &mut h_ey,
                        &mut self.ade_edges, &mut self.ade_poles,
                        &self.materials, &self.cell_mat,
                    );
                }
            }
        }
        // Populate Ez edge averages (shares up to 4 cells in x-y)
        for i in 0..=nx {
            let il = if i == 0 { 0 } else { i - 1 };
            let ir = if i == nx { nx - 1 } else { i };
            for j in 0..=ny {
                let jl = if j == 0 { 0 } else { j - 1 };
                let jr = if j == ny { ny - 1 } else { j };
                for k in 0..nz {
                    let idx = (i * (ny + 1) + j) * nz + k;
                    let mut buf = [(0, 0, 0); 4];
                    let mut n = 0;
                    buf[n] = (il, jl, k); n += 1;
                    if jr != jl { buf[n] = (il, jr, k); n += 1; }
                    if ir != il { buf[n] = (ir, jl, k); n += 1; }
                    if ir != il && jr != jl { buf[n] = (ir, jr, k); n += 1; }
                    avg_edge(
                        FdtdAxis::Z, idx, &buf[..n],
                        &mut eps_ez, &mut sig_ez, &mut pec_ez_flag,
                        &mut g_ez, &mut h_ez,
                        &mut self.ade_edges, &mut self.ade_poles,
                        &self.materials, &self.cell_mat,
                    );
                }
            }
        }

        // Apply outer PEC boundaries
        let b = self.config.boundaries;
        if !b.x_min.is_pmc() {
            for j in 0..ny { for k in 0..=nz { pec_ey_flag[(j) * (nz + 1) + k] = true; } }
            for j in 0..=ny { for k in 0..nz { pec_ez_flag[j * nz + k] = true; } }
        }
        if !b.x_max.is_pmc() {
            for j in 0..ny { for k in 0..=nz { pec_ey_flag[(nx * ny + j) * (nz + 1) + k] = true; } }
            for j in 0..=ny { for k in 0..nz { pec_ez_flag[(nx * (ny + 1) + j) * nz + k] = true; } }
        }
        if !b.y_min.is_pmc() {
            for i in 0..nx { for k in 0..=nz { pec_ex_flag[(i * (ny + 1)) * (nz + 1) + k] = true; } }
            for i in 0..=nx { for k in 0..nz { pec_ez_flag[(i * (ny + 1)) * nz + k] = true; } }
        }
        if !b.y_max.is_pmc() {
            for i in 0..nx { for k in 0..=nz { pec_ex_flag[(i * (ny + 1) + ny) * (nz + 1) + k] = true; } }
            for i in 0..=nx { for k in 0..nz { pec_ez_flag[(i * (ny + 1) + ny) * nz + k] = true; } }
        }
        if !b.z_min.is_pmc() {
            for i in 0..nx { for j in 0..=ny { pec_ex_flag[(i * (ny + 1) + j) * (nz + 1)] = true; } }
            for i in 0..=nx { for j in 0..ny { pec_ey_flag[(i * ny + j) * (nz + 1)] = true; } }
        }
        if !b.z_max.is_pmc() {
            for i in 0..nx { for j in 0..=ny { pec_ex_flag[(i * (ny + 1) + j) * (nz + 1) + nz] = true; } }
            for i in 0..=nx { for j in 0..ny { pec_ey_flag[(i * ny + j) * (nz + 1) + nz] = true; } }
        }

        // Apply thin-sheet PEC rectangles
        for sheet in &self.pec_sheets {
            match sheet.axis_normal {
                FdtdAxis::X => {
                    let i = sheet.i0.min(nx);
                    for j in sheet.j0.min(ny)..sheet.j1.min(ny) {
                        for k in sheet.k0.min(nz)..=sheet.k1.min(nz) {
                            pec_ey_flag[(i * ny + j) * (nz + 1) + k] = true;
                        }
                    }
                    for j in sheet.j0.min(ny)..=sheet.j1.min(ny) {
                        for k in sheet.k0.min(nz)..sheet.k1.min(nz) {
                            pec_ez_flag[(i * (ny + 1) + j) * nz + k] = true;
                        }
                    }
                }
                FdtdAxis::Y => {
                    let j = sheet.j0.min(ny);
                    for i in sheet.i0.min(nx)..sheet.i1.min(nx) {
                        for k in sheet.k0.min(nz)..=sheet.k1.min(nz) {
                            pec_ex_flag[(i * (ny + 1) + j) * (nz + 1) + k] = true;
                        }
                    }
                    for i in sheet.i0.min(nx)..=sheet.i1.min(nx) {
                        for k in sheet.k0.min(nz)..sheet.k1.min(nz) {
                            pec_ez_flag[(i * (ny + 1) + j) * nz + k] = true;
                        }
                    }
                }
                FdtdAxis::Z => {
                    let k = sheet.k0.min(nz);
                    for i in sheet.i0.min(nx)..sheet.i1.min(nx) {
                        for j in sheet.j0.min(ny)..=sheet.j1.min(ny) {
                            pec_ex_flag[(i * (ny + 1) + j) * (nz + 1) + k] = true;
                        }
                    }
                    for i in sheet.i0.min(nx)..=sheet.i1.min(nx) {
                        for j in sheet.j0.min(ny)..sheet.j1.min(ny) {
                            pec_ey_flag[(i * ny + j) * (nz + 1) + k] = true;
                        }
                    }
                }
            }
        }

        // Fold passive lumped R, C, L and resistive lumped-port conductances into edge eps/sigma
        let edge_geom = |axis: FdtdAxis| -> (f64, f64) {
            match axis {
                FdtdAxis::X => (dx, dy * dz),
                FdtdAxis::Y => (dy, dx * dz),
                FdtdAxis::Z => (dz, dx * dy),
            }
        };
        let make_port_edges = |axis: FdtdAxis,
                               i: usize,
                               j: usize,
                               k: usize,
                               n_series: usize|
         -> Vec<RuntimePortEdge> {
            let ns = n_series.max(1);
            let (dl, da) = edge_geom(axis);
            let mut out = Vec::with_capacity(ns);
            for s in 0..ns {
                let (ei, ej, ek, idx) = match axis {
                    FdtdAxis::X => {
                        let ei = (i + s).min(nx - 1);
                        let ej = j.min(ny);
                        let ek = k.min(nz);
                        (ei, ej, ek, (ei * (ny + 1) + ej) * (nz + 1) + ek)
                    }
                    FdtdAxis::Y => {
                        let ei = i.min(nx);
                        let ej = (j + s).min(ny - 1);
                        let ek = k.min(nz);
                        (ei, ej, ek, (ei * ny + ej) * (nz + 1) + ek)
                    }
                    FdtdAxis::Z => {
                        let ei = i.min(nx);
                        let ej = j.min(ny);
                        let ek = (k + s).min(nz - 1);
                        (ei, ej, ek, (ei * (ny + 1) + ej) * nz + ek)
                    }
                };
                out.push(RuntimePortEdge {
                    idx,
                    dl,
                    da,
                    i: ei,
                    j: ej,
                    k: ek,
                    e_old: 0.0,
                    cb_e: 0.0,
                });
            }
            out
        };

        for lp in &mut self.lumped_ports {
            let ns = lp.spec.n_series.max(1);
            let r_tot = lp.spec.r_source_ohm.max(1.0e-6);
            lp.r_eff = r_tot;
            lp.edges = make_port_edges(lp.spec.axis, lp.spec.i, lp.spec.j, lp.spec.k, ns);
            let sig_add = (ns as f64) * lp.edges[0].dl / (r_tot * lp.edges[0].da);
            let (sig_arr, pec_arr) = match lp.spec.axis {
                FdtdAxis::X => (&mut sig_ex, &pec_ex_flag),
                FdtdAxis::Y => (&mut sig_ey, &pec_ey_flag),
                FdtdAxis::Z => (&mut sig_ez, &pec_ez_flag),
            };
            for e in &lp.edges {
                if !pec_arr[e.idx] {
                    sig_arr[e.idx] += sig_add;
                }
            }
            lp.v_dft.iter_mut().for_each(|c| *c = C64::new(0.0, 0.0));
            lp.i_dft.iter_mut().for_each(|c| *c = C64::new(0.0, 0.0));
            lp.trace_v.clear();
            lp.trace_i.clear();
            lp.trace_i_loop.clear();
        }

        for cp in &mut self.circuit_ports {
            cp.edges = make_port_edges(cp.spec.axis, cp.spec.i, cp.spec.j, cp.spec.k, cp.spec.n_series);
            cp.v_prev = 0.0;
            cp.v_dft.iter_mut().for_each(|c| *c = C64::new(0.0, 0.0));
            cp.i_dft.iter_mut().for_each(|c| *c = C64::new(0.0, 0.0));
            cp.trace_v.clear();
            cp.trace_i.clear();
            cp.trace_i_loop.clear();
        }

        self.inductors.clear();
        self.diodes.clear();
        for elem in &self.lumped_elements {
            let ns = elem.n_series.max(1);
            let edges = make_port_edges(elem.axis, elem.i, elem.j, elem.k, ns);
            let dl = edges[0].dl;
            let da = edges[0].da;
            match elem.kind {
                LumpedElementKind::Resistor { r_ohm } => {
                    let r_edge = r_ohm.max(1.0e-9) / ns as f64;
                    let sig_add = dl / (r_edge * da);
                    let sig_arr = match elem.axis {
                        FdtdAxis::X => &mut sig_ex,
                        FdtdAxis::Y => &mut sig_ey,
                        FdtdAxis::Z => &mut sig_ez,
                    };
                    for e in &edges {
                        sig_arr[e.idx] += sig_add;
                    }
                }
                LumpedElementKind::Capacitor { c_f } => {
                    let c_edge = c_f.max(0.0) * ns as f64;
                    let eps_add = c_edge * dl / da;
                    let eps_arr = match elem.axis {
                        FdtdAxis::X => &mut eps_ex,
                        FdtdAxis::Y => &mut eps_ey,
                        FdtdAxis::Z => &mut eps_ez,
                    };
                    for e in &edges {
                        eps_arr[e.idx] += eps_add;
                    }
                }
                LumpedElementKind::Inductor { l_h } => {
                    let l_edge = l_h.max(1.0e-18) / ns as f64;
                    // Trapezoidal rule adds g_L = dt/(2*L_edge) in parallel across the edge.
                    let sig_add = dt * dl / (2.0 * l_edge * da);
                    let sig_arr = match elem.axis {
                        FdtdAxis::X => &mut sig_ex,
                        FdtdAxis::Y => &mut sig_ey,
                        FdtdAxis::Z => &mut sig_ez,
                    };
                    for e in &edges {
                        sig_arr[e.idx] += sig_add;
                    }
                    self.inductors.push(RuntimeInductor {
                        axis: elem.axis,
                        i_state: vec![0.0; edges.len()],
                        edges,
                        l_edge,
                    });
                }
                LumpedElementKind::Diode {
                    i_sat_a,
                    n_vt_v,
                    r_series_ohm,
                    anode_plus,
                } => {
                    self.diodes.push(RuntimeDiode {
                        axis: elem.axis,
                        edges,
                        i_sat: i_sat_a.max(1.0e-24),
                        n_vt: n_vt_v.max(1.0e-4),
                        r_series: r_series_ohm.max(0.0) / ns as f64,
                        sign: if anode_plus { 1.0 } else { -1.0 },
                    });
                }
            }
        }

        // Finalize (ca, cb) coefficient arrays for E
        let build_ca_cb = |eps: &[f64],
                           sig: &[f64],
                           g: &[f64],
                           h: &[f64],
                           pec: &[bool]|
         -> (Vec<f64>, Vec<f64>, Vec<usize>) {
            let mut ca = vec![0.0; eps.len()];
            let mut cb = vec![0.0; eps.len()];
            let mut pec_list = Vec::new();
            for i in 0..eps.len() {
                if pec[i] {
                    pec_list.push(i);
                } else {
                    let a = eps[i] / dt + 0.5 * sig[i] + g[i];
                    let b = eps[i] / dt - 0.5 * sig[i] - h[i];
                    ca[i] = b / a;
                    cb[i] = 1.0 / a;
                }
            }
            (ca, cb, pec_list)
        };
        let (ca_ex, cb_ex, pec_ex) = build_ca_cb(&eps_ex, &sig_ex, &g_ex, &h_ex, &pec_ex_flag);
        let (ca_ey, cb_ey, pec_ey) = build_ca_cb(&eps_ey, &sig_ey, &g_ey, &h_ey, &pec_ey_flag);
        let (ca_ez, cb_ez, pec_ez) = build_ca_cb(&eps_ez, &sig_ez, &g_ez, &h_ez, &pec_ez_flag);
        self.ca_ex = ca_ex;
        self.cb_ex = cb_ex;
        self.ca_ey = ca_ey;
        self.cb_ey = cb_ey;
        self.ca_ez = ca_ez;
        self.cb_ez = cb_ez;
        self.pec_ex = pec_ex;
        self.pec_ey = pec_ey;
        self.pec_ez = pec_ez;

        // Cache cb_e for ADE edges, ports, inductors, diodes; drop ADE edges lying on PEC
        self.ade_edges.retain_mut(|ae| {
            let cb = match ae.axis {
                FdtdAxis::X => self.cb_ex[ae.idx],
                FdtdAxis::Y => self.cb_ey[ae.idx],
                FdtdAxis::Z => self.cb_ez[ae.idx],
            };
            ae.inv_a = cb;
            cb > 0.0
        });
        for lp in &mut self.lumped_ports {
            let cb_arr = match lp.spec.axis {
                FdtdAxis::X => &self.cb_ex,
                FdtdAxis::Y => &self.cb_ey,
                FdtdAxis::Z => &self.cb_ez,
            };
            for e in &mut lp.edges {
                e.cb_e = cb_arr[e.idx];
            }
        }
        for cp in &mut self.circuit_ports {
            let cb_arr = match cp.spec.axis {
                FdtdAxis::X => &self.cb_ex,
                FdtdAxis::Y => &self.cb_ey,
                FdtdAxis::Z => &self.cb_ez,
            };
            for e in &mut cp.edges {
                e.cb_e = cb_arr[e.idx];
            }
        }
        for ind in &mut self.inductors {
            let cb_arr = match ind.axis {
                FdtdAxis::X => &self.cb_ex,
                FdtdAxis::Y => &self.cb_ey,
                FdtdAxis::Z => &self.cb_ez,
            };
            for e in &mut ind.edges {
                e.cb_e = cb_arr[e.idx];
            }
        }
        for dio in &mut self.diodes {
            let cb_arr = match dio.axis {
                FdtdAxis::X => &self.cb_ex,
                FdtdAxis::Y => &self.cb_ey,
                FdtdAxis::Z => &self.cb_ez,
            };
            for e in &mut dio.edges {
                e.cb_e = cb_arr[e.idx];
            }
        }

        // H update coefficients (fast scalar path if every material is non-magnetic & lossless)
        self.db_vac = dt / MU0;
        self.all_nonmagnetic = self
            .materials
            .iter()
            .all(|m| (m.mu_r - 1.0).abs() < 1.0e-12 && m.sigma_m.abs() < 1.0e-15);
        if !self.all_nonmagnetic {
            self.da_hx = vec![1.0; self.hx.len()];
            self.db_hx = vec![self.db_vac; self.hx.len()];
            for i in 0..=nx {
                let il = if i == 0 { 0 } else { i - 1 };
                let ir = if i == nx { nx - 1 } else { i };
                for j in 0..ny {
                    for k in 0..nz {
                        let m0 = &self.materials[self.cell_mat[(il * ny + j) * nz + k] as usize];
                        let m1 = &self.materials[self.cell_mat[(ir * ny + j) * nz + k] as usize];
                        let mu = 0.5 * (m0.mu_r + m1.mu_r) * MU0;
                        let sm = 0.5 * (m0.sigma_m + m1.sigma_m);
                        let a = mu / dt + 0.5 * sm;
                        let idx = (i * ny + j) * nz + k;
                        self.da_hx[idx] = (mu / dt - 0.5 * sm) / a;
                        self.db_hx[idx] = 1.0 / a;
                    }
                }
            }
            self.da_hy = vec![1.0; self.hy.len()];
            self.db_hy = vec![self.db_vac; self.hy.len()];
            for i in 0..nx {
                for j in 0..=ny {
                    let jl = if j == 0 { 0 } else { j - 1 };
                    let jr = if j == ny { ny - 1 } else { j };
                    for k in 0..nz {
                        let m0 = &self.materials[self.cell_mat[(i * ny + jl) * nz + k] as usize];
                        let m1 = &self.materials[self.cell_mat[(i * ny + jr) * nz + k] as usize];
                        let mu = 0.5 * (m0.mu_r + m1.mu_r) * MU0;
                        let sm = 0.5 * (m0.sigma_m + m1.sigma_m);
                        let a = mu / dt + 0.5 * sm;
                        let idx = (i * (ny + 1) + j) * nz + k;
                        self.da_hy[idx] = (mu / dt - 0.5 * sm) / a;
                        self.db_hy[idx] = 1.0 / a;
                    }
                }
            }
            self.da_hz = vec![1.0; self.hz.len()];
            self.db_hz = vec![self.db_vac; self.hz.len()];
            for i in 0..nx {
                for j in 0..ny {
                    for k in 0..=nz {
                        let kl = if k == 0 { 0 } else { k - 1 };
                        let kr = if k == nz { nz - 1 } else { k };
                        let m0 = &self.materials[self.cell_mat[(i * ny + j) * nz + kl] as usize];
                        let m1 = &self.materials[self.cell_mat[(i * ny + j) * nz + kr] as usize];
                        let mu = 0.5 * (m0.mu_r + m1.mu_r) * MU0;
                        let sm = 0.5 * (m0.sigma_m + m1.sigma_m);
                        let a = mu / dt + 0.5 * sm;
                        let idx = (i * ny + j) * (nz + 1) + k;
                        self.da_hz[idx] = (mu / dt - 0.5 * sm) / a;
                        self.db_hz[idx] = 1.0 / a;
                    }
                }
            }
        } else {
            self.da_hx.clear();
            self.db_hx.clear();
            self.da_hy.clear();
            self.db_hy.clear();
            self.da_hz.clear();
            self.db_hz.clear();
        }

        // Build CPML coefficients and psi slab storage
        self.cx_min = b.x_min.cpml_params().map(|(c, m, k, a)| Cpml1d::build(c.min(nx), dx, dt, m, k, a, false));
        self.cx_max = b.x_max.cpml_params().map(|(c, m, k, a)| Cpml1d::build(c.min(nx), dx, dt, m, k, a, true));
        self.cy_min = b.y_min.cpml_params().map(|(c, m, k, a)| Cpml1d::build(c.min(ny), dy, dt, m, k, a, false));
        self.cy_max = b.y_max.cpml_params().map(|(c, m, k, a)| Cpml1d::build(c.min(ny), dy, dt, m, k, a, true));
        self.cz_min = b.z_min.cpml_params().map(|(c, m, k, a)| Cpml1d::build(c.min(nz), dz, dt, m, k, a, false));
        self.cz_max = b.z_max.cpml_params().map(|(c, m, k, a)| Cpml1d::build(c.min(nz), dz, dt, m, k, a, true));

        let alloc_opt = |opt: &Option<Cpml1d>, h_sz: usize, e_sz: usize| -> (Vec<f64>, Vec<f64>) {
            match opt {
                Some(c) => (vec![0.0; c.b_h.len() * h_sz], vec![0.0; c.b_e.len() * e_sz]),
                None => (Vec::new(), Vec::new()),
            }
        };
        let (hx0, ex0) = alloc_opt(&self.cx_min, (ny + 1) * nz, ny * (nz + 1));
        self.psi_hyx_0 = hx0;
        self.psi_eyx_0 = ex0;
        let (hx0b, ex0b) = alloc_opt(&self.cx_min, ny * (nz + 1), (ny + 1) * nz);
        self.psi_hzx_0 = hx0b;
        self.psi_ezx_0 = ex0b;
        let (hx1, ex1) = alloc_opt(&self.cx_max, (ny + 1) * nz, ny * (nz + 1));
        self.psi_hyx_1 = hx1;
        self.psi_eyx_1 = ex1;
        let (hx1b, ex1b) = alloc_opt(&self.cx_max, ny * (nz + 1), (ny + 1) * nz);
        self.psi_hzx_1 = hx1b;
        self.psi_ezx_1 = ex1b;

        let (hy0, ey0) = alloc_opt(&self.cy_min, (nx + 1) * nz, nx * (nz + 1));
        self.psi_hxy_0 = hy0;
        self.psi_exy_0 = ey0;
        let (hy0b, ey0b) = alloc_opt(&self.cy_min, nx * (nz + 1), (nx + 1) * nz);
        self.psi_hzy_0 = hy0b;
        self.psi_ezy_0 = ey0b;
        let (hy1, ey1) = alloc_opt(&self.cy_max, (nx + 1) * nz, nx * (nz + 1));
        self.psi_hxy_1 = hy1;
        self.psi_exy_1 = ey1;
        let (hy1b, ey1b) = alloc_opt(&self.cy_max, nx * (nz + 1), (nx + 1) * nz);
        self.psi_hzy_1 = hy1b;
        self.psi_ezy_1 = ey1b;

        let (hz0, ez0) = alloc_opt(&self.cz_min, (nx + 1) * ny, nx * (ny + 1));
        self.psi_hxz_0 = hz0;
        self.psi_exz_0 = ez0;
        let (hz0b, ez0b) = alloc_opt(&self.cz_min, nx * (ny + 1), (nx + 1) * ny);
        self.psi_hyz_0 = hz0b;
        self.psi_eyz_0 = ez0b;
        let (hz1, ez1) = alloc_opt(&self.cz_max, (nx + 1) * ny, nx * (ny + 1));
        self.psi_hxz_1 = hz1;
        self.psi_exz_1 = ez1;
        let (hz1b, ez1b) = alloc_opt(&self.cz_max, nx * (ny + 1), (nx + 1) * ny);
        self.psi_hyz_1 = hz1b;
        self.psi_eyz_1 = ez1b;

        // Initialize NTFF equivalence box accumulator
        self.ntff = self.config.ntff_box.and_then(|bx| {
            if nf > 0
                && bx.i0 >= 1
                && bx.i0 < bx.i1
                && bx.i1 < nx
                && bx.j0 >= 1
                && bx.j0 < bx.j1
                && bx.j1 < ny
                && bx.k0 >= 1
                && bx.k0 < bx.k1
                && bx.k1 < nz
            {
                Some(NtffAccum::new(bx, nf))
            } else {
                None
            }
        });

        // Initialize volumetric heating cell-center DFT accumulators
        let n_cells = nx * ny * nz;
        if self.config.record_heating_freq_idx.is_some_and(|fi| fi < nf) {
            self.heat_ex = vec![C64::new(0.0, 0.0); n_cells];
            self.heat_ey = vec![C64::new(0.0, 0.0); n_cells];
            self.heat_ez = vec![C64::new(0.0, 0.0); n_cells];
        } else {
            self.heat_ex.clear();
            self.heat_ey.clear();
            self.heat_ez.clear();
        }

        // Zero fields and PEC masks
        self.ex.fill(0.0);
        self.ey.fill(0.0);
        self.ez.fill(0.0);
        self.hx.fill(0.0);
        self.hy.fill(0.0);
        self.hz.fill(0.0);
        self.step_idx = 0;
        self.time_s.clear();
        self.peak_energy = 0.0;
        self.last_energy = 0.0;
        self.prepared = true;
    }

    #[inline]
    fn loop_current_at(&self, axis: FdtdAxis, i: usize, j: usize, k: usize) -> f64 {
        let (dx, dy, dz) = (self.config.dx, self.config.dy, self.config.dz);
        match axis {
            FdtdAxis::X => {
                if j == 0 || k == 0 {
                    return 0.0;
                }
                let dhz_dy = (self.hz[self.hz_idx(i, j, k)] - self.hz[self.hz_idx(i, j - 1, k)]) / dy;
                let dhy_dz = (self.hy[self.hy_idx(i, j, k)] - self.hy[self.hy_idx(i, j, k - 1)]) / dz;
                (dhz_dy - dhy_dz) * dy * dz
            }
            FdtdAxis::Y => {
                if i == 0 || k == 0 {
                    return 0.0;
                }
                let dhx_dz = (self.hx[self.hx_idx(i, j, k)] - self.hx[self.hx_idx(i, j, k - 1)]) / dz;
                let dhz_dx = (self.hz[self.hz_idx(i, j, k)] - self.hz[self.hz_idx(i - 1, j, k)]) / dx;
                (dhx_dz - dhz_dx) * dx * dz
            }
            FdtdAxis::Z => {
                if i == 0 || j == 0 {
                    return 0.0;
                }
                let dhy_dx = (self.hy[self.hy_idx(i, j, k)] - self.hy[self.hy_idx(i - 1, j, k)]) / dx;
                let dhx_dy = (self.hx[self.hx_idx(i, j, k)] - self.hx[self.hx_idx(i, j - 1, k)]) / dy;
                (dhy_dx - dhx_dy) * dx * dy
            }
        }
    }

    #[inline]
    fn e_field(&self, axis: FdtdAxis) -> &[f64] {
        match axis {
            FdtdAxis::X => &self.ex,
            FdtdAxis::Y => &self.ey,
            FdtdAxis::Z => &self.ez,
        }
    }

    fn update_h(&mut self) {
        let (nx, ny, nz) = (self.config.nx, self.config.ny, self.config.nz);
        let (inv_dx, inv_dy, inv_dz) = (1.0 / self.config.dx, 1.0 / self.config.dy, 1.0 / self.config.dz);
        let db_vac = self.db_vac;
        let use_par = nx * ny * nz >= RAYON_CELL_THRESHOLD;
        let ex = &self.ex;
        let ey = &self.ey;
        let ez = &self.ez;
        let nonmag = self.all_nonmagnetic;

        // Hx: (nx+1, ny, nz)
        let hx_row = ny * nz;
        if use_par {
            let da_hx = &self.da_hx;
            let db_hx = &self.db_hx;
            self.hx.par_chunks_mut(hx_row).enumerate().for_each(|(i, plane)| {
                let ey_i = i * ny * (nz + 1);
                let ez_i = i * (ny + 1) * nz;
                let h_i = i * hx_row;
                for j in 0..ny {
                    let ey_ij = ey_i + j * (nz + 1);
                    let ez_ij0 = ez_i + j * nz;
                    let ez_ij1 = ez_ij0 + nz;
                    let p_base = j * nz;
                    for k in 0..nz {
                        let curl = (ey[ey_ij + k + 1] - ey[ey_ij + k]) * inv_dz
                            - (ez[ez_ij1 + k] - ez[ez_ij0 + k]) * inv_dy;
                        if nonmag {
                            plane[p_base + k] += db_vac * curl;
                        } else {
                            let idx = h_i + p_base + k;
                            plane[p_base + k] = da_hx[idx] * plane[p_base + k] + db_hx[idx] * curl;
                        }
                    }
                }
            });
        } else {
            for i in 0..=nx {
                let ey_i = i * ny * (nz + 1);
                let ez_i = i * (ny + 1) * nz;
                let h_i = i * hx_row;
                for j in 0..ny {
                    let ey_ij = ey_i + j * (nz + 1);
                    let ez_ij0 = ez_i + j * nz;
                    let ez_ij1 = ez_ij0 + nz;
                    let h_ij = h_i + j * nz;
                    for k in 0..nz {
                        let curl = (ey[ey_ij + k + 1] - ey[ey_ij + k]) * inv_dz
                            - (ez[ez_ij1 + k] - ez[ez_ij0 + k]) * inv_dy;
                        let idx = h_ij + k;
                        if nonmag {
                            self.hx[idx] += db_vac * curl;
                        } else {
                            self.hx[idx] = self.da_hx[idx] * self.hx[idx] + self.db_hx[idx] * curl;
                        }
                    }
                }
            }
        }

        // Hy: (nx, ny+1, nz)
        let hy_row = (ny + 1) * nz;
        if use_par {
            let da_hy = &self.da_hy;
            let db_hy = &self.db_hy;
            self.hy.par_chunks_mut(hy_row).enumerate().for_each(|(i, plane)| {
                let ex_i = i * (ny + 1) * (nz + 1);
                let ez_i0 = i * (ny + 1) * nz;
                let ez_i1 = ez_i0 + (ny + 1) * nz;
                let h_i = i * hy_row;
                for j in 0..=ny {
                    let ex_ij = ex_i + j * (nz + 1);
                    let ez_ij0 = ez_i0 + j * nz;
                    let ez_ij1 = ez_i1 + j * nz;
                    let p_base = j * nz;
                    for k in 0..nz {
                        let curl = (ez[ez_ij1 + k] - ez[ez_ij0 + k]) * inv_dx
                            - (ex[ex_ij + k + 1] - ex[ex_ij + k]) * inv_dz;
                        if nonmag {
                            plane[p_base + k] += db_vac * curl;
                        } else {
                            let idx = h_i + p_base + k;
                            plane[p_base + k] = da_hy[idx] * plane[p_base + k] + db_hy[idx] * curl;
                        }
                    }
                }
            });
        } else {
            for i in 0..nx {
                let ex_i = i * (ny + 1) * (nz + 1);
                let ez_i0 = i * (ny + 1) * nz;
                let ez_i1 = ez_i0 + (ny + 1) * nz;
                let h_i = i * hy_row;
                for j in 0..=ny {
                    let ex_ij = ex_i + j * (nz + 1);
                    let ez_ij0 = ez_i0 + j * nz;
                    let ez_ij1 = ez_i1 + j * nz;
                    let h_ij = h_i + j * nz;
                    for k in 0..nz {
                        let curl = (ez[ez_ij1 + k] - ez[ez_ij0 + k]) * inv_dx
                            - (ex[ex_ij + k + 1] - ex[ex_ij + k]) * inv_dz;
                        let idx = h_ij + k;
                        if nonmag {
                            self.hy[idx] += db_vac * curl;
                        } else {
                            self.hy[idx] = self.da_hy[idx] * self.hy[idx] + self.db_hy[idx] * curl;
                        }
                    }
                }
            }
        }

        // Hz: (nx, ny, nz+1)
        let hz_row = ny * (nz + 1);
        if use_par {
            let da_hz = &self.da_hz;
            let db_hz = &self.db_hz;
            self.hz.par_chunks_mut(hz_row).enumerate().for_each(|(i, plane)| {
                let ex_i = i * (ny + 1) * (nz + 1);
                let ey_i0 = i * ny * (nz + 1);
                let ey_i1 = ey_i0 + ny * (nz + 1);
                let h_i = i * hz_row;
                for j in 0..ny {
                    let ex_ij0 = ex_i + j * (nz + 1);
                    let ex_ij1 = ex_ij0 + (nz + 1);
                    let ey_ij0 = ey_i0 + j * (nz + 1);
                    let ey_ij1 = ey_i1 + j * (nz + 1);
                    let p_base = j * (nz + 1);
                    for k in 0..=nz {
                        let curl = (ex[ex_ij1 + k] - ex[ex_ij0 + k]) * inv_dy
                            - (ey[ey_ij1 + k] - ey[ey_ij0 + k]) * inv_dx;
                        if nonmag {
                            plane[p_base + k] += db_vac * curl;
                        } else {
                            let idx = h_i + p_base + k;
                            plane[p_base + k] = da_hz[idx] * plane[p_base + k] + db_hz[idx] * curl;
                        }
                    }
                }
            });
        } else {
            for i in 0..nx {
                let ex_i = i * (ny + 1) * (nz + 1);
                let ey_i0 = i * ny * (nz + 1);
                let ey_i1 = ey_i0 + ny * (nz + 1);
                let h_i = i * hz_row;
                for j in 0..ny {
                    let ex_ij0 = ex_i + j * (nz + 1);
                    let ex_ij1 = ex_ij0 + (nz + 1);
                    let ey_ij0 = ey_i0 + j * (nz + 1);
                    let ey_ij1 = ey_i1 + j * (nz + 1);
                    let h_ij = h_i + j * (nz + 1);
                    for k in 0..=nz {
                        let curl = (ex[ex_ij1 + k] - ex[ex_ij0 + k]) * inv_dy
                            - (ey[ey_ij1 + k] - ey[ey_ij0 + k]) * inv_dx;
                        let idx = h_ij + k;
                        if nonmag {
                            self.hz[idx] += db_vac * curl;
                        } else {
                            self.hz[idx] = self.da_hz[idx] * self.hz[idx] + self.db_hz[idx] * curl;
                        }
                    }
                }
            }
        }

        // CPML H corrections
        self.apply_cpml_h();
    }

    fn apply_cpml_h(&mut self) {
        let (nx, ny, nz) = (self.config.nx, self.config.ny, self.config.nz);
        let (inv_dx, inv_dy, inv_dz) = (1.0 / self.config.dx, 1.0 / self.config.dy, 1.0 / self.config.dz);
        let db_vac = self.db_vac;
        let nonmag = self.all_nonmagnetic;

        // X slabs (hy, hz)
        for (opt, is_max) in [(&self.cx_min, false), (&self.cx_max, true)] {
            if let Some(c) = opt {
                let nc = c.b_h.len();
                let i_start = if is_max { nx - nc } else { 0 };
                let (psi_hy, psi_hz) = if is_max {
                    (&mut self.psi_hyx_1, &mut self.psi_hzx_1)
                } else {
                    (&mut self.psi_hyx_0, &mut self.psi_hzx_0)
                };
                for s in 0..nc {
                    let i = i_start + s;
                    let (b, a, ik) = (c.b_h[s], c.a_h[s], c.ik_h_m1[s]);
                    for j in 0..=ny {
                        for k in 0..nz {
                            let d = (self.ez[(i + 1) * (ny + 1) * nz + j * nz + k]
                                - self.ez[i * (ny + 1) * nz + j * nz + k]) * inv_dx;
                            let p_idx = (s * (ny + 1) + j) * nz + k;
                            let p = b * psi_hy[p_idx] + a * d;
                            psi_hy[p_idx] = p;
                            let h_idx = (i * (ny + 1) + j) * nz + k;
                            let db = if nonmag { db_vac } else { self.db_hy[h_idx] };
                            self.hy[h_idx] += db * (ik * d + p);
                        }
                    }
                    for j in 0..ny {
                        for k in 0..=nz {
                            let d = (self.ey[(i + 1) * ny * (nz + 1) + j * (nz + 1) + k]
                                - self.ey[i * ny * (nz + 1) + j * (nz + 1) + k]) * inv_dx;
                            let p_idx = (s * ny + j) * (nz + 1) + k;
                            let p = b * psi_hz[p_idx] + a * d;
                            psi_hz[p_idx] = p;
                            let h_idx = (i * ny + j) * (nz + 1) + k;
                            let db = if nonmag { db_vac } else { self.db_hz[h_idx] };
                            self.hz[h_idx] -= db * (ik * d + p);
                        }
                    }
                }
            }
        }

        // Y slabs (hx, hz)
        for (opt, is_max) in [(&self.cy_min, false), (&self.cy_max, true)] {
            if let Some(c) = opt {
                let nc = c.b_h.len();
                let j_start = if is_max { ny - nc } else { 0 };
                let (psi_hx, psi_hz) = if is_max {
                    (&mut self.psi_hxy_1, &mut self.psi_hzy_1)
                } else {
                    (&mut self.psi_hxy_0, &mut self.psi_hzy_0)
                };
                for i in 0..=nx {
                    for s in 0..nc {
                        let j = j_start + s;
                        let (b, a, ik) = (c.b_h[s], c.a_h[s], c.ik_h_m1[s]);
                        for k in 0..nz {
                            let d = (self.ez[(i * (ny + 1) + j + 1) * nz + k]
                                - self.ez[(i * (ny + 1) + j) * nz + k]) * inv_dy;
                            let p_idx = (i * nc + s) * nz + k;
                            let p = b * psi_hx[p_idx] + a * d;
                            psi_hx[p_idx] = p;
                            let h_idx = (i * ny + j) * nz + k;
                            let db = if nonmag { db_vac } else { self.db_hx[h_idx] };
                            self.hx[h_idx] -= db * (ik * d + p);
                        }
                    }
                }
                for i in 0..nx {
                    for s in 0..nc {
                        let j = j_start + s;
                        let (b, a, ik) = (c.b_h[s], c.a_h[s], c.ik_h_m1[s]);
                        for k in 0..=nz {
                            let d = (self.ex[(i * (ny + 1) + j + 1) * (nz + 1) + k]
                                - self.ex[(i * (ny + 1) + j) * (nz + 1) + k]) * inv_dy;
                            let p_idx = (i * nc + s) * (nz + 1) + k;
                            let p = b * psi_hz[p_idx] + a * d;
                            psi_hz[p_idx] = p;
                            let h_idx = (i * ny + j) * (nz + 1) + k;
                            let db = if nonmag { db_vac } else { self.db_hz[h_idx] };
                            self.hz[h_idx] += db * (ik * d + p);
                        }
                    }
                }
            }
        }

        // Z slabs (hx, hy)
        for (opt, is_max) in [(&self.cz_min, false), (&self.cz_max, true)] {
            if let Some(c) = opt {
                let nc = c.b_h.len();
                let k_start = if is_max { nz - nc } else { 0 };
                let (psi_hx, psi_hy) = if is_max {
                    (&mut self.psi_hxz_1, &mut self.psi_hyz_1)
                } else {
                    (&mut self.psi_hxz_0, &mut self.psi_hyz_0)
                };
                for i in 0..=nx {
                    for j in 0..ny {
                        for s in 0..nc {
                            let k = k_start + s;
                            let (b, a, ik) = (c.b_h[s], c.a_h[s], c.ik_h_m1[s]);
                            let d = (self.ey[(i * ny + j) * (nz + 1) + k + 1]
                                - self.ey[(i * ny + j) * (nz + 1) + k]) * inv_dz;
                            let p_idx = (i * ny + j) * nc + s;
                            let p = b * psi_hx[p_idx] + a * d;
                            psi_hx[p_idx] = p;
                            let h_idx = (i * ny + j) * nz + k;
                            let db = if nonmag { db_vac } else { self.db_hx[h_idx] };
                            self.hx[h_idx] += db * (ik * d + p);
                        }
                    }
                }
                for i in 0..nx {
                    for j in 0..=ny {
                        for s in 0..nc {
                            let k = k_start + s;
                            let (b, a, ik) = (c.b_h[s], c.a_h[s], c.ik_h_m1[s]);
                            let d = (self.ex[(i * (ny + 1) + j) * (nz + 1) + k + 1]
                                - self.ex[(i * (ny + 1) + j) * (nz + 1) + k]) * inv_dz;
                            let p_idx = (i * (ny + 1) + j) * nc + s;
                            let p = b * psi_hy[p_idx] + a * d;
                            psi_hy[p_idx] = p;
                            let h_idx = (i * (ny + 1) + j) * nz + k;
                            let db = if nonmag { db_vac } else { self.db_hy[h_idx] };
                            self.hy[h_idx] -= db * (ik * d + p);
                        }
                    }
                }
            }
        }
    }

    fn update_e(&mut self) {
        let (nx, ny, nz) = (self.config.nx, self.config.ny, self.config.nz);
        let (inv_dx, inv_dy, inv_dz) = (1.0 / self.config.dx, 1.0 / self.config.dy, 1.0 / self.config.dz);
        let use_par = nx * ny * nz >= RAYON_CELL_THRESHOLD;
        let hx = &self.hx;
        let hy = &self.hy;
        let hz = &self.hz;

        // Ex interior: i in 0..nx, j in 1..ny, k in 1..nz
        let ex_row = (ny + 1) * (nz + 1);
        if use_par {
            let ca = &self.ca_ex;
            let cb = &self.cb_ex;
            self.ex.par_chunks_mut(ex_row).enumerate().for_each(|(i, plane)| {
                let hz_i = i * ny * (nz + 1);
                let hy_i = i * (ny + 1) * nz;
                let e_i = i * ex_row;
                for j in 1..ny {
                    let hz_j1 = hz_i + j * (nz + 1);
                    let hz_j0 = hz_j1 - (nz + 1);
                    let hy_j = hy_i + j * nz;
                    let p_base = j * (nz + 1);
                    for k in 1..nz {
                        let curl = (hz[hz_j1 + k] - hz[hz_j0 + k]) * inv_dy
                            - (hy[hy_j + k] - hy[hy_j + k - 1]) * inv_dz;
                        let idx = e_i + p_base + k;
                        plane[p_base + k] = ca[idx] * plane[p_base + k] + cb[idx] * curl;
                    }
                }
            });
        } else {
            for i in 0..nx {
                let hz_i = i * ny * (nz + 1);
                let hy_i = i * (ny + 1) * nz;
                let e_i = i * ex_row;
                for j in 1..ny {
                    let hz_j1 = hz_i + j * (nz + 1);
                    let hz_j0 = hz_j1 - (nz + 1);
                    let hy_j = hy_i + j * nz;
                    let e_ij = e_i + j * (nz + 1);
                    for k in 1..nz {
                        let curl = (hz[hz_j1 + k] - hz[hz_j0 + k]) * inv_dy
                            - (hy[hy_j + k] - hy[hy_j + k - 1]) * inv_dz;
                        let idx = e_ij + k;
                        self.ex[idx] = self.ca_ex[idx] * self.ex[idx] + self.cb_ex[idx] * curl;
                    }
                }
            }
        }

        // Ey interior: i in 1..nx, j in 0..ny, k in 1..nz
        let ey_row = ny * (nz + 1);
        if use_par {
            let ca = &self.ca_ey;
            let cb = &self.cb_ey;
            self.ey.par_chunks_mut(ey_row).enumerate().for_each(|(i, plane)| {
                if i == 0 || i == nx {
                    return;
                }
                let hx_i = i * ny * nz;
                let hz_i1 = i * ny * (nz + 1);
                let hz_i0 = hz_i1 - ny * (nz + 1);
                let e_i = i * ey_row;
                for j in 0..ny {
                    let hx_ij = hx_i + j * nz;
                    let hz_ij1 = hz_i1 + j * (nz + 1);
                    let hz_ij0 = hz_i0 + j * (nz + 1);
                    let p_base = j * (nz + 1);
                    for k in 1..nz {
                        let curl = (hx[hx_ij + k] - hx[hx_ij + k - 1]) * inv_dz
                            - (hz[hz_ij1 + k] - hz[hz_ij0 + k]) * inv_dx;
                        let idx = e_i + p_base + k;
                        plane[p_base + k] = ca[idx] * plane[p_base + k] + cb[idx] * curl;
                    }
                }
            });
        } else {
            for i in 1..nx {
                let hx_i = i * ny * nz;
                let hz_i1 = i * ny * (nz + 1);
                let hz_i0 = hz_i1 - ny * (nz + 1);
                let e_i = i * ey_row;
                for j in 0..ny {
                    let hx_ij = hx_i + j * nz;
                    let hz_ij1 = hz_i1 + j * (nz + 1);
                    let hz_ij0 = hz_i0 + j * (nz + 1);
                    let e_ij = e_i + j * (nz + 1);
                    for k in 1..nz {
                        let curl = (hx[hx_ij + k] - hx[hx_ij + k - 1]) * inv_dz
                            - (hz[hz_ij1 + k] - hz[hz_ij0 + k]) * inv_dx;
                        let idx = e_ij + k;
                        self.ey[idx] = self.ca_ey[idx] * self.ey[idx] + self.cb_ey[idx] * curl;
                    }
                }
            }
        }

        // Ez interior: i in 1..nx, j in 1..ny, k in 0..nz
        let ez_row = (ny + 1) * nz;
        if use_par {
            let ca = &self.ca_ez;
            let cb = &self.cb_ez;
            self.ez.par_chunks_mut(ez_row).enumerate().for_each(|(i, plane)| {
                if i == 0 || i == nx {
                    return;
                }
                let hy_i1 = i * (ny + 1) * nz;
                let hy_i0 = hy_i1 - (ny + 1) * nz;
                let hx_i = i * ny * nz;
                let e_i = i * ez_row;
                for j in 1..ny {
                    let hy_ij1 = hy_i1 + j * nz;
                    let hy_ij0 = hy_i0 + j * nz;
                    let hx_ij1 = hx_i + j * nz;
                    let hx_ij0 = hx_ij1 - nz;
                    let p_base = j * nz;
                    for k in 0..nz {
                        let curl = (hy[hy_ij1 + k] - hy[hy_ij0 + k]) * inv_dx
                            - (hx[hx_ij1 + k] - hx[hx_ij0 + k]) * inv_dy;
                        let idx = e_i + p_base + k;
                        plane[p_base + k] = ca[idx] * plane[p_base + k] + cb[idx] * curl;
                    }
                }
            });
        } else {
            for i in 1..nx {
                let hy_i1 = i * (ny + 1) * nz;
                let hy_i0 = hy_i1 - (ny + 1) * nz;
                let hx_i = i * ny * nz;
                let e_i = i * ez_row;
                for j in 1..ny {
                    let hy_ij1 = hy_i1 + j * nz;
                    let hy_ij0 = hy_i0 + j * nz;
                    let hx_ij1 = hx_i + j * nz;
                    let hx_ij0 = hx_ij1 - nz;
                    let e_ij = e_i + j * nz;
                    for k in 0..nz {
                        let curl = (hy[hy_ij1 + k] - hy[hy_ij0 + k]) * inv_dx
                            - (hx[hx_ij1 + k] - hx[hx_ij0 + k]) * inv_dy;
                        let idx = e_ij + k;
                        self.ez[idx] = self.ca_ez[idx] * self.ez[idx] + self.cb_ez[idx] * curl;
                    }
                }
            }
        }

        // PMC outer face updates (handling face junctions cleanly with odd-symmetry ghost H)
        self.apply_pmc_e();
        // CPML E corrections
        self.apply_cpml_e();
    }

    fn apply_pmc_e(&mut self) {
        let (nx, ny, nz) = (self.config.nx, self.config.ny, self.config.nz);
        let (inv_dx, inv_dy, inv_dz) = (1.0 / self.config.dx, 1.0 / self.config.dy, 1.0 / self.config.dz);
        let b = self.config.boundaries;
        let px0 = b.x_min.is_pmc();
        let px1 = b.x_max.is_pmc();
        let py0 = b.y_min.is_pmc();
        let py1 = b.y_max.is_pmc();
        let pz0 = b.z_min.is_pmc();
        let pz1 = b.z_max.is_pmc();

        if py0 || py1 || pz0 || pz1 {
            let j_lo = if py0 { 0 } else { 1 };
            let j_hi = if py1 { ny + 1 } else { ny };
            let k_lo = if pz0 { 0 } else { 1 };
            let k_hi = if pz1 { nz + 1 } else { nz };
            for i in 0..nx {
                for j in j_lo..j_hi {
                    let on_y = j == 0 || j == ny;
                    for k in k_lo..k_hi {
                        let on_z = k == 0 || k == nz;
                        if !on_y && !on_z {
                            continue;
                        }
                        let dhz_dy = if j == 0 {
                            2.0 * self.hz[self.hz_idx(i, 0, k)] * inv_dy
                        } else if j == ny {
                            -2.0 * self.hz[self.hz_idx(i, ny - 1, k)] * inv_dy
                        } else {
                            (self.hz[self.hz_idx(i, j, k)] - self.hz[self.hz_idx(i, j - 1, k)]) * inv_dy
                        };
                        let dhy_dz = if k == 0 {
                            2.0 * self.hy[self.hy_idx(i, j, 0)] * inv_dz
                        } else if k == nz {
                            -2.0 * self.hy[self.hy_idx(i, j, nz - 1)] * inv_dz
                        } else {
                            (self.hy[self.hy_idx(i, j, k)] - self.hy[self.hy_idx(i, j, k - 1)]) * inv_dz
                        };
                        let idx = self.ex_idx(i, j, k);
                        self.ex[idx] = self.ca_ex[idx] * self.ex[idx] + self.cb_ex[idx] * (dhz_dy - dhy_dz);
                    }
                }
            }
        }

        if px0 || px1 || pz0 || pz1 {
            let i_lo = if px0 { 0 } else { 1 };
            let i_hi = if px1 { nx + 1 } else { nx };
            let k_lo = if pz0 { 0 } else { 1 };
            let k_hi = if pz1 { nz + 1 } else { nz };
            for i in i_lo..i_hi {
                let on_x = i == 0 || i == nx;
                for j in 0..ny {
                    for k in k_lo..k_hi {
                        let on_z = k == 0 || k == nz;
                        if !on_x && !on_z {
                            continue;
                        }
                        let dhx_dz = if k == 0 {
                            2.0 * self.hx[self.hx_idx(i, j, 0)] * inv_dz
                        } else if k == nz {
                            -2.0 * self.hx[self.hx_idx(i, j, nz - 1)] * inv_dz
                        } else {
                            (self.hx[self.hx_idx(i, j, k)] - self.hx[self.hx_idx(i, j, k - 1)]) * inv_dz
                        };
                        let dhz_dx = if i == 0 {
                            2.0 * self.hz[self.hz_idx(0, j, k)] * inv_dx
                        } else if i == nx {
                            -2.0 * self.hz[self.hz_idx(nx - 1, j, k)] * inv_dx
                        } else {
                            (self.hz[self.hz_idx(i, j, k)] - self.hz[self.hz_idx(i - 1, j, k)]) * inv_dx
                        };
                        let idx = self.ey_idx(i, j, k);
                        self.ey[idx] = self.ca_ey[idx] * self.ey[idx] + self.cb_ey[idx] * (dhx_dz - dhz_dx);
                    }
                }
            }
        }

        if px0 || px1 || py0 || py1 {
            let i_lo = if px0 { 0 } else { 1 };
            let i_hi = if px1 { nx + 1 } else { nx };
            let j_lo = if py0 { 0 } else { 1 };
            let j_hi = if py1 { ny + 1 } else { ny };
            for i in i_lo..i_hi {
                let on_x = i == 0 || i == nx;
                for j in j_lo..j_hi {
                    let on_y = j == 0 || j == ny;
                    if !on_x && !on_y {
                        continue;
                    }
                    for k in 0..nz {
                        let dhy_dx = if i == 0 {
                            2.0 * self.hy[self.hy_idx(0, j, k)] * inv_dx
                        } else if i == nx {
                            -2.0 * self.hy[self.hy_idx(nx - 1, j, k)] * inv_dx
                        } else {
                            (self.hy[self.hy_idx(i, j, k)] - self.hy[self.hy_idx(i - 1, j, k)]) * inv_dx
                        };
                        let dhx_dy = if j == 0 {
                            2.0 * self.hx[self.hx_idx(i, 0, k)] * inv_dy
                        } else if j == ny {
                            -2.0 * self.hx[self.hx_idx(i, ny - 1, k)] * inv_dy
                        } else {
                            (self.hx[self.hx_idx(i, j, k)] - self.hx[self.hx_idx(i, j - 1, k)]) * inv_dy
                        };
                        let idx = self.ez_idx(i, j, k);
                        self.ez[idx] = self.ca_ez[idx] * self.ez[idx] + self.cb_ez[idx] * (dhy_dx - dhx_dy);
                    }
                }
            }
        }
    }

    fn apply_cpml_e(&mut self) {
        let (nx, ny, nz) = (self.config.nx, self.config.ny, self.config.nz);
        let (inv_dx, inv_dy, inv_dz) = (1.0 / self.config.dx, 1.0 / self.config.dy, 1.0 / self.config.dz);
        let bd = self.config.boundaries;
        let i_lo = if bd.x_min.is_pmc() { 0 } else { 1 };
        let i_hi = if bd.x_max.is_pmc() { nx + 1 } else { nx };
        let j_lo = if bd.y_min.is_pmc() { 0 } else { 1 };
        let j_hi = if bd.y_max.is_pmc() { ny + 1 } else { ny };
        let k_lo = if bd.z_min.is_pmc() { 0 } else { 1 };
        let k_hi = if bd.z_max.is_pmc() { nz + 1 } else { nz };

        // X slabs (ey, ez)
        for (opt, is_max) in [(&self.cx_min, false), (&self.cx_max, true)] {
            if let Some(c) = opt {
                let nc_e = c.b_e.len();
                let i_start = if is_max { nx - nc_e } else { 1 };
                let (psi_ey, psi_ez) = if is_max {
                    (&mut self.psi_eyx_1, &mut self.psi_ezx_1)
                } else {
                    (&mut self.psi_eyx_0, &mut self.psi_ezx_0)
                };
                for s in 0..nc_e {
                    let i = i_start + s;
                    let (b, a, ik) = (c.b_e[s], c.a_e[s], c.ik_e_m1[s]);
                    for j in 0..ny {
                        for k in k_lo..k_hi {
                            let d = (self.hz[(i * ny + j) * (nz + 1) + k]
                                - self.hz[((i - 1) * ny + j) * (nz + 1) + k]) * inv_dx;
                            let p_idx = (s * ny + j) * (nz + 1) + k;
                            let p = b * psi_ey[p_idx] + a * d;
                            psi_ey[p_idx] = p;
                            let e_idx = (i * ny + j) * (nz + 1) + k;
                            self.ey[e_idx] -= self.cb_ey[e_idx] * (ik * d + p);
                        }
                    }
                    for j in j_lo..j_hi {
                        for k in 0..nz {
                            let d = (self.hy[(i * (ny + 1) + j) * nz + k]
                                - self.hy[((i - 1) * (ny + 1) + j) * nz + k]) * inv_dx;
                            let p_idx = (s * (ny + 1) + j) * nz + k;
                            let p = b * psi_ez[p_idx] + a * d;
                            psi_ez[p_idx] = p;
                            let e_idx = (i * (ny + 1) + j) * nz + k;
                            self.ez[e_idx] += self.cb_ez[e_idx] * (ik * d + p);
                        }
                    }
                }
            }
        }
        // Y slabs (ex, ez)
        for (opt, is_max) in [(&self.cy_min, false), (&self.cy_max, true)] {
            if let Some(c) = opt {
                let nc_e = c.b_e.len();
                let j_start = if is_max { ny - nc_e } else { 1 };
                let (psi_ex, psi_ez) = if is_max {
                    (&mut self.psi_exy_1, &mut self.psi_ezy_1)
                } else {
                    (&mut self.psi_exy_0, &mut self.psi_ezy_0)
                };
                for i in 0..nx {
                    for s in 0..nc_e {
                        let j = j_start + s;
                        let (b, a, ik) = (c.b_e[s], c.a_e[s], c.ik_e_m1[s]);
                        for k in k_lo..k_hi {
                            let d = (self.hz[(i * ny + j) * (nz + 1) + k]
                                - self.hz[(i * ny + j - 1) * (nz + 1) + k]) * inv_dy;
                            let p_idx = (i * nc_e + s) * (nz + 1) + k;
                            let p = b * psi_ex[p_idx] + a * d;
                            psi_ex[p_idx] = p;
                            let e_idx = (i * (ny + 1) + j) * (nz + 1) + k;
                            self.ex[e_idx] += self.cb_ex[e_idx] * (ik * d + p);
                        }
                    }
                }
                for i in i_lo..i_hi {
                    for s in 0..nc_e {
                        let j = j_start + s;
                        let (b, a, ik) = (c.b_e[s], c.a_e[s], c.ik_e_m1[s]);
                        for k in 0..nz {
                            let d = (self.hx[(i * ny + j) * nz + k]
                                - self.hx[(i * ny + j - 1) * nz + k]) * inv_dy;
                            let p_idx = (i * nc_e + s) * nz + k;
                            let p = b * psi_ez[p_idx] + a * d;
                            psi_ez[p_idx] = p;
                            let e_idx = (i * (ny + 1) + j) * nz + k;
                            self.ez[e_idx] -= self.cb_ez[e_idx] * (ik * d + p);
                        }
                    }
                }
            }
        }
        // Z slabs (ex, ey)
        for (opt, is_max) in [(&self.cz_min, false), (&self.cz_max, true)] {
            if let Some(c) = opt {
                let nc_e = c.b_e.len();
                let k_start = if is_max { nz - nc_e } else { 1 };
                let (psi_ex, psi_ey) = if is_max {
                    (&mut self.psi_exz_1, &mut self.psi_eyz_1)
                } else {
                    (&mut self.psi_exz_0, &mut self.psi_eyz_0)
                };
                for i in 0..nx {
                    for j in j_lo..j_hi {
                        for s in 0..nc_e {
                            let k = k_start + s;
                            let (b, a, ik) = (c.b_e[s], c.a_e[s], c.ik_e_m1[s]);
                            let d = (self.hy[(i * (ny + 1) + j) * nz + k]
                                - self.hy[(i * (ny + 1) + j) * nz + k - 1]) * inv_dz;
                            let p_idx = (i * (ny + 1) + j) * nc_e + s;
                            let p = b * psi_ex[p_idx] + a * d;
                            psi_ex[p_idx] = p;
                            let e_idx = (i * (ny + 1) + j) * (nz + 1) + k;
                            self.ex[e_idx] -= self.cb_ex[e_idx] * (ik * d + p);
                        }
                    }
                }
                for i in i_lo..i_hi {
                    for j in 0..ny {
                        for s in 0..nc_e {
                            let k = k_start + s;
                            let (b, a, ik) = (c.b_e[s], c.a_e[s], c.ik_e_m1[s]);
                            let d = (self.hx[(i * ny + j) * nz + k]
                                - self.hx[(i * ny + j) * nz + k - 1]) * inv_dz;
                            let p_idx = (i * ny + j) * nc_e + s;
                            let p = b * psi_ey[p_idx] + a * d;
                            psi_ey[p_idx] = p;
                            let e_idx = (i * ny + j) * (nz + 1) + k;
                            self.ey[e_idx] += self.cb_ey[e_idx] * (ik * d + p);
                        }
                    }
                }
            }
        }
    }

    fn accumulate_ntff_h(&mut self, t_h: f64) {
        let Some(ntff) = self.ntff.as_mut() else {
            return;
        };
        let b = ntff.b;
        let (ny, nz) = (self.config.ny, self.config.nz);
        let hy = &self.hy;
        let hz = &self.hz;
        let hx = &self.hx;
        let hy_idx = |i: usize, j: usize, k: usize| (i * (ny + 1) + j) * nz + k;
        let hz_idx = |i: usize, j: usize, k: usize| (i * ny + j) * (nz + 1) + k;
        let hx_idx = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;
        let nx_b = b.i1 - b.i0;
        let ny_b = b.j1 - b.j0;
        let nz_b = b.k1 - b.k0;

        for (fi, &omega) in self.omega_dft.iter().enumerate() {
            let ph = C64::from_polar(1.0, -omega * t_h);
            // X faces (xm at i0, xp at i1)
            for (i_f, face) in [(b.i0, &mut ntff.xm), (b.i1, &mut ntff.xp)] {
                let h1 = &mut face.h1[fi];
                let h2 = &mut face.h2[fi];
                for jj in 0..ny_b {
                    let j = b.j0 + jj;
                    for kk in 0..nz_b {
                        let k = b.k0 + kk;
                        let idx = jj * nz_b + kk;
                        let hy_avg = 0.25 * (hy[hy_idx(i_f - 1, j, k)] + hy[hy_idx(i_f, j, k)]
                            + hy[hy_idx(i_f - 1, j + 1, k)] + hy[hy_idx(i_f, j + 1, k)]);
                        let hz_avg = 0.25 * (hz[hz_idx(i_f - 1, j, k)] + hz[hz_idx(i_f, j, k)]
                            + hz[hz_idx(i_f - 1, j, k + 1)] + hz[hz_idx(i_f, j, k + 1)]);
                        h1[idx] += ph * hy_avg;
                        h2[idx] += ph * hz_avg;
                    }
                }
            }
            // Y faces (ym at j0, yp at j1)
            for (j_f, face) in [(b.j0, &mut ntff.ym), (b.j1, &mut ntff.yp)] {
                let h1 = &mut face.h1[fi];
                let h2 = &mut face.h2[fi];
                for ii in 0..nx_b {
                    let i = b.i0 + ii;
                    for kk in 0..nz_b {
                        let k = b.k0 + kk;
                        let idx = ii * nz_b + kk;
                        let hx_avg = 0.25 * (hx[hx_idx(i, j_f - 1, k)] + hx[hx_idx(i, j_f, k)]
                            + hx[hx_idx(i + 1, j_f - 1, k)] + hx[hx_idx(i + 1, j_f, k)]);
                        let hz_avg = 0.25 * (hz[hz_idx(i, j_f - 1, k)] + hz[hz_idx(i, j_f, k)]
                            + hz[hz_idx(i, j_f - 1, k + 1)] + hz[hz_idx(i, j_f, k + 1)]);
                        h1[idx] += ph * hx_avg;
                        h2[idx] += ph * hz_avg;
                    }
                }
            }
            // Z faces (zm at k0, zp at k1)
            for (k_f, face) in [(b.k0, &mut ntff.zm), (b.k1, &mut ntff.zp)] {
                let h1 = &mut face.h1[fi];
                let h2 = &mut face.h2[fi];
                for ii in 0..nx_b {
                    let i = b.i0 + ii;
                    for jj in 0..ny_b {
                        let j = b.j0 + jj;
                        let idx = ii * ny_b + jj;
                        let hx_avg = 0.25 * (hx[hx_idx(i, j, k_f - 1)] + hx[hx_idx(i, j, k_f)]
                            + hx[hx_idx(i + 1, j, k_f - 1)] + hx[hx_idx(i + 1, j, k_f)]);
                        let hy_avg = 0.25 * (hy[hy_idx(i, j, k_f - 1)] + hy[hy_idx(i, j, k_f)]
                            + hy[hy_idx(i, j + 1, k_f - 1)] + hy[hy_idx(i, j + 1, k_f)]);
                        h1[idx] += ph * hx_avg;
                        h2[idx] += ph * hy_avg;
                    }
                }
            }
        }
    }

    fn accumulate_ntff_e(&mut self, t_e: f64) {
        let Some(ntff) = self.ntff.as_mut() else {
            return;
        };
        let b = ntff.b;
        let (ny, nz) = (self.config.ny, self.config.nz);
        let ex = &self.ex;
        let ey = &self.ey;
        let ez = &self.ez;
        let ex_idx = |i: usize, j: usize, k: usize| (i * (ny + 1) + j) * (nz + 1) + k;
        let ey_idx = |i: usize, j: usize, k: usize| (i * ny + j) * (nz + 1) + k;
        let ez_idx = |i: usize, j: usize, k: usize| (i * (ny + 1) + j) * nz + k;
        let nx_b = b.i1 - b.i0;
        let ny_b = b.j1 - b.j0;
        let nz_b = b.k1 - b.k0;

        for (fi, &omega) in self.omega_dft.iter().enumerate() {
            let ph = C64::from_polar(1.0, -omega * t_e);
            for (i_f, face) in [(b.i0, &mut ntff.xm), (b.i1, &mut ntff.xp)] {
                let e1 = &mut face.e1[fi];
                let e2 = &mut face.e2[fi];
                for jj in 0..ny_b {
                    let j = b.j0 + jj;
                    for kk in 0..nz_b {
                        let k = b.k0 + kk;
                        let idx = jj * nz_b + kk;
                        e1[idx] += ph * 0.5 * (ey[ey_idx(i_f, j, k)] + ey[ey_idx(i_f, j, k + 1)]);
                        e2[idx] += ph * 0.5 * (ez[ez_idx(i_f, j, k)] + ez[ez_idx(i_f, j + 1, k)]);
                    }
                }
            }
            for (j_f, face) in [(b.j0, &mut ntff.ym), (b.j1, &mut ntff.yp)] {
                let e1 = &mut face.e1[fi];
                let e2 = &mut face.e2[fi];
                for ii in 0..nx_b {
                    let i = b.i0 + ii;
                    for kk in 0..nz_b {
                        let k = b.k0 + kk;
                        let idx = ii * nz_b + kk;
                        e1[idx] += ph * 0.5 * (ex[ex_idx(i, j_f, k)] + ex[ex_idx(i, j_f, k + 1)]);
                        e2[idx] += ph * 0.5 * (ez[ez_idx(i, j_f, k)] + ez[ez_idx(i + 1, j_f, k)]);
                    }
                }
            }
            for (k_f, face) in [(b.k0, &mut ntff.zm), (b.k1, &mut ntff.zp)] {
                let e1 = &mut face.e1[fi];
                let e2 = &mut face.e2[fi];
                for ii in 0..nx_b {
                    let i = b.i0 + ii;
                    for jj in 0..ny_b {
                        let j = b.j0 + jj;
                        let idx = ii * ny_b + jj;
                        e1[idx] += ph * 0.5 * (ex[ex_idx(i, j, k_f)] + ex[ex_idx(i, j + 1, k_f)]);
                        e2[idx] += ph * 0.5 * (ey[ey_idx(i, j, k_f)] + ey[ey_idx(i + 1, j, k_f)]);
                    }
                }
            }
        }
    }

    fn accumulate_heating_e(&mut self, t_e: f64) {
        let Some(fi) = self.config.record_heating_freq_idx else {
            return;
        };
        if fi >= self.omega_dft.len() || self.heat_ex.is_empty() {
            return;
        }
        let ph = C64::from_polar(1.0, -self.omega_dft[fi] * t_e);
        let (nx, ny, nz) = (self.config.nx, self.config.ny, self.config.nz);
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let c = (i * ny + j) * nz + k;
                    let ex_c = 0.25 * (self.ex[self.ex_idx(i, j, k)]
                        + self.ex[self.ex_idx(i, j + 1, k)]
                        + self.ex[self.ex_idx(i, j, k + 1)]
                        + self.ex[self.ex_idx(i, j + 1, k + 1)]);
                    let ey_c = 0.25 * (self.ey[self.ey_idx(i, j, k)]
                        + self.ey[self.ey_idx(i + 1, j, k)]
                        + self.ey[self.ey_idx(i, j, k + 1)]
                        + self.ey[self.ey_idx(i + 1, j, k + 1)]);
                    let ez_c = 0.25 * (self.ez[self.ez_idx(i, j, k)]
                        + self.ez[self.ez_idx(i + 1, j, k)]
                        + self.ez[self.ez_idx(i, j + 1, k)]
                        + self.ez[self.ez_idx(i + 1, j + 1, k)]);
                    self.heat_ex[c] += ph * ex_c;
                    self.heat_ey[c] += ph * ey_c;
                    self.heat_ez[c] += ph * ez_c;
                }
            }
        }
    }

    /// Unnormalized electric-field energy proxy $\sum (E_x^2 + E_y^2 + E_z^2)$ over the physical
    /// (non-CPML) interior domain.
    ///
    /// Artificial CFS-CPML absorbing layers are excluded because a complex-frequency-shifted
    /// stretched coordinate approaches a finite real limit $s(0) = \kappa + \sigma/\alpha$ at DC
    /// and retains slowly decaying low-frequency field energy inside the sponge (Roden & Gedney
    /// 2000; Taflove & Hagness 2005, Ch. 7) that is not reflected back into the physical grid.
    /// Falls back to summing the entire grid if no interior cells remain outside the CPML layers.
    pub fn e_field_energy_sq(&self) -> f64 {
        let (nx, ny, nz) = (self.config.nx, self.config.ny, self.config.nz);
        let px0 = self.cx_min.as_ref().map_or(0, |c| c.b_h.len());
        let px1 = nx.saturating_sub(self.cx_max.as_ref().map_or(0, |c| c.b_h.len()));
        let py0 = self.cy_min.as_ref().map_or(0, |c| c.b_h.len());
        let py1 = ny.saturating_sub(self.cy_max.as_ref().map_or(0, |c| c.b_h.len()));
        let pz0 = self.cz_min.as_ref().map_or(0, |c| c.b_h.len());
        let pz1 = nz.saturating_sub(self.cz_max.as_ref().map_or(0, |c| c.b_h.len()));
        let no_cpml = px0 == 0 && px1 == nx && py0 == 0 && py1 == ny && pz0 == 0 && pz1 == nz;
        if no_cpml || px0 >= px1 || py0 >= py1 || pz0 >= pz1 {
            let sx: f64 = self.ex.iter().map(|v| v * v).sum();
            let sy: f64 = self.ey.iter().map(|v| v * v).sum();
            let sz: f64 = self.ez.iter().map(|v| v * v).sum();
            return sx + sy + sz;
        }
        let mut sum = 0.0;
        for i in px0..px1 {
            for j in py0..=py1 {
                for k in pz0..=pz1 {
                    let v = self.ex[self.ex_idx(i, j, k)];
                    sum += v * v;
                }
            }
        }
        for i in px0..=px1 {
            for j in py0..py1 {
                for k in pz0..=pz1 {
                    let v = self.ey[self.ey_idx(i, j, k)];
                    sum += v * v;
                }
            }
        }
        for i in px0..=px1 {
            for j in py0..=py1 {
                for k in pz0..pz1 {
                    let v = self.ez[self.ez_idx(i, j, k)];
                    sum += v * v;
                }
            }
        }
        sum
    }

    /// Advances the FDTD grid by one explicit Yee time step with optional circuit co-simulation.
    pub fn step_with_circuit<F>(&mut self, mut circuit_cb: F)
    where
        F: FnMut(usize, f64, f64, f64) -> (f64, f64),
    {
        self.step_with_circuit_and_record(&mut circuit_cb, |_, _, _, _| {});
    }

    /// Advances the FDTD grid by one step, invoking both Norton query and finalized-state record.
    pub fn step_with_circuit_and_record<F, G>(&mut self, mut query_cb: F, mut record_cb: G)
    where
        F: FnMut(usize, f64, f64, f64) -> (f64, f64),
        G: FnMut(usize, f64, f64, f64),
    {
        if !self.prepared {
            self.prepare();
        }
        let n = self.step_idx;
        let dt = self.dt_s;
        let t_h = (n as f64 + 0.5) * dt;
        let t_e = (n as f64 + 1.0) * dt;

        // 1. Update H^{n+1/2} (+ CPML H)
        self.update_h();

        // 2. Accumulate tangential H on NTFF equivalence box at t_{n+1/2}
        self.accumulate_ntff_h(t_h);

        // 3. Snapshot previous E on sparse ADE edges, ports, inductors, and diodes
        for ae in &mut self.ade_edges {
            ae.e_old = match ae.axis {
                FdtdAxis::X => self.ex[ae.idx],
                FdtdAxis::Y => self.ey[ae.idx],
                FdtdAxis::Z => self.ez[ae.idx],
            };
        }
        for lp in &mut self.lumped_ports {
            let e_arr = match lp.spec.axis {
                FdtdAxis::X => &self.ex,
                FdtdAxis::Y => &self.ey,
                FdtdAxis::Z => &self.ez,
            };
            for e in &mut lp.edges {
                e.e_old = e_arr[e.idx];
            }
        }
        for cp in &mut self.circuit_ports {
            let e_arr = match cp.spec.axis {
                FdtdAxis::X => &self.ex,
                FdtdAxis::Y => &self.ey,
                FdtdAxis::Z => &self.ez,
            };
            for e in &mut cp.edges {
                e.e_old = e_arr[e.idx];
            }
        }
        for ind in &mut self.inductors {
            let e_arr = match ind.axis {
                FdtdAxis::X => &self.ex,
                FdtdAxis::Y => &self.ey,
                FdtdAxis::Z => &self.ez,
            };
            for e in &mut ind.edges {
                e.e_old = e_arr[e.idx];
            }
        }
        for dio in &mut self.diodes {
            let e_arr = match dio.axis {
                FdtdAxis::X => &self.ex,
                FdtdAxis::Y => &self.ey,
                FdtdAxis::Z => &self.ez,
            };
            for e in &mut dio.edges {
                e.e_old = e_arr[e.idx];
            }
        }

        // 4. Update E^{n+1} (+ PMC + CPML E)
        self.update_e();

        // 5. Subtract ADE polarization current source terms (implicit E^{n+1} coeff is already in ca/cb)
        for ae in &self.ade_edges {
            let mut src = 0.0;
            for p in &self.ade_poles[ae.pole_start..ae.pole_end] {
                src += p.coeff.alpha_j * p.j_p + p.coeff.alpha_p * p.p_pol;
            }
            let delta = ae.inv_a * src;
            match ae.axis {
                FdtdAxis::X => self.ex[ae.idx] -= delta,
                FdtdAxis::Y => self.ey[ae.idx] -= delta,
                FdtdAxis::Z => self.ez[ae.idx] -= delta,
            }
        }

        // 6. Soft point sources and TE10 modal waveguide launch
        for sp in &self.soft_points {
            let val = sp.scale * sp.waveform.eval(t_h);
            match sp.axis {
                FdtdAxis::X => self.ex[sp.idx] += val,
                FdtdAxis::Y => self.ey[sp.idx] += val,
                FdtdAxis::Z => self.ez[sp.idx] += val,
            }
        }
        if let Some(te) = &self.soft_te10 {
            let amp = te.scale * te.waveform.eval(t_h);
            let ny = self.config.ny;
            let nz = self.config.nz;
            let base = te.i_plane * (ny + 1) * nz;
            for (jj, &sy) in te.sin_y.iter().enumerate() {
                let row = base + (jj + 1) * nz;
                let inc = amp * sy;
                for k in 0..nz {
                    self.ez[row + k] += inc;
                }
            }
        }

        // 7a. Resistive voltage-source / matched-load lumped ports
        let mut src_v_step = 0.0;
        let mut has_src = false;
        for lp in &mut self.lumped_ports {
            let v_src = lp.spec.waveform.map_or(0.0, |w| w.eval(t_h));
            if lp.spec.waveform.is_some() && !has_src {
                src_v_step = v_src;
                has_src = true;
            }
            let i_src_eq = v_src / lp.r_eff;
            let e_arr = match lp.spec.axis {
                FdtdAxis::X => &mut self.ex,
                FdtdAxis::Y => &mut self.ey,
                FdtdAxis::Z => &mut self.ez,
            };
            for e in &lp.edges {
                if e.cb_e > 0.0 {
                    e_arr[e.idx] -= e.cb_e * (i_src_eq / e.da);
                }
            }
        }
        if has_src {
            for (fi, &omega) in self.omega_dft.iter().enumerate() {
                self.src_v_dft[fi] += C64::from_polar(1.0, -omega * t_h) * src_v_step;
            }
        }

        // 7b. Live circuit co-simulation Norton ports (exact Sherman-Morrison scalar update;
        // passive conductance g_eq clamped >= 0 for explicit stability, active current in i_eq).
        for cp in &mut self.circuit_ports {
            let (g_eq, i_eq) = query_cb(cp.spec.id, t_h, dt, cp.v_prev);
            let ns = cp.edges.len().max(1) as f64;
            let g_pos = g_eq.max(0.0);
            let e_arr = match cp.spec.axis {
                FdtdAxis::X => &mut self.ex,
                FdtdAxis::Y => &mut self.ey,
                FdtdAxis::Z => &mut self.ez,
            };
            let mut v_mid_tot = 0.0;
            for e in &cp.edges {
                if e.cb_e > 0.0 {
                    let a0 = 1.0 / e.cb_e;
                    let g_d = 0.5 * (g_pos * ns) * e.dl / e.da;
                    let e_new = (a0 * e_arr[e.idx] - g_d * e.e_old - i_eq / e.da) / (a0 + g_d);
                    e_arr[e.idx] = e_new;
                    v_mid_tot += -0.5 * (e_new + e.e_old) * e.dl;
                }
            }
            let i_into_em = i_eq - g_pos * v_mid_tot;
            cp.v_prev = v_mid_tot;
            cp.i_last = i_into_em;
            record_cb(cp.spec.id, t_h, v_mid_tot, i_into_em);
        }

        // 7c. Passive lumped inductors (conductance dt/(2L) baked into ca/cb)
        for ind in &mut self.inductors {
            let e_arr = match ind.axis {
                FdtdAxis::X => &mut self.ex,
                FdtdAxis::Y => &mut self.ey,
                FdtdAxis::Z => &mut self.ez,
            };
            for (s, e) in ind.edges.iter().enumerate() {
                if e.cb_e > 0.0 {
                    e_arr[e.idx] += e.cb_e * (ind.i_state[s] / e.da);
                    let v_mid = -0.5 * (e_arr[e.idx] + e.e_old) * e.dl;
                    ind.i_state[s] += (dt / ind.l_edge) * v_mid;
                }
            }
        }

        // 7d. Nonlinear Shockley diodes (damped Newton-Raphson per edge)
        for dio in &self.diodes {
            let e_arr = match dio.axis {
                FdtdAxis::X => &mut self.ex,
                FdtdAxis::Y => &mut self.ey,
                FdtdAxis::Z => &mut self.ez,
            };
            for e in &dio.edges {
                if e.cb_e <= 0.0 {
                    continue;
                }
                let a_v = (1.0 / e.cb_e) * (e.da / e.dl);
                let v_base = -e_arr[e.idx] * e.dl;
                let v_old = -e.e_old * e.dl;
                let mut v = v_base;
                for _ in 0..24 {
                    let v_mid = 0.5 * (v + v_old);
                    let (id, gd) = shockley_iv_g(dio.sign * v_mid, dio.i_sat, dio.n_vt, dio.r_series);
                    let f = a_v * (v - v_base) + dio.sign * id;
                    let df = a_v + 0.5 * gd;
                    let dv = f / df;
                    v -= dv;
                    if dv.abs() <= 1.0e-11 * (1.0 + v.abs()) {
                        break;
                    }
                }
                e_arr[e.idx] = -v / e.dl;
            }
        }

        // 8. Final safety guard keeping PEC edges strictly zero
        for &idx in &self.pec_ex {
            self.ex[idx] = 0.0;
        }
        for &idx in &self.pec_ey {
            self.ey[idx] = 0.0;
        }
        for &idx in &self.pec_ez {
            self.ez[idx] = 0.0;
        }

        // 9. Advance ADE polarization states using finalized E^{n+1} and E^n
        for ae in &self.ade_edges {
            let e_new = match ae.axis {
                FdtdAxis::X => self.ex[ae.idx],
                FdtdAxis::Y => self.ey[ae.idx],
                FdtdAxis::Z => self.ez[ae.idx],
            };
            let e_old = ae.e_old;
            for p in &mut self.ade_poles[ae.pole_start..ae.pole_end] {
                let j_new = p.coeff.kj * p.j_p
                    + p.coeff.kp * p.p_pol
                    + p.coeff.be1 * e_new
                    + p.coeff.be0 * e_old;
                if p.coeff.has_p {
                    p.p_pol += 0.5 * dt * (j_new + p.j_p);
                }
                p.j_p = j_new;
            }
        }

        // 10. Record port traces and running DFTs (both V_mid and I_into_em centered at t_{n+1/2})
        if !self.lumped_ports.is_empty() {
            for lp_idx in 0..self.lumped_ports.len() {
                let (axis, r_eff, v_src) = {
                    let lp = &self.lumped_ports[lp_idx];
                    (lp.spec.axis, lp.r_eff, lp.spec.waveform.map_or(0.0, |w| w.eval(t_h)))
                };
                let (mut v_mid, mut i_loop_avg) = (0.0, 0.0);
                let n_ed = self.lumped_ports[lp_idx].edges.len().max(1);
                for s in 0..n_ed {
                    let (idx, dl, e_old, ei, ej, ek) = {
                        let e = &self.lumped_ports[lp_idx].edges[s];
                        (e.idx, e.dl, e.e_old, e.i, e.j, e.k)
                    };
                    let e_new = self.e_field(axis)[idx];
                    v_mid += -0.5 * (e_new + e_old) * dl;
                    i_loop_avg += self.loop_current_at(axis, ei, ej, ek);
                }
                i_loop_avg /= n_ed as f64;
                let i_into_em = (v_src - v_mid) / r_eff;
                let lp = &mut self.lumped_ports[lp_idx];
                lp.trace_v.push(v_mid);
                lp.trace_i.push(i_into_em);
                lp.trace_i_loop.push(i_loop_avg);
                for (fi, &omega) in self.omega_dft.iter().enumerate() {
                    let ph = C64::from_polar(1.0, -omega * t_h);
                    lp.v_dft[fi] += ph * v_mid;
                    lp.i_dft[fi] += ph * i_into_em;
                }
            }
        }
        if !self.circuit_ports.is_empty() {
            for cp_idx in 0..self.circuit_ports.len() {
                let axis = self.circuit_ports[cp_idx].spec.axis;
                let mut i_loop_avg = 0.0;
                let n_ed = self.circuit_ports[cp_idx].edges.len().max(1);
                for s in 0..n_ed {
                    let (ei, ej, ek) = {
                        let e = &self.circuit_ports[cp_idx].edges[s];
                        (e.i, e.j, e.k)
                    };
                    i_loop_avg += self.loop_current_at(axis, ei, ej, ek);
                }
                i_loop_avg /= n_ed as f64;
                let v_mid = self.circuit_ports[cp_idx].v_prev;
                let i_into_em = self.circuit_ports[cp_idx].i_last;
                let cp = &mut self.circuit_ports[cp_idx];
                cp.trace_v.push(v_mid);
                cp.trace_i.push(i_into_em);
                cp.trace_i_loop.push(i_loop_avg);
                for (fi, &omega) in self.omega_dft.iter().enumerate() {
                    let ph = C64::from_polar(1.0, -omega * t_h);
                    cp.v_dft[fi] += ph * v_mid;
                    cp.i_dft[fi] += ph * i_into_em;
                }
            }
        }

        // 11. Accumulate tangential E on NTFF box at t_{n+1}
        self.accumulate_ntff_e(t_e);

        // 12. Accumulate volumetric RF heating DFT at cell centers
        self.accumulate_heating_e(t_e);

        self.time_s.push(t_e);
        self.step_idx += 1;
    }

    /// Runs up to `config.n_steps` steps with no external circuit ports attached.
    pub fn run(&mut self) -> Fdtd3dResult {
        self.run_with_circuit(|_, _, _, _| (0.0, 0.0))
    }

    /// Runs up to `config.n_steps` steps coupled at every time step to an external circuit callback.
    pub fn run_with_circuit<F>(&mut self, mut circuit_cb: F) -> Fdtd3dResult
    where
        F: FnMut(usize, f64, f64, f64) -> (f64, f64),
    {
        if !self.prepared {
            self.prepare();
        }
        let n_steps = self.config.n_steps;
        let stop_ratio = self.config.stop_energy_ratio;
        let check_every = 40usize;
        let min_steps = (n_steps / 8).max(100);
        for step in 0..n_steps {
            self.step_with_circuit_and_record(&mut circuit_cb, |_, _, _, _| {});
            if let Some(ratio) = stop_ratio {
                if (step + 1) % check_every == 0 || step + 1 == n_steps {
                    let e = self.e_field_energy_sq();
                    if e > self.peak_energy {
                        self.peak_energy = e;
                    }
                    self.last_energy = e;
                    if step + 1 >= min_steps
                        && self.peak_energy > 0.0
                        && e <= ratio * self.peak_energy
                    {
                        break;
                    }
                }
            }
        }
        if stop_ratio.is_none() {
            self.last_energy = self.e_field_energy_sq();
            self.peak_energy = self.peak_energy.max(self.last_energy);
        }
        self.collect_result()
    }

    /// Runs using a type implementing [`CircuitPortStep`].
    pub fn run_with_circuit_trait(&mut self, circuit: &mut impl CircuitPortStep) -> Fdtd3dResult {
        if !self.prepared {
            self.prepare();
        }
        let n_steps = self.config.n_steps;
        let stop_ratio = self.config.stop_energy_ratio;
        let check_every = 40usize;
        let min_steps = (n_steps / 8).max(100);
        for step in 0..n_steps {
            let t_h = (self.step_idx as f64 + 0.5) * self.dt_s;
            self.step_with_circuit(|pid, t, dt, vp| circuit.step(pid, t, dt, vp));
            for cp in &self.circuit_ports {
                circuit.record(cp.spec.id, t_h, cp.v_prev, cp.i_last);
            }
            if let Some(ratio) = stop_ratio {
                if (step + 1) % check_every == 0 || step + 1 == n_steps {
                    let e = self.e_field_energy_sq();
                    if e > self.peak_energy {
                        self.peak_energy = e;
                    }
                    self.last_energy = e;
                    if step + 1 >= min_steps
                        && self.peak_energy > 0.0
                        && e <= ratio * self.peak_energy
                    {
                        break;
                    }
                }
            }
        }
        if stop_ratio.is_none() {
            self.last_energy = self.e_field_energy_sq();
            self.peak_energy = self.peak_energy.max(self.last_energy);
        }
        self.collect_result()
    }

    fn collect_result(&self) -> Fdtd3dResult {
        let dt = self.dt_s;
        let nf = self.config.dft_freqs_hz.len();
        let mut ports = Vec::with_capacity(self.lumped_ports.len() + self.circuit_ports.len());
        let mut port_v_dft = Vec::new();
        let mut port_i_dft = Vec::new();
        let mut z_in_ohm = Vec::new();
        let mut z0_list = Vec::new();
        let mut exc_idx = None;

        for (pi, lp) in self.lumped_ports.iter().enumerate() {
            if exc_idx.is_none() && lp.spec.waveform.is_some() {
                exc_idx = Some(pi);
            }
            ports.push(PortTimeTrace {
                port_id: lp.spec.id,
                voltage_v: lp.trace_v.clone(),
                current_a: lp.trace_i.clone(),
                loop_current_a: lp.trace_i_loop.clone(),
            });
            let vd: Vec<C64> = lp.v_dft.iter().map(|c| c * dt).collect();
            let id: Vec<C64> = lp.i_dft.iter().map(|c| c * dt).collect();
            let zi: Vec<C64> = vd
                .iter()
                .zip(&id)
                .map(|(v, i)| if i.norm() > 1.0e-30 { v / i } else { C64::new(0.0, 0.0) })
                .collect();
            port_v_dft.push(vd);
            port_i_dft.push(id);
            z_in_ohm.push(zi);
            z0_list.push(lp.spec.z0_ohm.max(1.0e-6));
        }
        for cp in &self.circuit_ports {
            ports.push(PortTimeTrace {
                port_id: cp.spec.id,
                voltage_v: cp.trace_v.clone(),
                current_a: cp.trace_i.clone(),
                loop_current_a: cp.trace_i_loop.clone(),
            });
            let vd: Vec<C64> = cp.v_dft.iter().map(|c| c * dt).collect();
            let id: Vec<C64> = cp.i_dft.iter().map(|c| c * dt).collect();
            let zi: Vec<C64> = vd
                .iter()
                .zip(&id)
                .map(|(v, i)| if i.norm() > 1.0e-30 { v / i } else { C64::new(0.0, 0.0) })
                .collect();
            port_v_dft.push(vd);
            port_i_dft.push(id);
            z_in_ohm.push(zi);
            z0_list.push(50.0);
        }

        // Power-wave S-parameters: a = (V + Z0*I)/(2*sqrt(Z0)), b = (V - Z0*I)/(2*sqrt(Z0))
        let mut s_params = vec![vec![C64::new(0.0, 0.0); nf]; port_v_dft.len()];
        if let Some(ex) = exc_idx {
            let sq_ex = z0_list[ex].sqrt();
            let a_ex: Vec<C64> = (0..nf)
                .map(|fi| (port_v_dft[ex][fi] + port_i_dft[ex][fi] * z0_list[ex]) / (2.0 * sq_ex))
                .collect();
            for p in 0..port_v_dft.len() {
                let sq_p = z0_list[p].sqrt();
                for fi in 0..nf {
                    let b_p = (port_v_dft[p][fi] - port_i_dft[p][fi] * z0_list[p]) / (2.0 * sq_p);
                    if a_ex[fi].norm() > 1.0e-30 {
                        s_params[p][fi] = b_p / a_ex[fi];
                    }
                }
            }
        }

        // Volumetric RF heating power Q_rf = 0.5 * sigma_eff(f0) * |E_phasor(f0)|^2 [W/m^3]
        let q_rf_w_m3 = self.config.record_heating_freq_idx.and_then(|fi| {
            if fi >= nf || self.heat_ex.is_empty() {
                return None;
            }
            let freq = self.config.dft_freqs_hz[fi];
            let scale = if !self.src_v_dft.is_empty() && self.src_v_dft[fi].norm() > 1.0e-30 {
                self.config.heating_ref_v_peak / (self.src_v_dft[fi].norm() * dt)
            } else {
                1.0
            };
            let s_dt = scale * dt;
            let n_cells = self.config.nx * self.config.ny * self.config.nz;
            let mut q = vec![0.0; n_cells];
            for c in 0..n_cells {
                let mat = &self.materials[self.cell_mat[c] as usize];
                let sig_eff = mat.sigma_eff_at(freq);
                if sig_eff > 0.0 {
                    let ex_p = self.heat_ex[c] * s_dt;
                    let ey_p = self.heat_ey[c] * s_dt;
                    let ez_p = self.heat_ez[c] * s_dt;
                    let e_sq = ex_p.norm_sqr() + ey_p.norm_sqr() + ez_p.norm_sqr();
                    q[c] = 0.5 * sig_eff * e_sq;
                }
            }
            Some(q)
        });

        // 3D NTFF radiation pattern extraction
        let mut ntff_out = Vec::new();
        if let Some(ntff) = &self.ntff {
            for (fi, &freq) in self.config.dft_freqs_hz.iter().enumerate() {
                let p_acc = if let Some(ex) = exc_idx {
                    0.5 * (port_v_dft[ex][fi] * port_i_dft[ex][fi].conj()).re
                } else {
                    0.0
                };
                let s11_sq = exc_idx.map_or(0.0, |ex| s_params[ex][fi].norm_sqr());
                ntff_out.push(self.compute_ntff(ntff, fi, freq, p_acc, s11_sq));
            }
        }

        Fdtd3dResult {
            dt_s: dt,
            steps_run: self.step_idx,
            time_s: self.time_s.clone(),
            dft_freqs_hz: self.config.dft_freqs_hz.clone(),
            ports,
            port_v_dft,
            port_i_dft,
            z_in_ohm,
            s_params,
            q_rf_w_m3,
            ntff: ntff_out,
            peak_energy: self.peak_energy,
            final_energy: self.last_energy,
        }
    }

    fn compute_ntff(
        &self,
        ntff: &NtffAccum,
        fi: usize,
        freq_hz: f64,
        accepted_power_w: f64,
        s11_norm_sq: f64,
    ) -> NtffResult {
        let dt = self.dt_s;
        let k0 = 2.0 * PI * freq_hz.max(1.0) / C0;
        let (dx, dy, dz) = (self.config.dx, self.config.dy, self.config.dz);
        let b = ntff.b;
        let xc = 0.5 * (b.i0 + b.i1) as f64 * dx;
        let yc = 0.5 * (b.j0 + b.j1) as f64 * dy;
        let zc = 0.5 * (b.k0 + b.k1) as f64 * dz;
        let nx_b = b.i1 - b.i0;
        let ny_b = b.j1 - b.j0;
        let nz_b = b.k1 - b.k0;
        let ds_x = dy * dz * dt;
        let ds_y = dx * dz * dt;
        let ds_z = dx * dy * dt;
        let u_pref = k0 * k0 / (32.0 * PI * PI * ETA0);

        // Evaluates far-field (E_theta_amp, E_phi_amp, radiation intensity U [W/sr]) at (theta, phi)
        let eval_dir = |theta: f64, phi: f64| -> (C64, C64, f64) {
            let (st, ct) = theta.sin_cos();
            let (sp, cp) = phi.sin_cos();
            let rx = st * cp;
            let ry = st * sp;
            let rz = ct;
            let tx = ct * cp;
            let ty = ct * sp;
            let tz = -st;
            let px = -sp;
            let py = cp;

            let mut n_vec = [C64::new(0.0, 0.0); 3];
            let mut l_vec = [C64::new(0.0, 0.0); 3];

            // X faces: n = (sign, 0, 0), Js = sign*(0, -Hz, Hy), Ms = sign*(0, Ez, -Ey)
            for (face, x_pos, sign) in [
                (&ntff.xm, b.i0 as f64 * dx, -1.0),
                (&ntff.xp, b.i1 as f64 * dx, 1.0),
            ] {
                let (e1, e2, h1, h2) = (&face.e1[fi], &face.e2[fi], &face.h1[fi], &face.h2[fi]);
                let x_off = rx * (x_pos - xc);
                for jj in 0..ny_b {
                    let y_off = x_off + ry * ((b.j0 + jj) as f64 + 0.5) * dy - ry * yc;
                    for kk in 0..nz_b {
                        let r_dot = y_off + rz * ((b.k0 + kk) as f64 + 0.5) * dz - rz * zc;
                        let ph = C64::from_polar(ds_x * sign, k0 * r_dot);
                        let idx = jj * nz_b + kk;
                        n_vec[1] -= h2[idx] * ph;
                        n_vec[2] += h1[idx] * ph;
                        l_vec[1] += e2[idx] * ph;
                        l_vec[2] -= e1[idx] * ph;
                    }
                }
            }
            // Y faces: n = (0, sign, 0), Js = sign*(Hz, 0, -Hx), Ms = sign*(-Ez, 0, Ex)
            for (face, y_pos, sign) in [
                (&ntff.ym, b.j0 as f64 * dy, -1.0),
                (&ntff.yp, b.j1 as f64 * dy, 1.0),
            ] {
                let (e1, e2, h1, h2) = (&face.e1[fi], &face.e2[fi], &face.h1[fi], &face.h2[fi]);
                let y_off = ry * (y_pos - yc);
                for ii in 0..nx_b {
                    let x_off = y_off + rx * ((b.i0 + ii) as f64 + 0.5) * dx - rx * xc;
                    for kk in 0..nz_b {
                        let r_dot = x_off + rz * ((b.k0 + kk) as f64 + 0.5) * dz - rz * zc;
                        let ph = C64::from_polar(ds_y * sign, k0 * r_dot);
                        let idx = ii * nz_b + kk;
                        n_vec[0] += h2[idx] * ph;
                        n_vec[2] -= h1[idx] * ph;
                        l_vec[0] -= e2[idx] * ph;
                        l_vec[2] += e1[idx] * ph;
                    }
                }
            }
            // Z faces: n = (0, 0, sign), Js = sign*(-Hy, Hx, 0), Ms = sign*(Ey, -Ex, 0)
            for (face, z_pos, sign) in [
                (&ntff.zm, b.k0 as f64 * dz, -1.0),
                (&ntff.zp, b.k1 as f64 * dz, 1.0),
            ] {
                let (e1, e2, h1, h2) = (&face.e1[fi], &face.e2[fi], &face.h1[fi], &face.h2[fi]);
                let z_off = rz * (z_pos - zc);
                for ii in 0..nx_b {
                    let x_off = z_off + rx * ((b.i0 + ii) as f64 + 0.5) * dx - rx * xc;
                    for jj in 0..ny_b {
                        let r_dot = x_off + ry * ((b.j0 + jj) as f64 + 0.5) * dy - ry * yc;
                        let ph = C64::from_polar(ds_z * sign, k0 * r_dot);
                        let idx = ii * ny_b + jj;
                        n_vec[0] -= h2[idx] * ph;
                        n_vec[1] += h1[idx] * ph;
                        l_vec[0] += e2[idx] * ph;
                        l_vec[1] -= e1[idx] * ph;
                    }
                }
            }

            let n_t = n_vec[0] * tx + n_vec[1] * ty + n_vec[2] * tz;
            let n_p = n_vec[0] * px + n_vec[1] * py;
            let l_t = l_vec[0] * tx + l_vec[1] * ty + l_vec[2] * tz;
            let l_p = l_vec[0] * px + l_vec[1] * py;
            let f_t = l_p + n_t * ETA0;
            let f_p = l_t - n_p * ETA0;
            let j_k = C64::new(0.0, -k0 / (4.0 * PI));
            let e_th = j_k * f_t;
            let e_ph = -j_k * f_p;
            let u = u_pref * (f_t.norm_sqr() + f_p.norm_sqr());
            (e_th, e_ph, u)
        };

        // Total radiated power via Gauss-Legendre in cos(theta) and uniform midpoint in phi
        let (gl_mu, gl_w) = gauss_legendre_20();
        let n_int_phi = 36usize;
        let dphi = 2.0 * PI / n_int_phi as f64;
        let mut p_rad = 0.0;
        let mut u_max = 0.0;
        for (&mu, &w) in gl_mu.iter().zip(gl_w.iter()) {
            let theta = mu.clamp(-1.0, 1.0).acos();
            for ip in 0..n_int_phi {
                let phi = ip as f64 * dphi;
                let (_, _, u) = eval_dir(theta, phi);
                p_rad += u * w * dphi;
                if u > u_max {
                    u_max = u;
                }
            }
        }
        let d_peak = if p_rad > 1.0e-30 {
            4.0 * PI * u_max / p_rad
        } else {
            0.0
        };
        let eta_rad = if accepted_power_w > 1.0e-30 {
            p_rad / accepted_power_w
        } else {
            0.0
        };
        let mismatch = (1.0 - s11_norm_sq).max(0.0);
        let gain_scale = mismatch * eta_rad;
        let to_dbi = |v: f64| 10.0 * v.max(1.0e-12).log10();

        // Full 3D sphere grid
        let n_th = self.config.ntff_n_theta.max(2);
        let n_ph = self.config.ntff_n_phi.max(1);
        let theta_deg: Vec<f64> = (0..n_th)
            .map(|i| 180.0 * i as f64 / (n_th - 1) as f64)
            .collect();
        let phi_deg: Vec<f64> = (0..n_ph)
            .map(|j| 360.0 * j as f64 / n_ph as f64)
            .collect();
        let mut directivity_grid_dbi = Vec::with_capacity(n_th * n_ph);
        let mut d_peak_grid = d_peak;
        for &th_d in &theta_deg {
            let th = th_d.to_radians();
            for &ph_d in &phi_deg {
                let (_, _, u) = eval_dir(th, ph_d.to_radians());
                let d_lin = if p_rad > 1.0e-30 { 4.0 * PI * u / p_rad } else { 0.0 };
                if d_lin > d_peak_grid {
                    d_peak_grid = d_lin;
                }
                directivity_grid_dbi.push(to_dbi(d_lin));
            }
        }

        // Principal-plane cuts spanning -180..=180 deg at 5 deg spacing
        let make_cut = |phi_base_deg: f64| -> FieldCut {
            let n_ang = 73usize;
            let mut angles_deg = Vec::with_capacity(n_ang);
            let mut e_theta = Vec::with_capacity(n_ang);
            let mut e_phi = Vec::with_capacity(n_ang);
            let mut directivity_linear = Vec::with_capacity(n_ang);
            let mut directivity_dbi = Vec::with_capacity(n_ang);
            let mut realized_gain_dbi = Vec::with_capacity(n_ang);
            for idx in 0..n_ang {
                let a = -180.0 + 5.0 * idx as f64;
                let (th, ph) = if a >= 0.0 {
                    (a.to_radians(), phi_base_deg.to_radians())
                } else {
                    ((-a).to_radians(), (phi_base_deg + 180.0).to_radians())
                };
                let (et, ep, u) = eval_dir(th, ph);
                let d_lin = if p_rad > 1.0e-30 { 4.0 * PI * u / p_rad } else { 0.0 };
                angles_deg.push(a);
                e_theta.push(et);
                e_phi.push(ep);
                directivity_linear.push(d_lin);
                directivity_dbi.push(to_dbi(d_lin));
                realized_gain_dbi.push(to_dbi(d_lin * gain_scale));
            }
            FieldCut {
                angles_deg,
                e_theta,
                e_phi,
                directivity_linear,
                directivity_dbi,
                realized_gain_dbi,
            }
        };

        NtffResult {
            freq_hz,
            radiated_power_w: p_rad,
            accepted_power_w,
            radiation_efficiency: eta_rad,
            peak_directivity_linear: d_peak_grid,
            peak_directivity_dbi: to_dbi(d_peak_grid),
            peak_realized_gain_dbi: to_dbi(d_peak_grid * gain_scale),
            e_plane_cut: make_cut(0.0),
            h_plane_cut: make_cut(90.0),
            theta_deg,
            phi_deg,
            directivity_grid_dbi,
        }
    }
}

/// 20-point Gauss-Legendre nodes and weights on `[-1, 1]` (symmetric; Abramowitz & Stegun Table 25.4).
fn gauss_legendre_20() -> ([f64; 20], [f64; 20]) {
    let x_pos = [
        0.076_526_521_133_497_33,
        0.227_785_851_141_645_08,
        0.373_706_088_715_419_56,
        0.510_867_001_950_827_10,
        0.636_053_680_726_515_03,
        0.746_331_906_460_150_79,
        0.839_116_971_822_218_82,
        0.912_234_428_251_325_91,
        0.963_971_927_277_913_79,
        0.993_128_599_185_094_92,
    ];
    let w_pos = [
        0.152_753_387_130_725_85,
        0.149_172_986_472_603_75,
        0.142_096_109_318_382_05,
        0.131_688_638_449_176_63,
        0.118_194_531_961_518_42,
        0.101_930_119_817_240_44,
        0.083_276_741_576_704_75,
        0.062_672_048_334_109_06,
        0.040_601_429_800_386_94,
        0.017_614_007_139_152_12,
    ];
    let mut xs = [0.0; 20];
    let mut ws = [0.0; 20];
    for i in 0..10 {
        xs[9 - i] = -x_pos[i];
        ws[9 - i] = w_pos[i];
        xs[10 + i] = x_pos[i];
        ws[10 + i] = w_pos[i];
    }
    (xs, ws)
}

// ---------------------------------------------------------------------------
// 1D Dispersive / Lossy Fresnel Validator
// ---------------------------------------------------------------------------

/// Configuration for [`run_fdtd_1d_dispersive_slab`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fdtd1dSlabConfig {
    pub slab_material: FdtdMaterial,
    pub slab_thickness_m: f64,
    pub freqs_hz: Vec<f64>,
    pub dx_m: f64,
    pub cfl: f64,
    pub n_steps: usize,
    pub cpml_cells: usize,
}

/// Wideband reflection/transmission output from [`run_fdtd_1d_dispersive_slab`] alongside exact
/// analytical Fresnel slab coefficients referenced to the front/back slab faces.
#[derive(Clone, Debug, PartialEq)]
pub struct Fdtd1dSlabResult {
    pub freqs_hz: Vec<f64>,
    pub r_complex: Vec<C64>,
    pub t_complex: Vec<C64>,
    pub r_analytic: Vec<C64>,
    pub t_analytic: Vec<C64>,
    pub max_r_err: f64,
    pub max_t_err: f64,
    pub dt_s: f64,
    pub steps_run: usize,
}

/// Fast 1D Yee-grid FDTD solver with TF/SF one-way launch, CFS-CPML, and multi-pole ADE
/// Debye/Drude/Lorentz dispersion for direct analytical Fresnel verification.
pub fn run_fdtd_1d_dispersive_slab(config: &Fdtd1dSlabConfig) -> Fdtd1dSlabResult {
    let dx = config.dx_m.max(1.0e-7);
    let cfl = config.cfl.clamp(0.05, 0.999);
    let dt = cfl * dx / C0;
    if config.freqs_hz.is_empty() {
        return Fdtd1dSlabResult {
            freqs_hz: Vec::new(),
            r_complex: Vec::new(),
            t_complex: Vec::new(),
            r_analytic: Vec::new(),
            t_analytic: Vec::new(),
            max_r_err: 0.0,
            max_t_err: 0.0,
            dt_s: dt,
            steps_run: 0,
        };
    }
    let nc = config.cpml_cells.max(6);
    let n_slab = ((config.slab_thickness_m / dx).round() as usize).max(1);
    let d_slab = n_slab as f64 * dx;
    let buf_left = 20usize;
    let buf_right = 20usize;
    let i_src = nc + 5;
    let i_p1 = i_src + 4;
    let slab_i0 = i_p1 + buf_left;
    let slab_i1 = slab_i0 + n_slab;
    let i_p2 = slab_i1 + 4;
    let nx = i_p2 + buf_right + nc;

    let f_min = config
        .freqs_hz
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .max(1.0);
    let f_max = config
        .freqs_hz
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        .max(f_min * 1.1);
    let fc = 0.5 * (f_min + f_max);
    let bw = 0.5 * (f_max - f_min);
    let tau_p = 1.0 / (PI * bw.max(0.2 * fc));
    let t0 = 4.5 * tau_p;
    let omega_arr: Vec<f64> = config.freqs_hz.iter().map(|f| 2.0 * PI * f).collect();

    let cpml_l = Cpml1d::build(nc, dx, dt, 3.0, 7.0, 0.05, false);
    let cpml_r = Cpml1d::build(nc, dx, dt, 3.0, 7.0, 0.05, true);

    let run_pass = |with_slab: bool| -> (Vec<C64>, Vec<C64>) {
        let mut ez = vec![0.0; nx + 1];
        let mut hy = vec![0.0; nx];
        let mut cell_eps = vec![1.0; nx];
        let mut cell_sig = vec![0.0; nx];
        let mut cell_disp = vec![0.0; nx];
        if with_slab {
            for i in slab_i0..slab_i1 {
                cell_eps[i] = config.slab_material.eps_r;
                cell_sig[i] = config.slab_material.sigma_e;
                if !config.slab_material.ade_poles.is_empty() {
                    cell_disp[i] = 1.0;
                }
            }
        }
        let n_int = nx - 1;
        let mut ca = vec![0.0; n_int];
        let mut cb = vec![0.0; n_int];
        let mut poles_per_edge: Vec<Vec<AdePoleCoeff>> = Vec::new();
        let mut ade_edge_ids: Vec<usize> = Vec::new();
        let mut ade_states: Vec<Vec<(f64, f64)>> = Vec::new();

        for idx in 0..n_int {
            let e_r = 0.5 * (cell_eps[idx] + cell_eps[idx + 1]);
            let sig = 0.5 * (cell_sig[idx] + cell_sig[idx + 1]);
            let frac = 0.5 * (cell_disp[idx] + cell_disp[idx + 1]);
            let mut g_tot = 0.0;
            let mut h_tot = 0.0;
            if with_slab && frac > 0.0 {
                let mut pc = Vec::with_capacity(config.slab_material.ade_poles.len());
                for &pole in &config.slab_material.ade_poles {
                    let c = AdePoleCoeff::from_pole(pole, dt, frac);
                    g_tot += c.g_ade;
                    h_tot += c.h_ade;
                    pc.push(c);
                }
                ade_edge_ids.push(idx);
                ade_states.push(vec![(0.0, 0.0); pc.len()]);
                poles_per_edge.push(pc);
            }
            let a = EPS0 * e_r / dt + 0.5 * sig + g_tot;
            let b = EPS0 * e_r / dt - 0.5 * sig - h_tot;
            ca[idx] = b / a;
            cb[idx] = 1.0 / a;
        }
        let db = dt / MU0;
        let mut psi_h_l = vec![0.0; nc];
        let mut psi_h_r = vec![0.0; nc];
        let mut psi_e_l = vec![0.0; nc - 1];
        let mut psi_e_r = vec![0.0; nc - 1];
        let mut ez_old = vec![0.0; n_int];
        let mut e_p1 = vec![C64::new(0.0, 0.0); omega_arr.len()];
        let mut e_p2 = vec![C64::new(0.0, 0.0); omega_arr.len()];

        for n in 0..config.n_steps {
            let t_h = (n as f64 + 0.5) * dt;
            for i in 0..nx {
                let dez = (ez[i + 1] - ez[i]) / dx;
                hy[i] += db * dez;
                if i < nc {
                    let p = cpml_l.b_h[i] * psi_h_l[i] + cpml_l.a_h[i] * dez;
                    psi_h_l[i] = p;
                    hy[i] += db * (cpml_l.ik_h_m1[i] * dez + p);
                } else if i >= nx - nc {
                    let s = i - (nx - nc);
                    let p = cpml_r.b_h[s] * psi_h_r[s] + cpml_r.a_h[s] * dez;
                    psi_h_r[s] = p;
                    hy[i] += db * (cpml_r.ik_h_m1[s] * dez + p);
                }
            }
            // TF/SF H correction at i_src - 1
            let te_inc = n as f64 * dt - t0;
            let u_e = te_inc / tau_p;
            let e_inc = (-u_e * u_e).exp() * (2.0 * PI * fc * te_inc).cos();
            hy[i_src - 1] -= (db / dx) * e_inc;

            ez_old.copy_from_slice(&ez[1..nx]);
            for idx in 0..n_int {
                let i = idx + 1;
                let dhy = (hy[i] - hy[i - 1]) / dx;
                ez[i] = ca[idx] * ez_old[idx] + cb[idx] * dhy;
                if i < nc {
                    let s = i - 1;
                    let p = cpml_l.b_e[s] * psi_e_l[s] + cpml_l.a_e[s] * dhy;
                    psi_e_l[s] = p;
                    ez[i] += cb[idx] * (cpml_l.ik_e_m1[s] * dhy + p);
                } else if i >= nx - nc + 1 {
                    let s = i - (nx - nc + 1);
                    let p = cpml_r.b_e[s] * psi_e_r[s] + cpml_r.a_e[s] * dhy;
                    psi_e_r[s] = p;
                    ez[i] += cb[idx] * (cpml_r.ik_e_m1[s] * dhy + p);
                }
            }
            for (k, &idx) in ade_edge_ids.iter().enumerate() {
                let mut src = 0.0;
                for (c, &(jp, pp)) in poles_per_edge[k].iter().zip(ade_states[k].iter()) {
                    src += c.alpha_j * jp + c.alpha_p * pp;
                }
                ez[idx + 1] -= cb[idx] * src;
            }
            // TF/SF E correction at i_src
            let th_inc = t_h - 0.5 * dx / C0 - t0;
            let u_h = th_inc / tau_p;
            let h_inc = -(1.0 / ETA0) * (-u_h * u_h).exp() * (2.0 * PI * fc * th_inc).cos();
            ez[i_src] -= (cb[i_src - 1] / dx) * h_inc;

            for (k, &idx) in ade_edge_ids.iter().enumerate() {
                let e_new = ez[idx + 1];
                let e_prev = ez_old[idx];
                for (c, state) in poles_per_edge[k].iter().zip(ade_states[k].iter_mut()) {
                    let j_new = c.kj * state.0 + c.kp * state.1 + c.be1 * e_new + c.be0 * e_prev;
                    if c.has_p {
                        state.1 += 0.5 * dt * (j_new + state.0);
                    }
                    state.0 = j_new;
                }
            }
            let t_e = (n as f64 + 1.0) * dt;
            for (fi, &omega) in omega_arr.iter().enumerate() {
                let ph = C64::from_polar(1.0, -omega * t_e);
                e_p1[fi] += ez[i_p1] * ph;
                e_p2[fi] += ez[i_p2] * ph;
            }
        }
        (e_p1, e_p2)
    };

    let (ref_p1, _) = run_pass(false);
    let (dut_p1, dut_p2) = run_pass(true);
    let d1 = (slab_i0 - i_p1) as f64 * dx;
    let d2 = (i_p2 - slab_i1) as f64 * dx;

    let mut r_complex = Vec::with_capacity(config.freqs_hz.len());
    let mut t_complex = Vec::with_capacity(config.freqs_hz.len());
    let mut r_analytic = Vec::with_capacity(config.freqs_hz.len());
    let mut t_analytic = Vec::with_capacity(config.freqs_hz.len());
    let mut max_r_err = 0.0_f64;
    let mut max_t_err = 0.0_f64;

    for (fi, &freq) in config.freqs_hz.iter().enumerate() {
        let k0 = 2.0 * PI * freq / C0;
        let r_num = if ref_p1[fi].norm() > 1.0e-30 {
            ((dut_p1[fi] - ref_p1[fi]) / ref_p1[fi]) * C64::from_polar(1.0, 2.0 * k0 * d1)
        } else {
            C64::new(0.0, 0.0)
        };
        let t_num = if ref_p1[fi].norm() > 1.0e-30 {
            (dut_p2[fi] / ref_p1[fi]) * C64::from_polar(1.0, k0 * (d1 + d2))
        } else {
            C64::new(0.0, 0.0)
        };
        // Exact Fresnel normal-incidence slab coefficients (e^{+jwt} convention, Im(n) <= 0)
        let er = config.slab_material.eps_r_eff(freq);
        let mut n_idx = er.sqrt();
        if n_idx.im > 0.0 {
            n_idx = -n_idx;
        }
        let z = C64::new(1.0, 0.0) / n_idx;
        let kd = n_idx * (k0 * d_slab);
        let cos_kd = kd.cos();
        let sin_kd = kd.sin();
        let j = C64::new(0.0, 1.0);
        let denom = cos_kd * 2.0 + j * (z + C64::new(1.0, 0.0) / z) * sin_kd;
        let r_ex = j * (z - C64::new(1.0, 0.0) / z) * sin_kd / denom;
        let t_ex = C64::new(2.0, 0.0) / denom;
        max_r_err = max_r_err.max((r_num - r_ex).norm());
        max_t_err = max_t_err.max((t_num - t_ex).norm());
        r_complex.push(r_num);
        t_complex.push(t_num);
        r_analytic.push(r_ex);
        t_analytic.push(t_ex);
    }

    Fdtd1dSlabResult {
        freqs_hz: config.freqs_hz.clone(),
        r_complex,
        t_complex,
        r_analytic,
        t_analytic,
        max_r_err,
        max_t_err,
        dt_s: dt,
        steps_run: config.n_steps,
    }
}

// ---------------------------------------------------------------------------
// High-Level Drivers
// ---------------------------------------------------------------------------

/// Wideband TE10 rectangular waveguide result from [`run_fdtd_waveguide_wideband`].
#[derive(Clone, Debug, PartialEq)]
pub struct FdtdWaveguideResult {
    pub freqs_hz: Vec<f64>,
    pub cutoff_hz: f64,
    /// Complex $S_{11}(f)$ de-embedded to `x = 0`.
    pub s11: Vec<C64>,
    /// Complex $S_{21}(f)$ de-embedded across `[0, length_l]`.
    pub s21: Vec<C64>,
    pub time_s: Vec<f64>,
    pub v1_time: Vec<f64>,
    pub v2_time: Vec<f64>,
    pub dt_s: f64,
    pub steps_run: usize,
}

/// Runs a wideband single-pulse 3D rectangular waveguide simulation (TE10 mode propagating along $x$)
/// with an optional full-cross-section dielectric slab `(x0, x1, eps_r, sigma_e)` in `[0, length_l]`.
pub fn run_fdtd_waveguide_wideband(
    width_a: f64,
    height_b: f64,
    length_l: f64,
    slab: Option<(f64, f64, f64, f64)>,
    freqs_hz: &[f64],
    cells_per_lambda: f64,
) -> FdtdWaveguideResult {
    let a = width_a.max(1.0e-4);
    let b = height_b.max(1.0e-4);
    let len = length_l.max(1.0e-3);
    let cutoff_hz = C0 / (2.0 * a);
    if freqs_hz.is_empty() {
        return FdtdWaveguideResult {
            freqs_hz: Vec::new(),
            cutoff_hz,
            s11: Vec::new(),
            s21: Vec::new(),
            time_s: Vec::new(),
            v1_time: Vec::new(),
            v2_time: Vec::new(),
            dt_s: 0.0,
            steps_run: 0,
        };
    }
    let f_min = freqs_hz
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .max(cutoff_hz * 1.02);
    let f_max = freqs_hz
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        .max(f_min * 1.1);
    let eps_max = slab.map_or(1.0, |s| s.2.max(1.0));
    let lambda_min_d = C0 / (f_max * eps_max.sqrt());
    let dx_target = lambda_min_d / cells_per_lambda.max(8.0);
    let n_len = ((len / dx_target).ceil() as usize).max(16);
    let dx = len / n_len as f64;
    let ny = ((a / dx_target).ceil() as usize).clamp(10, 40);
    let nz = ((b / dx_target).ceil() as usize).clamp(4, 16);
    let dy = a / ny as f64;
    let dz = b / nz as f64;

    let cpml = 16usize;
    let pad_l = 6usize;
    let pad_r = 6usize;
    let i_src = cpml + 6;
    let i_p1 = i_src + pad_l;
    let i_p2 = i_p1 + n_len;
    let nx = i_p2 + pad_r + cpml;

    let fc = 0.5 * (f_min + f_max);
    let bw = 0.5 * (f_max - f_min);
    let tau_p = 1.0 / (PI * bw.max(0.2 * fc));
    let t0 = 4.5 * tau_p;
    let wf = Waveform::ModulatedGaussian {
        f_center_hz: fc,
        t0_s: t0,
        tau_s: tau_p,
        amp: 1.0,
    };

    let mut cfg = Fdtd3dConfig::new(nx, ny, nz, dx, dy, dz, 1);
    cfg.boundaries = FdtdBoundaries::waveguide_x(cpml);
    cfg.cfl = 0.95;
    let dt = cfg.dt_s();
    let v_g_min = C0 * (1.0 - (cutoff_hz / f_min).powi(2)).max(0.05).sqrt();
    let transit = len * eps_max.sqrt() / v_g_min;
    let t_total = t0 + 5.0 * tau_p + 8.0 * transit;
    let max_steps = ((t_total / dt).ceil() as usize).clamp(800, 20_000);
    cfg.n_steps = max_steps;

    let sin_y: Vec<f64> = (1..ny).map(|j| (PI * j as f64 / ny as f64).sin()).collect();
    let omega_arr: Vec<f64> = freqs_hz.iter().map(|f| 2.0 * PI * f).collect();

    let run_wg = |with_slab: bool| -> (Vec<C64>, Vec<C64>, Vec<f64>, Vec<f64>, Vec<f64>, usize) {
        let mut grid = Fdtd3dGrid::new(cfg.clone());
        grid.set_te10_soft_source(i_src, wf, 1.0);
        grid.prepare();
        if with_slab {
            if let Some((x0, x1, eps_r, sigma)) = slab {
                let xa = x0.clamp(0.0, len);
                let xb = x1.clamp(0.0, len);
                if xb > xa {
                    // Sub-cell Yee homogenization across planar x-normal slab faces
                    // (Kaneda, Houshmand & Itoh 1997; Taflove & Hagness 2005, Ch. 10 §10.6):
                    // arithmetic overlap average over the dual cell for tangential Ey/Ez,
                    // harmonic average over the primal cell for normal Ex.
                    let er = eps_r.max(1.0e-6);
                    let sig_slab = sigma.max(0.0);
                    let dt_g = grid.dt_s;
                    let overlap = |a0: f64, a1: f64, b0: f64, b1: f64| {
                        (a1.min(b1) - a0.max(b0)).max(0.0)
                    };
                    for i in 1..nx {
                        let x_i = (i as f64 - i_p1 as f64) * dx;
                        let f = overlap(xa, xb, x_i - 0.5 * dx, x_i + 0.5 * dx) / dx;
                        if f <= 0.0 {
                            continue;
                        }
                        let eps = EPS0 * (1.0 + f * (er - 1.0));
                        let sig = f * sig_slab;
                        let a_c = eps / dt_g + 0.5 * sig;
                        let b_c = eps / dt_g - 0.5 * sig;
                        let ca = b_c / a_c;
                        let cb = 1.0 / a_c;
                        for j in 0..ny {
                            for k in 1..nz {
                                let idx = grid.ey_idx(i, j, k);
                                if grid.cb_ey[idx] > 0.0 {
                                    grid.ca_ey[idx] = ca;
                                    grid.cb_ey[idx] = cb;
                                }
                            }
                        }
                        for j in 1..ny {
                            for k in 0..nz {
                                let idx = grid.ez_idx(i, j, k);
                                if grid.cb_ez[idx] > 0.0 {
                                    grid.ca_ez[idx] = ca;
                                    grid.cb_ez[idx] = cb;
                                }
                            }
                        }
                    }
                    for i in 0..nx {
                        let x_l = (i as f64 - i_p1 as f64) * dx;
                        let f = overlap(xa, xb, x_l, x_l + dx) / dx;
                        if f <= 0.0 {
                            continue;
                        }
                        let eps = EPS0 / ((1.0 - f) + f / er);
                        let sig = if f >= 1.0 - 1.0e-12 { sig_slab } else { 0.0 };
                        let a_c = eps / dt_g + 0.5 * sig;
                        let b_c = eps / dt_g - 0.5 * sig;
                        let ca = b_c / a_c;
                        let cb = 1.0 / a_c;
                        for j in 1..ny {
                            for k in 1..nz {
                                let idx = grid.ex_idx(i, j, k);
                                if grid.cb_ex[idx] > 0.0 {
                                    grid.ca_ex[idx] = ca;
                                    grid.cb_ex[idx] = cb;
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut v1_dft = vec![C64::new(0.0, 0.0); omega_arr.len()];
        let mut v2_dft = vec![C64::new(0.0, 0.0); omega_arr.len()];
        let mut v1_t = Vec::with_capacity(max_steps);
        let mut v2_t = Vec::with_capacity(max_steps);
        let mut peak_e = 0.0_f64;
        let min_steps = ((t0 + 4.0 * tau_p + 3.0 * transit) / dt).ceil() as usize;

        for step in 0..max_steps {
            grid.step_with_circuit(|_, _, _, _| (0.0, 0.0));
            let t_e = (step as f64 + 1.0) * dt;
            let mut m1 = 0.0;
            let mut m2 = 0.0;
            for (jj, &sy) in sin_y.iter().enumerate() {
                let j = jj + 1;
                let mut s1 = 0.0;
                let mut s2 = 0.0;
                for k in 0..nz {
                    s1 += grid.ez[grid.ez_idx(i_p1, j, k)];
                    s2 += grid.ez[grid.ez_idx(i_p2, j, k)];
                }
                m1 += (s1 / nz as f64) * sy;
                m2 += (s2 / nz as f64) * sy;
            }
            v1_t.push(m1);
            v2_t.push(m2);
            for (fi, &omega) in omega_arr.iter().enumerate() {
                let ph = C64::from_polar(1.0, -omega * t_e);
                v1_dft[fi] += ph * m1;
                v2_dft[fi] += ph * m2;
            }
            if (step + 1) % 50 == 0 {
                let e = grid.e_field_energy_sq();
                if e > peak_e {
                    peak_e = e;
                }
                if step + 1 >= min_steps && peak_e > 0.0 && e <= 1.0e-8 * peak_e {
                    return (v1_dft, v2_dft, grid.time_s, v1_t, v2_t, step + 1);
                }
            }
        }
        (v1_dft, v2_dft, grid.time_s, v1_t, v2_t, max_steps)
    };

    let (v1_ref, v2_ref, time_s_ref, v1_t_ref, v2_t_ref, steps_ref) = run_wg(false);
    let (s11, s21, time_s, v1_time, v2_time, steps_run) = if slab.is_some() {
        let (v1_dut, v2_dut, t_s, v1_t, v2_t, steps) = run_wg(true);
        let s11: Vec<C64> = v1_dut
            .iter()
            .zip(&v1_ref)
            .map(|(vd, vr)| if vr.norm() > 1.0e-30 { (vd - vr) / vr } else { C64::new(0.0, 0.0) })
            .collect();
        let s21: Vec<C64> = v2_dut
            .iter()
            .zip(&v1_ref)
            .map(|(vd, vr)| if vr.norm() > 1.0e-30 { vd / vr } else { C64::new(0.0, 0.0) })
            .collect();
        (s11, s21, t_s, v1_t, v2_t, steps)
    } else {
        let s11 = vec![C64::new(0.0, 0.0); freqs_hz.len()];
        let s21: Vec<C64> = v2_ref
            .iter()
            .zip(&v1_ref)
            .map(|(v2, v1)| if v1.norm() > 1.0e-30 { v2 / v1 } else { C64::new(0.0, 0.0) })
            .collect();
        (s11, s21, time_s_ref, v1_t_ref, v2_t_ref, steps_ref)
    };

    FdtdWaveguideResult {
        freqs_hz: freqs_hz.to_vec(),
        cutoff_hz,
        s11,
        s21,
        time_s,
        v1_time,
        v2_time,
        dt_s: dt,
        steps_run,
    }
}

/// Broadband resonant cavity spectrum from [`run_fdtd_cavity_resonance`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FdtdCavityResult {
    /// Dominant lowest resonant peak frequency [Hz] (sub-bin parabolic log-magnitude refinement).
    pub f_peak_hz: f64,
    /// Top detected resonant peak frequencies [Hz], sorted ascending.
    pub peak_freqs_hz: Vec<f64>,
    pub freqs_hz: Vec<f64>,
    pub spectrum: Vec<f64>,
    pub time_s: Vec<f64>,
    pub probe_e: Vec<f64>,
    pub dt_s: f64,
    pub steps_run: usize,
}

/// Excites a PEC rectangular cavity `(lx, ly, lz)` with a broadband impulse and extracts its
/// resonant spectrum via Hann-windowed zero-padded FFT.
pub fn run_fdtd_cavity_resonance(
    lx: f64,
    ly: f64,
    lz: f64,
    nx: usize,
    ny: usize,
    nz: usize,
    n_steps: usize,
) -> FdtdCavityResult {
    let nx = nx.max(4);
    let ny = ny.max(4);
    let nz = nz.max(4);
    let dx = lx.max(1.0e-4) / nx as f64;
    let dy = ly.max(1.0e-4) / ny as f64;
    let dz = lz.max(1.0e-4) / nz as f64;

    let mut cfg = Fdtd3dConfig::new(nx, ny, nz, dx, dy, dz, n_steps.max(256));
    cfg.boundaries = FdtdBoundaries::all_pec();
    cfg.cfl = 0.95;
    let dt = cfg.dt_s();
    let mut grid = Fdtd3dGrid::new(cfg);

    // Broadband pulse exciting all TE and TM cavity modes
    let f_min_est = 0.5 * C0 / lx.max(ly).max(lz).max(1.0e-4);
    let f_max_est = (0.15 * C0 / dx.min(dy).min(dz)).max(4.0 * f_min_est);
    let tau = 1.0 / (PI * f_max_est);
    let t0 = 4.0 * tau;
    let wf = Waveform::Gaussian { t0_s: t0, tau_s: tau, amp: 1.0 };
    let (si, sj, sk) = ((nx / 3).max(1), (ny / 4).max(1), (nz / 3).max(1));
    grid.add_soft_point_source(FdtdAxis::Z, si, sj, sk, wf, 1.0);
    grid.add_soft_point_source(FdtdAxis::X, si, sj, sk, wf, 0.35);
    grid.add_soft_point_source(FdtdAxis::Y, si, sj, sk, wf, 0.25);
    grid.prepare();

    let (pi, pj, pk) = (((2 * nx) / 3).clamp(1, nx - 1), ((3 * ny) / 5).clamp(1, ny - 1), ((2 * nz) / 3).clamp(1, nz - 1));
    let mut probe_e = Vec::with_capacity(grid.config.n_steps);
    for _ in 0..grid.config.n_steps {
        grid.step_with_circuit(|_, _, _, _| (0.0, 0.0));
        probe_e.push(grid.ez[grid.ez_idx(pi, pj, pk)]);
    }

    let ns = probe_e.len();
    let nfft = (ns * 8).next_power_of_two().clamp(4096, 65_536);
    let mut buf = vec![C64::new(0.0, 0.0); nfft];
    for (i, &v) in probe_e.iter().enumerate() {
        let w = 0.5 * (1.0 - (2.0 * PI * i as f64 / (ns.saturating_sub(1).max(1)) as f64).cos());
        buf[i] = C64::new(v * w, 0.0);
    }
    fft(&mut buf, false);
    let df = 1.0 / (nfft as f64 * dt);
    let n_half = nfft / 2;
    let freqs_hz: Vec<f64> = (0..n_half).map(|k| k as f64 * df).collect();
    let spectrum: Vec<f64> = buf[..n_half].iter().map(|c| c.norm()).collect();

    let k_lo = ((0.6 * f_min_est / df).floor() as usize).clamp(2, n_half - 3);
    let k_hi = ((f_max_est / df).ceil() as usize).clamp(k_lo + 2, n_half - 2);
    let s_max = spectrum[k_lo..k_hi]
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        .max(1.0e-30);
    let mut peak_freqs_hz = Vec::new();
    for k in (k_lo + 1)..(k_hi - 1) {
        if spectrum[k] > spectrum[k - 1] && spectrum[k] > spectrum[k + 1] && spectrum[k] > 0.12 * s_max {
            let ym = spectrum[k - 1].max(1.0e-30).ln();
            let y0 = spectrum[k].max(1.0e-30).ln();
            let yp = spectrum[k + 1].max(1.0e-30).ln();
            let denom = ym - 2.0 * y0 + yp;
            let delta = if denom.abs() > 1.0e-12 {
                (0.5 * (ym - yp) / denom).clamp(-0.5, 0.5)
            } else {
                0.0
            };
            peak_freqs_hz.push((k as f64 + delta) * df);
        }
    }
    let f_peak_hz = peak_freqs_hz.first().copied().unwrap_or(0.0);

    FdtdCavityResult {
        f_peak_hz,
        peak_freqs_hz,
        freqs_hz,
        spectrum,
        time_s: grid.time_s,
        probe_e,
        dt_s: dt,
        steps_run: grid.step_idx,
    }
}

/// Complete broadband & far-field microstrip patch antenna result from [`run_fdtd_patch_antenna`].
#[derive(Clone, Debug, PartialEq)]
pub struct FdtdPatchResult {
    pub freqs_hz: Vec<f64>,
    pub s11: Vec<C64>,
    pub s11_db: Vec<f64>,
    pub z_in_ohm: Vec<C64>,
    pub f_res_hz: f64,
    pub s11_min_db: f64,
    pub bw_10db_hz: f64,
    /// Principal E-plane ($\phi = 90^\circ$, $yz$-plane along resonant length `patch_l`) directivity cut.
    pub e_plane_cut: FieldCut,
    /// Principal H-plane ($\phi = 0^\circ$, $xz$-plane along patch width `patch_w`) directivity cut.
    pub h_plane_cut: FieldCut,
    pub peak_directivity_dbi: f64,
    pub radiation_efficiency: f64,
    pub peak_realized_gain_dbi: f64,
    pub ntff_at_res: NtffResult,
    pub time_s: Vec<f64>,
    pub port_voltage_v: Vec<f64>,
    pub port_current_a: Vec<f64>,
    pub dt_s: f64,
    pub steps_run: usize,
}

/// Simulates a probe-fed rectangular microstrip patch antenna (width `patch_w` along $x$, resonant
/// length `patch_l` along $y$, dielectric substrate height `sub_h` along $z$) with finite ground
/// plane, full CFS-CPML open boundary, resistive voltage-source probe port at `(0, feed_offset_y)`,
/// and closed-box 3D NTFF radiation pattern extraction.
pub fn run_fdtd_patch_antenna(
    patch_w: f64,
    patch_l: f64,
    sub_h: f64,
    sub_eps_r: f64,
    sub_tan_d: f64,
    feed_offset_y: f64,
    z0: f64,
    freqs_hz: &[f64],
) -> FdtdPatchResult {
    run_fdtd_patch_antenna_with_options(
        patch_w,
        patch_l,
        sub_h,
        sub_eps_r,
        sub_tan_d,
        feed_offset_y,
        z0,
        freqs_hz,
        None,
        None,
    )
}

/// Variant of [`run_fdtd_patch_antenna`] allowing optional overrides for mesh refinement
/// (`cells_per_lambda`) and maximum explicit time steps (`n_steps_override`).
#[allow(clippy::too_many_arguments)]
pub fn run_fdtd_patch_antenna_with_options(
    patch_w: f64,
    patch_l: f64,
    sub_h: f64,
    sub_eps_r: f64,
    sub_tan_d: f64,
    feed_offset_y: f64,
    z0: f64,
    freqs_hz: &[f64],
    cells_per_lambda: Option<f64>,
    n_steps_override: Option<usize>,
) -> FdtdPatchResult {
    let w = patch_w.max(1.0e-3);
    let l = patch_l.max(1.0e-3);
    let h = sub_h.max(1.0e-4);
    let er = sub_eps_r.max(1.0);
    let td = sub_tan_d.max(0.0);
    let z0_eff = z0.max(1.0);

    // Analytic Hammerstad/Balanis resonant frequency estimate for pulse & NTFF targeting
    let eps_eff = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) / (1.0 + 12.0 * h / w).sqrt();
    let dl = 0.412 * h * (eps_eff + 0.3) * (w / h + 0.264)
        / ((eps_eff - 0.258) * (w / h + 0.8));
    let f_est = C0 / (2.0 * (l + 2.0 * dl) * eps_eff.sqrt());
    let freqs_owned: Vec<f64> = if freqs_hz.is_empty() {
        (0..41)
            .map(|i| f_est * (0.8 + 0.4 * i as f64 / 40.0))
            .collect()
    } else {
        freqs_hz.to_vec()
    };
    let freqs_hz = freqs_owned.as_slice();

    let f_min = freqs_hz
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .max(0.2 * f_est);
    let f_max = freqs_hz
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        .max(f_min * 1.1);
    let fc = 0.5 * (f_min + f_max);
    let bw = 0.5 * (f_max - f_min);

    // Grid sizing balanced for sub-1-dB resonance accuracy and fast (<2-4 s) release runtime
    // at the default 14 cells/lambda while honoring explicit mesh refinement.
    let (nx_patch, ny_patch, sub_k) = match cells_per_lambda {
        Some(cpl_in) => {
            let cpl = cpl_in.clamp(8.0, 24.0);
            let scale = cpl / 14.0;
            let lam_d = C0 / (f_max * er.sqrt());
            let dx_lam = lam_d / cpl;
            let nxp = ((w / dx_lam).ceil() as usize)
                .max((14.0 * scale).round() as usize)
                .clamp(10, 28);
            let nyp = ((l / dx_lam).ceil() as usize)
                .max((12.0 * scale).round() as usize)
                .clamp(8, 24);
            let sk = ((2.0 * scale).round() as usize).clamp(2, 4);
            (nxp, nyp, sk)
        }
        None => (14usize, 12usize, 2usize),
    };
    let dx = w / nx_patch as f64;
    let dy = l / ny_patch as f64;
    let dz = h / sub_k as f64;

    let gnd_pad_x = 3usize;
    let gnd_pad_y = 3usize;
    let air_x = 4usize;
    let air_y = 4usize;
    let air_z_bot = 4usize;
    let air_z_top = 8usize;
    let ntff_gap = 2usize;
    let cpml = 6usize;

    let nx_gnd = nx_patch + 2 * gnd_pad_x;
    let ny_gnd = ny_patch + 2 * gnd_pad_y;
    let nx = nx_gnd + 2 * (air_x + cpml);
    let ny = ny_gnd + 2 * (air_y + cpml);
    let nz = sub_k + air_z_bot + air_z_top + 2 * cpml;

    let gx0 = cpml + air_x;
    let gx1 = gx0 + nx_gnd;
    let gy0 = cpml + air_y;
    let gy1 = gy0 + ny_gnd;
    let k_gnd = cpml + air_z_bot;
    let k_patch = k_gnd + sub_k;

    let px0 = gx0 + gnd_pad_x;
    let px1 = px0 + nx_patch;
    let py0 = gy0 + gnd_pad_y;
    let py1 = py0 + ny_patch;

    // Probe feed coordinate relative to patch center
    let feed_i = (px0 + px1) / 2;
    let feed_j_f = 0.5 * (py0 + py1) as f64 + feed_offset_y / dy;
    let feed_j = (feed_j_f.round() as usize).clamp(py0 + 1, py1 - 1);

    let ntff_box = NtffBox {
        i0: cpml + ntff_gap,
        i1: nx - cpml - ntff_gap,
        j0: cpml + ntff_gap,
        j1: ny - cpml - ntff_gap,
        k0: cpml + ntff_gap,
        k1: nz - cpml - ntff_gap,
    };

    let mut cfg = Fdtd3dConfig::new(nx, ny, nz, dx, dy, dz, 1);
    cfg.cfl = 0.95;
    cfg.boundaries = FdtdBoundaries {
        x_min: FdtdBoundary::Cpml { cells: cpml, m: 3.0, kappa_max: 7.0, alpha_max: 0.05 },
        x_max: FdtdBoundary::Cpml { cells: cpml, m: 3.0, kappa_max: 7.0, alpha_max: 0.05 },
        y_min: FdtdBoundary::Cpml { cells: cpml, m: 3.0, kappa_max: 7.0, alpha_max: 0.05 },
        y_max: FdtdBoundary::Cpml { cells: cpml, m: 3.0, kappa_max: 7.0, alpha_max: 0.05 },
        z_min: FdtdBoundary::Cpml { cells: cpml, m: 3.0, kappa_max: 7.0, alpha_max: 0.05 },
        z_max: FdtdBoundary::Cpml { cells: cpml, m: 3.0, kappa_max: 7.0, alpha_max: 0.05 },
    };
    cfg.dft_freqs_hz = freqs_hz.to_vec();
    cfg.ntff_box = Some(ntff_box);
    cfg.ntff_n_theta = 37;
    cfg.ntff_n_phi = 72;
    cfg.stop_energy_ratio = Some(1.0e-5);

    let dt = cfg.dt_s();
    let tau_p = 1.0 / (PI * bw.max(0.35 * fc));
    let t0 = 4.5 * tau_p;
    // Allow sufficient ring-down for resonant patch Q while keeping runtime bounded
    let t_total = t0 + 4.0 * tau_p + 14.0 / f_est.max(1.0);
    let default_steps = ((t_total / dt).ceil() as usize).clamp(1500, 6000);
    cfg.n_steps = n_steps_override
        .map(|s| s.clamp(300, 20_000))
        .unwrap_or(default_steps);

    // Keep NTFF frequency memory lightweight by evaluating NTFF only on a single Grid frequency
    // set at the closest target frequency to the analytic estimate after running port S11 DFTs.
    // To avoid allocating N_freq full 6-face boxes when freqs_hz is dense, pick nearest index.
    let mut grid_cfg = cfg.clone();
    grid_cfg.ntff_box = None;

    let mut grid = Fdtd3dGrid::new(grid_cfg);
    let sub_mat = grid.add_material(FdtdMaterial::dielectric_tan_d("PatchSubstrate", er, td, f_est));
    grid.fill_box(gx0, gx1, gy0, gy1, k_gnd, k_patch, sub_mat);
    grid.add_pec_sheet(PecSheet {
        axis_normal: FdtdAxis::Z,
        i0: gx0,
        i1: gx1,
        j0: gy0,
        j1: gy1,
        k0: k_gnd,
        k1: k_gnd,
    });
    grid.add_pec_sheet(PecSheet {
        axis_normal: FdtdAxis::Z,
        i0: px0,
        i1: px1,
        j0: py0,
        j1: py1,
        k0: k_patch,
        k1: k_patch,
    });
    grid.add_lumped_port(LumpedPort {
        id: 1,
        axis: FdtdAxis::Z,
        i: feed_i,
        j: feed_j,
        k: k_gnd,
        n_series: sub_k,
        z0_ohm: z0_eff,
        r_source_ohm: z0_eff,
        waveform: Some(Waveform::ModulatedGaussian {
            f_center_hz: fc,
            t0_s: t0,
            tau_s: tau_p,
            amp: 1.0,
        }),
    });

    // Capture NTFF snapshots at up to 7 frequencies spanning [0.88*f_est, 1.12*f_est]
    // so the true simulated resonance is closely matched without storing every DFT bin.
    grid.prepare();
    let ntff_freqs: Vec<f64> = {
        let lo_f = 0.88 * f_est;
        let hi_f = 1.12 * f_est;
        let in_band: Vec<f64> = freqs_hz
            .iter()
            .copied()
            .filter(|&f| f >= lo_f && f <= hi_f)
            .collect();
        if in_band.is_empty() {
            vec![f_est]
        } else if in_band.len() <= 7 {
            in_band
        } else {
            (0..7)
                .map(|m| in_band[(m * (in_band.len() - 1)) / 6])
                .collect()
        }
    };
    let mut ntff_acc = NtffAccum::new(ntff_box, ntff_freqs.len());
    let ntff_omegas: Vec<f64> = ntff_freqs.iter().map(|f| 2.0 * PI * f).collect();
    let mut ntff_v_dft = vec![C64::new(0.0, 0.0); ntff_freqs.len()];
    let mut ntff_i_dft = vec![C64::new(0.0, 0.0); ntff_freqs.len()];

    let n_steps = grid.config.n_steps;
    let min_steps = (n_steps / 6).max(300).min(n_steps);
    let mut peak_e = 0.0_f64;
    let ntff_box_copy = ntff_box;
    let ny_b = ntff_box_copy.j1 - ntff_box_copy.j0;
    let nx_b = ntff_box_copy.i1 - ntff_box_copy.i0;
    let nz_b = ntff_box_copy.k1 - ntff_box_copy.k0;

    for step in 0..n_steps {
        let t_h = (step as f64 + 0.5) * dt;
        let t_e = (step as f64 + 1.0) * dt;
        // Manually step while accumulating lightweight 5-frequency NTFF box
        grid.update_h();
        // Accumulate H on NTFF faces
        for (fi, &omega) in ntff_omegas.iter().enumerate() {
            let ph = C64::from_polar(1.0, -omega * t_h);
            for (i_f, face) in [(ntff_box_copy.i0, &mut ntff_acc.xm), (ntff_box_copy.i1, &mut ntff_acc.xp)] {
                let h1 = &mut face.h1[fi];
                let h2 = &mut face.h2[fi];
                for jj in 0..ny_b {
                    let j = ntff_box_copy.j0 + jj;
                    for kk in 0..nz_b {
                        let k = ntff_box_copy.k0 + kk;
                        let idx = jj * nz_b + kk;
                        h1[idx] += ph * 0.25 * (grid.hy[grid.hy_idx(i_f - 1, j, k)] + grid.hy[grid.hy_idx(i_f, j, k)]
                            + grid.hy[grid.hy_idx(i_f - 1, j + 1, k)] + grid.hy[grid.hy_idx(i_f, j + 1, k)]);
                        h2[idx] += ph * 0.25 * (grid.hz[grid.hz_idx(i_f - 1, j, k)] + grid.hz[grid.hz_idx(i_f, j, k)]
                            + grid.hz[grid.hz_idx(i_f - 1, j, k + 1)] + grid.hz[grid.hz_idx(i_f, j, k + 1)]);
                    }
                }
            }
            for (j_f, face) in [(ntff_box_copy.j0, &mut ntff_acc.ym), (ntff_box_copy.j1, &mut ntff_acc.yp)] {
                let h1 = &mut face.h1[fi];
                let h2 = &mut face.h2[fi];
                for ii in 0..nx_b {
                    let i = ntff_box_copy.i0 + ii;
                    for kk in 0..nz_b {
                        let k = ntff_box_copy.k0 + kk;
                        let idx = ii * nz_b + kk;
                        h1[idx] += ph * 0.25 * (grid.hx[grid.hx_idx(i, j_f - 1, k)] + grid.hx[grid.hx_idx(i, j_f, k)]
                            + grid.hx[grid.hx_idx(i + 1, j_f - 1, k)] + grid.hx[grid.hx_idx(i + 1, j_f, k)]);
                        h2[idx] += ph * 0.25 * (grid.hz[grid.hz_idx(i, j_f - 1, k)] + grid.hz[grid.hz_idx(i, j_f, k)]
                            + grid.hz[grid.hz_idx(i, j_f - 1, k + 1)] + grid.hz[grid.hz_idx(i, j_f, k + 1)]);
                    }
                }
            }
            for (k_f, face) in [(ntff_box_copy.k0, &mut ntff_acc.zm), (ntff_box_copy.k1, &mut ntff_acc.zp)] {
                let h1 = &mut face.h1[fi];
                let h2 = &mut face.h2[fi];
                for ii in 0..nx_b {
                    let i = ntff_box_copy.i0 + ii;
                    for jj in 0..ny_b {
                        let j = ntff_box_copy.j0 + jj;
                        let idx = ii * ny_b + jj;
                        h1[idx] += ph * 0.25 * (grid.hx[grid.hx_idx(i, j, k_f - 1)] + grid.hx[grid.hx_idx(i, j, k_f)]
                            + grid.hx[grid.hx_idx(i + 1, j, k_f - 1)] + grid.hx[grid.hx_idx(i + 1, j, k_f)]);
                        h2[idx] += ph * 0.25 * (grid.hy[grid.hy_idx(i, j, k_f - 1)] + grid.hy[grid.hy_idx(i, j, k_f)]
                            + grid.hy[grid.hy_idx(i, j + 1, k_f - 1)] + grid.hy[grid.hy_idx(i, j + 1, k_f)]);
                    }
                }
            }
        }

        // Snapshot port edges, update E, inject source, record port
        for e in &mut grid.lumped_ports[0].edges {
            e.e_old = grid.ez[e.idx];
        }
        grid.update_e();
        let v_src = grid.lumped_ports[0].spec.waveform.map_or(0.0, |w| w.eval(t_h));
        let i_src_eq = v_src / grid.lumped_ports[0].r_eff;
        for e in &grid.lumped_ports[0].edges {
            if e.cb_e > 0.0 {
                grid.ez[e.idx] -= e.cb_e * (i_src_eq / e.da);
            }
        }
        for &idx in &grid.pec_ex { grid.ex[idx] = 0.0; }
        for &idx in &grid.pec_ey { grid.ey[idx] = 0.0; }
        for &idx in &grid.pec_ez { grid.ez[idx] = 0.0; }

        let mut v_mid = 0.0;
        let mut i_loop = 0.0;
        let n_ed = grid.lumped_ports[0].edges.len();
        for s in 0..n_ed {
            let (idx, dl, e_old, ei, ej, ek) = {
                let e = &grid.lumped_ports[0].edges[s];
                (e.idx, e.dl, e.e_old, e.i, e.j, e.k)
            };
            v_mid += -0.5 * (grid.ez[idx] + e_old) * dl;
            i_loop += grid.loop_current_at(FdtdAxis::Z, ei, ej, ek);
        }
        i_loop /= n_ed.max(1) as f64;
        let i_em = (v_src - v_mid) / grid.lumped_ports[0].r_eff;
        grid.lumped_ports[0].trace_v.push(v_mid);
        grid.lumped_ports[0].trace_i.push(i_em);
        grid.lumped_ports[0].trace_i_loop.push(i_loop);
        for (fi, &omega) in grid.omega_dft.iter().enumerate() {
            let ph = C64::from_polar(1.0, -omega * t_h);
            grid.lumped_ports[0].v_dft[fi] += ph * v_mid;
            grid.lumped_ports[0].i_dft[fi] += ph * i_em;
        }
        for (fi, &omega) in ntff_omegas.iter().enumerate() {
            let ph = C64::from_polar(1.0, -omega * t_h);
            ntff_v_dft[fi] += ph * v_mid;
            ntff_i_dft[fi] += ph * i_em;
        }

        // Accumulate E on NTFF faces
        for (fi, &omega) in ntff_omegas.iter().enumerate() {
            let ph = C64::from_polar(1.0, -omega * t_e);
            for (i_f, face) in [(ntff_box_copy.i0, &mut ntff_acc.xm), (ntff_box_copy.i1, &mut ntff_acc.xp)] {
                let e1 = &mut face.e1[fi];
                let e2 = &mut face.e2[fi];
                for jj in 0..ny_b {
                    let j = ntff_box_copy.j0 + jj;
                    for kk in 0..nz_b {
                        let k = ntff_box_copy.k0 + kk;
                        let idx = jj * nz_b + kk;
                        e1[idx] += ph * 0.5 * (grid.ey[grid.ey_idx(i_f, j, k)] + grid.ey[grid.ey_idx(i_f, j, k + 1)]);
                        e2[idx] += ph * 0.5 * (grid.ez[grid.ez_idx(i_f, j, k)] + grid.ez[grid.ez_idx(i_f, j + 1, k)]);
                    }
                }
            }
            for (j_f, face) in [(ntff_box_copy.j0, &mut ntff_acc.ym), (ntff_box_copy.j1, &mut ntff_acc.yp)] {
                let e1 = &mut face.e1[fi];
                let e2 = &mut face.e2[fi];
                for ii in 0..nx_b {
                    let i = ntff_box_copy.i0 + ii;
                    for kk in 0..nz_b {
                        let k = ntff_box_copy.k0 + kk;
                        let idx = ii * nz_b + kk;
                        e1[idx] += ph * 0.5 * (grid.ex[grid.ex_idx(i, j_f, k)] + grid.ex[grid.ex_idx(i, j_f, k + 1)]);
                        e2[idx] += ph * 0.5 * (grid.ez[grid.ez_idx(i, j_f, k)] + grid.ez[grid.ez_idx(i + 1, j_f, k)]);
                    }
                }
            }
            for (k_f, face) in [(ntff_box_copy.k0, &mut ntff_acc.zm), (ntff_box_copy.k1, &mut ntff_acc.zp)] {
                let e1 = &mut face.e1[fi];
                let e2 = &mut face.e2[fi];
                for ii in 0..nx_b {
                    let i = ntff_box_copy.i0 + ii;
                    for jj in 0..ny_b {
                        let j = ntff_box_copy.j0 + jj;
                        let idx = ii * ny_b + jj;
                        e1[idx] += ph * 0.5 * (grid.ex[grid.ex_idx(i, j, k_f)] + grid.ex[grid.ex_idx(i, j + 1, k_f)]);
                        e2[idx] += ph * 0.5 * (grid.ey[grid.ey_idx(i, j, k_f)] + grid.ey[grid.ey_idx(i + 1, j, k_f)]);
                    }
                }
            }
        }
        grid.time_s.push(t_e);
        grid.step_idx += 1;

        if (step + 1) % 50 == 0 {
            let e = grid.e_field_energy_sq();
            if e > peak_e {
                peak_e = e;
            }
            if step + 1 >= min_steps && peak_e > 0.0 && e <= 1.0e-5 * peak_e {
                break;
            }
        }
    }

    let res = grid.collect_result();
    let s11 = res.s_params.first().cloned().unwrap_or_default();
    let z_in_ohm = res.z_in_ohm.first().cloned().unwrap_or_default();
    let s11_db: Vec<f64> = s11
        .iter()
        .map(|s| 20.0 * s.norm().max(1.0e-12).log10())
        .collect();

    // Find resonant frequency (minimum |S11|) and -10 dB bandwidth
    let mut min_idx = 0usize;
    let mut s11_min_db = f64::INFINITY;
    for (i, &db) in s11_db.iter().enumerate() {
        if db < s11_min_db {
            s11_min_db = db;
            min_idx = i;
        }
    }
    let f_res_hz = if freqs_hz.is_empty() {
        f_est
    } else if min_idx > 0 && min_idx + 1 < freqs_hz.len() {
        let ym = s11_db[min_idx - 1];
        let y0 = s11_db[min_idx];
        let yp = s11_db[min_idx + 1];
        let denom = ym - 2.0 * y0 + yp;
        let frac = if denom.abs() > 1.0e-12 {
            (0.5 * (ym - yp) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        let df_loc = freqs_hz[min_idx + 1] - freqs_hz[min_idx];
        freqs_hz[min_idx] + frac * df_loc
    } else {
        freqs_hz[min_idx]
    };

    let bw_10db_hz = if !s11_db.is_empty() && s11_min_db < -10.0 {
        let mut lo_i = min_idx;
        while lo_i > 0 && s11_db[lo_i - 1] <= -10.0 {
            lo_i -= 1;
        }
        let mut hi_i = min_idx;
        while hi_i + 1 < s11_db.len() && s11_db[hi_i + 1] <= -10.0 {
            hi_i += 1;
        }
        let f_lo = if lo_i > 0 {
            let t = (s11_db[lo_i - 1] - (-10.0)) / (s11_db[lo_i - 1] - s11_db[lo_i]).max(1.0e-12);
            freqs_hz[lo_i - 1] + t.clamp(0.0, 1.0) * (freqs_hz[lo_i] - freqs_hz[lo_i - 1])
        } else {
            freqs_hz[lo_i]
        };
        let f_hi = if hi_i + 1 < s11_db.len() {
            let t = (-10.0 - s11_db[hi_i]) / (s11_db[hi_i + 1] - s11_db[hi_i]).max(1.0e-12);
            freqs_hz[hi_i] + t.clamp(0.0, 1.0) * (freqs_hz[hi_i + 1] - freqs_hz[hi_i])
        } else {
            freqs_hz[hi_i]
        };
        (f_hi - f_lo).max(0.0)
    } else {
        0.0
    };

    // Pick the NTFF snapshot closest to the simulated resonance frequency
    let mut best_ni = 0usize;
    let mut best_nd = f64::INFINITY;
    for (ni, &nf_hz) in ntff_freqs.iter().enumerate() {
        let d = (nf_hz - f_res_hz).abs();
        if d < best_nd {
            best_nd = d;
            best_ni = ni;
        }
    }
    let vd = ntff_v_dft[best_ni] * dt;
    let id = ntff_i_dft[best_ni] * dt;
    let p_acc = 0.5 * (vd * id.conj()).re;
    let sq_z0 = z0_eff.sqrt();
    let a_in = (vd + id * z0_eff) / (2.0 * sq_z0);
    let b_in = (vd - id * z0_eff) / (2.0 * sq_z0);
    let s11_sq = if a_in.norm() > 1.0e-30 { (b_in / a_in).norm_sqr() } else { 0.0 };
    let mut ntff_at_res = grid.compute_ntff(&ntff_acc, best_ni, ntff_freqs[best_ni], p_acc, s11_sq);
    // Swap E-plane / H-plane cuts because resonant length L runs along y (phi=90 deg is E-plane).
    std::mem::swap(&mut ntff_at_res.e_plane_cut, &mut ntff_at_res.h_plane_cut);

    let (port_voltage_v, port_current_a) = res
        .ports
        .first()
        .map(|p| (p.voltage_v.clone(), p.current_a.clone()))
        .unwrap_or_default();

    FdtdPatchResult {
        freqs_hz: freqs_hz.to_vec(),
        s11,
        s11_db,
        z_in_ohm,
        f_res_hz,
        s11_min_db,
        bw_10db_hz,
        e_plane_cut: ntff_at_res.e_plane_cut.clone(),
        h_plane_cut: ntff_at_res.h_plane_cut.clone(),
        peak_directivity_dbi: ntff_at_res.peak_directivity_dbi,
        radiation_efficiency: ntff_at_res.radiation_efficiency,
        peak_realized_gain_dbi: ntff_at_res.peak_realized_gain_dbi,
        ntff_at_res,
        time_s: res.time_s,
        port_voltage_v,
        port_current_a,
        dt_s: res.dt_s,
        steps_run: res.steps_run,
    }
}

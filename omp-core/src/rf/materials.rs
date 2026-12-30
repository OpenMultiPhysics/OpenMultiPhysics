//! High-frequency electromagnetic material models, frequency dispersion, temperature dependence,
//! anisotropic tensors, Leontovich surface impedance (IBC), and thin-sheet transition boundary
//! conditions (TBC) in SI units under the $e^{+j\omega t}$ phasor convention.
//!
//! # References
//! - D. M. Pozar, *Microwave Engineering*, 4th ed., Wiley, 2011, Ch. 1–2 & 9.
//! - J.-M. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed., Wiley, 2014, Ch. 1 & 9.
//! - A. Taflove & S. C. Hagness, *Computational Electrodynamics: The Finite-Difference Time-Domain
//!   Method*, 3rd ed., Artech House, 2005, Ch. 9.
//! - U. Kaatze, "Complex permittivity of water as a function of frequency and temperature",
//!   *J. Chem. Eng. Data* 34(4):371–374, 1989.
//! - S. Gabriel, R. W. Lau & C. Gabriel, "The dielectric properties of biological tissues: III.
//!   Parametric models for the dielectric spectrum of tissues", *Phys. Med. Biol.* 41:2271–2293, 1996.
//! - A. R. Djordjevic et al., "Wideband frequency-domain characterization of FR-4 and time-domain
//!   causality", *IEEE Trans. Electromagn. Compat.* 43(4):662–667, 2001.
//! - E. Hammerstad & F. Bekkadal, *Microstrip Handbook*, ELAB Report STF44 A74169, 1975.

use num_complex::Complex64 as C64;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Speed of light in vacuum $c_0$ [m/s] (exact SI definition).
pub const C0: f64 = 299_792_458.0;
/// Vacuum permeability $\mu_0 = 4\pi \times 10^{-7}$ [H/m].
pub const MU0: f64 = 4.0e-7 * PI;
/// Vacuum permittivity $\varepsilon_0 = 1/(\mu_0 c_0^2)$ [F/m].
pub const EPS0: f64 = 1.0 / (MU0 * C0 * C0);
/// Free-space intrinsic wave impedance $\eta_0 = \sqrt{\mu_0/\varepsilon_0} = \mu_0 c_0$ [$\Omega$].
pub const ETA0: f64 = MU0 * C0;
/// Electron gyromagnetic ratio $\gamma_e = 1.75882001076 \times 10^{11}$ [rad/(s·T)] (CODATA).
pub const GAMMA_E: f64 = 1.758_820_010_76e11;

/// One Debye relaxation pole: $\Delta\varepsilon / (1 + j\omega\tau)$.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DebyePole {
    pub delta_eps: f64,
    /// Relaxation time $\tau$ [s].
    pub tau_s: f64,
}

/// One Lorentz oscillator pole: $\Delta\varepsilon\,\omega_0^2 / (\omega_0^2 - \omega^2 + j\gamma\omega)$.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LorentzPole {
    pub delta_eps: f64,
    /// Natural angular resonance frequency $\omega_0$ [rad/s].
    pub omega0_rad_s: f64,
    /// Damping collision rate $\gamma$ [rad/s].
    pub gamma_rad_s: f64,
}

/// Frequency-dispersion law for relative permittivity $\tilde{\varepsilon}_r(\omega)$.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum DispersionModel {
    /// Frequency-independent $\varepsilon_r$ and dielectric loss tangent $\tan\delta$.
    Constant { eps_r: f64, tan_delta: f64 },
    /// Multi-pole Debye relaxation: $\tilde{\varepsilon}_r(\omega) = \varepsilon_\infty + \sum_p \frac{\Delta\varepsilon_p}{1 + j\omega\tau_p}$.
    Debye { eps_inf: f64, poles: Vec<DebyePole> },
    /// Drude free-electron gas: $\tilde{\varepsilon}_r(\omega) = \varepsilon_\infty - \frac{\omega_p^2}{\omega(\omega - j\gamma)}$.
    Drude { eps_inf: f64, omega_p_rad_s: f64, gamma_rad_s: f64 },
    /// Multi-pole Lorentz oscillator: $\tilde{\varepsilon}_r(\omega) = \varepsilon_\infty + \sum_p \frac{\Delta\varepsilon_p \omega_{0,p}^2}{\omega_{0,p}^2 - \omega^2 + j\gamma_p \omega}$.
    Lorentz { eps_inf: f64, poles: Vec<LorentzPole> },
    /// Causal Djordjevic–Sarkar wideband dielectric model (Kramers–Kronig consistent).
    DjordjevicSarkar {
        /// Reference real permittivity at `f_ref_hz`.
        eps_r_ref: f64,
        /// Reference loss tangent at `f_ref_hz`.
        tan_d_ref: f64,
        /// Reference measurement frequency [Hz].
        f_ref_hz: f64,
        /// Lower transition frequency $f_1$ [Hz] (typically $10^4$ Hz).
        f1_hz: f64,
        /// Upper transition frequency $f_2$ [Hz] (typically $10^{12}$ Hz).
        f2_hz: f64,
    },
    /// Temperature-dependent liquid water Debye model (Kaatze 1989, valid 273–373 K).
    WaterKaatze,
}

/// Optional temperature-dependence coefficients for electromagnetic material properties.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TempLaw {
    /// Reference temperature $T_{\text{ref}}$ [K] (default `293.15` K).
    pub t_ref_k: f64,
    /// Linear temperature coefficient of permittivity $(1/\varepsilon_r)\,d\varepsilon_r/dT$ [1/K].
    pub alpha_eps: f64,
    /// Linear temperature coefficient of loss tangent $(1/\tan\delta)\,d(\tan\delta)/dT$ [1/K].
    pub alpha_tan_d: f64,
    /// Linear temperature coefficient of electrical resistivity $\alpha_R$ [1/K]:
    /// $\sigma(T) = \sigma_{\text{ref}} / (1 + \alpha_R (T - T_{\text{ref}}))$.
    pub alpha_rho: f64,
    /// Linear coefficient of thermal expansion (CTE) $\alpha_{\text{CTE}}$ [1/K] (for RF-structural detuning).
    pub cte_1_k: f64,
}

impl Default for TempLaw {
    fn default() -> Self {
        Self { t_ref_k: 293.15, alpha_eps: 0.0, alpha_tan_d: 0.0, alpha_rho: 0.0, cte_1_k: 0.0 }
    }
}

/// Magnetic permeability model (isotropic scalar, diagonal anisotropic, or magnetized ferrite Polder tensor).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum PermeabilityModel {
    /// Isotropic complex permeability $\tilde{\mu}_r = \mu_r(1 - j\tan\delta_m)$.
    Isotropic { mu_r: f64, tan_delta_m: f64 },
    /// Diagonal anisotropic permeability $\operatorname{diag}(\mu_x, \mu_y, \mu_z)$.
    Diagonal { mu_xyz: [f64; 3] },
    /// z-biased saturated microwave ferrite Polder tensor (Pozar 2011, §9.1):
    /// $\mu = 1 + \frac{\omega_0 \omega_m}{\omega_0^2 - \omega^2}$, $\kappa = \frac{\omega \omega_m}{\omega_0^2 - \omega^2}$
    /// with Gilbert damping $\omega_0 \to \omega_0 + j\alpha_G \omega$.
    FerritePolder {
        /// Internal DC magnetic bias field $H_0$ [A/m] along $+z$.
        h0_a_m: f64,
        /// Saturation magnetization $M_s$ [A/m] (e.g., YIG: $4\pi M_s \approx 1780\text{ G} \Rightarrow M_s \approx 1.416\times 10^5$ A/m).
        ms_a_m: f64,
        /// Dimensionless Gilbert damping factor $\alpha_G = \gamma \Delta H / (2\omega)$ (typically $10^{-3}$–$10^{-2}$).
        damping: f64,
    },
}

impl Default for PermeabilityModel {
    fn default() -> Self {
        Self::Isotropic { mu_r: 1.0, tan_delta_m: 0.0 }
    }
}

/// Full RF electromagnetic material definition (permittivity, permeability, conductivity, anisotropy,
/// temperature law, and optional thermal properties for coupled microwave heating).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RfMaterial {
    pub name: String,
    pub dispersion: DispersionModel,
    /// Optional diagonal permittivity anisotropy scaling $[s_x, s_y, s_z]$ (default `[1, 1, 1]`).
    pub eps_aniso: [f64; 3],
    pub permeability: PermeabilityModel,
    /// DC / low-frequency bulk electrical conductivity $\sigma_{\text{ref}}$ [S/m].
    pub sigma_s_m: f64,
    /// RMS surface roughness $R_q$ [m] for Hammerstad–Bekkadal surface-impedance correction (`0` = smooth).
    pub roughness_m: f64,
    pub temp_law: TempLaw,
    /// Mass density $\rho$ [kg/m³] (for coupled microwave heating).
    pub rho_kg_m3: f64,
    /// Specific heat capacity $c_p$ [J/(kg·K)] (for coupled microwave heating).
    pub cp_j_kg_k: f64,
    /// Thermal conductivity $k_{\text{th}}$ [W/(m·K)] (for coupled microwave heating).
    pub k_th_w_m_k: f64,
}

impl Default for RfMaterial {
    fn default() -> Self {
        Self::vacuum()
    }
}

/// Built-in open-literature RF material presets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RfPreset {
    Vacuum,
    Copper,
    Aluminum,
    Silver,
    Gold,
    Brass,
    Fr4,
    Ptfe,
    HydrocarbonCeramic,
    Alumina96,
    FusedSilica,
    DistilledWater,
    MuscleTissue,
    LossySilicon,
    YigFerrite,
}

impl RfPreset {
    pub const NAMES: &'static [&'static str] = &[
        "Vacuum / Air",
        "Copper (annealed)",
        "Aluminum 6061",
        "Silver",
        "Gold",
        "Brass",
        "FR-4 Epoxy",
        "PTFE (Teflon)",
        "Hydrocarbon Ceramic (eps_r=3.55)",
        "Alumina 96% (Al2O3)",
        "Fused Silica",
        "Distilled Water (Debye, T-dep)",
        "Biological Muscle (2.45 GHz Debye)",
        "Lossy Silicon",
        "YIG Ferrite (Polder)",
    ];

    pub fn from_name(name: &str) -> Self {
        let s = name.to_ascii_lowercase();
        if s.contains("copper") {
            Self::Copper
        } else if s.contains("alum") && !s.contains("alumina") {
            Self::Aluminum
        } else if s.contains("silver") {
            Self::Silver
        } else if s.contains("gold") {
            Self::Gold
        } else if s.contains("brass") {
            Self::Brass
        } else if s.contains("fr-4") || s.contains("fr4") {
            Self::Fr4
        } else if s.contains("ptfe") || s.contains("teflon") {
            Self::Ptfe
        } else if s.contains("hydrocarbon") || s.contains("3.55") {
            Self::HydrocarbonCeramic
        } else if s.contains("alumina") {
            Self::Alumina96
        } else if s.contains("silica") {
            Self::FusedSilica
        } else if s.contains("water") {
            Self::DistilledWater
        } else if s.contains("muscle") || s.contains("tissue") {
            Self::MuscleTissue
        } else if s.contains("silicon") {
            Self::LossySilicon
        } else if s.contains("yig") || s.contains("ferrite") {
            Self::YigFerrite
        } else {
            Self::Vacuum
        }
    }

    pub fn material(self) -> RfMaterial {
        match self {
            Self::Vacuum => RfMaterial::vacuum(),
            Self::Copper => RfMaterial::copper(),
            Self::Aluminum => RfMaterial::aluminum(),
            Self::Silver => RfMaterial::metal("Silver", 6.30e7, 0.0038, 18.9e-6, 10490.0, 235.0, 429.0),
            Self::Gold => RfMaterial::metal("Gold", 4.10e7, 0.0034, 14.2e-6, 19300.0, 129.0, 318.0),
            Self::Brass => RfMaterial::metal("Brass", 1.59e7, 0.0015, 19.0e-6, 8500.0, 380.0, 109.0),
            Self::Fr4 => RfMaterial {
                name: "FR-4 Epoxy".into(),
                dispersion: DispersionModel::DjordjevicSarkar {
                    eps_r_ref: 4.4,
                    tan_d_ref: 0.02,
                    f_ref_hz: 1.0e9,
                    f1_hz: 1.0e4,
                    f2_hz: 1.0e12,
                },
                eps_aniso: [1.0; 3],
                permeability: PermeabilityModel::default(),
                sigma_s_m: 0.0,
                roughness_m: 0.0,
                temp_law: TempLaw { t_ref_k: 293.15, alpha_eps: 2.0e-4, alpha_tan_d: 1.0e-3, alpha_rho: 0.0, cte_1_k: 14.0e-6 },
                rho_kg_m3: 1850.0,
                cp_j_kg_k: 1150.0,
                k_th_w_m_k: 0.30,
            },
            Self::Ptfe => RfMaterial::dielectric("PTFE", 2.1, 0.0002, 2200.0, 1000.0, 0.25),
            Self::HydrocarbonCeramic => RfMaterial::dielectric("Hydrocarbon Ceramic", 3.55, 0.0027, 1790.0, 930.0, 0.71),
            Self::Alumina96 => RfMaterial::dielectric("Alumina 96%", 9.8, 0.0002, 3750.0, 880.0, 25.0),
            Self::FusedSilica => RfMaterial::dielectric("Fused Silica", 3.78, 0.0001, 2200.0, 740.0, 1.38),
            Self::DistilledWater => RfMaterial::distilled_water(),
            Self::MuscleTissue => RfMaterial::muscle_tissue(),
            Self::LossySilicon => RfMaterial {
                name: "Lossy Silicon".into(),
                dispersion: DispersionModel::Constant { eps_r: 11.7, tan_delta: 0.0 },
                eps_aniso: [1.0; 3],
                permeability: PermeabilityModel::default(),
                sigma_s_m: 10.0,
                roughness_m: 0.0,
                temp_law: TempLaw { t_ref_k: 293.15, alpha_eps: 1.2e-4, alpha_tan_d: 0.0, alpha_rho: -0.005, cte_1_k: 2.6e-6 },
                rho_kg_m3: 2330.0,
                cp_j_kg_k: 700.0,
                k_th_w_m_k: 148.0,
            },
            Self::YigFerrite => RfMaterial {
                name: "YIG Ferrite".into(),
                dispersion: DispersionModel::Constant { eps_r: 15.0, tan_delta: 0.0002 },
                eps_aniso: [1.0; 3],
                permeability: PermeabilityModel::FerritePolder {
                    h0_a_m: 1.6e5,
                    ms_a_m: 1.416e5,
                    damping: 0.002,
                },
                sigma_s_m: 0.0,
                roughness_m: 0.0,
                temp_law: TempLaw::default(),
                rho_kg_m3: 5170.0,
                cp_j_kg_k: 570.0,
                k_th_w_m_k: 6.0,
            },
        }
    }
}

impl RfMaterial {
    pub fn vacuum() -> Self {
        Self {
            name: "Vacuum".into(),
            dispersion: DispersionModel::Constant { eps_r: 1.0, tan_delta: 0.0 },
            eps_aniso: [1.0; 3],
            permeability: PermeabilityModel::default(),
            sigma_s_m: 0.0,
            roughness_m: 0.0,
            temp_law: TempLaw::default(),
            rho_kg_m3: 1.204,
            cp_j_kg_k: 1005.0,
            k_th_w_m_k: 0.026,
        }
    }

    pub fn dielectric(name: &str, eps_r: f64, tan_delta: f64, rho: f64, cp: f64, k_th: f64) -> Self {
        Self {
            name: name.into(),
            dispersion: DispersionModel::Constant { eps_r, tan_delta },
            eps_aniso: [1.0; 3],
            permeability: PermeabilityModel::default(),
            sigma_s_m: 0.0,
            roughness_m: 0.0,
            temp_law: TempLaw::default(),
            rho_kg_m3: rho,
            cp_j_kg_k: cp,
            k_th_w_m_k: k_th,
        }
    }

    pub fn metal(name: &str, sigma: f64, alpha_rho: f64, cte: f64, rho: f64, cp: f64, k_th: f64) -> Self {
        Self {
            name: name.into(),
            dispersion: DispersionModel::Constant { eps_r: 1.0, tan_delta: 0.0 },
            eps_aniso: [1.0; 3],
            permeability: PermeabilityModel::default(),
            sigma_s_m: sigma,
            roughness_m: 0.0,
            temp_law: TempLaw { t_ref_k: 293.15, alpha_eps: 0.0, alpha_tan_d: 0.0, alpha_rho, cte_1_k: cte },
            rho_kg_m3: rho,
            cp_j_kg_k: cp,
            k_th_w_m_k: k_th,
        }
    }

    /// Standard annealed copper ($\sigma = 5.8\times 10^7$ S/m, $\alpha_R = 0.00393$/K, CTE $16.5\times 10^{-6}$/K).
    pub fn copper() -> Self {
        Self::metal("Copper", 5.8e7, 0.00393, 16.5e-6, 8960.0, 385.0, 401.0)
    }

    /// Aluminum 6061 ($\sigma = 2.5\times 10^7$ S/m, CTE $23.6\times 10^{-6}$/K).
    pub fn aluminum() -> Self {
        Self::metal("Aluminum 6061", 2.5e7, 0.0039, 23.6e-6, 2700.0, 896.0, 167.0)
    }

    /// Distilled liquid water with Kaatze (1989) temperature-dependent Debye relaxation.
    pub fn distilled_water() -> Self {
        Self {
            name: "Distilled Water".into(),
            dispersion: DispersionModel::WaterKaatze,
            eps_aniso: [1.0; 3],
            permeability: PermeabilityModel::default(),
            sigma_s_m: 0.005, // mild ionic conductivity [S/m]
            roughness_m: 0.0,
            temp_law: TempLaw { t_ref_k: 293.15, alpha_eps: 0.0, alpha_tan_d: 0.0, alpha_rho: -0.02, cte_1_k: 2.1e-4 },
            rho_kg_m3: 998.0,
            cp_j_kg_k: 4184.0,
            k_th_w_m_k: 0.60,
        }
    }

    /// Biological muscle tissue Debye approximation near 0.5–10 GHz (Gabriel et al. 1996).
    /// At 2.45 GHz: $\varepsilon' \approx 52.7$, $\sigma_{\text{eff}} \approx 1.74$ S/m ($\varepsilon'' \approx 12.8$).
    pub fn muscle_tissue() -> Self {
        Self {
            name: "Muscle Tissue".into(),
            dispersion: DispersionModel::Debye {
                eps_inf: 4.0,
                poles: vec![DebyePole { delta_eps: 50.0, tau_s: 7.23e-12 }],
            },
            eps_aniso: [1.0; 3],
            permeability: PermeabilityModel::default(),
            sigma_s_m: 0.70,
            roughness_m: 0.0,
            temp_law: TempLaw { t_ref_k: 310.15, alpha_eps: -0.003, alpha_tan_d: 0.0, alpha_rho: -0.015, cte_1_k: 0.0 },
            rho_kg_m3: 1050.0,
            cp_j_kg_k: 3421.0,
            k_th_w_m_k: 0.49,
        }
    }

    /// Temperature-adjusted electrical conductivity $\sigma(T)$ [S/m].
    pub fn sigma_at(&self, temp_k: f64) -> f64 {
        if self.sigma_s_m <= 0.0 {
            return 0.0;
        }
        let dt = temp_k - self.temp_law.t_ref_k;
        let denom = (1.0 + self.temp_law.alpha_rho * dt).max(0.05);
        self.sigma_s_m / denom
    }

    /// Effective complex relative permittivity $\tilde{\varepsilon}_{r,\text{eff}}(\omega, T) = \varepsilon' - j(\varepsilon'' + \sigma/(\omega\varepsilon_0))$
    /// under the $e^{+j\omega t}$ convention ($\operatorname{Im} \le 0$ for passive media).
    pub fn eps_r_eff(&self, freq_hz: f64, temp_k: f64) -> C64 {
        let omega = 2.0 * PI * freq_hz.max(1.0);
        let dt = temp_k - self.temp_law.t_ref_k;
        let base = match &self.dispersion {
            DispersionModel::Constant { eps_r, tan_delta } => {
                let er = (*eps_r * (1.0 + self.temp_law.alpha_eps * dt)).max(1.0e-6);
                let td = (*tan_delta * (1.0 + self.temp_law.alpha_tan_d * dt)).max(0.0);
                C64::new(er, -er * td)
            }
            DispersionModel::Debye { eps_inf, poles } => {
                let mut e = C64::new(*eps_inf, 0.0);
                for p in poles {
                    e += C64::new(p.delta_eps, 0.0) / C64::new(1.0, omega * p.tau_s);
                }
                let scale = (1.0 + self.temp_law.alpha_eps * dt).max(0.1);
                C64::new(e.re * scale, e.im * scale)
            }
            DispersionModel::Drude { eps_inf, omega_p_rad_s, gamma_rad_s } => {
                let wp2 = omega_p_rad_s * omega_p_rad_s;
                let denom = C64::new(omega * omega, -omega * *gamma_rad_s);
                C64::new(*eps_inf, 0.0) - C64::new(wp2, 0.0) / denom
            }
            DispersionModel::Lorentz { eps_inf, poles } => {
                let mut e = C64::new(*eps_inf, 0.0);
                for p in poles {
                    let w02 = p.omega0_rad_s * p.omega0_rad_s;
                    let denom = C64::new(w02 - omega * omega, p.gamma_rad_s * omega);
                    e += C64::new(p.delta_eps * w02, 0.0) / denom;
                }
                e
            }
            DispersionModel::DjordjevicSarkar { eps_r_ref, tan_d_ref, f_ref_hz, f1_hz, f2_hz } => {
                // Djordjevic et al. (2001): causal wideband complex permittivity
                let f = freq_hz.max(1.0);
                let fr = f_ref_hz.max(1.0);
                let f1 = f1_hz.max(1.0);
                let f2 = f2_hz.max(f1 * 10.0);
                let k_ds = eps_r_ref * tan_d_ref / (0.5 * PI) * (f2 / f1).ln()
                    / ((f2 / fr).atan() - (f1 / fr).atan()).max(1e-12);
                let eps_inf = eps_r_ref - k_ds / (f2 / f1).ln() * 0.5 * ((f2 * f2 + fr * fr) / (f1 * f1 + fr * fr)).ln();
                let re = eps_inf + k_ds / (f2 / f1).ln() * 0.5 * ((f2 * f2 + f * f) / (f1 * f1 + f * f)).ln();
                let im = -k_ds / (f2 / f1).ln() * ((f2 / f).atan() - (f1 / f).atan());
                C64::new(re.max(1.0), im.min(0.0))
            }
            DispersionModel::WaterKaatze => {
                // Single-Debye pure-water fit, T in [273.15, 373.15] K:
                // - eps_s(T) polynomial: Malmberg & Maryott (1956), J. Res. NBS 56(1):1-8.
                // - eps_inf = 5.2 (matched to Kaatze 1989, J. Chem. Eng. Data 34(4):371-374, Table 1).
                // - 2*pi*tau(T) cubic polynomial [s]: Stogryn (1971), IEEE Trans. MTT 19(8):733-736,
                //   divided by 2*pi to obtain Debye relaxation time tau(T) (agrees closely with Kaatze 1989 Table 1).
                let tc = (temp_k - 273.15).clamp(0.0, 100.0);
                let eps_s = 88.045 - 0.4147 * tc + 6.295e-4 * tc * tc + 1.075e-5 * tc * tc * tc;
                let eps_inf = 5.2;
                let tau_2pi = (1.1109e-10 - 3.824e-12 * tc + 6.938e-14 * tc * tc - 5.096e-16 * tc * tc * tc).max(1.2e-11);
                let tau = tau_2pi / (2.0 * PI);
                C64::new(eps_inf, 0.0) + C64::new(eps_s - eps_inf, 0.0) / C64::new(1.0, omega * tau)
            }
        };
        let sig = self.sigma_at(temp_k);
        base - C64::new(0.0, sig / (omega * EPS0))
    }

    /// Diagonal anisotropic complex permittivity tensor $[\tilde{\varepsilon}_{xx}, \tilde{\varepsilon}_{yy}, \tilde{\varepsilon}_{zz}]$.
    pub fn eps_r_diag(&self, freq_hz: f64, temp_k: f64) -> [C64; 3] {
        let e = self.eps_r_eff(freq_hz, temp_k);
        [e * self.eps_aniso[0], e * self.eps_aniso[1], e * self.eps_aniso[2]]
    }

    /// Effective scalar/diagonal permeability (for isotropic or diagonal media).
    pub fn mu_r_eff(&self, freq_hz: f64) -> C64 {
        match self.permeability {
            PermeabilityModel::Isotropic { mu_r, tan_delta_m } => C64::new(mu_r, -mu_r * tan_delta_m.max(0.0)),
            PermeabilityModel::Diagonal { mu_xyz } => C64::new((mu_xyz[0] + mu_xyz[1] + mu_xyz[2]) / 3.0, 0.0),
            PermeabilityModel::FerritePolder { .. } => self.mu_tensor_3x3(freq_hz)[0][0],
        }
    }

    /// Full $3 \times 3$ complex relative permeability tensor $\overline{\overline{\mu}}_r(\omega)$.
    /// Includes the off-diagonal gyrotropic terms $\pm j\kappa$ for biased ferrites (Pozar 2011, Eq. 9.21).
    pub fn mu_tensor_3x3(&self, freq_hz: f64) -> [[C64; 3]; 3] {
        let z = C64::new(0.0, 0.0);
        match self.permeability {
            PermeabilityModel::Isotropic { mu_r, tan_delta_m } => {
                let m = C64::new(mu_r, -mu_r * tan_delta_m.max(0.0));
                [[m, z, z], [z, m, z], [z, z, m]]
            }
            PermeabilityModel::Diagonal { mu_xyz } => [
                [C64::new(mu_xyz[0], 0.0), z, z],
                [z, C64::new(mu_xyz[1], 0.0), z],
                [z, z, C64::new(mu_xyz[2], 0.0)],
            ],
            PermeabilityModel::FerritePolder { h0_a_m, ms_a_m, damping } => {
                let omega = 2.0 * PI * freq_hz.max(1.0);
                let w0 = GAMMA_E * MU0 * h0_a_m;
                let wm = GAMMA_E * MU0 * ms_a_m;
                let w0_c = C64::new(w0, damping.max(1e-6) * omega);
                let denom = w0_c * w0_c - C64::new(omega * omega, 0.0);
                let mu = C64::new(1.0, 0.0) + w0_c * wm / denom;
                let kappa = C64::new(omega * wm, 0.0) / denom;
                let jk = C64::new(0.0, 1.0) * kappa;
                [[mu, jk, z], [-jk, mu, z], [z, z, C64::new(1.0, 0.0)]]
            }
        }
    }

    /// Classical electromagnetic skin depth $\delta_s = \sqrt{2 / (\omega \mu_0 \mu_r \sigma)}$ [m].
    pub fn skin_depth(&self, freq_hz: f64, temp_k: f64) -> f64 {
        let sig = self.sigma_at(temp_k);
        if sig <= 0.0 {
            return f64::INFINITY;
        }
        let omega = 2.0 * PI * freq_hz.max(1.0);
        let mu_r = self.mu_r_eff(freq_hz).re.max(1e-6);
        (2.0 / (omega * MU0 * mu_r * sig)).sqrt()
    }

    /// Leontovich Impedance Boundary Condition (IBC) surface impedance $Z_s(\omega, T)$ [$\Omega$]
    /// with optional Hammerstad–Bekkadal (1975) surface-roughness multiplier:
    /// $$Z_s = K_H \,(1 + j) \sqrt{\frac{\omega \mu_0 \mu_r}{2\sigma(T)}}, \qquad
    ///   K_H = 1 + \frac{2}{\pi}\arctan\!\left(1.4 \left(\frac{R_q}{\delta_s}\right)^2\right).$$
    pub fn surface_impedance(&self, freq_hz: f64, temp_k: f64) -> C64 {
        let sig = self.sigma_at(temp_k);
        if sig <= 0.0 {
            let er = self.eps_r_eff(freq_hz, temp_k);
            let mr = self.mu_r_eff(freq_hz);
            return (mr / er).sqrt() * ETA0;
        }
        let omega = 2.0 * PI * freq_hz.max(1.0);
        let mu_r = self.mu_r_eff(freq_hz).re.max(1e-6);
        let rs_smooth = (omega * MU0 * mu_r / (2.0 * sig)).sqrt();
        let kh = if self.roughness_m > 0.0 {
            let ds = self.skin_depth(freq_hz, temp_k);
            1.0 + (2.0 / PI) * (1.4 * (self.roughness_m / ds).powi(2)).atan()
        } else {
            1.0
        };
        C64::new(rs_smooth * kh, rs_smooth * kh)
    }

    /// Time-averaged volumetric electromagnetic power dissipation density $Q_{\text{rf}}$ [W/m³]
    /// for peak phasor electric field magnitude $|\mathbf{E}|$ [V/m]:
    /// $$Q_{\text{rf}} = \frac{1}{2} \omega \varepsilon_0 \left(-\operatorname{Im}(\tilde{\varepsilon}_{r,\text{eff}})\right) |\mathbf{E}|^2.$$
    pub fn volumetric_loss_w_m3(&self, freq_hz: f64, temp_k: f64, e_mag_sq: f64) -> f64 {
        let omega = 2.0 * PI * freq_hz.max(1.0);
        let eps_eff = self.eps_r_eff(freq_hz, temp_k);
        let eps_double_prime = (-eps_eff.im).max(0.0);
        0.5 * omega * EPS0 * eps_double_prime * e_mag_sq.max(0.0)
    }
}

/// Thin conducting or dielectric slab Transition Boundary Condition (TBC, Senior & Volakis 1995;
/// Jin 2014, §9.3) replacing a thin sheet of thickness `d_m` without meshing its interior.
///
/// Relates tangential fields on side 1 and side 2 of the sheet:
/// $$\hat{\mathbf{n}} \times \mathbf{H}_1 = Y_s \mathbf{E}_{t,1} - Y_t \mathbf{E}_{t,2}, \qquad
///   -\hat{\mathbf{n}} \times \mathbf{H}_2 = Y_s \mathbf{E}_{t,2} - Y_t \mathbf{E}_{t,1}.$$
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TransitionSheet {
    pub thickness_m: f64,
    pub material: RfMaterial,
}

impl TransitionSheet {
    /// Returns the sheet self-admittance $Y_s$ [S] and mutual transfer admittance $Y_t$ [S]
    /// at `(freq_hz, temp_k)`. For an electrically thin conductive film ($|k d| \ll 1$),
    /// $Y_s - Y_t \to \sigma d = 1/R_{\text{sheet}}$ (resistive sheet limit).
    pub fn admittances(&self, freq_hz: f64, temp_k: f64) -> (C64, C64) {
        let omega = 2.0 * PI * freq_hz.max(1.0);
        let eps = self.material.eps_r_eff(freq_hz, temp_k);
        let mu = self.material.mu_r_eff(freq_hz);
        let k = (C64::new(omega / C0, 0.0)) * (eps * mu).sqrt();
        // Ensure passive wave decay Im(k) <= 0 under exp(+j w t)
        let k = if k.im > 0.0 { -k } else { k };
        let z_mat = C64::new(ETA0, 0.0) * (mu / eps).sqrt();
        let kd = k * self.thickness_m.max(1e-12);
        let j = C64::new(0.0, 1.0);
        if kd.norm() < 1e-4 {
            // Stable small-argument Laurent expansion: cot(kd)/(j Z) ~ 1/(j Z kd) - kd/(3 j Z)
            let y_series = C64::new(1.0, 0.0) / (j * z_mat * kd);
            let y_shunt = j * kd / (2.0 * z_mat);
            return (y_series + y_shunt, y_series);
        }
        let sin_kd = kd.sin();
        let cos_kd = kd.cos();
        let y_s = -j * cos_kd / (z_mat * sin_kd);
        let y_t = -j / (z_mat * sin_kd);
        (y_s, y_t)
    }

    /// Exact normal-incidence plane-wave reflection $R$ and transmission $T$ through a free-standing
    /// transition sheet in vacuum (useful for analytical validation).
    pub fn normal_plane_wave_rt(&self, freq_hz: f64, temp_k: f64) -> (C64, C64) {
        let (ys, yt) = self.admittances(freq_hz, temp_k);
        let y0 = C64::new(1.0 / ETA0, 0.0);
        // 2x2 boundary system: (ys + y0) E1 - yt E2 = 2 y0, -yt E1 + (ys + y0) E2 = 0
        let a = ys + y0;
        let det = a * a - yt * yt;
        let e1 = C64::new(2.0, 0.0) * y0 * a / det;
        let e2 = C64::new(2.0, 0.0) * y0 * yt / det;
        (e1 - C64::new(1.0, 0.0), e2)
    }
}

//! Thermal-cycling and thermal-aging life models: Coffin-Manson and Norris-Landzberg for solder
//! joints and die attach, LESIT and Bayerer (CIPS 2008) for bond-wire lift-off / power-module
//! power cycling, Arrhenius and the 10 K rule for insulation and electrolytic capacitor aging.
//!
//! Temperatures in K, temperature swings in K, frequencies in cycles per day (Norris-Landzberg),
//! lives in cycles or hours as stated.
//!
//! # Equations
//! * Coffin-Manson: $N_f = N_{ref} (\Delta T_{ref}/\Delta T)^n$ (n about 2 for solder, 4-5 for bond wires).
//! * Norris-Landzberg (IPC-9701 form), life ratio of use over test conditions:
//!   $$\frac{N_{use}}{N_{test}} = \left(\frac{\Delta T_{test}}{\Delta T_{use}}\right)^n
//!   \left(\frac{f_{use}}{f_{test}}\right)^m \exp\left[\frac{E_a}{k}\left(\frac{1}{T_{max,use}} - \frac{1}{T_{max,test}}\right)\right]$$
//!   (SnPb: n = 1.9, m = 1/3, E_a/k = 1414 K; SnAgCu after Pan et al. 2005: n = 2.65, m = 0.136, E_a/k = 2185 K).
//!   A lower cycle frequency (longer dwell, more creep) and a higher peak temperature shorten the life.
//! * LESIT / Coffin-Manson-Arrhenius: $N_f = A\, \Delta T^{\alpha} \exp(E_a / (k_B T_{jm}))$,
//!   $T_{jm} = (T_{max} + T_{min})/2$. The defaults are the constants of the LESIT project fast power-cycling
//!   tests of IGBT modules (Held, Jacob, Nicoletti, Scacco and Poech, "Fast power cycling test of IGBT modules in
//!   traction application", Proc. PEDS 1997, pp. 425-430) as quoted in the literature: $A = 3.025 \cdot 10^5$,
//!   $\alpha = -5.039$, $E_a = 9.89 \cdot 10^{-20}$ J = 0.617 eV. They hold for Al2O3 DBC modules at
//!   $t_{on}$ of 0.6-4.8 s and bond-wire lift-off as the failure mode; use your own fit for other technologies.
//! * Bayerer et al. (CIPS 2008):
//!   $N_f = K \Delta T^{\beta_1} \exp(\beta_2 / T_{j,min}) t_{on}^{\beta_3} I^{\beta_4} V^{\beta_5} D^{\beta_6}$ with
//!   $K = 9.34 \cdot 10^{14}$, $\beta = (-4.416, 1285, -0.463, -0.716, -0.761, -0.5)$, $T_{j,min}$ in K, $t_{on}$ in s,
//!   $I$ the current per bond foot [A], $V$ the blocking voltage in units of 100 V, $D$ the bond wire diameter [um].
//! * Arrhenius aging: $L(T) = L_{ref} \exp[(E_a/k)(1/T - 1/T_{ref})]$ ($k$ = 8.617e-5 eV/K); 10 K rule:
//!   $L(T) = L_{ref} 2^{(T_{ref} - T)/10}$. The aging damage of a temperature history is
//!   $D = \int dt / L(T(t))$ (Miner's rule for time-based aging), failure at $D = 1$.

/// Boltzmann constant [eV/K].
pub const KB_EV: f64 = 8.617333262e-5;
/// Boltzmann constant [J/K].
pub const KB_J: f64 = 1.380649e-23;
/// Elementary charge [J/eV].
pub const EV_J: f64 = 1.602176634e-19;

/// Coffin-Manson life $N_{ref} (\Delta T_{ref}/\Delta T)^n$ [cycles].
pub fn coffin_manson(n_ref: f64, dt_ref: f64, dt: f64, n_exp: f64) -> f64 {
    n_ref * (dt_ref / dt).powf(n_exp)
}

/// Norris-Landzberg constants.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NorrisLandzberg {
    /// temperature swing exponent n
    pub n_exp: f64,
    /// frequency exponent m (life grows with the cycle frequency)
    pub f_exp: f64,
    /// activation temperature E_a / k [K]
    pub ea_k: f64,
}

impl NorrisLandzberg {
    /// Eutectic SnPb (Norris and Landzberg 1969).
    pub const SNPB: NorrisLandzberg = NorrisLandzberg { n_exp: 1.9, f_exp: 1.0 / 3.0, ea_k: 1414.0 };
    /// SnAgCu (Pan et al. 2005).
    pub const SAC: NorrisLandzberg = NorrisLandzberg { n_exp: 2.65, f_exp: 0.136, ea_k: 2185.0 };
    /// Plain Coffin-Manson with exponent `n`.
    pub fn coffin_manson(n: f64) -> NorrisLandzberg {
        NorrisLandzberg { n_exp: n, f_exp: 0.0, ea_k: 0.0 }
    }

    /// Life ratio $N_{use}/N_{test}$ (the acceleration factor of the test over the field is its inverse).
    pub fn life_ratio(&self, dt_test: f64, dt_use: f64, f_test: f64, f_use: f64, tmax_test: f64, tmax_use: f64) -> f64 {
        (dt_test / dt_use).powf(self.n_exp) * (f_use / f_test).powf(self.f_exp) * (self.ea_k * (1.0 / tmax_use - 1.0 / tmax_test)).exp()
    }
}

/// Reference condition of a solder-joint life: cycles to failure `n_ref` at swing `dt_ref` [K],
/// frequency `f_ref` [cycles/day] and peak temperature `tmax_ref` [K].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolderRef {
    pub n_ref: f64,
    pub dt_ref: f64,
    pub f_ref: f64,
    pub tmax_ref: f64,
}

impl SolderRef {
    /// Cycles to failure at a swing `dt`, frequency `f` [cycles/day] and peak temperature `tmax` [K].
    pub fn cycles(&self, nl: &NorrisLandzberg, dt: f64, f: f64, tmax: f64) -> f64 {
        self.n_ref * nl.life_ratio(self.dt_ref, dt, self.f_ref, f, self.tmax_ref, tmax)
    }
}

/// LESIT constants (Coffin-Manson-Arrhenius).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lesit {
    pub a: f64,
    /// swing exponent (negative)
    pub alpha: f64,
    /// activation energy [eV]
    pub ea_ev: f64,
}

impl Default for Lesit {
    fn default() -> Self {
        Lesit { a: 3.025e5, alpha: -5.039, ea_ev: 9.89e-20 / EV_J }
    }
}

impl Lesit {
    /// Cycles to failure at swing `dt` [K] and mean junction temperature `tjm` [K].
    pub fn cycles(&self, dt: f64, tjm: f64) -> f64 {
        self.a * dt.powf(self.alpha) * (self.ea_ev / (KB_EV * tjm)).exp()
    }
}

/// Bayerer (CIPS 2008) power-cycling model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bayerer {
    /// heating pulse duration t_on [s]
    pub t_on: f64,
    /// current per bond foot [A]
    pub i_foot: f64,
    /// blocking voltage class [V]
    pub v_class: f64,
    /// bond wire diameter [um]
    pub d_um: f64,
}

/// Exponents and pre-factor of the Bayerer (CIPS 2008) power-cycling equation
/// $N_f = K_{\text{tech}}\,K\,\Delta T^{\beta_1}\exp(\beta_2/T_{j,\min})\,t_{\text{on}}^{\beta_3}\,I^{\beta_4}(V/100)^{\beta_5}\,D^{\beta_6}$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BayererExponents {
    pub k: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub beta3: f64,
    pub beta4: f64,
    pub beta5: f64,
    pub beta6: f64,
}

impl BayererExponents {
    /// Published Bayerer et al. (CIPS 2008) constants.
    pub const CIPS_2008: Self = Self {
        k: 9.34e14,
        beta1: -4.416,
        beta2: 1285.0,
        beta3: -0.463,
        beta4: -0.716,
        beta5: -0.761,
        beta6: -0.5,
    };
}

impl Default for BayererExponents {
    fn default() -> Self {
        Self::CIPS_2008
    }
}

impl Bayerer {
    /// Open-literature technology multiplier for Si IGBT (Al wire, CIPS 2008 baseline).
    pub const K_SI_IGBT: f64 = 1.0;
    /// Open-literature SiC MOSFET (Al wire) stiffness derating relative to Si IGBT CIPS 2008 baseline
    /// (higher SiC elastic modulus ~410 GPa vs Si ~130 GPa elevates bond-interface shear stress).
    pub const K_SIC_AL_WIRE: f64 = 0.35;
    /// Open-literature Cu wirebond / Ag-sintered die-attach enhancement relative to Al wire CIPS 2008.
    pub const K_CU_AG_SINTER: f64 = 3.0;
    /// Open-literature Double-Sided Cooling (DSC, bondwire-free top & bottom Ag-sintered Cu clip /
    /// spacer interconnect) enhancement relative to Al wire CIPS 2008 baseline.
    pub const K_DSC_SINTER: f64 = 5.0;
    /// Open-literature bondwire-free Press-Pack dry clamped pressure-contact IGBT/IGCT/thyristor
    /// stack multiplier relative to Al wire CIPS 2008 baseline (pressure-contact micro-fretting /
    /// thermo-mechanical fatigue regime).
    pub const K_PRESS_PACK: f64 = 8.0;

    /// Cycles to failure at swing `dt` [K] and minimum junction temperature `tjmin` [K].
    pub fn cycles(&self, dt: f64, tjmin: f64) -> f64 {
        self.cycles_scaled(dt, tjmin, 1.0)
    }

    /// Cycles to failure with a technology multiplier `k_tech` (1.0 for Bayerer CIPS 2008 baseline).
    pub fn cycles_scaled(&self, dt: f64, tjmin: f64, k_tech: f64) -> f64 {
        self.cycles_with_exponents(dt, tjmin, k_tech, &BayererExponents::CIPS_2008)
    }

    /// Cycles to failure with a technology multiplier `k_tech` and custom [`BayererExponents`].
    pub fn cycles_with_exponents(&self, dt: f64, tjmin: f64, k_tech: f64, exp: &BayererExponents) -> f64 {
        if !(dt > 0.0) || !(tjmin > 0.0) || !(k_tech > 0.0) || !(exp.k > 0.0) {
            return f64::INFINITY;
        }
        k_tech
            * exp.k
            * dt.powf(exp.beta1)
            * (exp.beta2 / tjmin).exp()
            * self.t_on.max(1e-3).powf(exp.beta3)
            * self.i_foot.max(1e-3).powf(exp.beta4)
            * (self.v_class.max(1.0) / 100.0).powf(exp.beta5)
            * self.d_um.max(1.0).powf(exp.beta6)
    }
}

/// Engelmaier (1983, *IEEE Trans. CHMT* 6(3), 232–237) solder-joint shear-strain fatigue model.
///
/// # Governing Equations
/// * Cyclic shear strain range:
///   $$\Delta\gamma = F\,\frac{L_D\,\Delta\alpha\,\Delta T}{h_s}$$
/// * Mean-temperature & frequency-dependent fatigue ductility exponent:
///   $$c = -0.442 - 6\times 10^{-4}\,T_{sj,^\circ\text{C}} + 1.74\times 10^{-2}\,\ln(1 + f_{\text{cpd}})$$
/// * Median cycles to failure:
///   $$N_f = \frac{1}{2}\left(\frac{\Delta\gamma}{2\,\varepsilon_f'}\right)^{1/c}$$
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Engelmaier {
    /// Distance to neutral point $L_D$ (half diagonal of die/package) [m].
    pub dnp_m: f64,
    /// CTE mismatch $\Delta\alpha = |\alpha_{\text{sub}} - \alpha_{\text{die}}|$ [1/K].
    pub delta_cte: f64,
    /// Solder joint standoff / bondline thickness $h_s$ [m].
    pub thickness_m: f64,
    /// Empirical non-ideal factor $F$ (typically 0.7–1.5; default 1.0).
    pub f_factor: f64,
    /// Fatigue ductility coefficient $\varepsilon_f'$ (`0.325` for SnPb, `0.24`–`0.30` for SAC305).
    pub eps_f: f64,
}

impl Default for Engelmaier {
    fn default() -> Self {
        // Representative 10 mm die/BGA (L_D = 5 mm), Delta_CTE = 13 ppm/K, h_s = 0.10 mm, SnPb/SAC305
        Self { dnp_m: 5.0e-3, delta_cte: 13.0e-6, thickness_m: 1.0e-4, f_factor: 1.0, eps_f: 0.325 }
    }
}

impl Engelmaier {
    /// Cyclic shear strain range $\Delta\gamma$ [-] for temperature swing `dt` [K].
    pub fn shear_strain_range(&self, dt: f64) -> f64 {
        if !(self.thickness_m > 0.0) || !(dt > 0.0) {
            return 0.0;
        }
        (self.f_factor * self.dnp_m * self.delta_cte * dt / self.thickness_m).abs()
    }

    /// Fatigue ductility exponent $c$ (< 0) at mean solder temperature `t_mean_k` [K] and
    /// cycle frequency `f_cpd` [cycles/day].
    pub fn exponent_c(t_mean_k: f64, f_cpd: f64) -> f64 {
        let t_c = t_mean_k - 273.15;
        let f = f_cpd.clamp(1e-3, 1e5);
        (-0.442 - 6.0e-4 * t_c + 1.74e-2 * (1.0 + f).ln()).min(-0.15)
    }

    /// Median cycles to failure $N_f$ at swing `dt` [K], mean temperature `t_mean_k` [K], and
    /// cycle frequency `f_cpd` [cycles/day].
    pub fn cycles(&self, dt: f64, t_mean_k: f64, f_cpd: f64) -> f64 {
        let dgam = self.shear_strain_range(dt);
        if !(dgam > 0.0) || !(self.eps_f > 0.0) {
            return f64::INFINITY;
        }
        let c = Self::exponent_c(t_mean_k, f_cpd);
        (0.5 * (dgam / (2.0 * self.eps_f)).powf(1.0 / c)).max(0.5)
    }
}

/// Darveaux (2000, *IEEE ECTC* / *ASME J. Electron. Packag.*) inelastic strain-energy density
/// crack initiation and propagation solder fatigue model (converted to SI: $\Delta W$ in MPa,
/// crack length $a$ in mm).
///
/// # Governing Equations
/// * Cyclic shear strain $\Delta\gamma = L_D\,\Delta\alpha\,\Delta T / h_s$.
/// * Inelastic work density per cycle $\Delta W$ [MPa] estimated from elastic–plastic shear loop
///   with temperature-dependent shear yield stress $\tau_y(T)$ and shear modulus $G_s$.
/// * Crack initiation cycles: $N_0 = K_1\,(\Delta W_{\text{MPa}})^{K_2}$ ($K_2 < 0$).
/// * Crack propagation rate [mm/cycle]: $da/dN = K_3\,(\Delta W_{\text{MPa}})^{K_4}$ ($K_4 > 0$).
/// * Characteristic cycles to failure: $N_\alpha = N_0 + a_{\text{crack}} / (da/dN)$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Darveaux {
    /// Distance to neutral point $L_D$ [m].
    pub dnp_m: f64,
    /// CTE mismatch $\Delta\alpha$ [1/K].
    pub delta_cte: f64,
    /// Solder bondline thickness $h_s$ [m].
    pub thickness_m: f64,
    /// Characteristic crack propagation length $a_{\text{crack}}$ [mm] (e.g. solder pad diameter or die width).
    pub crack_len_mm: f64,
    /// Initiation coefficient $K_1$ [cycles at $\Delta W = 1\text{ MPa}$].
    pub k1: f64,
    /// Initiation exponent $K_2$ (< 0).
    pub k2: f64,
    /// Propagation coefficient $K_3$ [mm/cycle at $\Delta W = 1\text{ MPa}$].
    pub k3_mm: f64,
    /// Propagation exponent $K_4$ (> 0).
    pub k4: f64,
    /// Solder shear yield stress at 25 °C $\tau_{y0}$ [MPa].
    pub tau_y0_mpa: f64,
    /// Solder shear modulus $G_s$ [MPa].
    pub g_shear_mpa: f64,
}

impl Darveaux {
    /// Eutectic 62Sn36Pb2Ag constants from Darveaux (2000) converted exactly from psi/in to MPa/mm:
    /// $K_1 = 22400 \cdot 145.0377^{-1.52} = 11.622$, $K_2 = -1.52$,
    /// $K_3 = 5.86\times 10^{-7} \cdot 25.4 \cdot 145.0377^{0.98} = 1.9537\times 10^{-3}$ mm/cycle, $K_4 = 0.98$.
    pub fn snpb(dnp_m: f64, delta_cte: f64, thickness_m: f64, crack_len_mm: f64) -> Self {
        Self {
            dnp_m,
            delta_cte,
            thickness_m,
            crack_len_mm,
            k1: 11.622,
            k2: -1.52,
            k3_mm: 1.9537e-3,
            k4: 0.98,
            tau_y0_mpa: 22.0,
            g_shear_mpa: 11500.0,
        }
    }

    /// Lead-free SAC305 Darveaux-form open-literature constants (Syed 2004 / Darveaux-form):
    /// $K_1 = 18.0$, $K_2 = -1.40$, $K_3 = 1.40\times 10^{-3}$ mm/cycle, $K_4 = 1.05$.
    pub fn sac305(dnp_m: f64, delta_cte: f64, thickness_m: f64, crack_len_mm: f64) -> Self {
        Self {
            dnp_m,
            delta_cte,
            thickness_m,
            crack_len_mm,
            k1: 18.0,
            k2: -1.40,
            k3_mm: 1.40e-3,
            k4: 1.05,
            tau_y0_mpa: 28.0,
            g_shear_mpa: 15000.0,
        }
    }

    /// Estimate cyclic inelastic strain-energy density $\Delta W$ [MPa] for swing `dt` [K] and
    /// mean temperature `t_mean_k` [K].
    pub fn delta_w_mpa(&self, dt: f64, t_mean_k: f64) -> f64 {
        if !(self.thickness_m > 0.0) || !(dt > 0.0) {
            return 0.0;
        }
        let dgam = (self.dnp_m * self.delta_cte * dt / self.thickness_m).abs();
        let t_c = t_mean_k - 273.15;
        let tau_y = (self.tau_y0_mpa * (1.0 - 0.0045 * (t_c - 25.0))).clamp(4.0, 50.0);
        let gam_el = 2.0 * tau_y / self.g_shear_mpa.max(1000.0);
        if dgam > gam_el {
            tau_y * (dgam - gam_el)
        } else {
            // Smooth creep/micro-plasticity transition below nominal elastic range.
            let ratio = dgam / gam_el.max(1e-9);
            tau_y * dgam * 0.25 * ratio * ratio
        }
    }

    /// Characteristic cycles to failure $N_\alpha = N_0 + a / (da/dN)$ for given $\Delta W$ [MPa].
    pub fn cycles_from_dw(&self, dw_mpa: f64) -> f64 {
        if !(dw_mpa > 0.0) || !(self.k1 > 0.0) || !(self.k3_mm > 0.0) {
            return f64::INFINITY;
        }
        let n0 = self.k1 * dw_mpa.powf(self.k2);
        let dadn = self.k3_mm * dw_mpa.powf(self.k4);
        let n_prop = if dadn > 0.0 { self.crack_len_mm.max(0.0) / dadn } else { 0.0 };
        (n0 + n_prop).max(0.5)
    }

    /// Characteristic cycles to failure $N_\alpha$ at swing `dt` [K] and mean temperature `t_mean_k` [K].
    pub fn cycles(&self, dt: f64, t_mean_k: f64) -> f64 {
        self.cycles_from_dw(self.delta_w_mpa(dt, t_mean_k))
    }
}

/// Motor / transformer insulation thermal classes (IEC 60085 / IEEE 1; Montsinger 1930; Dakin 1948):
/// rated hot-spot temperature [°C] at which nominal thermal life is 20 000 h.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InsulationClass {
    ClassA,
    ClassB,
    ClassF,
    ClassH,
    ClassN,
}

impl InsulationClass {
    pub const NAMES: &[&str] = &[
        "Class A (105 °C)",
        "Class B (130 °C)",
        "Class F (155 °C)",
        "Class H (180 °C)",
        "Class N (200 °C)",
    ];

    pub fn from_choice(s: &str) -> Self {
        if s == Self::NAMES[0] {
            Self::ClassA
        } else if s == Self::NAMES[1] {
            Self::ClassB
        } else if s == Self::NAMES[3] {
            Self::ClassH
        } else if s == Self::NAMES[4] {
            Self::ClassN
        } else {
            Self::ClassF
        }
    }

    /// Rated hot-spot temperature [K].
    pub fn t_rated_k(self) -> f64 {
        match self {
            Self::ClassA => 105.0 + 273.15,
            Self::ClassB => 130.0 + 273.15,
            Self::ClassF => 155.0 + 273.15,
            Self::ClassH => 180.0 + 273.15,
            Self::ClassN => 200.0 + 273.15,
        }
    }
}

/// Simoni (1981, *IEEE Trans. Electr. Insul.*) combined electro-thermal insulation life [h]:
/// $$L(T, E) = L_{\text{ref}} \exp\left[\frac{E_a}{k_B}\left(\frac{1}{T} - \frac{1}{T_{\text{ref}}}\right)\right]
/// \left(\frac{E_{\text{ref}}}{E}\right)^{n_e(T)}, \qquad n_e(T) = \max\!\left(1,\; n_{e0} - b_T\left(\frac{1}{T_{\text{ref}}} - \frac{1}{T}\right)\right)$$
pub fn simoni_electro_thermal_life(
    l_ref_h: f64,
    t_ref_k: f64,
    t_k: f64,
    ea_ev: f64,
    e_ratio: f64,
    n_e0: f64,
    b_t: f64,
) -> f64 {
    let l_th = arrhenius_life(l_ref_h, t_ref_k, t_k, ea_ev);
    if !(e_ratio > 0.0) || n_e0 <= 0.0 {
        return l_th;
    }
    let n_eff = (n_e0 - b_t * (1.0 / t_ref_k - 1.0 / t_k)).max(1.0);
    l_th * e_ratio.powf(-n_eff)
}

/// Transformer cellulose Kraft paper Degree-of-Polymerization (DP) decay rate $k(T)$ [1/h]
/// (Emsley & Stevens 1994, *IEE Proc. Sci. Meas. Technol.* 141(5), 324–334):
/// $$\frac{1}{\text{DP}(t)} - \frac{1}{\text{DP}_0} = \int_0^t A_{\text{dp}} \exp\left(-\frac{E_a}{k_B T(\tau)}\right) d\tau$$
/// Standard dry Kraft constants: $E_a = 1.150\text{ eV}$ (111 kJ/mol), $A_{\text{dp}} = 2.0\times 10^8\text{ h}^{-1}$,
/// $\text{DP}_0 = 1000$, $\text{DP}_{\text{eol}} = 200$.
pub fn cellulose_dp_rate_per_h(t_k: f64, a_per_h: f64, ea_ev: f64) -> f64 {
    if !(t_k > 0.0) || !(a_per_h > 0.0) {
        return 0.0;
    }
    a_per_h * (-ea_ev / (KB_EV * t_k)).exp()
}

/// Integrate Emsley–Stevens transformer cellulose DP decay over `(t_s, temp_k)` and return
/// `(damage, final_dp, cumulative_damage_history)`.
pub fn cellulose_dp_damage(
    t: &[f64],
    temp_k: &[f64],
    dp0: f64,
    dp_eol: f64,
    a_per_h: f64,
    ea_ev: f64,
) -> (f64, f64, Vec<f64>) {
    let n = t.len().min(temp_k.len());
    let mut cum = vec![0.0; n];
    let delta_inv_eol = (1.0 / dp_eol.max(1.0) - 1.0 / dp0.max(dp_eol + 1.0)).max(1e-12);
    let mut inv_dp_inc = 0.0;
    for i in 1..n {
        let dt_h = (t[i] - t[i - 1]).max(0.0) / 3600.0;
        let k0 = cellulose_dp_rate_per_h(temp_k[i - 1], a_per_h, ea_ev);
        let k1 = cellulose_dp_rate_per_h(temp_k[i], a_per_h, ea_ev);
        inv_dp_inc += 0.5 * (k0 + k1) * dt_h;
        cum[i] = inv_dp_inc / delta_inv_eol;
    }
    let final_dp = 1.0 / (1.0 / dp0.max(1.0) + inv_dp_inc);
    (inv_dp_inc / delta_inv_eol, final_dp, cum)
}

/// Elastomer / O-ring Arrhenius compression-set retention model (Gillen et al. 2005,
/// *Polym. Degrad. Stab.* 87, 335–347):
/// $\text{CS}(t) = 1 - \exp\left(-\int k(T)\,dt\right)$ where $k(T_{\text{ref}}) = -\ln(1 - \text{CS}_{\text{eol}}) / L_{\text{ref}}$,
/// so damage $D = \frac{-\ln(1 - \text{CS}(t))}{-\ln(1 - \text{CS}_{\text{eol}})} = \int dt / L(T)$ reaches 1 at $\text{CS} = \text{CS}_{\text{eol}}$.
pub fn elastomer_compression_set(damage: f64, cs_eol: f64) -> f64 {
    let c = cs_eol.clamp(0.05, 0.99);
    let z = -damage.max(0.0) * (-(1.0 - c).ln());
    1.0 - z.exp()
}

/// Wagner (1933) parabolic high-temperature oxidation scale thickness model:
/// $x(t)^2 = x_0^2 + \int k_{p,\text{ref}} \exp\left[\frac{E_a}{k_B}\left(\frac{1}{T_{\text{ref}}} - \frac{1}{T}\right)\right] dt$,
/// reaching allowable scale limit $x_{\text{lim}}$ at $D = (x^2 - x_0^2)/(x_{\text{lim}}^2 - x_0^2) = 1$.
/// Returns `(damage, final_thickness_m, cumulative_damage_history)`.
pub fn parabolic_oxidation(
    t: &[f64],
    temp_k: &[f64],
    x0_m: f64,
    x_lim_m: f64,
    kp_ref_m2_per_h: f64,
    t_ref_k: f64,
    ea_ev: f64,
) -> (f64, f64, Vec<f64>) {
    let n = t.len().min(temp_k.len());
    let mut cum = vec![0.0; n];
    let denom = (x_lim_m * x_lim_m - x0_m * x0_m).max(1e-30);
    let mut dx2 = 0.0;
    let kp_at = |tk: f64| kp_ref_m2_per_h * ((ea_ev / KB_EV) * (1.0 / t_ref_k - 1.0 / tk.max(1.0))).exp();
    for i in 1..n {
        let dt_h = (t[i] - t[i - 1]).max(0.0) / 3600.0;
        dx2 += 0.5 * (kp_at(temp_k[i - 1]) + kp_at(temp_k[i])) * dt_h;
        cum[i] = dx2 / denom;
    }
    let final_x = (x0_m * x0_m + dx2).sqrt();
    (dx2 / denom, final_x, cum)
}

/// Exponential LED lumen maintenance $\Phi(t)/\Phi_0$ corresponding to normalized $L_p$ damage `damage`
/// (with `lumen_eol` = 0.70 for $L_{70}$).
pub fn led_lumen_maintenance(damage: f64, lumen_eol: f64) -> f64 {
    let lim = lumen_eol.clamp(0.1, 0.99);
    (damage.max(0.0) * lim.ln()).exp()
}

/// Arrhenius life [h] at `t_k` for `l_ref` [h] at `t_ref_k` and activation energy `ea_ev`.
pub fn arrhenius_life(l_ref: f64, t_ref_k: f64, t_k: f64, ea_ev: f64) -> f64 {
    l_ref * ((ea_ev / KB_EV) * (1.0 / t_k - 1.0 / t_ref_k)).exp()
}

/// Life [h] by the rule "the life halves per `doubling` K" (10 K rule).
pub fn ten_degree_life(l_ref: f64, t_ref_k: f64, t_k: f64, doubling: f64) -> f64 {
    l_ref * 2f64.powf((t_ref_k - t_k) / doubling)
}

/// Activation energy [eV] for which the Arrhenius life halves exactly between `t_k` and `t_k + delta` K.
pub fn ea_for_halving(t_k: f64, delta: f64) -> f64 {
    KB_EV * std::f64::consts::LN_2 / (1.0 / t_k - 1.0 / (t_k + delta))
}

/// Aging damage $\int dt / L(T(t))$ of a temperature history (trapezoid rule); `life_s(T)` returns the
/// life in seconds. Returns the damage and the cumulative damage at every sample.
pub fn aging_damage(t: &[f64], temp_k: &[f64], life_s: impl Fn(f64) -> f64) -> (f64, Vec<f64>) {
    let n = t.len().min(temp_k.len());
    let mut cum = vec![0.0; n];
    let mut d = 0.0;
    for i in 1..n {
        let r0 = 1.0 / life_s(temp_k[i - 1]);
        let r1 = 1.0 / life_s(temp_k[i]);
        d += 0.5 * (r0 + r1) * (t[i] - t[i - 1]);
        cum[i] = d;
    }
    (d, cum)
}

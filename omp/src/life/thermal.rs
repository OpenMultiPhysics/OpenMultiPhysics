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

impl Bayerer {
    /// Cycles to failure at swing `dt` [K] and minimum junction temperature `tjmin` [K].
    pub fn cycles(&self, dt: f64, tjmin: f64) -> f64 {
        9.34e14 * dt.powf(-4.416) * (1285.0 / tjmin).exp() * self.t_on.powf(-0.463) * self.i_foot.powf(-0.716) * (self.v_class / 100.0).powf(-0.761) * self.d_um.powf(-0.5)
    }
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

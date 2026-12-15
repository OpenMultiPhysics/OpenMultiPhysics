//! Stress-life (S-N) fatigue: Basquin law, mean-stress corrections (Goodman, Gerber, Soderberg,
//! Morrow, Walker), endurance limit with Marin factors, and Palmgren-Miner damage accumulation.
//!
//! # Equations (stress in Pa, N in cycles to failure)
//! * Basquin: $\sigma_a = \sigma_f' (2N)^b$ with $b < 0$, i.e. $N = \tfrac12 (\sigma_a/\sigma_f')^{1/b}$
//!   (one reversal fails at $\sigma_a = \sigma_f'$). Inversion: [`SnCurve::amplitude_at`].
//!   Equivalent range form $N S^k = K$ with $k = -1/b$, $K = \tfrac12 (2\sigma_f')^k$ ($S = 2\sigma_a$).
//! * Fully reversed amplitude $\sigma_{ar}$ equivalent to $(\sigma_a, \sigma_m)$ (tension positive):
//!   Goodman $\sigma_a / (1 - \sigma_m/S_u)$, Gerber $\sigma_a / (1 - (\sigma_m/S_u)^2)$, Soderberg
//!   $\sigma_a / (1 - \sigma_m/S_y)$, Morrow $\sigma_a / (1 - \sigma_m/\sigma_f')$, Walker
//!   $\sigma_{max}^{1-\gamma} \sigma_a^{\gamma}$ ($\sigma_{max} = \sigma_a + \sigma_m$). A compressive mean
//!   stress gives no credit (conservative: $\sigma_{ar} = \sigma_a$) except in the Walker form.
//!   When the mean reaches $S_u$ (or $S_y$, $\sigma_f'$) the cycle fails at once ($N = 1/2$).
//! * Marin factors (Shigley): the component curve is the specimen curve derated by
//!   $k = k_a k_b k_c k_d k_e k_f$, i.e. the amplitude entering the curve is $\sigma_{ar}/k$.
//! * Below the endurance limit $S_e$: ignored (infinite life), continued with the Haibach slope
//!   $2k-1$, or continued unchanged (elementary Miner).
//! * Palmgren-Miner: $D = \sum n_i / N_i$, failure at $D = 1$.

use crate::life::rainflow::Cycle;
use crate::materials::{MaterialDef, MaterialState};

/// Mean-stress correction rule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MeanStress {
    None,
    Goodman,
    Gerber,
    Soderberg,
    Morrow,
    /// Walker exponent gamma (0.5 ... 1; 1 = no mean-stress sensitivity)
    Walker(f64),
}

/// What happens to cycles below the endurance limit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BelowLimit {
    /// no damage (infinite life)
    Ignore,
    /// Haibach modification: slope 2k - 1 below the knee
    Haibach,
    /// Basquin line continued (no endurance limit)
    Elementary,
}

/// Stress-life curve of a component.
#[derive(Clone, Debug)]
pub struct SnCurve {
    /// fatigue strength coefficient sigma_f' [Pa]
    pub sf: f64,
    /// fatigue strength exponent b (negative)
    pub b: f64,
    /// ultimate tensile strength [Pa] (Goodman, Gerber); 0 = unknown
    pub su: f64,
    /// yield strength [Pa] (Soderberg); 0 = unknown
    pub sy: f64,
    /// endurance limit of the specimen, fully reversed amplitude [Pa]; 0 = none
    pub se: f64,
    pub below: BelowLimit,
    pub mean: MeanStress,
    /// product of the Marin factors (1 = specimen)
    pub k_marin: f64,
}

impl SnCurve {
    /// Basquin curve without endurance limit and mean-stress correction.
    pub fn basquin(sf: f64, b: f64) -> SnCurve {
        SnCurve { sf, b, su: 0.0, sy: 0.0, se: 0.0, below: BelowLimit::Ignore, mean: MeanStress::None, k_marin: 1.0 }
    }

    /// Basquin line through the amplitudes `s1` at `n1` and `s2` at `n2` cycles
    /// (sigma_a = a N^b, sigma_f' = a / 2^b).
    pub fn from_two_points(s1: f64, n1: f64, s2: f64, n2: f64) -> Result<SnCurve, String> {
        if !(s1 > 0.0 && s2 > 0.0 && n1 > 0.0 && n2 > 0.0) || n1 == n2 || s1 == s2 {
            return Err("S-N points need positive stresses and cycle counts with two different values".into());
        }
        let b = (s2 / s1).ln() / (n2 / n1).ln();
        let a = s1 / n1.powf(b);
        Ok(SnCurve::basquin(a / 2f64.powf(b), b))
    }

    /// Shigley's construction: f S_u at 10^3 cycles and the endurance limit S_e at `n_e` cycles.
    pub fn shigley(su: f64, se: f64, f: f64, n_e: f64) -> Result<SnCurve, String> {
        let mut c = SnCurve::from_two_points(f * su, 1.0e3, se, n_e)?;
        c.su = su;
        Ok(c)
    }

    /// Exponent k = -1/b of N S^k = K.
    pub fn k_exp(&self) -> f64 {
        -1.0 / self.b
    }

    /// Constant K = 1/2 (2 k_marin sigma_f')^k of the range form N S^k = K (derating included).
    pub fn k_const(&self) -> f64 {
        0.5 * (2.0 * self.sf * self.k_marin).powf(self.k_exp())
    }

    /// Fully reversed amplitude [Pa] of the curve that fails after `n` cycles: sigma_f' (2N)^b.
    pub fn amplitude_at(&self, n: f64) -> f64 {
        self.sf * (2.0 * n).powf(self.b)
    }

    /// Pure Basquin life [cycles] of a fully reversed amplitude of the specimen curve (at least 1/2).
    fn basquin_n(&self, s: f64) -> f64 {
        (0.5 * (s / self.sf).powf(1.0 / self.b)).max(0.5)
    }

    /// Fully reversed amplitude equivalent to amplitude `sa` with mean `sm`, with the Marin derating:
    /// the value to enter the specimen curve. Infinite when the mean reaches its limit.
    pub fn equivalent_amplitude(&self, sa: f64, sm: f64) -> f64 {
        let sa = sa.abs();
        let lim = |s: f64| if s > 0.0 { s } else { f64::INFINITY };
        let corr = match self.mean {
            MeanStress::None => sa,
            MeanStress::Goodman | MeanStress::Soderberg | MeanStress::Morrow => {
                let s = match self.mean {
                    MeanStress::Goodman => lim(self.su),
                    MeanStress::Soderberg => lim(self.sy),
                    _ => lim(self.sf),
                };
                if sm <= 0.0 {
                    sa
                } else if sm >= s {
                    f64::INFINITY
                } else {
                    sa / (1.0 - sm / s)
                }
            }
            MeanStress::Gerber => {
                let s = lim(self.su);
                if sm <= 0.0 {
                    sa
                } else if sm >= s {
                    f64::INFINITY
                } else {
                    sa / (1.0 - (sm / s) * (sm / s))
                }
            }
            MeanStress::Walker(g) => {
                let smax = sa + sm;
                if smax <= 0.0 {
                    0.0
                } else {
                    smax.powf(1.0 - g) * sa.powf(g)
                }
            }
        };
        corr / self.k_marin
    }

    /// Cycles to failure of a fully reversed equivalent amplitude `s` of the specimen curve
    /// (infinite below an ignored endurance limit; never below 1/2).
    pub fn cycles_to_failure(&self, s: f64) -> f64 {
        if s.is_nan() || s <= 0.0 {
            return f64::INFINITY;
        }
        if !s.is_finite() {
            return 0.5;
        }
        if self.se > 0.0 && s < self.se {
            return match self.below {
                BelowLimit::Ignore => f64::INFINITY,
                BelowLimit::Elementary => self.basquin_n(s),
                BelowLimit::Haibach => {
                    let k = self.k_exp();
                    self.basquin_n(self.se) * (s / self.se).powf(-(2.0 * k - 1.0))
                }
            };
        }
        self.basquin_n(s)
    }

    /// Cycles to failure of a load cycle of amplitude `sa` and mean `sm`.
    pub fn life(&self, sa: f64, sm: f64) -> f64 {
        self.cycles_to_failure(self.equivalent_amplitude(sa, sm))
    }

    /// Damage `count / N` of one counted cycle.
    pub fn damage_of(&self, c: &Cycle) -> f64 {
        let n = self.life(c.amplitude(), c.mean);
        if n.is_infinite() {
            0.0
        } else {
            c.count / n
        }
    }

    /// Palmgren-Miner damage sum of counted cycles.
    pub fn miner(&self, cycles: &[Cycle]) -> f64 {
        cycles.iter().map(|c| self.damage_of(c)).sum()
    }

    /// Material curve from an E1 [`MaterialDef`]: yield stress at 20 deg C, ultimate strength from a
    /// small table of the built-in alloys (otherwise estimated as S_y / 0.7). Ferrous alloys and
    /// titanium: S_e = 0.5 S_u (at most 700 MPa) at 10^6 cycles; non-ferrous (aluminium, copper,
    /// brass): no knee, fatigue strength 0.4 S_u at 5e8 cycles. f S_u at 10^3 cycles (Shigley).
    /// Returns the curve and a note on what was taken from the table or estimated.
    pub fn from_material(m: &MaterialDef) -> Result<(SnCurve, String), String> {
        let state = MaterialState::at_temp_k(293.15);
        let sy = m.yield_stress.as_ref().map(|p| p.eval(&state, &[])).filter(|v| v.is_finite() && *v > 0.0);
        let (su_tab, ferrous): (Option<f64>, bool) = match m.id.as_str() {
            "steel_s355" => (Some(510e6), true),
            "steel_aisi304" => (Some(515e6), true),
            "ti_6al_4v" => (Some(950e6), true),
            // 718-type Ni-Cr superalloy preset id; rounded class-typical ultimate strength (aged condition)
            "inconel_718" => (Some(1240e6), true),
            "al_6061_t6" => (Some(310e6), false),
            "cu_c11000" => (Some(220e6), false),
            "brass_c360" => (Some(385e6), false),
            _ => (None, true),
        };
        let (su, note) = match (su_tab, sy) {
            (Some(su), _) => (su, format!("{}: S_u = {:.0} MPa from the alloy table", m.id, su / 1e6)),
            (None, Some(sy)) => (sy / 0.7, format!("{}: S_u estimated as S_y / 0.7 = {:.0} MPa", m.id, sy / 0.7 / 1e6)),
            (None, None) => return Err(format!("material '{}' has neither a yield stress nor a tabulated ultimate strength", m.id)),
        };
        let su_mpa = su / 1e6;
        let f = (0.9 - (su_mpa - 483.0).max(0.0) * 0.00014).max(0.77);
        let mut c = if ferrous {
            let se = 0.5 * su.min(1400e6);
            let mut c = SnCurve::shigley(su, se, f, 1.0e6)?;
            c.se = se;
            c
        } else {
            SnCurve::shigley(su, 0.4 * su, f, 5.0e8)?
        };
        c.sy = sy.unwrap_or(0.0);
        Ok((c, note))
    }
}

/// Surface finish of the Marin surface factor k_a = a S_u^b (S_u in MPa).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Surface {
    Ground,
    Machined,
    HotRolled,
    AsForged,
}

/// Marin surface factor (Shigley Table 6-2).
pub fn marin_surface(su: f64, s: Surface) -> f64 {
    let (a, b) = match s {
        Surface::Ground => (1.58, -0.085),
        Surface::Machined => (4.51, -0.265),
        Surface::HotRolled => (57.7, -0.718),
        Surface::AsForged => (272.0, -0.995),
    };
    (a * (su / 1e6).powf(b)).min(1.0)
}

/// Marin size factor of a rotating round section of diameter `d_mm` (Shigley 6-20).
pub fn marin_size(d_mm: f64) -> f64 {
    if d_mm < 2.79 {
        1.0
    } else if d_mm <= 51.0 {
        1.24 * d_mm.powf(-0.107)
    } else if d_mm <= 254.0 {
        1.51 * d_mm.powf(-0.157)
    } else {
        0.6
    }
}

/// Marin load factor: bending 1, axial 0.85, torsion 0.59.
pub fn marin_load(kind: &str) -> f64 {
    match kind {
        "axial" => 0.85,
        "torsion" => 0.59,
        _ => 1.0,
    }
}

/// Marin reliability factor k_e = 1 - 0.08 z_a for a reliability in percent (z_a: standard normal
/// deviate of the reliability, Abramowitz-Stegun 26.2.23); 90 % gives 0.897, 99 % gives 0.814.
pub fn marin_reliability(pct: f64) -> f64 {
    let p = (1.0 - pct / 100.0).clamp(1e-9, 0.5);
    let t = (-2.0 * p.ln()).sqrt();
    let z = t - (2.515517 + 0.802853 * t + 0.010328 * t * t) / (1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t);
    1.0 - 0.08 * z
}

// ------------------------------------------------------------------ strain-life (LCF)

/// Mean-stress rule for strain-life (low-cycle) fatigue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LcfMeanCorr {
    /// No mean-stress correction (Coffin–Manson–Basquin).
    None,
    /// Morrow (1965): elastic term scaled by $(\sigma_f' - \sigma_m) / E$.
    Morrow,
    /// Smith–Watson–Topper (1970): $\sigma_{\max} \varepsilon_a = \frac{(\sigma_f')^2}{E}(2N_f)^{2b} + \sigma_f'\varepsilon_f'(2N_f)^{b+c}$.
    Swt,
}

/// Strain-life (Coffin–Manson–Basquin) low-cycle fatigue model with cyclic Ramberg–Osgood
/// plasticity and optional Neuber notch conversion from nominal elastic stress.
///
/// # Governing Equations (stress in Pa, strain dimensionless, life in cycles)
/// * Cyclic Ramberg–Osgood curve:
///   $$\varepsilon_a = \frac{\sigma_a}{E} + \left(\frac{\sigma_a}{K'}\right)^{1/n'}$$
/// * Neuber notch rule (Neuber 1961) converting nominal stress amplitude $S_a$ with elastic stress
///   concentration factor $K_t \ge 1$ to local notch $(\sigma_a, \varepsilon_a)$:
///   $$\sigma_a\,\varepsilon_a = \frac{(K_t\,S_a)^2}{E}$$
/// * Coffin–Manson–Basquin strain–life relation (Basquin 1910; Manson 1953; Coffin 1954):
///   $$\varepsilon_a = \frac{\sigma_f'}{E}(2N_f)^b + \varepsilon_f'(2N_f)^c$$
/// * Morrow (1965) mean-stress correction replaces $\sigma_f'$ in the elastic term by
///   $\sigma_f' - \sigma_m$.
/// * Smith–Watson–Topper (1970) damage parameter:
///   $$\sigma_{\max}\,\varepsilon_a = \frac{(\sigma_f')^2}{E}(2N_f)^{2b} + \sigma_f'\,\varepsilon_f'(2N_f)^{b+c}$$
///   where $\sigma_{\max} = \sigma_a + \sigma_m$ (zero damage when $\sigma_{\max} \le 0$).
#[derive(Clone, Copy, Debug)]
pub struct StrainLife {
    /// Young's modulus $E$ [Pa]
    pub e_mod: f64,
    /// Fatigue strength coefficient $\sigma_f'$ [Pa]
    pub sf: f64,
    /// Fatigue strength exponent $b$ (< 0)
    pub b: f64,
    /// Fatigue ductility coefficient $\varepsilon_f'$ [-]
    pub ef: f64,
    /// Fatigue ductility exponent $c$ (< 0, typically -0.5 to -0.7)
    pub c: f64,
    /// Cyclic strength coefficient $K'$ [Pa]
    pub k_prime: f64,
    /// Cyclic strain-hardening exponent $n'$ (typically 0.1–0.2)
    pub n_prime: f64,
    /// Elastic stress concentration factor $K_t \ge 1$ for Neuber notch correction
    pub kt: f64,
    /// Mean-stress rule (None, Morrow, or SWT)
    pub mean: LcfMeanCorr,
}

impl Default for StrainLife {
    /// Representative structural steel cyclic properties (SAE 1045 / S355 class).
    fn default() -> Self {
        Self {
            e_mod: 205e9,
            sf: 950e6,
            b: -0.09,
            ef: 0.45,
            c: -0.58,
            k_prime: 1200e6,
            n_prime: 0.15,
            kt: 1.0,
            mean: LcfMeanCorr::Morrow,
        }
    }
}

impl StrainLife {
    /// Total strain amplitude $\varepsilon_a$ at local stress amplitude $\sigma_a$ via cyclic
    /// Ramberg–Osgood.
    pub fn ramberg_osgood_strain(&self, sigma_a: f64) -> f64 {
        let s = sigma_a.abs();
        if !(s > 0.0) || !(self.e_mod > 0.0) {
            return 0.0;
        }
        let eps_el = s / self.e_mod;
        let eps_pl = if self.k_prime > 0.0 && self.n_prime > 0.0 {
            (s / self.k_prime).powf(1.0 / self.n_prime)
        } else {
            0.0
        };
        eps_el + eps_pl
    }

    /// Solve Neuber's rule $\sigma_a\,\varepsilon_a(\sigma_a) = (K_t S_a)^2 / E$ for local notch
    /// stress and strain amplitudes $(\sigma_a, \varepsilon_a)$ given nominal stress amplitude `s_nom`.
    pub fn neuber_local(&self, s_nom: f64) -> (f64, f64) {
        let s_eff = (s_nom.abs() * self.kt.max(1.0)).max(0.0);
        if !(s_eff > 0.0) || !(self.e_mod > 0.0) {
            return (0.0, 0.0);
        }
        if !(self.k_prime > 0.0) || !(self.n_prime > 0.0) {
            return (s_eff, s_eff / self.e_mod);
        }
        let target = s_eff * s_eff / self.e_mod;
        // Local stress is strictly bounded by (0, s_eff] because plasticity lowers stress below elastic K_t*S_a.
        let (mut lo, mut hi) = (0.0_f64, s_eff);
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            let prod = mid * self.ramberg_osgood_strain(mid);
            if prod < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let sig = 0.5 * (lo + hi);
        (sig, self.ramberg_osgood_strain(sig))
    }

    /// Cycles to failure $N_f$ from local strain amplitude `eps_a`, local stress amplitude `sig_a`,
    /// and local mean stress `sig_m` [Pa].
    pub fn life_from_local(&self, eps_a: f64, sig_a: f64, sig_m: f64) -> f64 {
        if !(eps_a > 0.0) || !(self.e_mod > 0.0) || !(self.sf > 0.0) || !(self.b < 0.0) || !(self.c < 0.0) {
            return f64::INFINITY;
        }
        let rhs = |log_2n: f64| -> f64 {
            match self.mean {
                LcfMeanCorr::None => {
                    (self.sf / self.e_mod) * (self.b * log_2n).exp() + self.ef * (self.c * log_2n).exp()
                }
                LcfMeanCorr::Morrow => {
                    let sf_eff = (self.sf - sig_m).max(1e-6 * self.sf);
                    (sf_eff / self.e_mod) * (self.b * log_2n).exp() + self.ef * (self.c * log_2n).exp()
                }
                LcfMeanCorr::Swt => {
                    (self.sf * self.sf / self.e_mod) * (2.0 * self.b * log_2n).exp()
                        + self.sf * self.ef * ((self.b + self.c) * log_2n).exp()
                }
            }
        };
        let lhs = match self.mean {
            LcfMeanCorr::Swt => {
                let smax = sig_a + sig_m;
                if !(smax > 0.0) {
                    return f64::INFINITY;
                }
                smax * eps_a
            }
            _ => eps_a,
        };
        // rhs(log_2n) is strictly decreasing in log_2n = ln(2*Nf).
        let (mut lo, mut hi) = (0.0_f64, 45.0_f64); // 2*Nf in [1, 3.5e19]
        if rhs(lo) <= lhs {
            return 0.5;
        }
        if rhs(hi) >= lhs {
            return f64::INFINITY;
        }
        for _ in 0..90 {
            let mid = 0.5 * (lo + hi);
            if rhs(mid) > lhs {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (0.5 * (lo + hi)).exp()
    }

    /// Cycles to failure $N_f$ from nominal stress amplitude `sa_nom` and nominal mean stress `sm_nom` [Pa].
    pub fn life(&self, sa_nom: f64, sm_nom: f64) -> f64 {
        let (sig_a, eps_a) = self.neuber_local(sa_nom);
        // Local mean stress via Neuber on peak stress minus local amplitude (relaxed by notch plasticity).
        let sm_local = if sm_nom == 0.0 {
            0.0
        } else {
            let (sig_max, _) = self.neuber_local(sa_nom.abs() + sm_nom.abs());
            sm_nom.signum() * (sig_max - sig_a).max(0.0)
        };
        self.life_from_local(eps_a, sig_a, sm_local)
    }

    /// Palmgren–Miner damage `count / N_f` of one rainflow stress cycle.
    pub fn damage_of(&self, c: &Cycle) -> f64 {
        let n = self.life(c.amplitude(), c.mean);
        if n.is_finite() && n > 0.0 { c.count / n } else { 0.0 }
    }

    /// Total Palmgren–Miner LCF damage across rainflow stress cycles.
    pub fn miner(&self, cycles: &[Cycle]) -> f64 {
        cycles.iter().map(|c| self.damage_of(c)).sum()
    }
}

//! Doyle–Fuller–Newman 1D Pseudo-2D (P2D) and Single-Particle Model with Electrolyte (SPMe)
//! lithium-ion battery electrochemical-thermal solvers.
//!
//! References:
//! * Doyle, Fuller & Newman (1993), *J. Electrochem. Soc.* 140(6), 1526–1533 (porous electrode
//!   + concentrated solution theory + spherical solid diffusion).
//! * Marquis, Sulzer, Timms, Please & Chapman (2019), *J. Electrochem. Soc.* 166(15), A3693–A3706
//!   (SPMe asymptotic reduction with electrolyte overpotentials).

use super::{FARADAY, R_GAS};
use crate::pde::direct::DirectSolver;
use std::f64::consts::PI;

/// Cathode/anode chemistry presets for open-circuit potential $U(\theta)$ and entropic coefficient.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LiIonChemistry {
    /// Graphite anode + NMC811/NMC622-class cathode (~3.7 V nominal).
    GraphiteNmc,
    /// Graphite anode + LFP flat-plateau cathode (~3.25 V nominal).
    GraphiteLfp,
}

/// Concentration- and temperature-dependent liquid electrolyte transport law
/// for salt diffusivity $D_e(c_e, T)$ [m²/s] and ionic conductivity $\kappa_e(c_e, T)$ [S/m].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ElectrolyteTransportLaw {
    /// Constant reference `d_e0` and `kappa_e0` (scaled by `arrhenius_elec(T)` when `thermal_arrhenius` is true).
    #[default]
    Constant,
    /// Capiglia et al. (1999), *J. Power Sources* 81–82:859–863 (Marquis et al. 2019,
    /// *J. Electrochem. Soc.* 166(15):A3693–A3706, Dualfoil 1998 parameter set).
    ///
    /// With $c_m = \max(c_e / 1000,\, 0.01)$ [mol/L]:
    /// - $D_e(c_e) = 5.34 \times 10^{-10} \exp(-0.65\,c_m)$ [m²/s]
    /// - $\kappa_e(c_e) = \max(0.0911 + 1.9101\,c_m - 1.052\,c_m^2 + 0.1554\,c_m^3,\, 10^{-4})$ [S/m]
    /// Scaled by `arrhenius_elec(T)` when `thermal_arrhenius` is true.
    Capiglia1999,
    /// Valøen & Reimers (2005), *J. Electrochem. Soc.* 152(5):A882–A891.
    ///
    /// With $c_m = \max(c_e / 1000,\, 0.01)$ [mol/L] and temperature $T$ [K]:
    /// - $\kappa_e(c_e, T) = 0.1\,c_m \left[-10.5 + 0.0740\,T - 6.96\times 10^{-5}\,T^2 + c_m(0.668 - 0.0178\,T + 2.8\times 10^{-5}\,T^2) + c_m^2(0.494 - 8.86\times 10^{-4}\,T)\right]^2$ [S/m]
    /// - $D_e(c_e, T) = 10^{-4} \cdot 10^{-4.43 - 54 / (T - 229 - 5 c_m) - 0.22 c_m}$ [m²/s]
    /// Temperature dependence is intrinsic to the correlation (no extra Arrhenius multiplier).
    ValoenReimers2005,
}

/// Complete physical parameters of a P2D / SPMe lithium-ion cell.
#[derive(Clone, Debug)]
pub struct LiIonCellParams {
    pub chemistry: LiIonChemistry,
    /// Layer thicknesses [m]: negative electrode, separator, positive electrode.
    pub l_n: f64,
    pub l_s: f64,
    pub l_p: f64,
    /// Discretization: cells in negative, separator, positive, and radial particle shells.
    pub n_n: usize,
    pub n_s: usize,
    pub n_p: usize,
    pub n_r: usize,
    /// Electrolyte volume fractions $\varepsilon_e$ [-].
    pub eps_e_n: f64,
    pub eps_e_s: f64,
    pub eps_e_p: f64,
    /// Active solid volume fractions $\varepsilon_s$ [-].
    pub eps_s_n: f64,
    pub eps_s_p: f64,
    /// Bruggeman tortuosity exponent $p$ [-].
    pub bruggeman: f64,
    /// Active particle radii $R_s$ [m].
    pub r_s_n: f64,
    pub r_s_p: f64,
    /// Solid diffusivities $D_s$ [m²/s].
    pub d_s_n: f64,
    pub d_s_p: f64,
    /// Maximum interstitial Li concentrations $c_{s,\max}$ [mol/m³].
    pub cs_max_n: f64,
    pub cs_max_p: f64,
    /// Initial stoichiometries $\theta_0 = c_{s,0} / c_{s,\max}$ [-].
    pub theta_n0: f64,
    pub theta_p0: f64,
    /// Electronic conductivities $\sigma_s$ [S/m].
    pub sigma_s_n: f64,
    pub sigma_s_p: f64,
    /// Reaction rate constants $k$ [m^{2.5}/(mol^{0.5}·s)].
    pub k_n: f64,
    pub k_p: f64,
    /// SEI / film area-specific resistance [Ω·m²].
    pub r_film_n: f64,
    pub r_film_p: f64,
    /// Electrolyte reference diffusivity $D_e$ [m²/s], ionic conductivity $\kappa_e$ [S/m], transference number $t_+^0$, initial concentration $c_{e,0}$ [mol/m³].
    pub d_e0: f64,
    pub kappa_e0: f64,
    pub t_plus: f64,
    pub c_e0: f64,
    /// Active cell area $A_{\text{cell}}$ [m²] (for total current/capacity/heat scaling).
    pub area_m2: f64,
    /// Lumped thermal capacity per unit area $C''_{\text{th}}$ [J/(m²·K)] and cooling $h$ [W/(m²·K)].
    pub c_th_area_j_m2_k: f64,
    pub h_cool_w_m2_k: f64,
    pub t_ambient_k: f64,
    /// Enable Arrhenius temperature dependence of $D_s(T), D_e(T), \kappa_e(T), k(T)$ and entropic
    /// OCV shift $U(T) = U(T_{\text{ref}}) + (T - T_{\text{ref}}) dU/dT$ (enabled in live co-sim mode).
    pub thermal_arrhenius: bool,
    /// When `true`, cell temperature is driven by an external thermal network node rather than the
    /// internal lumped $C''_{\text{th}} dT/dt$ integrator.
    pub external_thermal: bool,
    /// Concentration/temperature-dependent electrolyte transport correlation (defaults to `Constant`).
    pub electrolyte_law: ElectrolyteTransportLaw,
}

impl Default for LiIonCellParams {
    fn default() -> Self {
        Self::nmc_graphite()
    }
}

impl LiIonCellParams {
    pub fn nmc_graphite() -> Self {
        Self {
            chemistry: LiIonChemistry::GraphiteNmc,
            l_n: 80.0e-6,
            l_s: 25.0e-6,
            l_p: 80.0e-6,
            n_n: 8,
            n_s: 4,
            n_p: 8,
            n_r: 8,
            eps_e_n: 0.30,
            eps_e_s: 0.45,
            eps_e_p: 0.30,
            eps_s_n: 0.55,
            eps_s_p: 0.50,
            bruggeman: 1.5,
            r_s_n: 10.0e-6,
            r_s_p: 10.0e-6,
            d_s_n: 3.9e-14,
            d_s_p: 1.0e-14,
            cs_max_n: 30_555.0,
            cs_max_p: 51_554.0,
            theta_n0: 0.85,
            theta_p0: 0.40,
            sigma_s_n: 100.0,
            sigma_s_p: 10.0,
            k_n: 2.0e-11,
            k_p: 2.0e-11,
            r_film_n: 0.0,
            r_film_p: 0.0,
            d_e0: 2.6e-10,
            kappa_e0: 1.1,
            t_plus: 0.363,
            c_e0: 1000.0,
            area_m2: 0.10,
            c_th_area_j_m2_k: 4000.0,
            h_cool_w_m2_k: 15.0,
            t_ambient_k: 298.15,
            thermal_arrhenius: false,
            external_thermal: false,
            electrolyte_law: ElectrolyteTransportLaw::Constant,
        }
    }

    pub fn lfp_graphite() -> Self {
        let mut p = Self::nmc_graphite();
        p.chemistry = LiIonChemistry::GraphiteLfp;
        p.cs_max_p = 22_806.0;
        p.theta_p0 = 0.05;
        p
    }

    /// Reference temperature $T_{\text{ref}} = 298.15\,\text{K}$ for Arrhenius transport scaling.
    pub const T_REF_K: f64 = 298.15;

    /// Arrhenius multiplier $\exp\left(\frac{E_a}{R}\left(\frac{1}{T_{\text{ref}}} - \frac{1}{T}\right)\right)$
    /// anchored at $T_{\text{ref}} = 298.15\,\text{K}$ (`1.0` when `thermal_arrhenius == false`).
    #[inline]
    pub fn arrhenius_scale(&self, ea_j_mol: f64, temp_k: f64) -> f64 {
        if !self.thermal_arrhenius {
            return 1.0;
        }
        let t = temp_k.clamp(220.0, 500.0);
        ((ea_j_mol / R_GAS) * (1.0 / Self::T_REF_K - 1.0 / t)).exp()
    }

    /// Electrolyte diffusivity & ionic conductivity Arrhenius scale ($E_{a,e} = 17.1\,\text{kJ/mol}$,
    /// Gu & Wang 2000).
    #[inline]
    pub fn arrhenius_elec(&self, temp_k: f64) -> f64 {
        self.arrhenius_scale(17_100.0, temp_k)
    }

    /// Liquid electrolyte salt diffusivity $D_e(c_e, T)$ [m²/s] before Bruggeman scaling.
    #[inline]
    pub fn electrolyte_diffusivity(&self, ce_mol_m3: f64, temp_k: f64) -> f64 {
        match self.electrolyte_law {
            ElectrolyteTransportLaw::Constant => self.d_e0 * self.arrhenius_elec(temp_k),
            ElectrolyteTransportLaw::Capiglia1999 => {
                let c_m = (ce_mol_m3 / 1000.0).max(0.01);
                5.34e-10 * (-0.65 * c_m).exp() * self.arrhenius_elec(temp_k)
            }
            ElectrolyteTransportLaw::ValoenReimers2005 => {
                let c_m = (ce_mol_m3 / 1000.0).max(0.01);
                let t = temp_k.clamp(220.0, 500.0);
                let denom = (t - 229.0 - 5.0 * c_m).max(15.0);
                let exp_10 = -4.43 - 54.0 / denom - 0.22 * c_m;
                (1.0e-4 * 10.0_f64.powf(exp_10)).max(1.0e-13)
            }
        }
    }

    /// Liquid electrolyte ionic conductivity $\kappa_e(c_e, T)$ [S/m] before Bruggeman scaling.
    #[inline]
    pub fn electrolyte_conductivity(&self, ce_mol_m3: f64, temp_k: f64) -> f64 {
        match self.electrolyte_law {
            ElectrolyteTransportLaw::Constant => self.kappa_e0 * self.arrhenius_elec(temp_k),
            ElectrolyteTransportLaw::Capiglia1999 => {
                let c_m = (ce_mol_m3 / 1000.0).max(0.01);
                let k = 0.0911 + 1.9101 * c_m - 1.052 * c_m * c_m + 0.1554 * c_m * c_m * c_m;
                k.max(1.0e-4) * self.arrhenius_elec(temp_k)
            }
            ElectrolyteTransportLaw::ValoenReimers2005 => {
                let c_m = (ce_mol_m3 / 1000.0).max(0.01);
                let t = temp_k.clamp(220.0, 500.0);
                let t2 = t * t;
                let s = -10.5 + 0.0740 * t - 6.96e-5 * t2
                    + c_m * (0.668 - 0.0178 * t + 2.8e-5 * t2)
                    + c_m * c_m * (0.494 - 8.86e-4 * t);
                (0.1 * c_m * s * s).max(1.0e-4)
            }
        }
    }

    /// Solid-phase Li diffusivity Arrhenius scale ($E_{a,s} = 30.0\,\text{kJ/mol}$).
    #[inline]
    pub fn arrhenius_solid(&self, temp_k: f64) -> f64 {
        self.arrhenius_scale(30_000.0, temp_k)
    }

    /// Butler–Volmer reaction rate constant Arrhenius scale ($E_{a,k} = 20.0\,\text{kJ/mol}$).
    #[inline]
    pub fn arrhenius_rxn(&self, temp_k: f64) -> f64 {
        self.arrhenius_scale(20_000.0, temp_k)
    }

    /// Temperature-adjusted anode OCP $U_n(\theta, T) = U_n(\theta) + (T - T_{\text{ref}}) dU_n/dT$
    /// (reduces identically to `ocp_anode(theta)` when `thermal_arrhenius == false`).
    #[inline]
    pub fn ocp_anode_at(&self, theta: f64, temp_k: f64) -> (f64, f64) {
        let (u, dudt) = self.ocp_anode(theta);
        if self.thermal_arrhenius { (u + (temp_k - Self::T_REF_K) * dudt, dudt) } else { (u, dudt) }
    }

    /// Temperature-adjusted cathode OCP $U_p(\theta, T) = U_p(\theta) + (T - T_{\text{ref}}) dU_p/dT$
    /// (reduces identically to `ocp_cathode(theta)` when `thermal_arrhenius == false`).
    #[inline]
    pub fn ocp_cathode_at(&self, theta: f64, temp_k: f64) -> (f64, f64) {
        let (u, dudt) = self.ocp_cathode(theta);
        if self.thermal_arrhenius { (u + (temp_k - Self::T_REF_K) * dudt, dudt) } else { (u, dudt) }
    }

    /// Theoretical anode stoichiometric lithium capacity per unit area [A·s/m² = C/m²].
    pub fn theoretical_anode_c_m2(&self) -> f64 {
        self.eps_s_n * self.l_n * self.cs_max_n * FARADAY
    }

    /// 1D axial cell-center coordinates $x$ [m] across anode `[0, L_n]`, separator `[L_n, L_n + L_s]`,
    /// and cathode `[L_n + L_s, L_n + L_s + L_p]`, matching `final_ce` and `final_phi_e`.
    pub fn x_centers_m(&self) -> Vec<f64> {
        let mut xs = Vec::with_capacity(self.n_n + self.n_s + self.n_p);
        let dx_n = self.l_n / self.n_n.max(1) as f64;
        for i in 0..self.n_n {
            xs.push((i as f64 + 0.5) * dx_n);
        }
        let dx_s = self.l_s / self.n_s.max(1) as f64;
        for i in 0..self.n_s {
            xs.push(self.l_n + (i as f64 + 0.5) * dx_s);
        }
        let dx_p = self.l_p / self.n_p.max(1) as f64;
        for i in 0..self.n_p {
            xs.push(self.l_n + self.l_s + (i as f64 + 0.5) * dx_p);
        }
        xs
    }

    /// Graphite open-circuit potential $U_n(\theta)$ [V] and entropic slope $dU_n/dT$ [V/K].
    pub fn ocp_anode(&self, theta: f64) -> (f64, f64) {
        let x = theta.clamp(1.0e-4, 0.9999);
        let u = 0.7222 + 0.1387 * x + 0.029 * x.sqrt() - 0.0172 / x
            + 0.0019 / x.powf(1.5)
            + 0.2808 * (0.90 - 15.0 * x).exp()
            - 0.7984 * (0.4465 * x - 0.4108).exp();
        let dudt = -0.10e-3 * (1.0 - 0.5 * x);
        (u, dudt)
    }

    /// Cathode open-circuit potential $U_p(\theta)$ [V] and entropic slope $dU_p/dT$ [V/K].
    pub fn ocp_cathode(&self, theta: f64) -> (f64, f64) {
        let x = theta.clamp(0.01, 0.9999);
        match self.chemistry {
            LiIonChemistry::GraphiteNmc => {
                let u = 4.3452 - 1.6518 * x + 1.6225 * x.powi(2) - 2.0843 * x.powi(3) + 3.5146 * x.powi(4)
                    - 2.2166 * x.powi(5)
                    - 0.5623e-4 * (109.451 * x - 100.006).exp();
                let dudt = -0.15e-3 * (0.5 - x);
                (u, dudt)
            }
            LiIonChemistry::GraphiteLfp => {
                let u = 3.4323
                    - 0.8428 * (-80.2493 * (1.0 - x).powf(1.3198)).exp()
                    - 3.2474e-6 * (20.2645 * (1.0 - x).powf(3.8003)).exp()
                    + 3.2482e-6 * (20.2646 * (1.0 - x).powf(3.7995)).exp();
                (u.clamp(2.2, 4.2), -0.05e-3)
            }
        }
    }
}

/// Output of one time step of a P2D or SPMe battery simulation.
#[derive(Clone, Debug)]
pub struct P2dStepOutput {
    pub time_s: f64,
    pub voltage_v: f64,
    pub current_a_m2: f64,
    pub temp_k: f64,
    /// Total reversible + irreversible heat flux [W/m²].
    pub heat_total_w_m2: f64,
    pub heat_irrev_w_m2: f64,
    pub heat_rev_w_m2: f64,
    /// Mean anode and cathode stoichiometries [-].
    pub theta_n_mean: f64,
    pub theta_p_mean: f64,
    /// Electrolyte lithium inventory $\int \varepsilon_e c_e\,\mathrm{d}x$ [mol/m²].
    pub electrolyte_li_mol_m2: f64,
    /// Total solid lithium inventory in anode + cathode [mol/m²].
    pub solid_li_mol_m2: f64,
}

/// Complete discharge/cycle history.
#[derive(Clone, Debug)]
pub struct P2dResult {
    pub steps: Vec<P2dStepOutput>,
    pub final_ce: Vec<f64>,
    pub final_phi_e: Vec<f64>,
}

impl P2dResult {
    /// Cumulative charge transferred $Q(t_k) = \frac{1}{3600} \sum_{j \le k} (i_j A) \Delta t_j$ [Ah].
    pub fn cumulative_charge_ah(&self, area_m2: f64) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.steps.len());
        let mut q = 0.0;
        let mut t_prev = 0.0;
        for s in &self.steps {
            let dt = (s.time_s - t_prev).max(0.0);
            t_prev = s.time_s;
            q += s.current_a_m2 * area_m2 * dt / 3600.0;
            out.push(q);
        }
        out
    }

    /// Cumulative electrical energy delivered $E(t_k) = \frac{1}{3600} \sum_{j \le k} V_j (i_j A) \Delta t_j$ [Wh].
    pub fn cumulative_energy_wh(&self, area_m2: f64) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.steps.len());
        let mut e = 0.0;
        let mut t_prev = 0.0;
        for s in &self.steps {
            let dt = (s.time_s - t_prev).max(0.0);
            t_prev = s.time_s;
            e += s.voltage_v * s.current_a_m2 * area_m2 * dt / 3600.0;
            out.push(e);
        }
        out
    }

    /// Total charge transferred over the run [Ah].
    pub fn total_charge_ah(&self, area_m2: f64) -> f64 {
        self.cumulative_charge_ah(area_m2).last().copied().unwrap_or(0.0)
    }

    /// Total electrical energy delivered over the run [Wh].
    pub fn total_energy_wh(&self, area_m2: f64) -> f64 {
        self.cumulative_energy_wh(area_m2).last().copied().unwrap_or(0.0)
    }
}

struct RadialOperator {
    inv_m: Vec<f64>,
    vol: Vec<f64>,
    vol_tot: f64,
    surf_area: f64,
    gain_surf: f64,
    nr: usize,
}

impl RadialOperator {
    fn new(r_p: f64, d_s: f64, nr: usize, dt: f64) -> Self {
        let dr = r_p / nr as f64;
        let mut r_f = Vec::with_capacity(nr + 1);
        for j in 0..=nr {
            r_f.push(r_p * j as f64 / nr as f64);
        }
        let vol: Vec<f64> = (0..nr).map(|j| (4.0 / 3.0) * PI * (r_f[j + 1].powi(3) - r_f[j].powi(3))).collect();
        let vol_tot: f64 = vol.iter().sum();
        let mut m = vec![0.0; nr * nr];
        for j in 0..nr {
            m[j * nr + j] = vol[j] / dt;
            if j > 0 {
                let g = 4.0 * PI * r_f[j].powi(2) * d_s / dr;
                m[j * nr + j] += g;
                m[j * nr + (j - 1)] -= g;
            }
            if j + 1 < nr {
                let g = 4.0 * PI * r_f[j + 1].powi(2) * d_s / dr;
                m[j * nr + j] += g;
                m[j * nr + (j + 1)] -= g;
            }
        }
        let inv_m = invert_dense(&m, nr);
        let surf_area = 4.0 * PI * r_p * r_p;
        let gain_surf = inv_m[(nr - 1) * nr + (nr - 1)] * surf_area;
        Self { inv_m, vol, vol_tot, surf_area, gain_surf, nr }
    }

    fn cs_free_surf(&self, cs_old: &[f64], dt: f64) -> f64 {
        let mut acc = 0.0;
        let last = (self.nr - 1) * self.nr;
        for k in 0..self.nr {
            acc += self.inv_m[last + k] * (self.vol[k] / dt * cs_old[k]);
        }
        acc
    }

    fn advance(&self, cs_old: &[f64], jn: f64, dt: f64) -> Vec<f64> {
        let mut rhs: Vec<f64> = (0..self.nr).map(|k| self.vol[k] / dt * cs_old[k]).collect();
        rhs[self.nr - 1] -= self.surf_area * jn;
        let mut out = vec![0.0; self.nr];
        for r in 0..self.nr {
            let mut s = 0.0;
            for c in 0..self.nr {
                s += self.inv_m[r * self.nr + c] * rhs[c];
            }
            out[r] = s.max(0.0);
        }
        out
    }

    fn mean(&self, cs: &[f64]) -> f64 {
        let num: f64 = (0..self.nr).map(|k| cs[k] * self.vol[k]).sum();
        num / self.vol_tot
    }
}

fn invert_dense(a: &[f64], n: usize) -> Vec<f64> {
    let mut aug = vec![0.0; n * 2 * n];
    for r in 0..n {
        for c in 0..n {
            aug[r * (2 * n) + c] = a[r * n + c];
        }
        aug[r * (2 * n) + n + r] = 1.0;
    }
    for col in 0..n {
        let mut piv = col;
        let mut max_v = aug[col * 2 * n + col].abs();
        for r in (col + 1)..n {
            let v = aug[r * 2 * n + col].abs();
            if v > max_v {
                max_v = v;
                piv = r;
            }
        }
        if piv != col {
            for k in 0..(2 * n) {
                aug.swap(col * 2 * n + k, piv * 2 * n + k);
            }
        }
        let d = aug[col * 2 * n + col];
        for k in 0..(2 * n) {
            aug[col * 2 * n + k] /= d;
        }
        for r in 0..n {
            if r != col {
                let f = aug[r * 2 * n + col];
                for k in 0..(2 * n) {
                    aug[r * 2 * n + k] -= f * aug[col * 2 * n + k];
                }
            }
        }
    }
    let mut inv = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            inv[r * n + c] = aug[r * 2 * n + n + c];
        }
    }
    inv
}

/// Smooth C¹ extension of `sinh(arg)` with linear continuation beyond `|arg| = 28.0`.
/// Keeps `d(sinh)/d(arg) = cosh(28) > 0` at extreme overpotentials so the Butler–Volmer
/// reaction sensitivity `∂j_n/∂φ_s` stays strictly positive and never creates a singular
/// pure-Neumann cathode potential block.
fn smooth_sinh(arg: f64) -> f64 {
    const LIM: f64 = 28.0;
    if arg > LIM {
        LIM.sinh() + LIM.cosh() * (arg - LIM)
    } else if arg < -LIM {
        -LIM.sinh() + LIM.cosh() * (arg + LIM)
    } else {
        arg.sinh()
    }
}

/// Wrapper around cached sparse LU factorization so `P2dBatterySolver` remains `Clone + Debug`
/// (clones start with an empty cache and lazily rebuild on first solve).
struct CachedDirectSolver(Option<DirectSolver>);

impl Clone for CachedDirectSolver {
    fn clone(&self) -> Self {
        Self(None)
    }
}

impl std::fmt::Debug for CachedDirectSolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CachedDirectSolver")
    }
}

/// Precomputed per-step FVM grid geometry and Bruggeman effective transport properties.
struct P2dStepCoeffs {
    dx: Vec<f64>,
    eps_e: Vec<f64>,
    eps_s: Vec<f64>,
    a_s: Vec<f64>,
    brugg_e: Vec<f64>,
    de_eff: Vec<f64>,
    ke_eff: Vec<f64>,
    sig_n_eff: f64,
    sig_p_eff: f64,
    kd_coeff: f64,
    temp_k: f64,
}

/// Full 1D Newman Pseudo-2D (P2D) Li-ion battery electrochemical-thermal solver.
#[derive(Clone, Debug)]
pub struct P2dBatterySolver {
    pub p: LiIonCellParams,
    pub ce: Vec<f64>,
    pub phi_e: Vec<f64>,
    pub phi_s_n: Vec<f64>,
    pub phi_s_p: Vec<f64>,
    pub cs_n: Vec<Vec<f64>>,
    pub cs_p: Vec<Vec<f64>>,
    pub temp_k: f64,
    pub time_s: f64,
    lu_cache: CachedDirectSolver,
}

impl P2dBatterySolver {
    pub fn new(p: LiIonCellParams) -> Self {
        let nx = p.n_n + p.n_s + p.n_p;
        let ce = vec![p.c_e0; nx];
        let phi_e = vec![0.0; nx];
        let (u_n0, _) = p.ocp_anode(p.theta_n0);
        let (u_p0, _) = p.ocp_cathode(p.theta_p0);
        let phi_s_n = vec![0.0; p.n_n];
        let phi_s_p = vec![u_p0 - u_n0; p.n_p];
        let cs_n = vec![vec![p.theta_n0 * p.cs_max_n; p.n_r]; p.n_n];
        let cs_p = vec![vec![p.theta_p0 * p.cs_max_p; p.n_r]; p.n_p];
        let temp_k = p.t_ambient_k;
        Self { p, ce, phi_e, phi_s_n, phi_s_p, cs_n, cs_p, temp_k, time_s: 0.0, lu_cache: CachedDirectSolver(None) }
    }

    fn step_coeffs(&self, temp_k: f64) -> P2dStepCoeffs {
        let (dx, eps_e, eps_s, a_s) = self.grid();
        let (nn, ns) = (self.p.n_n, self.p.n_s);
        let f_e = self.p.arrhenius_elec(temp_k);
        let brugg_e: Vec<f64> = eps_e.iter().map(|e| e.powf(self.p.bruggeman)).collect();
        let de_eff: Vec<f64> = brugg_e.iter().map(|&b| self.p.d_e0 * f_e * b).collect();
        let ke_eff: Vec<f64> = brugg_e.iter().map(|&b| self.p.kappa_e0 * f_e * b).collect();
        let sig_n_eff = self.p.sigma_s_n * eps_s[0].powf(self.p.bruggeman);
        let sig_p_eff = self.p.sigma_s_p * eps_s[nn + ns].powf(self.p.bruggeman);
        let kd_coeff = 2.0 * R_GAS * temp_k / FARADAY * (1.0 - self.p.t_plus);
        P2dStepCoeffs { dx, eps_e, eps_s, a_s, brugg_e, de_eff, ke_eff, sig_n_eff, sig_p_eff, kd_coeff, temp_k }
    }

    fn grid(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let (nn, ns, np) = (self.p.n_n, self.p.n_s, self.p.n_p);
        let nx = nn + ns + np;
        let mut dx = Vec::with_capacity(nx);
        let mut eps_e = Vec::with_capacity(nx);
        let mut eps_s = Vec::with_capacity(nx);
        let mut a_s = Vec::with_capacity(nx);
        for _ in 0..nn {
            dx.push(self.p.l_n / nn as f64);
            eps_e.push(self.p.eps_e_n);
            eps_s.push(self.p.eps_s_n);
            a_s.push(3.0 * self.p.eps_s_n / self.p.r_s_n);
        }
        for _ in 0..ns {
            dx.push(self.p.l_s / ns as f64);
            eps_e.push(self.p.eps_e_s);
            eps_s.push(0.0);
            a_s.push(0.0);
        }
        for _ in 0..np {
            dx.push(self.p.l_p / np as f64);
            eps_e.push(self.p.eps_e_p);
            eps_s.push(self.p.eps_s_p);
            a_s.push(3.0 * self.p.eps_s_p / self.p.r_s_p);
        }
        (dx, eps_e, eps_s, a_s)
    }

    /// Solves scalar Butler–Volmer reaction flux $j_n$ [mol/(m²·s)] with Schur-complement solid surface coupling
    /// using bracketed safeguarded Newton–bisection so flat OCP plateaus (e.g. LFP) and extreme overpotentials
    /// converge reliably without derivative-floor cycling.
    fn solve_jn_cell(
        &self,
        is_cathode: bool,
        phi_s: f64,
        phi_e: f64,
        ce: f64,
        cs_free: f64,
        gain: f64,
        temp_k: f64,
    ) -> (f64, f64, f64, f64) {
        let cs_max = if is_cathode { self.p.cs_max_p } else { self.p.cs_max_n };
        let k_rxn = (if is_cathode { self.p.k_p } else { self.p.k_n }) * self.p.arrhenius_rxn(temp_k);
        let r_film = if is_cathode { self.p.r_film_p } else { self.p.r_film_n };
        let ce_pos = ce.max(1.0e-30);
        let coeff = 0.5 * FARADAY / (R_GAS * temp_k);

        let eval_bv = |j_val: f64| -> (f64, f64, f64, f64) {
            let cs_s = (cs_free - gain * j_val).clamp(1.0e-3 * cs_max, 0.9999 * cs_max);
            let th = cs_s / cs_max;
            let (u_eq, dudt) =
                if is_cathode { self.p.ocp_cathode_at(th, temp_k) } else { self.p.ocp_anode_at(th, temp_k) };
            let eta = phi_s - phi_e - u_eq - FARADAY * r_film * j_val;
            let i0 = FARADAY * k_rxn * (ce_pos * cs_s * (cs_max - cs_s)).max(0.0).sqrt();
            let j_bv = (i0 / FARADAY) * 2.0 * smooth_sinh(coeff * eta);
            (j_bv, eta, u_eq, dudt)
        };
        let res_fn = |j_val: f64| j_val - eval_bv(j_val).0;

        let r0 = res_fn(0.0);
        let j = if r0.abs() <= 1e-14 {
            0.0
        } else {
            let (mut j_lo, mut j_hi) = if r0 < 0.0 {
                let mut lo = 0.0;
                let j_c = if gain > 1e-30 { ((cs_free - 1.0e-3 * cs_max) / gain).max(1e-6) } else { 1e-6 };
                let r_c = res_fn(j_c);
                let mut hi = if r_c >= 0.0 {
                    j_c
                } else {
                    lo = j_c;
                    ((j_c - r_c) * 1.01 + 1e-6).max(j_c * 2.0)
                };
                for _ in 0..64 {
                    if res_fn(hi) >= 0.0 {
                        break;
                    }
                    lo = hi;
                    hi = (hi * 2.0).max(hi + 1e-3);
                }
                (lo, hi)
            } else {
                let mut hi = 0.0;
                let j_c = if gain > 1e-30 { ((cs_free - 0.9999 * cs_max) / gain).min(-1e-6) } else { -1e-6 };
                let r_c = res_fn(j_c);
                let mut lo = if r_c <= 0.0 {
                    j_c
                } else {
                    hi = j_c;
                    ((j_c - r_c) * 1.01 - 1e-6).min(j_c * 2.0)
                };
                for _ in 0..64 {
                    if res_fn(lo) <= 0.0 {
                        break;
                    }
                    hi = lo;
                    lo = (lo * 2.0).min(lo - 1e-3);
                }
                (lo, hi)
            };

            let mut cur = 0.5 * (j_lo + j_hi);
            let mut prev_span = j_hi - j_lo;
            for iter in 0..64 {
                let r_j = res_fn(cur);
                if r_j < 0.0 {
                    j_lo = cur;
                } else {
                    j_hi = cur;
                }
                let span = j_hi - j_lo;
                let tol = 1e-13 * (1.0 + cur.abs());
                if r_j.abs() <= tol || span <= tol {
                    break;
                }
                let dj = (1e-7 * cur.abs().max(1.0)).min(0.25 * span).max(1e-15 * (1.0 + cur.abs()));
                let jp = (cur + dj).min(j_hi);
                let jm = (cur - dj).max(j_lo);
                let dr = if jp > jm { (res_fn(jp) - res_fn(jm)) / (jp - jm) } else { 0.0 };
                let j_new = if dr > 1e-12 { cur - r_j / dr } else { f64::NAN };
                let use_newton = j_new.is_finite()
                    && j_new > j_lo + 1e-12 * span
                    && j_new < j_hi - 1e-12 * span
                    && (iter % 4 != 3 || span < 0.5 * prev_span);
                if use_newton {
                    cur = j_new;
                } else {
                    cur = 0.5 * (j_lo + j_hi);
                    prev_span = span;
                }
            }
            cur
        };
        let (_, eta, _, dudt) = eval_bv(j);
        (j, eta, dudt, (cs_free - gain * j).clamp(0.0, cs_max))
    }

    /// Evaluates the coupled P2D FVM residual given precomputed electrolyte concentrations `ce`
    /// and surface reaction fluxes `jn` into `res`.
    fn eval_residual_from_jn(
        &self,
        z: &[f64],
        ce: &[f64],
        jn: &[f64],
        ce_old: &[f64],
        coeffs: &P2dStepCoeffs,
        i_app: f64,
        dt: f64,
        res: &mut [f64],
    ) {
        let (nn, ns, np) = (self.p.n_n, self.p.n_s, self.p.n_p);
        let nx = nn + ns + np;
        let u_e = &z[0..nx];
        let pe = &z[nx..2 * nx];
        let psn = &z[2 * nx..2 * nx + nn];
        let psp = &z[2 * nx + nn..];
        let dx = &coeffs.dx;
        let eps_e = &coeffs.eps_e;
        let a_s = &coeffs.a_s;
        let dynamic_elec = self.p.electrolyte_law != ElectrolyteTransportLaw::Constant;
        let de_eff_dyn: Vec<f64>;
        let ke_eff_dyn: Vec<f64>;
        let (de_eff, ke_eff): (&[f64], &[f64]) = if dynamic_elec {
            de_eff_dyn = (0..nx)
                .map(|i| self.p.electrolyte_diffusivity(ce[i], coeffs.temp_k) * coeffs.brugg_e[i])
                .collect();
            ke_eff_dyn = (0..nx)
                .map(|i| self.p.electrolyte_conductivity(ce[i], coeffs.temp_k) * coeffs.brugg_e[i])
                .collect();
            (&de_eff_dyn, &ke_eff_dyn)
        } else {
            (&coeffs.de_eff, &coeffs.ke_eff)
        };
        let kd_coeff = coeffs.kd_coeff;

        for i in 0..nx {
            let f_in = if i > 0 {
                let dh = 2.0 / (1.0 / de_eff[i - 1] + 1.0 / de_eff[i]);
                dh * (ce[i] - ce[i - 1]) / (0.5 * (dx[i - 1] + dx[i]))
            } else {
                0.0
            };
            let f_out = if i + 1 < nx {
                let dh = 2.0 / (1.0 / de_eff[i] + 1.0 / de_eff[i + 1]);
                dh * (ce[i + 1] - ce[i]) / (0.5 * (dx[i] + dx[i + 1]))
            } else {
                0.0
            };
            res[i] = FARADAY
                * (eps_e[i] * dx[i] * (ce[i] - ce_old[i]) / dt
                    - (f_out - f_in)
                    - a_s[i] * (1.0 - self.p.t_plus) * jn[i] * dx[i]);
        }

        for i in 0..nx {
            let c_in = if i > 0 {
                let kh = 2.0 / (1.0 / ke_eff[i - 1] + 1.0 / ke_eff[i]);
                let kdh = kh * kd_coeff;
                let dcx = 0.5 * (dx[i - 1] + dx[i]);
                kh * (pe[i] - pe[i - 1]) / dcx - kdh * (u_e[i] - u_e[i - 1]) / dcx
            } else {
                0.0
            };
            let c_out = if i + 1 < nx {
                let kh = 2.0 / (1.0 / ke_eff[i] + 1.0 / ke_eff[i + 1]);
                let kdh = kh * kd_coeff;
                let dcx = 0.5 * (dx[i] + dx[i + 1]);
                kh * (pe[i + 1] - pe[i]) / dcx - kdh * (u_e[i + 1] - u_e[i]) / dcx
            } else {
                0.0
            };
            res[nx + i] = -(c_out - c_in) - a_s[i] * FARADAY * jn[i] * dx[i];
        }

        let sig_n_eff = coeffs.sig_n_eff;
        for i in 0..nn {
            if i == 0 {
                // Pin phi_s_n[0] = 0 reference potential (compatibility satisfied by KCL on electrolyte & cathode)
                res[2 * nx + i] = psn[0];
            } else {
                let f_l = sig_n_eff * (psn[i] - psn[i - 1]) / dx[i - 1];
                let f_r = if i + 1 < nn { sig_n_eff * (psn[i + 1] - psn[i]) / dx[i] } else { 0.0 };
                res[2 * nx + i] = (f_r - f_l) - a_s[i] * FARADAY * jn[i] * dx[i];
            }
        }

        let sig_p_eff = coeffs.sig_p_eff;
        for k in 0..np {
            let idx = nn + ns + k;
            let f_l = if k > 0 { sig_p_eff * (psp[k] - psp[k - 1]) / dx[idx - 1] } else { 0.0 };
            let f_r = if k + 1 == np { -i_app } else { sig_p_eff * (psp[k + 1] - psp[k]) / dx[idx] };
            res[2 * nx + nn + k] = (f_r - f_l) - a_s[idx] * FARADAY * jn[idx] * dx[idx];
        }
    }

    /// Evaluates the coupled P2D FVM residual with log-electrolyte unknowns `u_e = ln(c_e)` in
    /// `z[0..nx]` (so `c_e = exp(u_e) > 0` strictly without hard-clamping at `1 mol/m³` during
    /// high-C-rate cathode electrolyte depletion, and `ln(c_e[i+1]/c_e[i]) = u_e[i+1] - u_e[i]`
    /// stays exact and linear). The electrolyte species rows are scaled by Faraday's constant `F`
    /// into `[A/m²]` so all residuals share the same `O(i_app)` magnitude in Newton's line search.
    fn eval_residual(
        &self,
        z: &[f64],
        ce_old: &[f64],
        cs_free_n: &[f64],
        cs_free_p: &[f64],
        rad_n: &RadialOperator,
        rad_p: &RadialOperator,
        coeffs: &P2dStepCoeffs,
        i_app: f64,
        dt: f64,
        temp_k: f64,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let (nn, ns, np) = (self.p.n_n, self.p.n_s, self.p.n_p);
        let nx = nn + ns + np;
        let u_e = &z[0..nx];
        let ce: Vec<f64> = u_e.iter().map(|&u| u.clamp(-60.0, 20.0).exp()).collect();
        let pe = &z[nx..2 * nx];
        let psn = &z[2 * nx..2 * nx + nn];
        let psp = &z[2 * nx + nn..];

        let mut jn = vec![0.0; nx];
        let mut eta = vec![0.0; nx];
        let mut dudt = vec![0.0; nx];
        for i in 0..nn {
            let (j, et, du, _) = self.solve_jn_cell(false, psn[i], pe[i], ce[i], cs_free_n[i], rad_n.gain_surf, temp_k);
            jn[i] = j;
            eta[i] = et;
            dudt[i] = du;
        }
        for k in 0..np {
            let idx = nn + ns + k;
            let (j, et, du, _) =
                self.solve_jn_cell(true, psp[k], pe[idx], ce[idx], cs_free_p[k], rad_p.gain_surf, temp_k);
            jn[idx] = j;
            eta[idx] = et;
            dudt[idx] = du;
        }

        let mut res = vec![0.0; z.len()];
        self.eval_residual_from_jn(z, &ce, &jn, ce_old, coeffs, i_app, dt, &mut res);
        (res, ce, jn, eta, dudt)
    }

    /// Assembles the exact 1D tridiagonal-block finite-difference Jacobian using 9-color
    /// structural graph coloring (3 variable kinds × 3 axial phases `cell % 3`) and per-cell
    /// Butler–Volmer `j_n` caching: perturbing columns spaced by 3 cells never overlaps any
    /// residual row (`|cell(r) - cell(c)| <= 1`) and re-solves `solve_jn_cell` ONLY for the
    /// perturbed electrode cells (copying all other cells from `jn_base`). Always emits the
    /// invariant structural stencil so `DirectSolver::refactor_values` reuses the symbolic LU.
    #[allow(clippy::too_many_arguments)]
    fn eval_jacobian_colored(
        &self,
        z: &[f64],
        ce_base: &[f64],
        jn_base: &[f64],
        res_base: &[f64],
        ce_old: &[f64],
        cs_free_n: &[f64],
        cs_free_p: &[f64],
        rad_n: &RadialOperator,
        rad_p: &RadialOperator,
        coeffs: &P2dStepCoeffs,
        i_app: f64,
        dt: f64,
        temp_k: f64,
        zp: &mut [f64],
        ce_work: &mut [f64],
        jn_work: &mut [f64],
        rp: &mut [f64],
        trips: &mut Vec<(u32, u32, f64)>,
    ) -> Result<(), String> {
        let (nn, ns, np) = (self.p.n_n, self.p.n_s, self.p.n_p);
        let nx = nn + ns + np;
        trips.clear();
        zp.copy_from_slice(z);
        ce_work.copy_from_slice(ce_base);
        jn_work.copy_from_slice(jn_base);

        let mut cols: Vec<(usize, usize, f64)> = Vec::with_capacity(nx / 3 + 2);

        for kind in 0..3usize {
            for phase in 0..3usize {
                cols.clear();
                match kind {
                    0 => {
                        let mut i = phase;
                        while i < nx {
                            let m = i;
                            let dz = 1e-6 * z[m].abs().max(1.0);
                            cols.push((m, i, dz));
                            i += 3;
                        }
                    }
                    1 => {
                        let mut i = phase;
                        while i < nx {
                            let m = nx + i;
                            let dz = 1e-6 * z[m].abs().max(1.0);
                            cols.push((m, i, dz));
                            i += 3;
                        }
                    }
                    _ => {
                        let mut i = phase;
                        while i < nn {
                            let m = 2 * nx + i;
                            let dz = 1e-6 * z[m].abs().max(1.0);
                            cols.push((m, i, dz));
                            i += 3;
                        }
                        for k in 0..np {
                            let cell = nn + ns + k;
                            if cell % 3 == phase {
                                let m = 2 * nx + nn + k;
                                let dz = 1e-6 * z[m].abs().max(1.0);
                                cols.push((m, cell, dz));
                            }
                        }
                    }
                }
                if cols.is_empty() {
                    continue;
                }

                // Perturb all independent columns in this color simultaneously and re-solve j_n
                // ONLY for perturbed electrode cells.
                for &(m, cell, dz) in &cols {
                    zp[m] = z[m] + dz;
                    if kind == 0 {
                        ce_work[cell] = zp[cell].clamp(-60.0, 20.0).exp();
                    }
                    if cell < nn {
                        jn_work[cell] = self
                            .solve_jn_cell(
                                false,
                                zp[2 * nx + cell],
                                zp[nx + cell],
                                ce_work[cell],
                                cs_free_n[cell],
                                rad_n.gain_surf,
                                temp_k,
                            )
                            .0;
                    } else if cell >= nn + ns {
                        let k = cell - (nn + ns);
                        jn_work[cell] = self
                            .solve_jn_cell(
                                true,
                                zp[2 * nx + nn + k],
                                zp[nx + cell],
                                ce_work[cell],
                                cs_free_p[k],
                                rad_p.gain_surf,
                                temp_k,
                            )
                            .0;
                    }
                }

                self.eval_residual_from_jn(zp, ce_work, jn_work, ce_old, coeffs, i_app, dt, rp);

                // Extract derivatives along the invariant tridiagonal-block structural stencil.
                for &(m, cell, dz) in &cols {
                    let c_lo = cell.saturating_sub(1);
                    let c_hi = (cell + 1).min(nx - 1);
                    let mut push_row = |r: usize| -> Result<(), String> {
                        let dr = (rp[r] - res_base[r]) / dz;
                        if !dr.is_finite() {
                            return Err("P2D Jacobian entry became non-finite".into());
                        }
                        trips.push((r as u32, m as u32, dr));
                        Ok(())
                    };
                    match kind {
                        0 => {
                            for r in c_lo..=c_hi {
                                push_row(r)?;
                                push_row(nx + r)?;
                            }
                            if cell > 0 && cell < nn {
                                push_row(2 * nx + cell)?;
                            } else if cell >= nn + ns {
                                push_row(2 * nx + nn + (cell - nn - ns))?;
                            }
                        }
                        1 => {
                            if cell < nn || cell >= nn + ns {
                                push_row(cell)?;
                            }
                            for r in c_lo..=c_hi {
                                push_row(nx + r)?;
                            }
                            if cell > 0 && cell < nn {
                                push_row(2 * nx + cell)?;
                            } else if cell >= nn + ns {
                                push_row(2 * nx + nn + (cell - nn - ns))?;
                            }
                        }
                        _ => {
                            push_row(cell)?;
                            push_row(nx + cell)?;
                            if cell < nn {
                                let r_hi = (cell + 1).min(nn - 1);
                                for r in c_lo..=r_hi {
                                    if r == 0 && cell != 0 {
                                        continue;
                                    }
                                    push_row(2 * nx + r)?;
                                }
                            } else {
                                let k = cell - (nn + ns);
                                let k_lo = k.saturating_sub(1);
                                let k_hi = (k + 1).min(np - 1);
                                for rk in k_lo..=k_hi {
                                    push_row(2 * nx + nn + rk)?;
                                }
                            }
                        }
                    }
                }

                // Restore only the touched entries back to base values.
                for &(m, cell, _) in &cols {
                    zp[m] = z[m];
                    if kind == 0 {
                        ce_work[cell] = ce_base[cell];
                    }
                    if cell < nn || cell >= nn + ns {
                        jn_work[cell] = jn_base[cell];
                    }
                }
            }
        }
        Ok(())
    }

    /// Advances the P2D battery by `dt` seconds at applied current density `i_app_a_m2` (discharge positive),
    /// with adaptive substepping fallback if a large step fails to converge.
    pub fn step(&mut self, i_app_a_m2: f64, dt: f64) -> Result<P2dStepOutput, String> {
        let t_start = self.time_s;
        match self.step_single(i_app_a_m2, dt) {
            Ok(out) => Ok(out),
            Err(first_err) => {
                let snapshot = self.clone();
                let mut last_err = first_err;
                for &n_sub in &[2usize, 4, 8, 16, 32] {
                    *self = snapshot.clone();
                    let sub_dt = dt / n_sub as f64;
                    let mut heat_tot_acc = 0.0;
                    let mut heat_irrev_acc = 0.0;
                    let mut heat_rev_acc = 0.0;
                    let mut last_out: Option<P2dStepOutput> = None;
                    let mut ok = true;
                    for _ in 0..n_sub {
                        match self.step_single(i_app_a_m2, sub_dt) {
                            Ok(o) => {
                                heat_tot_acc += o.heat_total_w_m2;
                                heat_irrev_acc += o.heat_irrev_w_m2;
                                heat_rev_acc += o.heat_rev_w_m2;
                                last_out = Some(o);
                            }
                            Err(e) => {
                                last_err = e;
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        let mut out = last_out.unwrap();
                        self.time_s = t_start + dt;
                        out.time_s = self.time_s;
                        out.heat_total_w_m2 = heat_tot_acc / n_sub as f64;
                        out.heat_irrev_w_m2 = heat_irrev_acc / n_sub as f64;
                        out.heat_rev_w_m2 = heat_rev_acc / n_sub as f64;
                        return Ok(out);
                    }
                }
                *self = snapshot;
                Err(last_err)
            }
        }
    }

    /// Single damped-Newton step with backtracking line search; leaves `self` unchanged on error.
    fn step_single(&mut self, i_app_a_m2: f64, dt: f64) -> Result<P2dStepOutput, String> {
        let coeffs = self.step_coeffs(self.temp_k);
        let (nn, ns, np) = (self.p.n_n, self.p.n_s, self.p.n_p);
        let nx = nn + ns + np;
        let f_s = self.p.arrhenius_solid(self.temp_k);
        let rad_n = RadialOperator::new(self.p.r_s_n, self.p.d_s_n * f_s, self.p.n_r, dt);
        let rad_p = RadialOperator::new(self.p.r_s_p, self.p.d_s_p * f_s, self.p.n_r, dt);
        let cs_free_n: Vec<f64> = (0..nn).map(|i| rad_n.cs_free_surf(&self.cs_n[i], dt)).collect();
        let cs_free_p: Vec<f64> = (0..np).map(|k| rad_p.cs_free_surf(&self.cs_p[k], dt)).collect();
        let ce_old = self.ce.clone();

        let n_z = 2 * nx + nn + np;
        let mut z = Vec::with_capacity(n_z);
        z.extend(self.ce.iter().map(|&c| c.max(1.0e-26).ln()));
        z.extend_from_slice(&self.phi_e);
        z.extend_from_slice(&self.phi_s_n);
        z.extend_from_slice(&self.phi_s_p);

        let mut zp = vec![0.0; n_z];
        let mut ce_work = vec![0.0; nx];
        let mut jn_work = vec![0.0; nx];
        let mut rp = vec![0.0; n_z];
        let mut neg_res = vec![0.0; n_z];
        let mut trips: Vec<(u32, u32, f64)> = Vec::with_capacity(7 * n_z);

        let res_tol = 1e-9 + 1e-10 * i_app_a_m2.abs();
        let mut converged = false;
        let mut last_max_res = f64::INFINITY;
        let mut final_fields: Option<(Vec<f64>, Vec<f64>, Vec<f64>)> = None;

        for _ in 0..40 {
            let (res, ce_base, jn_base, eta_base, dudt_base) = self.eval_residual(
                &z,
                &ce_old,
                &cs_free_n,
                &cs_free_p,
                &rad_n,
                &rad_p,
                &coeffs,
                i_app_a_m2,
                dt,
                self.temp_k,
            );
            let max_res = res.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let l2_res = res.iter().map(|v| v * v).sum::<f64>().sqrt();
            if !max_res.is_finite() || !l2_res.is_finite() {
                return Err("P2D residual became non-finite".into());
            }
            last_max_res = max_res;
            if max_res < res_tol {
                final_fields = Some((jn_base, eta_base, dudt_base));
                converged = true;
                break;
            }
            self.eval_jacobian_colored(
                &z,
                &ce_base,
                &jn_base,
                &res,
                &ce_old,
                &cs_free_n,
                &cs_free_p,
                &rad_n,
                &rad_p,
                &coeffs,
                i_app_a_m2,
                dt,
                self.temp_k,
                &mut zp,
                &mut ce_work,
                &mut jn_work,
                &mut rp,
                &mut trips,
            )?;
            for i in 0..n_z {
                neg_res[i] = -res[i];
            }
            match &mut self.lu_cache.0 {
                Some(s) => s.refactor_values(n_z, &trips, false)?,
                None => self.lu_cache.0 = Some(DirectSolver::factor(n_z, &trips, false)?),
            }
            let dz_step = self.lu_cache.0.as_ref().unwrap().solve(&neg_res);
            if dz_step.iter().any(|v| !v.is_finite()) {
                return Err("P2D Newton linear solve returned non-finite step".into());
            }

            // Step damping: cap max |Δln(c_e)| <= 2.0 and max |Δφ| <= 0.5 V per Newton step
            let max_du = dz_step[0..nx].iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let max_dphi = dz_step[nx..].iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let scale_u = if max_du > 2.0 { 2.0 / max_du } else { 1.0 };
            let scale_phi = if max_dphi > 0.5 { 0.5 / max_dphi } else { 1.0 };
            let step_scale = scale_u.min(scale_phi);

            // Backtracking line search minimizing residual norm
            let mut alpha = 1.0_f64;
            let mut accepted = false;
            let mut best_l2 = f64::INFINITY;
            let mut best_z: Option<Vec<f64>> = None;
            for _ in 0..12 {
                let mut z_try = z.clone();
                for m in 0..n_z {
                    z_try[m] += alpha * step_scale * dz_step[m];
                    if m < nx {
                        z_try[m] = z_try[m].clamp(-60.0, 20.0);
                    }
                }
                let (r_try, _, _, _, _) = self.eval_residual(
                    &z_try,
                    &ce_old,
                    &cs_free_n,
                    &cs_free_p,
                    &rad_n,
                    &rad_p,
                    &coeffs,
                    i_app_a_m2,
                    dt,
                    self.temp_k,
                );
                let l2_try = r_try.iter().map(|v| v * v).sum::<f64>().sqrt();
                let max_try = r_try.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                if l2_try.is_finite() && max_try.is_finite() {
                    if l2_try < best_l2 {
                        best_l2 = l2_try;
                        best_z = Some(z_try.clone());
                    }
                    if l2_try < (1.0 - 1e-4 * alpha) * l2_res || max_try < 0.99 * max_res {
                        z = z_try;
                        accepted = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if !accepted {
                if let Some(bz) = best_z
                    && best_l2 < l2_res
                {
                    z = bz;
                } else {
                    return Err(format!("P2D Newton line search stalled (max_res={max_res:.3e})"));
                }
            }
        }
        if !converged {
            return Err(format!("P2D Newton failed to converge (max_res={last_max_res:.3e})"));
        }

        let (jn, eta, dudt) = final_fields.unwrap_or_else(|| {
            let (_, _, j, e, d) = self.eval_residual(
                &z,
                &ce_old,
                &cs_free_n,
                &cs_free_p,
                &rad_n,
                &rad_p,
                &coeffs,
                i_app_a_m2,
                dt,
                self.temp_k,
            );
            (j, e, d)
        });
        for i in 0..nx {
            self.ce[i] = z[i].clamp(-60.0, 20.0).exp();
        }
        self.phi_e.copy_from_slice(&z[nx..2 * nx]);
        self.phi_s_n.copy_from_slice(&z[2 * nx..2 * nx + nn]);
        self.phi_s_p.copy_from_slice(&z[2 * nx + nn..]);

        for i in 0..nn {
            self.cs_n[i] = rad_n.advance(&self.cs_n[i], jn[i], dt);
        }
        for k in 0..np {
            self.cs_p[k] = rad_p.advance(&self.cs_p[k], jn[nn + ns + k], dt);
        }

        // Heat generation: reaction overpotential + ohmic + entropic
        let dx = &coeffs.dx;
        let eps_e = &coeffs.eps_e;
        let eps_s = &coeffs.eps_s;
        let a_s = &coeffs.a_s;
        let mut q_rxn = 0.0;
        let mut q_rev = 0.0;
        for i in 0..nx {
            q_rxn += a_s[i] * FARADAY * jn[i] * eta[i] * dx[i];
            q_rev += a_s[i] * FARADAY * jn[i] * self.temp_k * dudt[i] * dx[i];
        }
        let mut q_ohm = 0.0;
        let ke_eff_dyn: Vec<f64>;
        let ke_eff: &[f64] = if self.p.electrolyte_law != ElectrolyteTransportLaw::Constant {
            ke_eff_dyn = (0..nx)
                .map(|i| self.p.electrolyte_conductivity(self.ce[i], self.temp_k) * coeffs.brugg_e[i])
                .collect();
            &ke_eff_dyn
        } else {
            &coeffs.ke_eff
        };
        let kd_coeff = coeffs.kd_coeff;
        for i in 0..(nx - 1) {
            let dcx = 0.5 * (dx[i] + dx[i + 1]);
            let kh = 2.0 / (1.0 / ke_eff[i] + 1.0 / ke_eff[i + 1]);
            let i_e = -kh * (self.phi_e[i + 1] - self.phi_e[i]) / dcx + kh * kd_coeff * (z[i + 1] - z[i]) / dcx;
            q_ohm += i_e * i_e / kh * dcx;
        }
        let sig_n_eff = coeffs.sig_n_eff;
        for i in 0..(nn - 1) {
            let is_n = -sig_n_eff * (self.phi_s_n[i + 1] - self.phi_s_n[i]) / dx[i];
            q_ohm += is_n * is_n / sig_n_eff * dx[i];
        }
        let sig_p_eff = coeffs.sig_p_eff;
        for k in 0..(np - 1) {
            let is_p = -sig_p_eff * (self.phi_s_p[k + 1] - self.phi_s_p[k]) / dx[nn + ns + k];
            q_ohm += is_p * is_p / sig_p_eff * dx[nn + ns + k];
        }
        let heat_irrev_w_m2 = q_rxn + q_ohm;
        let heat_total_w_m2 = heat_irrev_w_m2 + q_rev;

        // Implicit lumped cell temperature update (skipped when an external thermal node drives temp_k)
        if !self.p.external_thermal {
            let c_th = self.p.c_th_area_j_m2_k.max(1.0);
            self.temp_k = (c_th / dt * self.temp_k + heat_total_w_m2 + self.p.h_cool_w_m2_k * self.p.t_ambient_k)
                / (c_th / dt + self.p.h_cool_w_m2_k);
        }
        self.time_s += dt;

        let voltage_v = self.phi_s_p[np - 1] - self.phi_s_n[0];
        let q_an_li: f64 = (0..nn).map(|i| rad_n.mean(&self.cs_n[i]) * eps_s[i] * dx[i]).sum();
        let q_ca_li: f64 = (0..np).map(|k| rad_p.mean(&self.cs_p[k]) * eps_s[nn + ns + k] * dx[nn + ns + k]).sum();
        let e_li: f64 = (0..nx).map(|i| eps_e[i] * self.ce[i] * dx[i]).sum();

        Ok(P2dStepOutput {
            time_s: self.time_s,
            voltage_v,
            current_a_m2: i_app_a_m2,
            temp_k: self.temp_k,
            heat_total_w_m2,
            heat_irrev_w_m2,
            heat_rev_w_m2: q_rev,
            theta_n_mean: q_an_li / (self.p.eps_s_n * self.p.l_n * self.p.cs_max_n),
            theta_p_mean: q_ca_li / (self.p.eps_s_p * self.p.l_p * self.p.cs_max_p),
            electrolyte_li_mol_m2: e_li,
            solid_li_mol_m2: q_an_li + q_ca_li,
        })
    }

    /// Executes a constant-current discharge with per-step cancellation/progress hook.
    /// `on_step(step_index, total_steps)` returns `Err(msg)` to abort early.
    pub fn run_constant_current(
        &mut self,
        i_app_a_m2: f64,
        dt: f64,
        n_steps: usize,
        v_cutoff_v: f64,
        on_step: &mut dyn FnMut(usize, usize) -> Result<(), String>,
    ) -> Result<P2dResult, String> {
        let mut steps = Vec::with_capacity(n_steps);
        for k in 0..n_steps {
            on_step(k, n_steps)?;
            let out = self.step(i_app_a_m2, dt)?;
            let v = out.voltage_v;
            steps.push(out);
            if v <= v_cutoff_v {
                break;
            }
        }
        Ok(P2dResult { steps, final_ce: self.ce.clone(), final_phi_e: self.phi_e.clone() })
    }

    pub fn discharge_constant_current(
        &mut self,
        i_app_a_m2: f64,
        dt: f64,
        n_steps: usize,
        v_cutoff_v: f64,
    ) -> Result<P2dResult, String> {
        self.run_constant_current(i_app_a_m2, dt, n_steps, v_cutoff_v, &mut |_, _| Ok(()))
    }
}

/// Single-Particle Model with Electrolyte (SPMe, Marquis et al. 2019).
///
/// Faster reduced-order physics solver retaining radial spherical solid diffusion in both
/// electrodes and 1D electrolyte salt diffusion + ionic potential drop.
#[derive(Clone, Debug)]
pub struct SpmeBatterySolver {
    pub p: LiIonCellParams,
    pub cs_n: Vec<f64>,
    pub cs_p: Vec<f64>,
    pub ce: Vec<f64>,
    pub temp_k: f64,
    pub time_s: f64,
}

impl SpmeBatterySolver {
    pub fn new(p: LiIonCellParams) -> Self {
        let nx = p.n_n + p.n_s + p.n_p;
        let cs_n = vec![p.theta_n0 * p.cs_max_n; p.n_r];
        let cs_p = vec![p.theta_p0 * p.cs_max_p; p.n_r];
        let ce = vec![p.c_e0; nx];
        let temp_k = p.t_ambient_k;
        Self { p, cs_n, cs_p, ce, temp_k, time_s: 0.0 }
    }

    /// Advances SPMe by `dt` seconds at applied current density `i_app_a_m2` (discharge positive).
    pub fn step(&mut self, i_app_a_m2: f64, dt: f64) -> P2dStepOutput {
        let f_s = self.p.arrhenius_solid(self.temp_k);
        let f_k = self.p.arrhenius_rxn(self.temp_k);
        let rad_n = RadialOperator::new(self.p.r_s_n, self.p.d_s_n * f_s, self.p.n_r, dt);
        let rad_p = RadialOperator::new(self.p.r_s_p, self.p.d_s_p * f_s, self.p.n_r, dt);
        let a_n = 3.0 * self.p.eps_s_n / self.p.r_s_n;
        let a_p = 3.0 * self.p.eps_s_p / self.p.r_s_p;
        let j_n = i_app_a_m2 / (a_n * self.p.l_n * FARADAY);
        let j_p = -i_app_a_m2 / (a_p * self.p.l_p * FARADAY);

        self.cs_n = rad_n.advance(&self.cs_n, j_n, dt);
        self.cs_p = rad_p.advance(&self.cs_p, j_p, dt);

        // 1D electrolyte mass conservation update via implicit tridiagonal solve
        let (nn, ns, np) = (self.p.n_n, self.p.n_s, self.p.n_p);
        let nx = nn + ns + np;
        let mut dx = Vec::with_capacity(nx);
        let mut eps_e = Vec::with_capacity(nx);
        let mut src = Vec::with_capacity(nx);
        for _ in 0..nn {
            dx.push(self.p.l_n / nn as f64);
            eps_e.push(self.p.eps_e_n);
            src.push(a_n * (1.0 - self.p.t_plus) * j_n);
        }
        for _ in 0..ns {
            dx.push(self.p.l_s / ns as f64);
            eps_e.push(self.p.eps_e_s);
            src.push(0.0);
        }
        for _ in 0..np {
            dx.push(self.p.l_p / np as f64);
            eps_e.push(self.p.eps_e_p);
            src.push(a_p * (1.0 - self.p.t_plus) * j_p);
        }
        let de_eff: Vec<f64> = (0..nx)
            .map(|i| self.p.electrolyte_diffusivity(self.ce[i], self.temp_k) * eps_e[i].powf(self.p.bruggeman))
            .collect();
        let mut trips = Vec::new();
        let mut rhs = vec![0.0; nx];
        for i in 0..nx {
            let mut diag = eps_e[i] * dx[i] / dt;
            rhs[i] = diag * self.ce[i] + src[i] * dx[i];
            if i > 0 {
                let dh = 2.0 / (1.0 / de_eff[i - 1] + 1.0 / de_eff[i]);
                let g = dh / (0.5 * (dx[i - 1] + dx[i]));
                diag += g;
                trips.push((i as u32, (i - 1) as u32, -g));
            }
            if i + 1 < nx {
                let dh = 2.0 / (1.0 / de_eff[i] + 1.0 / de_eff[i + 1]);
                let g = dh / (0.5 * (dx[i] + dx[i + 1]));
                diag += g;
                trips.push((i as u32, (i + 1) as u32, -g));
            }
            trips.push((i as u32, i as u32, diag));
        }
        if let Ok(solver) = DirectSolver::factor(nx, &trips, true) {
            self.ce = solver.solve(&rhs);
        }

        let cs_s_n = self.cs_n[self.p.n_r - 1].clamp(1e-3, self.p.cs_max_n - 1e-3);
        let cs_s_p = self.cs_p[self.p.n_r - 1].clamp(1e-3, self.p.cs_max_p - 1e-3);
        let (u_n, dudt_n) = self.p.ocp_anode_at(cs_s_n / self.p.cs_max_n, self.temp_k);
        let (u_p, dudt_p) = self.p.ocp_cathode_at(cs_s_p / self.p.cs_max_p, self.temp_k);

        let ce_n_mean = self.ce[0..nn].iter().sum::<f64>() / nn as f64;
        let ce_s_mean = self.ce[nn..nn + ns].iter().sum::<f64>() / ns.max(1) as f64;
        let ce_p_mean = self.ce[nn + ns..].iter().sum::<f64>() / np as f64;
        let i0_n = FARADAY * self.p.k_n * f_k * (ce_n_mean * cs_s_n * (self.p.cs_max_n - cs_s_n)).max(1.0).sqrt();
        let i0_p = FARADAY * self.p.k_p * f_k * (ce_p_mean * cs_s_p * (self.p.cs_max_p - cs_s_p)).max(1.0).sqrt();

        let rt_f = R_GAS * self.temp_k / FARADAY;
        let eta_n = 2.0 * rt_f * ((FARADAY * j_n) / (2.0 * i0_n)).asinh();
        let eta_p = 2.0 * rt_f * ((FARADAY * j_p) / (2.0 * i0_p)).asinh();

        let ke_n = self.p.electrolyte_conductivity(ce_n_mean, self.temp_k) * self.p.eps_e_n.powf(self.p.bruggeman);
        let ke_s = self.p.electrolyte_conductivity(ce_s_mean, self.temp_k) * self.p.eps_e_s.powf(self.p.bruggeman);
        let ke_p = self.p.electrolyte_conductivity(ce_p_mean, self.temp_k) * self.p.eps_e_p.powf(self.p.bruggeman);
        let r_e_ohm = self.p.l_n / (3.0 * ke_n) + self.p.l_s / ke_s + self.p.l_p / (3.0 * ke_p);
        let dphi_e_conc = 2.0 * rt_f * (1.0 - self.p.t_plus) * (ce_p_mean / ce_n_mean.max(1.0)).ln();
        let dphi_e = -i_app_a_m2 * r_e_ohm + dphi_e_conc;

        let voltage_v = u_p - u_n + eta_p - eta_n + dphi_e - i_app_a_m2 * (self.p.r_film_n + self.p.r_film_p);
        let q_rev = i_app_a_m2 * self.temp_k * (dudt_n - dudt_p);
        let q_irrev = i_app_a_m2 * ((u_p - u_n) - voltage_v);
        let heat_total = q_irrev + q_rev;
        if !self.p.external_thermal {
            let c_th = self.p.c_th_area_j_m2_k.max(1.0);
            self.temp_k = (c_th / dt * self.temp_k + heat_total + self.p.h_cool_w_m2_k * self.p.t_ambient_k)
                / (c_th / dt + self.p.h_cool_w_m2_k);
        }
        self.time_s += dt;

        let th_n = rad_n.mean(&self.cs_n) / self.p.cs_max_n;
        let th_p = rad_p.mean(&self.cs_p) / self.p.cs_max_p;
        let e_li: f64 = (0..nx).map(|i| eps_e[i] * self.ce[i] * dx[i]).sum();
        let s_li =
            rad_n.mean(&self.cs_n) * self.p.eps_s_n * self.p.l_n + rad_p.mean(&self.cs_p) * self.p.eps_s_p * self.p.l_p;

        P2dStepOutput {
            time_s: self.time_s,
            voltage_v,
            current_a_m2: i_app_a_m2,
            temp_k: self.temp_k,
            heat_total_w_m2: heat_total,
            heat_irrev_w_m2: q_irrev,
            heat_rev_w_m2: q_rev,
            theta_n_mean: th_n,
            theta_p_mean: th_p,
            electrolyte_li_mol_m2: e_li,
            solid_li_mol_m2: s_li,
        }
    }

    /// Executes a constant-current SPMe discharge, returning a [`P2dResult`] with the final 1D
    /// electrolyte concentration profile.
    pub fn run_constant_current(
        &mut self,
        i_app_a_m2: f64,
        dt: f64,
        n_steps: usize,
        v_cutoff_v: f64,
        on_step: &mut dyn FnMut(usize, usize) -> Result<(), String>,
    ) -> Result<P2dResult, String> {
        let mut steps = Vec::with_capacity(n_steps);
        for k in 0..n_steps {
            on_step(k, n_steps)?;
            let out = self.step(i_app_a_m2, dt);
            let v = out.voltage_v;
            steps.push(out);
            if v <= v_cutoff_v {
                break;
            }
        }
        Ok(P2dResult { steps, final_ce: self.ce.clone(), final_phi_e: Vec::new() })
    }
}

/// Unified P2D / SPMe electrochemical cell state for live circuit + thermal co-simulation.
///
/// Wraps either the full 1D Doyle–Fuller–Newman [`P2dBatterySolver`] or the reduced-order
/// [`SpmeBatterySolver`], providing instantaneous linearized Thévenin impedance $R_{\text{p2d}}(I, T)$
/// and temperature-coupled voltage estimation alongside exact PDE state advancement.
#[derive(Clone, Debug)]
pub enum P2dCore {
    P2d(P2dBatterySolver),
    Spme(SpmeBatterySolver),
}

impl P2dCore {
    pub fn new(params: LiIonCellParams, is_spme: bool) -> Self {
        if is_spme { Self::Spme(SpmeBatterySolver::new(params)) } else { Self::P2d(P2dBatterySolver::new(params)) }
    }

    #[inline]
    pub fn params(&self) -> &LiIonCellParams {
        match self {
            Self::P2d(s) => &s.p,
            Self::Spme(s) => &s.p,
        }
    }

    #[inline]
    pub fn temp_k(&self) -> f64 {
        match self {
            Self::P2d(s) => s.temp_k,
            Self::Spme(s) => s.temp_k,
        }
    }

    #[inline]
    pub fn set_temp_k(&mut self, t_k: f64) {
        let tc = t_k.clamp(220.0, 500.0);
        match self {
            Self::P2d(s) => s.temp_k = tc,
            Self::Spme(s) => s.temp_k = tc,
        }
    }

    /// Volume-weighted mean solid stoichiometries $(\bar{\theta}_n, \bar{\theta}_p)$ [-].
    pub fn mean_stoich(&self) -> (f64, f64) {
        let p = self.params();
        let rad_n = RadialOperator::new(p.r_s_n, p.d_s_n, p.n_r, 1.0);
        let rad_p = RadialOperator::new(p.r_s_p, p.d_s_p, p.n_r, 1.0);
        match self {
            Self::P2d(s) => {
                let th_n = s.cs_n.iter().map(|c| rad_n.mean(c)).sum::<f64>() / (p.n_n.max(1) as f64 * p.cs_max_n);
                let th_p = s.cs_p.iter().map(|c| rad_p.mean(c)).sum::<f64>() / (p.n_p.max(1) as f64 * p.cs_max_p);
                (th_n, th_p)
            }
            Self::Spme(s) => (rad_n.mean(&s.cs_n) / p.cs_max_n, rad_p.mean(&s.cs_p) / p.cs_max_p),
        }
    }

    /// Mean active-particle surface stoichiometries and electrode-mean electrolyte concentrations:
    /// $(\theta_{n,\text{surf}}, \theta_{p,\text{surf}}, \bar{c}_{e,n}, \bar{c}_{e,p})$.
    pub fn surface_state(&self) -> (f64, f64, f64, f64) {
        let p = self.params();
        let (nn, ns, np, nr) = (p.n_n.max(1), p.n_s, p.n_p.max(1), p.n_r.max(1));
        match self {
            Self::P2d(s) => {
                let th_n = s.cs_n.iter().map(|c| c[nr - 1]).sum::<f64>() / (nn as f64 * p.cs_max_n);
                let th_p = s.cs_p.iter().map(|c| c[nr - 1]).sum::<f64>() / (np as f64 * p.cs_max_p);
                let ce_n = s.ce[0..nn].iter().sum::<f64>() / nn as f64;
                let ce_p = s.ce[nn + ns..].iter().sum::<f64>() / np as f64;
                (th_n, th_p, ce_n, ce_p)
            }
            Self::Spme(s) => {
                let th_n = s.cs_n[nr - 1] / p.cs_max_n;
                let th_p = s.cs_p[nr - 1] / p.cs_max_p;
                let ce_n = s.ce[0..nn].iter().sum::<f64>() / nn as f64;
                let ce_p = s.ce[nn + ns..].iter().sum::<f64>() / np as f64;
                (th_n, th_p, ce_n, ce_p)
            }
        }
    }

    /// Cell open-circuit voltage $U_{\text{ocv}}(\bar{\theta}, T) = U_p - U_n$ [V] and
    /// entropic slope $\partial U / \partial T = \partial U_p / \partial T - \partial U_n / \partial T$ [V/K].
    pub fn ocv_and_dudt(&self) -> (f64, f64) {
        let p = self.params();
        let t = self.temp_k();
        let (th_n, th_p) = self.mean_stoich();
        let (u_n, du_n) = p.ocp_anode_at(th_n, t);
        let (u_p, du_p) = p.ocp_cathode_at(th_p, t);
        (u_p - u_n, du_p - du_n)
    }

    /// Instantaneous linearized cell polarization impedance $R_{\text{p2d}}(I, T)$ [Ω]:
    /// electrolyte ohmic + SEI film + linearized Butler–Volmer charge-transfer resistance.
    pub fn instantaneous_impedance_ohm(&self, i_discharge_a: f64) -> f64 {
        let p = self.params();
        let t = self.temp_k();
        let area = p.area_m2.max(1e-9);
        let i_app = i_discharge_a / area;
        let (th_n, th_p, ce_n, ce_p) = self.surface_state();
        let cs_s_n = (th_n * p.cs_max_n).clamp(1e-3, p.cs_max_n - 1e-3);
        let cs_s_p = (th_p * p.cs_max_p).clamp(1e-3, p.cs_max_p - 1e-3);

        let f_k = p.arrhenius_rxn(t);
        let ce_s = 0.5 * (ce_n + ce_p);
        let ke_n = p.electrolyte_conductivity(ce_n, t) * p.eps_e_n.powf(p.bruggeman);
        let ke_s = p.electrolyte_conductivity(ce_s, t) * p.eps_e_s.powf(p.bruggeman);
        let ke_p = p.electrolyte_conductivity(ce_p, t) * p.eps_e_p.powf(p.bruggeman);
        let r_e_ohm = p.l_n / (3.0 * ke_n) + p.l_s / ke_s + p.l_p / (3.0 * ke_p);

        let a_n = 3.0 * p.eps_s_n / p.r_s_n;
        let a_p = 3.0 * p.eps_s_p / p.r_s_p;
        let i0_n = FARADAY * p.k_n * f_k * (ce_n.max(1.0) * cs_s_n * (p.cs_max_n - cs_s_n)).max(1.0).sqrt();
        let i0_p = FARADAY * p.k_p * f_k * (ce_p.max(1.0) * cs_s_p * (p.cs_max_p - cs_s_p)).max(1.0).sqrt();
        let rt_f = R_GAS * t / FARADAY;
        let j0_n_tot = (i0_n * a_n * p.l_n).max(1e-9);
        let j0_p_tot = (i0_p * a_p * p.l_p).max(1e-9);
        let r_ct_n = rt_f / (j0_n_tot * j0_n_tot + 0.25 * i_app * i_app).sqrt();
        let r_ct_p = rt_f / (j0_p_tot * j0_p_tot + 0.25 * i_app * i_app).sqrt();

        let r_film_eff = match self {
            Self::P2d(_) => p.r_film_n / (a_n * p.l_n).max(1e-9) + p.r_film_p / (a_p * p.l_p).max(1e-9),
            Self::Spme(_) => p.r_film_n + p.r_film_p,
        };
        ((r_e_ohm + r_film_eff + r_ct_n + r_ct_p) / area).max(1e-6)
    }

    /// Non-mutating terminal voltage estimate $V_{\text{cell}}(I, T)$ [V] at the current solid/electrolyte
    /// state and cell temperature (used for `t = 0` DC operating point and temperature refreshes).
    pub fn voltage_estimate(&self, i_discharge_a: f64) -> f64 {
        let p = self.params();
        let t = self.temp_k();
        let area = p.area_m2.max(1e-9);
        let i_app = i_discharge_a / area;
        let (th_n, th_p, ce_n, ce_p) = self.surface_state();
        let cs_s_n = (th_n * p.cs_max_n).clamp(1e-3, p.cs_max_n - 1e-3);
        let cs_s_p = (th_p * p.cs_max_p).clamp(1e-3, p.cs_max_p - 1e-3);
        let (u_n, _) = p.ocp_anode_at(cs_s_n / p.cs_max_n, t);
        let (u_p, _) = p.ocp_cathode_at(cs_s_p / p.cs_max_p, t);

        let f_k = p.arrhenius_rxn(t);
        let a_n = 3.0 * p.eps_s_n / p.r_s_n;
        let a_p = 3.0 * p.eps_s_p / p.r_s_p;
        let j_n = i_app / (a_n * p.l_n * FARADAY);
        let j_p = -i_app / (a_p * p.l_p * FARADAY);
        let i0_n = FARADAY * p.k_n * f_k * (ce_n.max(1.0) * cs_s_n * (p.cs_max_n - cs_s_n)).max(1.0).sqrt();
        let i0_p = FARADAY * p.k_p * f_k * (ce_p.max(1.0) * cs_s_p * (p.cs_max_p - cs_s_p)).max(1.0).sqrt();
        let rt_f = R_GAS * t / FARADAY;
        let eta_n = 2.0 * rt_f * ((FARADAY * j_n) / (2.0 * i0_n)).asinh();
        let eta_p = 2.0 * rt_f * ((FARADAY * j_p) / (2.0 * i0_p)).asinh();

        let ce_s = 0.5 * (ce_n + ce_p);
        let ke_n = p.electrolyte_conductivity(ce_n, t) * p.eps_e_n.powf(p.bruggeman);
        let ke_s = p.electrolyte_conductivity(ce_s, t) * p.eps_e_s.powf(p.bruggeman);
        let ke_p = p.electrolyte_conductivity(ce_p, t) * p.eps_e_p.powf(p.bruggeman);
        let r_e_ohm = p.l_n / (3.0 * ke_n) + p.l_s / ke_s + p.l_p / (3.0 * ke_p);
        let dphi_e_conc = 2.0 * rt_f * (1.0 - p.t_plus) * (ce_p.max(1.0) / ce_n.max(1.0)).ln();
        let r_film_eff = match self {
            Self::P2d(_) => p.r_film_n / (a_n * p.l_n).max(1e-9) + p.r_film_p / (a_p * p.l_p).max(1e-9),
            Self::Spme(_) => p.r_film_n + p.r_film_p,
        };
        u_p - u_n + eta_p - eta_n - i_app * (r_e_ohm + r_film_eff) + dphi_e_conc
    }

    /// Advances the P2D/SPMe electrochemical PDE by `dt` [s] at applied discharge current density `i_app_a_m2` [A/m²].
    pub fn step(&mut self, i_app_a_m2: f64, dt: f64) -> Result<P2dStepOutput, String> {
        match self {
            Self::P2d(s) => s.step(i_app_a_m2, dt),
            Self::Spme(s) => Ok(s.step(i_app_a_m2, dt)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verify_colored_matches_dense_fd(mut solver: P2dBatterySolver, i_app: f64, dt: f64) {
        // Advance two steps so electrolyte concentration and potential profiles are non-uniform.
        solver.step(i_app, dt).expect("step 1");
        solver.step(i_app, dt).expect("step 2");

        let coeffs = solver.step_coeffs(solver.temp_k);
        let (nn, ns, np) = (solver.p.n_n, solver.p.n_s, solver.p.n_p);
        let nx = nn + ns + np;
        let rad_n = RadialOperator::new(solver.p.r_s_n, solver.p.d_s_n, solver.p.n_r, dt);
        let rad_p = RadialOperator::new(solver.p.r_s_p, solver.p.d_s_p, solver.p.n_r, dt);
        let cs_free_n: Vec<f64> = (0..nn).map(|i| rad_n.cs_free_surf(&solver.cs_n[i], dt)).collect();
        let cs_free_p: Vec<f64> = (0..np).map(|k| rad_p.cs_free_surf(&solver.cs_p[k], dt)).collect();
        let ce_old = solver.ce.clone();

        let n_z = 2 * nx + nn + np;
        let mut z = Vec::with_capacity(n_z);
        z.extend(solver.ce.iter().map(|&c| c.max(1.0e-26).ln()));
        z.extend_from_slice(&solver.phi_e);
        z.extend_from_slice(&solver.phi_s_n);
        z.extend_from_slice(&solver.phi_s_p);

        let (res, ce_base, jn_base, _, _) = solver.eval_residual(
            &z,
            &ce_old,
            &cs_free_n,
            &cs_free_p,
            &rad_n,
            &rad_p,
            &coeffs,
            i_app,
            dt,
            solver.temp_k,
        );

        // Reference full dense finite-difference Jacobian (one full eval_residual per column).
        let mut dense_ref = vec![0.0; n_z * n_z];
        for m in 0..n_z {
            let dz = 1e-6 * z[m].abs().max(1.0);
            let mut zp = z.clone();
            zp[m] += dz;
            let (rp, _, _, _, _) = solver.eval_residual(
                &zp,
                &ce_old,
                &cs_free_n,
                &cs_free_p,
                &rad_n,
                &rad_p,
                &coeffs,
                i_app,
                dt,
                solver.temp_k,
            );
            for r in 0..n_z {
                dense_ref[r * n_z + m] = (rp[r] - res[r]) / dz;
            }
        }

        // Colored + per-cell j_n-cached sparse Jacobian.
        let mut zp = vec![0.0; n_z];
        let mut ce_work = vec![0.0; nx];
        let mut jn_work = vec![0.0; nx];
        let mut rp = vec![0.0; n_z];
        let mut trips = Vec::new();
        solver
            .eval_jacobian_colored(
                &z,
                &ce_base,
                &jn_base,
                &res,
                &ce_old,
                &cs_free_n,
                &cs_free_p,
                &rad_n,
                &rad_p,
                &coeffs,
                i_app,
                dt,
                solver.temp_k,
                &mut zp,
                &mut ce_work,
                &mut jn_work,
                &mut rp,
                &mut trips,
            )
            .expect("colored Jacobian");

        let mut dense_colored = vec![0.0; n_z * n_z];
        for &(r, c, v) in &trips {
            dense_colored[r as usize * n_z + c as usize] += v;
        }

        let mut max_rel_err = 0.0_f64;
        for r in 0..n_z {
            for c in 0..n_z {
                let a = dense_ref[r * n_z + c];
                let b = dense_colored[r * n_z + c];
                let scale = a.abs().max(b.abs()).max(1.0);
                let rel = (a - b).abs() / scale;
                max_rel_err = max_rel_err.max(rel);
            }
        }
        assert!(
            max_rel_err < 1e-10,
            "colored/cached P2D Jacobian diverged from dense FD: max_rel_err = {max_rel_err:.3e}"
        );
    }

    #[test]
    fn colored_cached_jacobian_matches_dense_fd() {
        verify_colored_matches_dense_fd(P2dBatterySolver::new(LiIonCellParams::nmc_graphite()), 30.0, 5.0);
        verify_colored_matches_dense_fd(P2dBatterySolver::new(LiIonCellParams::lfp_graphite()), 25.0, 5.0);
        let mut p_cap = LiIonCellParams::nmc_graphite();
        p_cap.electrolyte_law = ElectrolyteTransportLaw::Capiglia1999;
        verify_colored_matches_dense_fd(P2dBatterySolver::new(p_cap), 30.0, 5.0);
        let mut p_vr = LiIonCellParams::nmc_graphite();
        p_vr.electrolyte_law = ElectrolyteTransportLaw::ValoenReimers2005;
        verify_colored_matches_dense_fd(P2dBatterySolver::new(p_vr), 30.0, 5.0);
    }
}

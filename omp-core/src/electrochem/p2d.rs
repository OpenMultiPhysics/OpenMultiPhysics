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
        }
    }

    pub fn lfp_graphite() -> Self {
        let mut p = Self::nmc_graphite();
        p.chemistry = LiIonChemistry::GraphiteLfp;
        p.cs_max_p = 22_806.0;
        p.theta_p0 = 0.05;
        p
    }

    /// Theoretical anode stoichiometric lithium capacity per unit area [A·s/m² = C/m²].
    pub fn theoretical_anode_c_m2(&self) -> f64 {
        self.eps_s_n * self.l_n * self.cs_max_n * FARADAY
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
        Self { p, ce, phi_e, phi_s_n, phi_s_p, cs_n, cs_p, temp_k, time_s: 0.0 }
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
        let k_rxn = if is_cathode { self.p.k_p } else { self.p.k_n };
        let r_film = if is_cathode { self.p.r_film_p } else { self.p.r_film_n };
        let ce_pos = ce.max(1.0e-30);
        let coeff = 0.5 * FARADAY / (R_GAS * temp_k);

        let eval_bv = |j_val: f64| -> (f64, f64, f64, f64) {
            let cs_s = (cs_free - gain * j_val).clamp(1.0e-3 * cs_max, 0.9999 * cs_max);
            let th = cs_s / cs_max;
            let (u_eq, dudt) = if is_cathode { self.p.ocp_cathode(th) } else { self.p.ocp_anode(th) };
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
        dx: &[f64],
        eps_e: &[f64],
        eps_s: &[f64],
        a_s: &[f64],
        i_app: f64,
        dt: f64,
        temp_k: f64,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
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
        let de_eff: Vec<f64> = eps_e.iter().map(|e| self.p.d_e0 * e.powf(self.p.bruggeman)).collect();
        let ke_eff: Vec<f64> = eps_e.iter().map(|e| self.p.kappa_e0 * e.powf(self.p.bruggeman)).collect();
        let kd_coeff = 2.0 * R_GAS * temp_k / FARADAY * (1.0 - self.p.t_plus);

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

        let sig_n_eff = self.p.sigma_s_n * eps_s[0].powf(self.p.bruggeman);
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

        let sig_p_eff = self.p.sigma_s_p * eps_s[nn + ns].powf(self.p.bruggeman);
        for k in 0..np {
            let idx = nn + ns + k;
            let f_l = if k > 0 { sig_p_eff * (psp[k] - psp[k - 1]) / dx[idx - 1] } else { 0.0 };
            let f_r = if k + 1 == np { -i_app } else { sig_p_eff * (psp[k + 1] - psp[k]) / dx[idx] };
            res[2 * nx + nn + k] = (f_r - f_l) - a_s[idx] * FARADAY * jn[idx] * dx[idx];
        }

        (res, jn, eta, dudt)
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
        let (dx, eps_e, eps_s, a_s) = self.grid();
        let (nn, ns, np) = (self.p.n_n, self.p.n_s, self.p.n_p);
        let nx = nn + ns + np;
        let rad_n = RadialOperator::new(self.p.r_s_n, self.p.d_s_n, self.p.n_r, dt);
        let rad_p = RadialOperator::new(self.p.r_s_p, self.p.d_s_p, self.p.n_r, dt);
        let cs_free_n: Vec<f64> = (0..nn).map(|i| rad_n.cs_free_surf(&self.cs_n[i], dt)).collect();
        let cs_free_p: Vec<f64> = (0..np).map(|k| rad_p.cs_free_surf(&self.cs_p[k], dt)).collect();
        let ce_old = self.ce.clone();

        let n_z = 2 * nx + nn + np;
        let mut z = Vec::with_capacity(n_z);
        z.extend(self.ce.iter().map(|&c| c.max(1.0e-26).ln()));
        z.extend_from_slice(&self.phi_e);
        z.extend_from_slice(&self.phi_s_n);
        z.extend_from_slice(&self.phi_s_p);

        let res_tol = 1e-9 + 1e-10 * i_app_a_m2.abs();
        let mut converged = false;
        let mut last_max_res = f64::INFINITY;
        for _ in 0..40 {
            let (res, _, _, _) = self.eval_residual(
                &z,
                &ce_old,
                &cs_free_n,
                &cs_free_p,
                &rad_n,
                &rad_p,
                &dx,
                &eps_e,
                &eps_s,
                &a_s,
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
                converged = true;
                break;
            }
            let mut trips = Vec::new();
            for m in 0..n_z {
                let dz = 1e-6 * z[m].abs().max(1.0);
                let mut zp = z.clone();
                zp[m] += dz;
                let (rp, _, _, _) = self.eval_residual(
                    &zp,
                    &ce_old,
                    &cs_free_n,
                    &cs_free_p,
                    &rad_n,
                    &rad_p,
                    &dx,
                    &eps_e,
                    &eps_s,
                    &a_s,
                    i_app_a_m2,
                    dt,
                    self.temp_k,
                );
                for r in 0..n_z {
                    let dr = (rp[r] - res[r]) / dz;
                    if !dr.is_finite() {
                        return Err("P2D Jacobian entry became non-finite".into());
                    }
                    if dr.abs() > 1e-30 {
                        trips.push((r as u32, m as u32, dr));
                    }
                }
            }
            let neg_res: Vec<f64> = res.iter().map(|v| -v).collect();
            let solver = DirectSolver::factor(n_z, &trips, false)?;
            let dz_step = solver.solve(&neg_res);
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
                let (r_try, _, _, _) = self.eval_residual(
                    &z_try,
                    &ce_old,
                    &cs_free_n,
                    &cs_free_p,
                    &rad_n,
                    &rad_p,
                    &dx,
                    &eps_e,
                    &eps_s,
                    &a_s,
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

        let (_, jn, eta, dudt) = self.eval_residual(
            &z,
            &ce_old,
            &cs_free_n,
            &cs_free_p,
            &rad_n,
            &rad_p,
            &dx,
            &eps_e,
            &eps_s,
            &a_s,
            i_app_a_m2,
            dt,
            self.temp_k,
        );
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
        let mut q_rxn = 0.0;
        let mut q_rev = 0.0;
        for i in 0..nx {
            q_rxn += a_s[i] * FARADAY * jn[i] * eta[i] * dx[i];
            q_rev += a_s[i] * FARADAY * jn[i] * self.temp_k * dudt[i] * dx[i];
        }
        let mut q_ohm = 0.0;
        let ke_eff: Vec<f64> = eps_e.iter().map(|e| self.p.kappa_e0 * e.powf(self.p.bruggeman)).collect();
        let kd_coeff = 2.0 * R_GAS * self.temp_k / FARADAY * (1.0 - self.p.t_plus);
        for i in 0..(nx - 1) {
            let dcx = 0.5 * (dx[i] + dx[i + 1]);
            let kh = 2.0 / (1.0 / ke_eff[i] + 1.0 / ke_eff[i + 1]);
            let i_e = -kh * (self.phi_e[i + 1] - self.phi_e[i]) / dcx + kh * kd_coeff * (z[i + 1] - z[i]) / dcx;
            q_ohm += i_e * i_e / kh * dcx;
        }
        let sig_n_eff = self.p.sigma_s_n * eps_s[0].powf(self.p.bruggeman);
        for i in 0..(nn - 1) {
            let is_n = -sig_n_eff * (self.phi_s_n[i + 1] - self.phi_s_n[i]) / dx[i];
            q_ohm += is_n * is_n / sig_n_eff * dx[i];
        }
        let sig_p_eff = self.p.sigma_s_p * eps_s[nn + ns].powf(self.p.bruggeman);
        for k in 0..(np - 1) {
            let is_p = -sig_p_eff * (self.phi_s_p[k + 1] - self.phi_s_p[k]) / dx[nn + ns + k];
            q_ohm += is_p * is_p / sig_p_eff * dx[nn + ns + k];
        }
        let heat_irrev_w_m2 = q_rxn + q_ohm;
        let heat_total_w_m2 = heat_irrev_w_m2 + q_rev;

        // Implicit lumped cell temperature update
        let c_th = self.p.c_th_area_j_m2_k.max(1.0);
        self.temp_k = (c_th / dt * self.temp_k + heat_total_w_m2 + self.p.h_cool_w_m2_k * self.p.t_ambient_k)
            / (c_th / dt + self.p.h_cool_w_m2_k);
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

    pub fn discharge_constant_current(
        &mut self,
        i_app_a_m2: f64,
        dt: f64,
        n_steps: usize,
        v_cutoff_v: f64,
    ) -> Result<P2dResult, String> {
        let mut steps = Vec::with_capacity(n_steps);
        for _ in 0..n_steps {
            let out = self.step(i_app_a_m2, dt)?;
            let v = out.voltage_v;
            steps.push(out);
            if v <= v_cutoff_v {
                break;
            }
        }
        Ok(P2dResult { steps, final_ce: self.ce.clone(), final_phi_e: self.phi_e.clone() })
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
        let rad_n = RadialOperator::new(self.p.r_s_n, self.p.d_s_n, self.p.n_r, dt);
        let rad_p = RadialOperator::new(self.p.r_s_p, self.p.d_s_p, self.p.n_r, dt);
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
        let de_eff: Vec<f64> = eps_e.iter().map(|e| self.p.d_e0 * e.powf(self.p.bruggeman)).collect();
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
        let (u_n, dudt_n) = self.p.ocp_anode(cs_s_n / self.p.cs_max_n);
        let (u_p, dudt_p) = self.p.ocp_cathode(cs_s_p / self.p.cs_max_p);

        let ce_n_mean = self.ce[0..nn].iter().sum::<f64>() / nn as f64;
        let ce_p_mean = self.ce[nn + ns..].iter().sum::<f64>() / np as f64;
        let i0_n = FARADAY * self.p.k_n * (ce_n_mean * cs_s_n * (self.p.cs_max_n - cs_s_n)).max(1.0).sqrt();
        let i0_p = FARADAY * self.p.k_p * (ce_p_mean * cs_s_p * (self.p.cs_max_p - cs_s_p)).max(1.0).sqrt();

        let rt_f = R_GAS * self.temp_k / FARADAY;
        let eta_n = 2.0 * rt_f * ((FARADAY * j_n) / (2.0 * i0_n)).asinh();
        let eta_p = 2.0 * rt_f * ((FARADAY * j_p) / (2.0 * i0_p)).asinh();

        let ke_n = self.p.kappa_e0 * self.p.eps_e_n.powf(self.p.bruggeman);
        let ke_s = self.p.kappa_e0 * self.p.eps_e_s.powf(self.p.bruggeman);
        let ke_p = self.p.kappa_e0 * self.p.eps_e_p.powf(self.p.bruggeman);
        let r_e_ohm = self.p.l_n / (3.0 * ke_n) + self.p.l_s / ke_s + self.p.l_p / (3.0 * ke_p);
        let dphi_e_conc = 2.0 * rt_f * (1.0 - self.p.t_plus) * (ce_p_mean / ce_n_mean.max(1.0)).ln();
        let dphi_e = -i_app_a_m2 * r_e_ohm + dphi_e_conc;

        let voltage_v = u_p - u_n + eta_p - eta_n + dphi_e - i_app_a_m2 * (self.p.r_film_n + self.p.r_film_p);
        let q_rev = i_app_a_m2 * self.temp_k * (dudt_n - dudt_p);
        let q_irrev = i_app_a_m2 * ((u_p - u_n) - voltage_v);
        let heat_total = q_irrev + q_rev;
        let c_th = self.p.c_th_area_j_m2_k.max(1.0);
        self.temp_k = (c_th / dt * self.temp_k + heat_total + self.p.h_cool_w_m2_k * self.p.t_ambient_k)
            / (c_th / dt + self.p.h_cool_w_m2_k);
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
}

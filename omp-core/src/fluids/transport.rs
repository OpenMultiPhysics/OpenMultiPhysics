//! Transport properties and surface tension of the pure fluids, following the published correlations cited per
//! fluid in [`super::data`] (implemented here from the papers; the coefficients are from CoolProp's fluid files, MIT
//! license, see `THIRD_PARTY_NOTICES.md`):
//!
//! * viscosity η = η₀(T) + η₀·B_η(T)·ρ_molar + Δη_h(T, ρ): dilute gas from a collision integral or a
//!   fitted rational function, Rainwater–Friend initial density dependence (Vogel et al. 1998), and a
//!   modified Batschinski–Hildebrand or rational higher-order term;
//! * thermal conductivity λ = λ₀(T) + Δλ_r(T, ρ) + Δλ_c(T, ρ) with the simplified Olchowy–Sengers
//!   critical enhancement (Olchowy & Sengers 1989; Perkins et al. 2013);
//! * water: IAPWS 2008 viscosity (Huber et al. 2009, J. Phys. Chem. Ref. Data 38:101) and IAPWS 2011
//!   conductivity (Huber et al. 2012, J. Phys. Chem. Ref. Data 41:033102), with their critical terms;
//! * carbon dioxide: Laesecke & Muzny (2017), J. Phys. Chem. Ref. Data 46:013107 (viscosity) and Huber
//!   et al. (2016), J. Phys. Chem. Ref. Data 45:013102 (conductivity);
//! * residual-entropy scaling (Bell, Purdue conference 2016) for the R-1233zd(E) viscosity, the model the
//!   coefficient set of that fluid is given for;
//! * extended corresponding states on propane (Huber, Laesecke & Perkins 2003, Ind. Eng. Chem. Res.
//!   42:3163) for the R-32 conductivity (fitted ψ and f_int) and, without fitted corrections (ψ = 1,
//!   modified Eucken f_int = 1.32·10⁻³), for fluids with no published correlation (R-1336mzz(Z)): an
//!   estimate (typically within 10–30 % for the liquid, better for the vapor).
//!
//! Surface tension: σ = Σ aᵢ(1 − T/T_c)^nᵢ (Mulero, Cachadiña & Parra 2012, J. Phys. Chem. Ref. Data
//! 41:043105), else the Brock–Bird corresponding-states estimate with Miller's Q (Poling, Prausnitz &
//! O'Connell 2001, The Properties of Gases and Liquids, 5th ed., Eq. 12-3.4/12-3.5), about ±5–10 %.

use super::coeffs::*;
use super::helmholtz;
use super::pure::PureFluid;
use std::f64::consts::PI;

/// Boltzmann constant of the Olchowy–Sengers critical enhancement (CODATA 2010 value) [J/K].
const K_B: f64 = 1.3806488e-23;

#[inline]
fn pw(x: f64, e: f64) -> f64 {
    if e == 0.0 {
        1.0
    } else if e.fract() == 0.0 && e.abs() < 64.0 {
        x.powi(e as i32)
    } else {
        x.powf(e)
    }
}

impl PureFluid {
    /// Dilute-gas viscosity of Chapman–Enskog theory with the Lennard-Jones collision integral of
    /// Neufeld, Janzen & Aziz (1972) [Pa·s].
    pub fn eta_kinetic(&self, t: f64) -> f64 {
        let ts = t / self.data.eps_k;
        let sigma_nm = self.data.sigma_eta * 1e9;
        let om = 1.16145 * ts.powf(-0.14874) + 0.52487 * (-0.77320 * ts).exp() + 2.16178 * (-2.43787 * ts).exp();
        26.692e-9 * (self.m * 1000.0 * t).sqrt() / (sigma_nm * sigma_nm * om)
    }

    /// Dilute-gas viscosity of Chung et al. (1988), Ind. Eng. Chem. Res. 27:671, Eqs. (6)–(10) without the
    /// polar and association corrections: Lennard-Jones σ = 0.809·V_c^(1/3), ε/k = T_c/1.2593, Neufeld's
    /// Ω*(T*) and the shape factor F_c = 1 − 0.2756·ω [Pa·s]. Within about ±5 % of the correlations of the
    /// refrigerants here (ammonia, strongly polar, −8 to −13 %).
    pub fn eta_chung_dilute(&self, t: f64) -> f64 {
        let sigma_nm = 0.809 / (self.data.rhom_red / 1000.0).powf(1.0 / 3.0);
        let ts = t * 1.2593 / self.t_red;
        let om = 1.16145 * ts.powf(-0.14874) + 0.52487 * (-0.77320 * ts).exp() + 2.16178 * (-2.43787 * ts).exp()
            - 6.435e-4 * ts.powf(0.14874) * (18.0323 * ts.powf(-0.76830) - 7.27371).sin();
        let fc = 1.0 - 0.2756 * self.data.acentric;
        26.692e-9 * (self.m * 1000.0 * t).sqrt() / (sigma_nm * sigma_nm * om) * fc
    }

    /// Dilute-gas viscosity η₀(T) of the fluid's correlation [Pa·s].
    pub fn viscosity_dilute(&self, t: f64) -> f64 {
        match &self.data.viscosity {
            Viscosity::Standard { dilute, .. } => match dilute {
                ViscDilute::CollisionIntegral { c, mfac, sigma_nm, eps_k, a, t: e } => {
                    let lt = (t / eps_k).ln();
                    let s: f64 = a.iter().zip(e.iter()).map(|(ai, ei)| ai * pw(lt, *ei)).sum();
                    c * (mfac * t).sqrt() / (sigma_nm * sigma_nm * s.exp())
                }
                ViscDilute::Rational { t_r, scale, n, np, m, mp } => {
                    let tr = t / t_r;
                    let num: f64 = n.iter().zip(np.iter()).map(|(a, e)| a * pw(tr, *e)).sum();
                    let den: f64 = m.iter().zip(mp.iter()).map(|(a, e)| a * pw(tr, *e)).sum();
                    scale * num / den
                }
                ViscDilute::PowersOfT { a, t: e } => a.iter().zip(e.iter()).map(|(ai, ei)| ai * pw(t, *ei)).sum(),
                ViscDilute::Co2Laesecke => {
                    // Laesecke & Muzny (2017), Eq. (4)
                    let a = [
                        1749.354893188350,
                        -369.069300007128,
                        5423856.34887691,
                        -2.21283852168356,
                        -269503.247933569,
                        73145.021531826,
                        5.34368649509278,
                    ];
                    let t3 = t.powf(1.0 / 3.0);
                    let den = a[0]
                        + a[1] * t.powf(1.0 / 6.0)
                        + a[2] * (a[3] * t3).exp()
                        + (a[4] + a[5] * t3) / t3.exp()
                        + a[6] * t.sqrt();
                    0.0010055 * t.sqrt() / den
                }
            },
            _ => self.eta_kinetic(t),
        }
    }

    /// Initial-density and higher-order viscosity η − η₀ of a `Standard` correlation [Pa·s].
    pub fn viscosity_background(&self, t: f64, rho: f64) -> f64 {
        let Viscosity::Standard { initial, higher, .. } = &self.data.viscosity else {
            return 0.0;
        };
        let rhom = rho / self.m;
        let mut eta = 0.0;
        if let Some(rf) = initial {
            let ts = t / rf.eps_k;
            let bs: f64 = rf.b.iter().zip(rf.t.iter()).map(|(b, e)| b * pw(ts, *e)).sum();
            eta += self.viscosity_dilute(t) * rf.scale * bs * rhom;
        }
        eta += match higher {
            ViscHigher::None => 0.0,
            ViscHigher::Mbh(h) => {
                let (delta, tau) = (rhom / h.rhom_r, h.t_r / t);
                let mut s = 0.0;
                for i in 0..h.a.len() {
                    s += h.a[i] * pw(delta, h.d1[i]) * pw(tau, h.t1[i]) * (h.gamma[i] * pw(delta, h.l[i])).exp();
                }
                let mut ff = 0.0;
                for i in 0..h.f.len() {
                    ff += h.f[i] * pw(delta, h.d2[i]) * pw(tau, h.t2[i]);
                }
                let num: f64 = h.g.iter().zip(h.h.iter()).map(|(g, e)| g * pw(tau, *e)).sum();
                let den: f64 = h.p.iter().zip(h.q.iter()).map(|(p, e)| p * pw(tau, *e)).sum();
                let d0 = num / den;
                s + ff * (1.0 / (d0 - delta) - 1.0 / d0)
            }
            ViscHigher::Rational { t_r, rhom_r, pt, pd, c, ct, cd, q, qt, qd } => {
                let (tau, delta) = (t / t_r, rhom / rhom_r);
                let num: f64 = (0..c.len()).map(|i| c[i] * pw(tau, ct[i]) * pw(delta, cd[i])).sum();
                let den: f64 = if q.is_empty() {
                    1.0
                } else {
                    (0..q.len()).map(|i| q[i] * pw(tau, qt[i]) * pw(delta, qd[i])).sum()
                };
                1e-6 * pw(tau, *pt) * pw(delta, *pd) * num / den
            }
            ViscHigher::Co2Laesecke => {
                // Laesecke & Muzny (2017), Eqs. (8)–(9)
                let (c1, c2, gamma) = (0.360603235428487, 0.121550806591497, 8.06282737481277);
                let (tt, rho_tl) = (self.t_triple, 1178.53);
                let (tr, rr) = (t / tt, rho / rho_tl);
                let eta_tl =
                    rho_tl.powf(2.0 / 3.0) * (self.data.r_u * tt).sqrt() / (self.m.powf(1.0 / 6.0) * 84446887.43579945);
                eta_tl * (c1 * tr * rr.powi(3) + (rr * rr + rr.powf(gamma)) / (tr - c2))
            }
        };
        eta
    }

    /// Dynamic viscosity [Pa·s] at T [K] and ρ [kg/m³] (single-phase state).
    pub fn viscosity(&self, t: f64, rho: f64) -> Result<f64, String> {
        if !(t > 0.0 && rho > 0.0) {
            return Err(format!("{}: viscosity at T = {t} K, ρ = {rho} kg/m³", self.data.name));
        }
        Ok(match &self.data.viscosity {
            Viscosity::Standard { .. } => self.viscosity_dilute(t) + self.viscosity_background(t, rho),
            Viscosity::WaterIapws2008 => self.water_viscosity(t, rho),
            Viscosity::EntropyScaling { c, c_liq, c_vap, rhosr_crit, x_cross } => {
                let ar = self.alphar(t, rho);
                let tau = self.t_red / t;
                let x = rho / self.m * self.data.r_u * (tau * ar.t - ar.a) / rhosr_crit;
                let psi = 1.0 / (1.0 + (-100.0 * (x - x_cross)).exp());
                let fl = c_liq[0] + x * (c_liq[1] + x * (c_liq[2] + x * c_liq[3]));
                let fv = c_vap[0] + x * (c_vap[1] + x * (c_vap[2] + x * c_vap[3]));
                let es_ref = (psi * fl + (1.0 - psi) * fv).exp();
                (1.0 + c * (es_ref - 1.0)) * self.eta_kinetic(t)
            }
            Viscosity::Ecs { psi, psi_t, psi_rhom_r } => {
                // Huber, Laesecke & Perkins (2003), Eqs. (9)–(12): η = η*(T) + Δη₀(T₀, ρ₀·ψ)·F_η,
                // F_η = √f·h^(−2/3)·√(M/M₀), f = T/T₀, h = ρ₀/ρ (molar)
                let r0 = super::pure_fluid("R290")?;
                let (t0, rhom0) = self.conformal_state_or_simple(r0, t, rho);
                let rhom = rho / self.m;
                let ps: f64 = psi.iter().zip(psi_t.iter()).map(|(a, e)| a * pw(rhom / psi_rhom_r, *e)).sum();
                let (f, h) = (t / t0, rhom0 / rhom);
                let resid = r0.viscosity_background(t0, rhom0 * ps * r0.m);
                self.eta_kinetic(t) + resid * f.sqrt() * h.powf(-2.0 / 3.0) * (self.m / r0.m).sqrt()
            }
            Viscosity::None => self.viscosity_ecs_estimate(t, rho)?,
        })
    }

    /// Viscosity [Pa·s] by extended corresponding states on propane without fitted corrections (ψ = 1;
    /// Chung et al. 1988 Lennard-Jones parameters for the dilute gas where none are published): the model of
    /// fluids without a correlation, available for every fluid to judge its accuracy.
    pub fn viscosity_ecs_estimate(&self, t: f64, rho: f64) -> Result<f64, String> {
        let r0 = super::pure_fluid("R290")?;
        let (t0, rhom0) = self.conformal_state_or_simple(r0, t, rho);
        let f = t / t0;
        let h = rhom0 / (rho / self.m);
        let resid = r0.viscosity_background(t0, rhom0 * r0.m);
        Ok(self.eta_chung_dilute(t) + resid * f.sqrt() * h.powf(-2.0 / 3.0) * (self.m / r0.m).sqrt())
    }

    /// Thermal conductivity [W/(m·K)] by extended corresponding states on propane without fitted
    /// corrections (ψ = 1, modified Eucken f_int = 1.32·10⁻³, universal Olchowy–Sengers constants).
    pub fn conductivity_ecs_estimate(&self, t: f64, rho: f64) -> Result<f64, String> {
        self.conductivity_ecs(t, rho, &[1.32e-3], &[0.0], 1.0, &[1.0], &[0.0], 1.0, &OlchowySengers::DEFAULT, true)
    }

    /// The conformal state of [`Self::conformal_state`], or where that has no solution (saturated vapor
    /// mapped into the reference fluid's dome, where the conformal-state equations have no solution) the simple
    /// corresponding state T₀ = T·T_c0/T_c, ρ₀ = ρ·ρ_c0/ρ_c (shape factors 1).
    pub fn conformal_state_or_simple(&self, r0: &PureFluid, t: f64, rho: f64) -> (f64, f64) {
        self.conformal_state(r0, t, rho)
            .unwrap_or((t * r0.tc / self.tc, rho / self.m * r0.data.rhom_c / self.data.rhom_c))
    }

    /// The state (T₀ [K], ρ₀ [mol/m³]) of the reference fluid with the same residual Helmholtz energy and
    /// compressibility factor as this fluid at (T, ρ) (conformal state of extended corresponding states).
    pub fn conformal_state(&self, r0: &PureFluid, t: f64, rho: f64) -> Result<(f64, f64), String> {
        let ar = self.alphar(t, rho);
        let delta = rho / self.rho_red;
        let z = 1.0 + delta * ar.d;
        let target = ar.a;
        let (rr0, tr0) = (r0.data.rhom_red, r0.t_red);
        let mut t0 = t * r0.tc / self.tc;
        let mut rm = rho / self.m * r0.data.rhom_c / self.data.rhom_c;
        let res = |t0: f64, rm: f64| -> (f64, f64, helmholtz::Derivs) {
            let a = helmholtz::residual(r0.data.alphar, tr0 / t0, rm / rr0);
            (a.a - target, 1.0 + rm / rr0 * a.d - z, a)
        };
        let (mut r1, mut r2, mut a) = res(t0, rm);
        for _ in 0..60 {
            let norm = (r1 * r1 + r2 * r2).sqrt();
            if norm < 1e-11 {
                return Ok((t0, rm));
            }
            let d = rm / rr0;
            let dtau = -tr0 / (t0 * t0);
            let j00 = a.t * dtau;
            let j01 = a.d / rr0;
            let j10 = d * a.dt * dtau;
            let j11 = (d * a.dd + a.d) / rr0;
            let det = j00 * j11 - j01 * j10;
            if !det.is_finite() || det == 0.0 {
                break;
            }
            let dt = (-r1 * j11 + r2 * j01) / det;
            let dr = (-r2 * j00 + r1 * j10) / det;
            let mut frac = 1.0;
            let mut improved = false;
            while frac > 1e-3 {
                let (tn, rn) = (t0 + frac * dt, rm + frac * dr);
                if tn > 0.0 && rn > 0.0 {
                    let (n1, n2, an) = res(tn, rn);
                    if (n1 * n1 + n2 * n2).sqrt() <= norm {
                        t0 = tn;
                        rm = rn;
                        r1 = n1;
                        r2 = n2;
                        a = an;
                        improved = true;
                        break;
                    }
                }
                frac *= 0.5;
            }
            if !improved {
                break;
            }
        }
        if (r1 * r1 + r2 * r2).sqrt() < 1e-8 {
            return Ok((t0, rm));
        }
        Err(format!("{}: conformal state on {} at {t} K, {rho} kg/m³ did not converge", self.data.name, r0.data.name))
    }

    /// Simplified Olchowy–Sengers critical enhancement of the conductivity [W/(m·K)].
    fn olchowy_sengers(&self, os: &OlchowySengers, t: f64, rho: f64, eta: f64) -> f64 {
        let (tc, rhoc, pc) = (self.t_red, self.data.rhom_red, self.pc);
        let ru = self.data.r_u;
        let rhom = rho / self.m;
        let delta = rhom / rhoc;
        let ar = self.alphar(t, rho);
        let dp_drho = ru * t * (1.0 + 2.0 * delta * ar.d + delta * delta * ar.dd);
        let x = pc / (rhoc * rhoc) * rhom / dp_drho;
        let t_ref = if os.t_ref > 0.0 { os.t_ref } else { 1.5 * tc };
        let ar_ref = helmholtz::residual(self.data.alphar, tc / t_ref, delta);
        let dp_drho_ref = ru * t_ref * (1.0 + 2.0 * delta * ar_ref.d + delta * delta * ar_ref.dd);
        let x_ref = pc / (rhoc * rhoc) * rhom / dp_drho_ref * t_ref / t;
        let num = x - x_ref;
        if !(num > 10.0 * f64::EPSILON) {
            return 0.0;
        }
        let zeta = os.zeta0 * (num / os.big_gamma).powf(os.nu / os.gamma);
        let st = self.props_single(t, rho);
        let (cp, cv) = (st.cp * self.m, st.cv * self.m);
        let qz = zeta * os.qd;
        let om = 2.0 / PI * ((cp - cv) / cp * qz.atan() + cv / cp * qz);
        let om0 = 2.0 / PI * (1.0 - (-1.0 / (1.0 / qz + qz * qz / (3.0 * delta * delta))).exp());
        rhom * cp * os.r0 * K_B * t / (6.0 * PI * eta * zeta) * (om - om0)
    }

    /// Residual conductivity Σ Bᵢ τ^tᵢ δ^dᵢ of a `Standard` correlation [W/(m·K)].
    fn conductivity_residual(&self, t: f64, rho: f64) -> f64 {
        match &self.data.conductivity {
            Conductivity::Standard { residual: r, .. } => {
                let (tau, delta) = (r.t_r / t, rho / r.rho_r);
                (0..r.b.len()).map(|i| r.b[i] * pw(tau, r.t[i]) * pw(delta, r.d[i])).sum()
            }
            _ => 0.0,
        }
    }

    /// Thermal conductivity [W/(m·K)] at T [K] and ρ [kg/m³] (single-phase state).
    pub fn conductivity(&self, t: f64, rho: f64) -> Result<f64, String> {
        if !(t > 0.0 && rho > 0.0) {
            return Err(format!("{}: conductivity at T = {t} K, ρ = {rho} kg/m³", self.data.name));
        }
        match &self.data.conductivity {
            Conductivity::Standard { dilute, critical, .. } => {
                let l0 = match dilute {
                    CondDilute::Rational { t_r, a, n, b, m } => {
                        let tr = t / t_r;
                        let num: f64 = a.iter().zip(n.iter()).map(|(ai, e)| ai * pw(tr, *e)).sum();
                        let den: f64 = b.iter().zip(m.iter()).map(|(bi, e)| bi * pw(tr, *e)).sum();
                        num / den
                    }
                    CondDilute::Co2Huber2016 => {
                        let tau = self.t_red / t;
                        let l = [0.0151874307, 0.0280674040, 0.0228564190, -0.00741624210];
                        tau.powf(-0.5) / (l[0] + l[1] * tau + l[2] * tau * tau + l[3] * tau * tau * tau) / 1000.0
                    }
                };
                let lr = self.conductivity_residual(t, rho);
                let lc = match critical {
                    Some(os) => self.olchowy_sengers(os, t, rho, self.viscosity(t, rho)?),
                    None => 0.0,
                };
                Ok(l0 + lr + lc)
            }
            Conductivity::WaterIapws2011 => Ok(self.water_conductivity(t, rho)),
            Conductivity::Ecs(e) => self.conductivity_ecs(
                t,
                rho,
                e.f_int,
                e.f_int_t,
                e.f_int_tr,
                e.psi,
                e.psi_t,
                e.psi_rhom_r,
                &e.critical,
                false,
            ),
            Conductivity::None => self.conductivity_ecs_estimate(t, rho),
        }
    }

    fn conductivity_ecs(
        &self,
        t: f64,
        rho: f64,
        fi: &[f64],
        fi_t: &[f64],
        fi_tr: f64,
        psi_a: &[f64],
        psi_t: &[f64],
        psi_r: f64,
        os: &OlchowySengers,
        chung: bool,
    ) -> Result<f64, String> {
        let r0 = super::pure_fluid("R290")?;
        let rhom = rho / self.m;
        let psi: f64 = psi_a.iter().zip(psi_t.iter()).map(|(a, e)| a * pw(rhom / psi_r, *e)).sum();
        let fint: f64 = fi.iter().zip(fi_t.iter()).map(|(a, e)| a * pw(t / fi_tr, *e)).sum();
        let eta0 = if chung { self.eta_chung_dilute(t) } else { self.eta_kinetic(t) } * 1e6; // µPa·s
        let a0 = self.alpha0(t, rho);
        let tau = self.t_red / t;
        let cp0 = self.r * (1.0 - tau * tau * a0.tt);
        let l_int = fint * eta0 * (cp0 - 2.5 * self.r) / 1e3;
        let l_dil = 15.0e-3 / 4.0 * (self.r / 1000.0) * eta0;
        let (t0, rm0) = self.conformal_state_or_simple(r0, t, rho);
        let f = t / t0;
        let h = rm0 / rhom;
        let l_res = r0.conductivity_residual(t0, rm0 * psi * r0.m);
        let big_f = f.sqrt() * h.powf(-2.0 / 3.0) * (r0.m / self.m).sqrt();
        let l_crit = self.olchowy_sengers(os, t, rho, self.viscosity(t, rho)?);
        Ok(l_int + l_dil + l_res * big_f + l_crit)
    }

    /// IAPWS 2008 viscosity of water with the critical enhancement [Pa·s].
    fn water_viscosity(&self, t: f64, rho: f64) -> f64 {
        let (tstar, rhostar, pstar) = (647.096, 322.0, 22.064e6);
        let (tb, rb) = (t / tstar, rho / rhostar);
        let (mu0, mu1) = water_visc_helper(tb, rb);
        let (x_mu, qc, qd, nu, gamma, zeta_0, lambda_0, tbar_r) =
            (0.068, 1.0 / 1.9, 1.0 / 1.1, 0.630, 1.239, 0.13, 0.06, 1.5);
        let rw = self.r;
        let ar = self.alphar(t, rho);
        let delta = rb;
        let drhodp = 1.0 / (rw * t * (1.0 + 2.0 * delta * ar.d + delta * delta * ar.dd));
        let drb = pstar / rhostar * drhodp;
        let arr = helmholtz::residual(self.data.alphar, 1.0 / tbar_r, delta);
        let drhodp_r = 1.0 / (rw * tbar_r * tstar * (1.0 + 2.0 * rb * arr.d + delta * delta * arr.dd));
        let drb_r = pstar / rhostar * drhodp_r;
        let dchi = (rb * (drb - drb_r * tbar_r / tb)).max(0.0);
        let zeta = zeta_0 * (dchi / lambda_0).powf(nu / gamma);
        let y = if zeta < 0.3817016416 {
            0.2 * qc
                * zeta
                * (qd * zeta).powi(5)
                * (1.0 - qc * zeta + (qc * zeta).powi(2) - 765.0 / 504.0 * (qd * zeta).powi(2))
        } else {
            let psi_d = (1.0 + (qd * zeta).powi(2)).powf(-0.5).acos();
            let w = ((qc * zeta - 1.0) / (qc * zeta + 1.0)).abs().sqrt() * (psi_d / 2.0).tan();
            let l = if qc * zeta > 1.0 { ((1.0 + w) / (1.0 - w)).ln() } else { 2.0 * w.abs().atan() };
            (3.0 * psi_d).sin() / 12.0 - 1.0 / (4.0 * qc * zeta) * (2.0 * psi_d).sin()
                + 1.0 / (qc * zeta).powi(2) * (1.0 - 1.25 * (qc * zeta).powi(2)) * psi_d.sin()
                - 1.0 / (qc * zeta).powi(3)
                    * ((1.0 - 1.5 * (qc * zeta).powi(2)) * psi_d - ((qc * zeta).powi(2) - 1.0).abs().powf(1.5) * l)
        };
        let mu2 = (x_mu * y).exp();
        mu0 * mu1 * mu2 / 1e6
    }

    /// IAPWS 2011 thermal conductivity of water with the critical enhancement [W/(m·K)].
    fn water_conductivity(&self, t: f64, rho: f64) -> f64 {
        const L: [[f64; 6]; 5] = [
            [1.60397357, -0.646013523, 0.111443906, 0.102997357, -0.0504123634, 0.00609859258],
            [2.33771842, -2.78843778, 1.53616167, -0.463045512, 0.0832827019, -0.00719201245],
            [2.19650529, -4.54580785, 3.55777244, -1.40944978, 0.275418278, -0.0205938816],
            [-1.21051378, 1.60812989, -0.621178141, 0.0716373224, 0.0, 0.0],
            [-2.7203370, 4.57586331, -3.18369245, 1.1168348, -0.19268305, 0.012913842],
        ];
        let (tstar, rhostar, pstar, lambdastar, mustar) = (647.096, 322.0, 22064000.0, 1e-3, 1e-6);
        let r = 461.51805;
        let (tb, rb) = (t / tstar, rho / rhostar);
        let l0 = tb.sqrt()
            / (2.443221e-3 + 1.323095e-2 / tb + 6.770357e-3 / tb.powi(2) - 3.454586e-3 / tb.powi(3)
                + 4.096266e-4 / tb.powi(4));
        let mut sum = 0.0;
        for (i, row) in L.iter().enumerate() {
            for (j, lij) in row.iter().enumerate() {
                sum += lij * (1.0 / tb - 1.0).powi(i as i32) * (rb - 1.0).powi(j as i32);
            }
        }
        let l1 = (rb * sum).exp();
        let (nu, big_gamma, gamma, xi_0, lambda_0, tr_bar, qd_bar) =
            (0.630, 177.8514, 1.239, 0.13, 0.06, 1.5, 1.0 / 0.4);
        let delta = rho / self.rho_red;
        let ar = self.alphar(t, rho);
        let drhodp = 1.0 / (r * t * (1.0 + 2.0 * rb * ar.d + rb * rb * ar.dd));
        let drb = pstar / rhostar * drhodp;
        let arr = helmholtz::residual(self.data.alphar, 1.0 / tr_bar, delta);
        let drhodp_r = 1.0 / (r * tr_bar * tstar * (1.0 + 2.0 * rb * arr.d + delta * delta * arr.dd));
        let drb_r = pstar / rhostar * drhodp_r;
        let st = self.props_single(t, rho);
        let mubar = self.water_viscosity(t, rho) / mustar;
        let dchi = rb * (drb - drb_r * tr_bar / tb);
        let xi = if dchi < 0.0 { 0.0 } else { xi_0 * (dchi / lambda_0).powf(nu / gamma) };
        let y = qd_bar * xi;
        let kappa = st.cp / st.cv;
        let z = if y < 1.2e-7 {
            0.0
        } else {
            2.0 / (PI * y)
                * (((1.0 - 1.0 / kappa) * y.atan() + y / kappa)
                    - (1.0 - (-1.0 / (1.0 / y + y * y / 3.0 / (rb * rb))).exp()))
        };
        let l2 = big_gamma * rb * (st.cp / r) * tb / mubar * z;
        (l0 * l1 + l2) * lambdastar
    }

    /// Surface tension [N/m] of the saturated liquid at T [K] (0 at and above T_c).
    pub fn surface_tension(&self, t: f64) -> Result<f64, String> {
        if let Some(st) = &self.data.surface_tension {
            let th = 1.0 - t / st.tc;
            if th <= 0.0 {
                return Ok(0.0);
            }
            return Ok(st.a.iter().zip(st.n.iter()).map(|(a, n)| a * th.powf(*n)).sum());
        }
        self.surface_tension_estimate(t)
    }

    /// Surface tension [N/m] by the Brock–Bird corresponding-states method with Miller's Q:
    /// σ [mN/m] = p_c^(2/3)·T_c^(1/3)·Q·(1 − T_r)^(11/9), p_c in bar, Q = 0.1196·(1 + T_br·ln(p_c/1.01325)/
    /// (1 − T_br)) − 0.279 (the model of fluids without a fitted correlation).
    pub fn surface_tension_estimate(&self, t: f64) -> Result<f64, String> {
        let th = 1.0 - t / self.tc;
        if th <= 0.0 {
            return Ok(0.0);
        }
        let tb = self.sat_p(101325.0)?.t;
        let pcb = self.pc / 1e5;
        let tbr = tb / self.tc;
        let q = 0.1196 * (1.0 + tbr * (pcb / 1.01325).ln() / (1.0 - tbr)) - 0.279;
        Ok(1e-3 * pcb.powf(2.0 / 3.0) * self.tc.powf(1.0 / 3.0) * q * th.powf(11.0 / 9.0))
    }

    /// Whether the transport properties come from a fluid-specific correlation (false: corresponding-states
    /// estimate without fitted corrections) and whether the surface tension has a fitted correlation.
    pub fn transport_fitted(&self) -> (bool, bool, bool) {
        (
            !matches!(self.data.viscosity, Viscosity::None),
            !matches!(self.data.conductivity, Conductivity::None),
            self.data.surface_tension.is_some(),
        )
    }

    /// Prandtl number c_p·η/λ at (T, ρ).
    pub fn prandtl(&self, t: f64, rho: f64) -> Result<f64, String> {
        let st = self.props_single(t, rho);
        Ok(st.cp * self.viscosity(t, rho)? / self.conductivity(t, rho)?)
    }
}

/// Dilute and finite-density factors μ̄₀ [µPa·s], μ̄₁ of the IAPWS 2008 water viscosity.
fn water_visc_helper(tb: f64, rb: f64) -> (f64, f64) {
    let mu0 = 100.0 * tb.sqrt() / (1.67752 + 2.20462 / tb + 0.6366564 / tb.powi(2) - 0.241605 / tb.powi(3));
    let mut h = [[0.0f64; 7]; 6];
    h[0][0] = 5.20094e-1;
    h[1][0] = 8.50895e-2;
    h[2][0] = -1.08374;
    h[3][0] = -2.89555e-1;
    h[0][1] = 2.22531e-1;
    h[1][1] = 9.99115e-1;
    h[2][1] = 1.88797;
    h[3][1] = 1.26613;
    h[5][1] = 1.20573e-1;
    h[0][2] = -2.81378e-1;
    h[1][2] = -9.06851e-1;
    h[2][2] = -7.72479e-1;
    h[3][2] = -4.89837e-1;
    h[4][2] = -2.57040e-1;
    h[0][3] = 1.61913e-1;
    h[1][3] = 2.57399e-1;
    h[0][4] = -3.25372e-2;
    h[3][4] = 6.98452e-2;
    h[4][5] = 8.72102e-3;
    h[3][6] = -4.35673e-3;
    h[5][6] = -5.93264e-4;
    let mut sum = 0.0;
    for (i, row) in h.iter().enumerate() {
        for (j, hij) in row.iter().enumerate() {
            sum += (1.0 / tb - 1.0).powi(i as i32) * hij * (rb - 1.0).powi(j as i32);
        }
    }
    (mu0, (rb * sum).exp())
}

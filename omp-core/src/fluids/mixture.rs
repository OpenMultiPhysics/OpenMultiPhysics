//! Multi-fluid Helmholtz-energy mixture model and the phase equilibrium of mixtures at fixed overall
//! composition (zeotropic refrigerant blends with temperature glide).
//!
//! Model (Kunz & Wagner 2012, J. Chem. Eng. Data 57:3032, "GERG-2008", Sec. 7; Lemmon & Jacobsen 1999;
//! the multi-fluid mixture formulation), molar basis, x the mole fractions:
//!
//! α(τ, δ, x) = Σᵢ xᵢ·(α⁰ᵢ(ρ, T) + ln xᵢ) + Σᵢ xᵢ·αʳᵢ(τ, δ) + Σᵢ<ⱼ xᵢxⱼ·Fᵢⱼ·αʳᵢⱼ(τ, δ),
//! τ = T_r(x)/T, δ = ρ·v_r(x), with the reducing functions
//! Y_r(x) = Σᵢ xᵢ²·Y_c,i + Σᵢ<ⱼ 2xᵢxⱼ·βᵢⱼγᵢⱼ·(xᵢ + xⱼ)/(βᵢⱼ²xᵢ + xⱼ)·Y_c,ij,
//! T_c,ij = (T_c,i·T_c,j)^½, v_c,ij = ⅛·(v_c,i^⅓ + v_c,j^⅓)³ (the reducing states of the pure-fluid EOS),
//! the pure-fluid ideal parts α⁰ᵢ at the component's own reduced variables, and the binary parameters
//! β_T, γ_T, β_v, γ_v, F and the departure functions (coefficients from CoolProp's mixture files, MIT license; Bell & Lemmon 2016,
//! J. Chem. Eng. Data 61:3752).
//!
//! Fugacity coefficients (Kunz & Wagner 2012, Table B4): ln φᵢ = ∂(nαʳ)/∂nᵢ − ln Z with
//! n(∂αʳ/∂nᵢ) = δαʳ_δ·(1 + n(∂v_r/∂nᵢ)/v_r) + τ·αʳ_τ·n(∂T_r/∂nᵢ)/T_r + αʳ_xᵢ − Σₖ xₖ·αʳ_xₖ,
//! n(∂Y_r/∂nᵢ) = ∂Y_r/∂xᵢ − Σₖ xₖ·∂Y_r/∂xₖ (the x treated as independent).
//!
//! Phase equilibrium at pressure p and molar vapor fraction β (bubble point β = 0, dew point β = 1):
//! Newton on ln Kᵢ and ln T with the equal-fugacity conditions ln Kᵢ = ln φᵢ^L − ln φᵢ^V and the
//! Rachford–Rice condition Σ zᵢ(Kᵢ − 1)/(1 + β(Kᵢ − 1)) = 0 (Michelsen & Mollerup 2007, Ch. 10), started
//! from Wilson's K-factors or a neighbouring solution. Mass-based quality and properties are reported,
//! with each component's reference state of h and s (IIR) carried over.

use super::coeffs::{BinaryPair, Residual};
use super::helmholtz::{self, Derivs};
use super::pure::PureFluid;

/// A mixture of pure fluids with fixed nominal composition.
#[derive(Debug)]
pub struct Mixture {
    pub name: String,
    pub comps: Vec<&'static PureFluid>,
    /// nominal (overall) mole fractions
    pub z: Vec<f64>,
    /// molar masses of the components [kg/mol]
    pub mw: Vec<f64>,
    // reducing temperatures and volumes of the components and their binary combinations, and the
    // binary parameters (oriented to the component order), dense N×N for i < j
    tc: Vec<f64>,
    vc: Vec<f64>,
    tcij: Vec<Vec<f64>>,
    vcij: Vec<Vec<f64>>,
    bt: Vec<Vec<f64>>,
    gt: Vec<Vec<f64>>,
    bv: Vec<Vec<f64>>,
    gv: Vec<Vec<f64>>,
    fij: Vec<Vec<f64>>,
    dep: Vec<Vec<&'static [Residual]>>,
    /// critical point estimate of the nominal composition (T [K], p [Pa], ρ [mol/m³]): the end of the
    /// bubble line traced in pressure (see [`Mixture::critical_estimate`])
    pub crit: Option<(f64, f64, f64)>,
}

/// Properties of a single-phase state of given composition (mass basis).
#[derive(Clone, Copy, Debug)]
pub struct MixProps {
    pub t: f64,
    pub p: f64,
    /// mass density [kg/m³] and molar density [mol/m³]
    pub rho: f64,
    pub rhom: f64,
    pub h: f64,
    pub s: f64,
    pub cv: f64,
    pub cp: f64,
    pub w: f64,
}

/// A two-phase equilibrium state at fixed overall composition.
#[derive(Clone, Debug)]
pub struct Equilibrium {
    pub t: f64,
    pub p: f64,
    /// molar and mass vapor fractions
    pub beta: f64,
    pub q: f64,
    /// liquid and vapor compositions (mole fractions)
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// the coexisting phases
    pub liq: MixProps,
    pub vap: MixProps,
    /// overall specific enthalpy [J/kg], entropy [J/(kg·K)] and volume [m³/kg]
    pub h: f64,
    pub s: f64,
    pub v: f64,
}

fn norm(x: &[f64]) -> Vec<f64> {
    let s: f64 = x.iter().sum();
    x.iter().map(|v| v / s).collect()
}

/// f = xᵢxⱼ(xᵢ + xⱼ)/(β²xᵢ + xⱼ) and its derivatives with respect to xᵢ and xⱼ (x independent).
fn fbeta(xi: f64, xj: f64, b: f64) -> (f64, f64, f64) {
    let d = b * b * xi + xj;
    if d.abs() < 1e-300 {
        return (0.0, 0.0, 0.0);
    }
    let s = xi + xj;
    let f = xi * xj * s / d;
    let di = xj * s / d + xi * xj / d - xi * xj * s * b * b / (d * d);
    let dj = xi * s / d + xi * xj / d - xi * xj * s / (d * d);
    (f, di, dj)
}

impl Mixture {
    /// The mixture of `comps` with mole fractions `z` and the binary parameters of `pairs`.
    pub fn new(
        name: &str,
        comps: Vec<&'static PureFluid>,
        z: Vec<f64>,
        pairs: &'static [BinaryPair],
    ) -> Result<Mixture, String> {
        let n = comps.len();
        if n < 2 || z.len() != n {
            return Err(format!("{name}: a mixture needs at least two components and one mole fraction each"));
        }
        let tc: Vec<f64> = comps.iter().map(|c| c.t_red).collect();
        let vc: Vec<f64> = comps.iter().map(|c| 1.0 / c.data.rhom_red).collect();
        let mut m = Mixture {
            name: name.to_string(),
            mw: comps.iter().map(|c| c.m).collect(),
            z: norm(&z),
            tcij: vec![vec![0.0; n]; n],
            vcij: vec![vec![0.0; n]; n],
            bt: vec![vec![1.0; n]; n],
            gt: vec![vec![1.0; n]; n],
            bv: vec![vec![1.0; n]; n],
            gv: vec![vec![1.0; n]; n],
            fij: vec![vec![0.0; n]; n],
            dep: vec![vec![&[][..]; n]; n],
            tc,
            vc,
            comps,
            crit: None,
        };
        for i in 0..n {
            for j in i + 1..n {
                let (a, b) = (m.comps[i].data.name, m.comps[j].data.name);
                let (p, swap) = match pairs.iter().find(|p| p.a == a && p.b == b) {
                    Some(p) => (p, false),
                    None => match pairs.iter().find(|p| p.a == b && p.b == a) {
                        Some(p) => (p, true),
                        None => return Err(format!("{name}: no binary interaction parameters for {a} + {b}")),
                    },
                };
                // the parameters of (b, a) are those of (a, b) with inverted β (the convention of the binary parameter files)
                m.bt[i][j] = if swap { 1.0 / p.beta_t } else { p.beta_t };
                m.bv[i][j] = if swap { 1.0 / p.beta_v } else { p.beta_v };
                m.gt[i][j] = p.gamma_t;
                m.gv[i][j] = p.gamma_v;
                m.fij[i][j] = p.f;
                m.dep[i][j] = p.departure;
                m.tcij[i][j] = (m.tc[i] * m.tc[j]).sqrt();
                m.vcij[i][j] = (m.vc[i].cbrt() + m.vc[j].cbrt()).powi(3) / 8.0;
            }
        }
        m.crit = m.critical_estimate();
        Ok(m)
    }

    /// The mixture with the nominal mass fractions `w`.
    pub fn from_mass(
        name: &str,
        comps: Vec<&'static PureFluid>,
        w: &[f64],
        pairs: &'static [BinaryPair],
    ) -> Result<Mixture, String> {
        let z: Vec<f64> = comps.iter().zip(w).map(|(c, wi)| wi / c.m).collect();
        Mixture::new(name, comps, z, pairs)
    }

    pub fn n(&self) -> usize {
        self.comps.len()
    }

    /// Molar mass [kg/mol] of composition x.
    pub fn molar_mass(&self, x: &[f64]) -> f64 {
        x.iter().zip(&self.mw).map(|(a, b)| a * b).sum()
    }

    /// Molar gas constant of composition x (mole-fraction average of the components' constants) [J/(mol·K)].
    pub fn r_u(&self, x: &[f64]) -> f64 {
        x.iter().zip(&self.comps).map(|(a, c)| a * c.data.r_u).sum()
    }

    /// Mass fractions of mole fractions x.
    pub fn mass_fractions(&self, x: &[f64]) -> Vec<f64> {
        let m = self.molar_mass(x);
        x.iter().zip(&self.mw).map(|(a, b)| a * b / m).collect()
    }

    /// Reducing functions T_r [K], v_r [m³/mol] and their derivatives with respect to the (independent) xᵢ.
    pub fn reducing(&self, x: &[f64]) -> (f64, f64, Vec<f64>, Vec<f64>) {
        let n = self.n();
        let (mut tr, mut vr) = (0.0, 0.0);
        let (mut dt, mut dv) = (vec![0.0; n], vec![0.0; n]);
        for i in 0..n {
            tr += x[i] * x[i] * self.tc[i];
            vr += x[i] * x[i] * self.vc[i];
            dt[i] += 2.0 * x[i] * self.tc[i];
            dv[i] += 2.0 * x[i] * self.vc[i];
            for j in i + 1..n {
                let ct = 2.0 * self.bt[i][j] * self.gt[i][j] * self.tcij[i][j];
                let cv = 2.0 * self.bv[i][j] * self.gv[i][j] * self.vcij[i][j];
                let (f, fi, fj) = fbeta(x[i], x[j], self.bt[i][j]);
                tr += ct * f;
                dt[i] += ct * fi;
                dt[j] += ct * fj;
                let (f, fi, fj) = fbeta(x[i], x[j], self.bv[i][j]);
                vr += cv * f;
                dv[i] += cv * fi;
                dv[j] += cv * fj;
            }
        }
        (tr, vr, dt, dv)
    }

    /// Residual Helmholtz energy of composition x at (τ, δ) and its (τ, δ) derivatives.
    pub fn alphar(&self, tau: f64, delta: f64, x: &[f64]) -> Derivs {
        let n = self.n();
        let mut a = Derivs::default();
        for i in 0..n {
            a.add(&helmholtz::residual(self.comps[i].data.alphar, tau, delta), x[i]);
            for j in i + 1..n {
                if self.fij[i][j] != 0.0 && !self.dep[i][j].is_empty() {
                    a.add(&helmholtz::residual(self.dep[i][j], tau, delta), x[i] * x[j] * self.fij[i][j]);
                }
            }
        }
        a
    }

    /// Pressure [Pa] and (∂p/∂ρ)_T [Pa·m³/mol] at T [K], molar density ρ [mol/m³] and composition x.
    pub fn p_dp(&self, t: f64, rhom: f64, x: &[f64]) -> (f64, f64) {
        let (tr, vr, _, _) = self.reducing(x);
        let (tau, d) = (tr / t, rhom * vr);
        let ar = self.alphar(tau, d, x);
        let rt = self.r_u(x) * t;
        (rhom * rt * (1.0 + d * ar.d), rt * (1.0 + 2.0 * d * ar.d + d * d * ar.dd))
    }

    /// Logarithms of the fugacity coefficients of composition x at T [K] and ρ [mol/m³].
    pub fn ln_phi(&self, t: f64, rhom: f64, x: &[f64]) -> Vec<f64> {
        let (g, z) = self.fug_terms(t, rhom, x);
        let lz = z.ln();
        g.iter().map(|v| v - lz).collect()
    }

    /// Logarithms of the fugacities ln(fᵢ / 1 Pa) = ln(xᵢ ρ R T) + αʳ + n ∂αʳ/∂nᵢ at T [K] and ρ [mol/m³].
    /// Unlike ln(xᵢ φᵢ p), this form does not pass through the compressibility factor, which in a liquid
    /// at low pressure is a small difference of large terms (ill-conditioned in ρ).
    pub fn ln_fugacity(&self, t: f64, rhom: f64, x: &[f64]) -> Vec<f64> {
        let (g, _) = self.fug_terms(t, rhom, x);
        let lrt = (rhom * self.r_u(x) * t).ln();
        g.iter().zip(x).map(|(v, xi)| v + xi.ln() + lrt).collect()
    }

    /// αʳ + n ∂αʳ/∂nᵢ for every component, and the compressibility factor Z = 1 + δ αʳ_δ.
    fn fug_terms(&self, t: f64, rhom: f64, x: &[f64]) -> (Vec<f64>, f64) {
        let n = self.n();
        let (tr, vr, dtr, dvr) = self.reducing(x);
        let (tau, d) = (tr / t, rhom * vr);
        let ar = self.alphar(tau, d, x);
        // ∂αʳ/∂xᵢ at constant τ, δ (x independent)
        let mut ax = vec![0.0; n];
        for i in 0..n {
            ax[i] += helmholtz::residual(self.comps[i].data.alphar, tau, d).a;
            for j in i + 1..n {
                if self.fij[i][j] != 0.0 && !self.dep[i][j].is_empty() {
                    let dij = helmholtz::residual(self.dep[i][j], tau, d).a * self.fij[i][j];
                    ax[i] += x[j] * dij;
                    ax[j] += x[i] * dij;
                }
            }
        }
        let sx = |v: &[f64]| -> f64 { v.iter().zip(x).map(|(a, b)| a * b).sum() };
        let (sax, sdt, sdv) = (sx(&ax), sx(&dtr), sx(&dvr));
        let g = (0..n)
            .map(|i| {
                let ndv = dvr[i] - sdv;
                let ndt = dtr[i] - sdt;
                let nda = d * ar.d * (1.0 + ndv / vr) + tau * ar.t * ndt / tr + ax[i] - sax;
                ar.a + nda
            })
            .collect();
        (g, 1.0 + d * ar.d)
    }

    /// Molar density [mol/m³] of composition x at (T, p) on the liquid (`liquid`) or vapor branch: Newton
    /// from above (liquid, convex isotherm) or from the ideal gas (vapor, concave isotherm), or from `guess`.
    /// None when the branch has no root (beyond its spinodal).
    pub fn rho_tp(&self, t: f64, p: f64, x: &[f64], liquid: bool, guess: Option<f64>) -> Option<f64> {
        let rt = self.r_u(x) * t;
        let start = match guess {
            Some(g) if g > 0.0 => g,
            _ => {
                if liquid {
                    // 5 % above the ideal-solution volume of the components' saturated liquids at T
                    let v: f64 = (0..self.n())
                        .map(|i| {
                            let c = self.comps[i];
                            let ta = (t * c.data.anc_rhol.t_r / c.tc).min(0.98 * c.data.anc_rhol.t_r);
                            x[i] / c.data.anc_rhol.eval(ta)
                        })
                        .sum();
                    1.05 / v
                } else {
                    p / rt
                }
            }
        };
        let mut rho = start;
        for it in 0..200 {
            let (pp, dp) = self.p_dp(t, rho, x);
            if !(dp > 0.0) || !pp.is_finite() {
                // unstable or beyond the spinodal: back off towards the branch
                if guess.is_some() && it == 0 {
                    return self.rho_tp(t, p, x, liquid, None);
                }
                rho = if liquid { rho * 1.02 } else { rho * 0.9 };
                if it > 60 {
                    return None;
                }
                continue;
            }
            let mut step = (pp - p) / dp;
            // keep the iterate positive and the step moderate
            if step > 0.5 * rho {
                step = 0.5 * rho;
            }
            if step < -0.5 * rho {
                step = -0.5 * rho;
            }
            rho -= step;
            if step.abs() < 1e-13 * rho {
                let (_, dp) = self.p_dp(t, rho, x);
                return if dp > 0.0 { Some(rho) } else { None };
            }
        }
        None
    }

    /// Single-phase properties of composition x at (T, ρ [mol/m³]) on mass basis.
    pub fn props(&self, t: f64, rhom: f64, x: &[f64]) -> MixProps {
        let n = self.n();
        let (tr, vr, _, _) = self.reducing(x);
        let (tau, d) = (tr / t, rhom * vr);
        let ar = self.alphar(tau, d, x);
        let ru = self.r_u(x);
        // ideal part: Σ xᵢ(α⁰ᵢ + ln xᵢ), τ·∂/∂τ = τᵢ·∂/∂τᵢ, with each component's reference offsets
        let (mut a0, mut a0t, mut a0tt, mut hoff, mut soff) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for i in 0..n {
            if x[i] <= 0.0 {
                continue;
            }
            let c = self.comps[i];
            let id = c.alpha0(t, rhom * c.m);
            let ti = c.t_red / t;
            a0 += x[i] * (id.a + x[i].ln());
            a0t += x[i] * ti * id.t;
            a0tt += x[i] * ti * ti * id.tt;
            let k = ru / c.data.r_u;
            hoff += x[i] * c.m * c.h_off * k;
            soff += x[i] * c.m * c.s_off * k;
        }
        let mm = self.molar_mass(x);
        let rt = ru * t;
        let p = rhom * rt * (1.0 + d * ar.d);
        let cv = -ru * (a0tt + tau * tau * ar.tt);
        let x1 = 1.0 + d * ar.d - d * tau * ar.dt;
        let x2 = 1.0 + 2.0 * d * ar.d + d * d * ar.dd;
        let cp = cv + ru * x1 * x1 / x2;
        let h = rt * (1.0 + a0t + tau * ar.t + d * ar.d) + hoff;
        let s = ru * (a0t + tau * ar.t - a0 - ar.a) + soff;
        let w2 = rt / mm * x2 * cp / cv;
        MixProps { t, p, rho: rhom * mm, rhom, h: h / mm, s: s / mm, cv: cv / mm, cp: cp / mm, w: w2.max(0.0).sqrt() }
    }

    /// Wilson's K-factors at (T, p): ln Kᵢ = ln(p_c,i/p) + 5.373(1 + ωᵢ)(1 − T_c,i/T).
    fn wilson(&self, t: f64, p: f64) -> Vec<f64> {
        self.comps.iter().map(|c| (c.pc / p).ln() + 5.373 * (1.0 + c.data.acentric) * (1.0 - c.tc / t)).collect()
    }

    /// Phase equilibrium at pressure p [Pa] and molar vapor fraction β of the nominal composition, started
    /// from `guess` (T and ln K of a neighbouring solution, plus the phase densities) or from Wilson's
    /// K-factors.
    pub fn flash_p_beta(&self, p: f64, beta: f64, guess: Option<&Equilibrium>) -> Result<Equilibrium, String> {
        let z = self.z.clone();
        self.flash_p_beta_z(p, beta, &z, guess)
    }

    /// [`Mixture::flash_p_beta`] for the overall composition z: [`Mixture::flash_direct`] from a guess,
    /// else (or when that fails) Newton on the K-factors with the phase densities solved inside.
    pub fn flash_p_beta_z(
        &self,
        p: f64,
        beta: f64,
        z: &[f64],
        guess: Option<&Equilibrium>,
    ) -> Result<Equilibrium, String> {
        if let Some(g) = guess {
            if let Ok(e) = self.flash_direct(p, beta, z, g) {
                return Ok(e);
            }
        }
        self.flash_k(p, beta, z, guess)
    }

    fn flash_k(&self, p: f64, beta: f64, z: &[f64], guess: Option<&Equilibrium>) -> Result<Equilibrium, String> {
        let n = self.n();
        let err =
            || format!("{}: phase equilibrium at {p:.0} Pa, vapor fraction {beta:.3} did not converge", self.name);
        // unknowns: ln K (n), ln T
        let mut u = vec![0.0; n + 1];
        let mut rho_g: (Option<f64>, Option<f64>) = (None, None);
        match guess {
            Some(g) => {
                for i in 0..n {
                    u[i] = (g.y[i].max(1e-300) / g.x[i].max(1e-300)).ln();
                }
                u[n] = g.t.ln();
                rho_g = (Some(g.liq.rhom), Some(g.vap.rhom));
            }
            None => {
                // T of the Rachford–Rice condition with Wilson's K (bisection)
                let rr = |t: f64| -> f64 {
                    let k = self.wilson(t, p);
                    (0..n).map(|i| z[i] * (k[i].exp() - 1.0) / (1.0 + beta * (k[i].exp() - 1.0))).sum()
                };
                let (mut lo, mut hi) = (50.0f64, 1500.0f64);
                for _ in 0..200 {
                    let m = 0.5 * (lo + hi);
                    if rr(m) > 0.0 {
                        hi = m;
                    } else {
                        lo = m;
                    }
                }
                let t = 0.5 * (lo + hi);
                u[..n].copy_from_slice(&self.wilson(t, p));
                u[n] = t.ln();
            }
        }
        let comp = |u: &[f64]| -> (Vec<f64>, Vec<f64>) {
            let k: Vec<f64> = u[..n].iter().map(|v| v.exp()).collect();
            let x: Vec<f64> = (0..n).map(|i| z[i] / (1.0 + beta * (k[i] - 1.0))).collect();
            let y: Vec<f64> = (0..n).map(|i| k[i] * x[i]).collect();
            (x, y)
        };
        // residuals and the phase densities they used
        let resid = |u: &[f64], rg: (Option<f64>, Option<f64>)| -> Option<(Vec<f64>, f64, f64)> {
            let t = u[n].exp();
            let (x, y) = comp(u);
            let (xn, yn) = (norm(&x), norm(&y));
            let rl = self.rho_tp(t, p, &xn, true, rg.0)?;
            let rv = self.rho_tp(t, p, &yn, false, rg.1)?;
            if rl < 1.02 * rv {
                return None;
            }
            let (fl, fv) = (self.ln_phi(t, rl, &xn), self.ln_phi(t, rv, &yn));
            let mut r: Vec<f64> = (0..n).map(|i| u[i] + fv[i] - fl[i]).collect();
            r.push(y.iter().sum::<f64>() - x.iter().sum::<f64>());
            Some((r, rl, rv))
        };
        let mut cur = resid(&u, rho_g).ok_or_else(err)?;
        for _ in 0..60 {
            let (r0, rl, rv) = cur.clone();
            let nr: f64 = r0.iter().map(|v| v.abs()).fold(0.0, f64::max);
            if nr < 1e-11 {
                break;
            }
            // finite-difference Jacobian
            let mut jac = vec![vec![0.0; n + 1]; n + 1];
            for k in 0..=n {
                let h = 1e-7 * (1.0 + u[k].abs());
                let mut up = u.clone();
                up[k] += h;
                let (rp, _, _) = resid(&up, (Some(rl), Some(rv))).ok_or_else(err)?;
                for i in 0..=n {
                    jac[i][k] = (rp[i] - r0[i]) / h;
                }
            }
            let du = solve(jac, r0.iter().map(|v| -v).collect()).ok_or_else(err)?;
            // damping: at most 0.05 in ln T and 0.5 in ln K per step
            let mut lam: f64 = 1.0;
            for k in 0..=n {
                let lim = if k == n { 0.05 } else { 0.5 };
                if du[k].abs() * lam > lim {
                    lam = lim / du[k].abs();
                }
            }
            let mut ok = false;
            for _ in 0..12 {
                let un: Vec<f64> = (0..=n).map(|k| u[k] + lam * du[k]).collect();
                if let Some(c) = resid(&un, (Some(rl), Some(rv))) {
                    let nn: f64 = c.0.iter().map(|v| v.abs()).fold(0.0, f64::max);
                    if nn < nr || lam < 1e-3 {
                        u = un;
                        cur = c;
                        ok = true;
                        break;
                    }
                }
                lam *= 0.5;
            }
            if !ok {
                return Err(err());
            }
        }
        let (r0, rl, rv) = cur;
        if r0.iter().map(|v| v.abs()).fold(0.0, f64::max) > 1e-8 {
            return Err(err());
        }
        let t = u[n].exp();
        let (x, y) = comp(&u);
        Ok(self.equilibrium(t, p, beta, norm(&x), norm(&y), rl, rv))
    }

    /// Equilibrium at p and molar vapor fraction β from a nearby equilibrium `g`: Newton on
    /// (ln T, ln ρ_L, ln ρ_V, x₁…x_{N−1}, y₁…y_{N−1}) with the equal fugacities ln(xᵢφᵢ^L) = ln(yᵢφᵢ^V), the
    /// two phase pressures and the material balance (1 − β)x + βy = z. No density is solved inside the
    /// iteration, so it stays well conditioned up to the vicinity of the critical point (where the
    /// nested formulation loses the phase roots).
    pub fn flash_direct(&self, p: f64, beta: f64, z: &[f64], g: &Equilibrium) -> Result<Equilibrium, String> {
        let n = self.n();
        let m = 2 * n + 1;
        let err =
            || format!("{}: phase equilibrium at {p:.0} Pa, vapor fraction {beta:.3} did not converge", self.name);
        let mut u = vec![0.0; m];
        u[0] = g.t.ln();
        u[1] = g.liq.rhom.ln();
        u[2] = g.vap.rhom.ln();
        for k in 0..n - 1 {
            u[3 + k] = g.x[k];
            u[3 + n - 1 + k] = g.y[k];
        }
        let unpack = |u: &[f64]| -> (f64, f64, f64, Vec<f64>, Vec<f64>) {
            let mut x: Vec<f64> = u[3..3 + n - 1].to_vec();
            let mut y: Vec<f64> = u[3 + n - 1..].to_vec();
            x.push(1.0 - x.iter().sum::<f64>());
            y.push(1.0 - y.iter().sum::<f64>());
            (u[0].exp(), u[1].exp(), u[2].exp(), x, y)
        };
        let resid = |u: &[f64]| -> Option<Vec<f64>> {
            let (t, rl, rv, x, y) = unpack(u);
            if x.iter().chain(&y).any(|v| !(*v > 0.0 && *v < 1.0)) {
                return None;
            }
            // equal fugacities in the density form (well conditioned in ρ_L at low pressure)
            let (fl, fv) = (self.ln_fugacity(t, rl, &x), self.ln_fugacity(t, rv, &y));
            let mut r: Vec<f64> = (0..n).map(|i| fl[i] - fv[i]).collect();
            // pressure residuals scaled by p + ρRT: the liquid pressure is a small difference of terms of
            // order ρRT, so the plain p_calc/p − 1 would sit on round-off at low pressure
            const RU: f64 = 8.314462618;
            r.push((self.p_dp(t, rl, &x).0 - p) / (p + rl * RU * t));
            r.push((self.p_dp(t, rv, &y).0 - p) / (p + rv * RU * t));
            for k in 0..n - 1 {
                r.push((1.0 - beta) * x[k] + beta * y[k] - z[k]);
            }
            r.iter().all(|v| v.is_finite()).then_some(r)
        };
        let nrm = |r: &[f64]| r.iter().map(|v| v.abs()).fold(0.0, f64::max);
        let mut r0 = resid(&u).ok_or_else(err)?;
        let mut done = false;
        for _ in 0..50 {
            if nrm(&r0) < 1e-12 {
                done = true;
                break;
            }
            let mut jac = vec![vec![0.0; m]; m];
            for k in 0..m {
                let h = 1e-8 * (1.0 + u[k].abs());
                let mut up = u.clone();
                up[k] += h;
                let rp = resid(&up).ok_or_else(err)?;
                for i in 0..m {
                    jac[i][k] = (rp[i] - r0[i]) / h;
                }
            }
            let du = solve(jac, r0.iter().map(|v| -v).collect()).ok_or_else(err)?;
            if du.iter().all(|d| d.abs() < 1e-13) && nrm(&r0) < 1e-9 {
                // Newton step at round-off: converged as far as the residual can resolve
                done = true;
                break;
            }
            let mut lam: f64 = 1.0;
            for (k, d) in du.iter().enumerate() {
                let lim = if k < 3 { 0.1 } else { 0.05 };
                if d.abs() * lam > lim {
                    lam = lim / d.abs();
                }
            }
            let mut ok = false;
            for _ in 0..20 {
                let un: Vec<f64> = (0..m).map(|k| u[k] + lam * du[k]).collect();
                if let Some(rn) = resid(&un) {
                    if nrm(&rn) < nrm(&r0) || lam < 1e-4 {
                        u = un;
                        r0 = rn;
                        ok = true;
                        break;
                    }
                }
                lam *= 0.5;
            }
            if !ok {
                return Err(err());
            }
        }
        if !done && nrm(&r0) > 1e-9 {
            return Err(err());
        }
        let (t, rl, rv, x, y) = unpack(&u);
        if rl < 1.02 * rv {
            return Err(format!("{}: no phase split at {p:.0} Pa (critical region)", self.name));
        }
        Ok(self.equilibrium(t, p, beta, x, y, rl, rv))
    }

    fn equilibrium(&self, t: f64, p: f64, beta: f64, x: Vec<f64>, y: Vec<f64>, rl: f64, rv: f64) -> Equilibrium {
        let liq = self.props(t, rl, &x);
        let vap = self.props(t, rv, &y);
        let (ml, mv) = (self.molar_mass(&x), self.molar_mass(&y));
        let mz = (1.0 - beta) * ml + beta * mv;
        let q = beta * mv / mz;
        let h = (1.0 - q) * liq.h + q * vap.h;
        let s = (1.0 - q) * liq.s + q * vap.s;
        let v = (1.0 - q) / liq.rho + q / vap.rho;
        Equilibrium { t, p, beta, q, x, y, liq, vap, h, s, v }
    }

    /// Equilibrium at p and the mass vapor fraction q (secant on the molar fraction β).
    pub fn flash_pq(&self, p: f64, q: f64, guess: Option<&Equilibrium>) -> Result<Equilibrium, String> {
        if q <= 0.0 || q >= 1.0 {
            return self.flash_p_beta(p, q.clamp(0.0, 1.0), guess);
        }
        let mut b = q;
        let mut e = self.flash_p_beta(p, b, guess)?;
        for _ in 0..30 {
            if (e.q - q).abs() < 1e-12 {
                return Ok(e);
            }
            // dq/dβ = M_V·M_L/M_z² at fixed phase compositions
            let ml = self.molar_mass(&e.x);
            let mv = self.molar_mass(&e.y);
            let mz = (1.0 - b) * ml + b * mv;
            let dq = mv * ml / (mz * mz);
            b = (b - (e.q - q) / dq).clamp(1e-12, 1.0 - 1e-12);
            e = self.flash_p_beta(p, b, Some(&e))?;
        }
        Ok(e)
    }

    /// Equilibrium at temperature T [K] and molar vapor fraction β of the nominal composition (secant on
    /// ln p with the equilibria at p; Clausius–Clapeyron-like linearity of ln p in 1/T makes it converge in a
    /// few steps). `p0` is a starting pressure, else the mole-fraction mean of the components' ancillaries.
    pub fn flash_t_beta(&self, t: f64, beta: f64, p0: Option<f64>) -> Result<Equilibrium, String> {
        let pg = p0.unwrap_or_else(|| {
            self.comps
                .iter()
                .zip(&self.z)
                .map(|(c, x)| x * c.data.anc_p.eval((t * c.data.anc_p.t_r / c.tc).min(0.99 * c.data.anc_p.t_r)).ln())
                .sum::<f64>()
                .exp()
        });
        let (mut l0, mut e0) = (pg.ln(), self.flash_p_beta(pg, beta, None)?);
        let mut l1 = l0 + 0.02;
        let mut e1 = self.flash_p_beta(l1.exp(), beta, Some(&e0))?;
        for _ in 0..50 {
            // ln p is nearly linear in 1/T along the saturation lines
            let (g0, g1) = (1.0 / e0.t - 1.0 / t, 1.0 / e1.t - 1.0 / t);
            if (e1.t - t).abs() < 1e-10 * t {
                return Ok(e1);
            }
            let l2 = l1 - g1 * (l1 - l0) / (g1 - g0);
            let l2 = l2.clamp(l1 - 0.5, l1 + 0.5);
            let e2 = self.flash_p_beta(l2.exp(), beta, Some(&e1))?;
            (l0, e0, l1, e1) = (l1, e1, l2, e2);
        }
        Err(format!("{}: equilibrium at {t:.2} K did not converge", self.name))
    }

    /// Bubble and dew points at p [Pa] of the nominal composition.
    pub fn bubble_dew(
        &self,
        p: f64,
        guess: Option<(&Equilibrium, &Equilibrium)>,
    ) -> Result<(Equilibrium, Equilibrium), String> {
        let b = self.flash_p_beta(p, 0.0, guess.map(|g| g.0))?;
        let d = self.flash_p_beta(p, 1.0, guess.map(|g| g.1).or(Some(&b)))?;
        Ok((b, d))
    }

    /// Single-phase state of the nominal composition at (p, T) on the liquid or vapor branch.
    pub fn pt(&self, p: f64, t: f64, liquid: bool, guess: Option<f64>) -> Option<MixProps> {
        let rho = self.rho_tp(t, p, &self.z, liquid, guess)?;
        Some(self.props(t, rho, &self.z))
    }

    /// Viscosity [Pa·s] of composition x at T [K] and molar density ρ [mol/m³]: the components at the same
    /// T and the same reduced density δ = ρ·v_r(x) as the mixture, combined as ln η = Σ xᵢ ln ηᵢ (one-fluid
    /// corresponding states with the logarithmic mixing rule of Grunberg & Nissan 1949, without interaction
    /// parameter). An estimate: about ±10 % for refrigerant blends of similar molecules, no fitted data.
    pub fn viscosity(&self, t: f64, rhom: f64, x: &[f64]) -> Result<f64, String> {
        let (_, vr, _, _) = self.reducing(x);
        let mut ln = 0.0;
        for (i, c) in self.comps.iter().enumerate() {
            if x[i] > 0.0 {
                ln += x[i] * c.viscosity(t, rhom * vr / self.vc[i] * c.m)?.ln();
            }
        }
        Ok(ln.exp())
    }

    /// Thermal conductivity [W/(m·K)] of composition x at T [K] and ρ [mol/m³]: the components at the same T
    /// and reduced density as for [`Mixture::viscosity`], mole-fraction average (an estimate, about ±10 %).
    pub fn conductivity(&self, t: f64, rhom: f64, x: &[f64]) -> Result<f64, String> {
        let (_, vr, _, _) = self.reducing(x);
        let mut l = 0.0;
        for (i, c) in self.comps.iter().enumerate() {
            if x[i] > 0.0 {
                l += x[i] * c.conductivity(t, rhom * vr / self.vc[i] * c.m)?;
            }
        }
        Ok(l)
    }

    /// Surface tension [N/m] of composition x at T [K]: mole-fraction average of the components' values at T
    /// (zero for a component above its critical temperature). An estimate: the liquid surface is enriched in
    /// the component of lower surface tension, so the linear average is an upper bound.
    pub fn surface_tension(&self, t: f64, x: &[f64]) -> Result<f64, String> {
        let mut s = 0.0;
        for (i, c) in self.comps.iter().enumerate() {
            if x[i] > 0.0 {
                s += x[i] * c.surface_tension(t)?;
            }
        }
        Ok(s)
    }

    /// Critical point estimate of the nominal composition (T [K], p [Pa], ρ [mol/m³]): the bubble line is
    /// traced upwards in pressure from 0.4 of the components' mean critical pressure until the equilibrium
    /// stops converging, i.e. the coexisting densities come within 2 % of each other (bisection of the
    /// pressure step to 1e-5 relative); the end point is taken. For the near-azeotropic refrigerant blends
    /// the bubble and dew lines meet within 0.01 % of the cricondenbar.
    pub fn critical_estimate(&self) -> Option<(f64, f64, f64)> {
        let pm: f64 = self.comps.iter().zip(&self.z).map(|(c, x)| c.pc * x).sum();
        let mut p = 0.4 * pm;
        let mut last = self.flash_p_beta(p, 0.0, None).ok()?;
        let mut step = 1.05;
        loop {
            let pn = p * step;
            match self.flash_p_beta(pn, 0.0, Some(&last)) {
                Ok(e) => {
                    p = pn;
                    last = e;
                }
                _ => {
                    if step < 1.0 + 1e-5 {
                        break;
                    }
                    step = 1.0 + (step - 1.0) * 0.5;
                }
            }
            if p > 3.0 * pm {
                return None;
            }
        }
        Some((last.t, p, 0.5 * (last.liq.rhom + last.vap.rhom)))
    }
}

/// Dense linear solve by Gaussian elimination with partial pivoting (small systems).
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for c in 0..n {
        let piv = (c..n).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[piv][c].abs() < 1e-300 {
            return None;
        }
        a.swap(c, piv);
        b.swap(c, piv);
        for r in c + 1..n {
            let f = a[r][c] / a[c][c];
            for k in c..n {
                a[r][k] -= f * a[c][k];
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|k| a[r][k] * x[k]).sum();
        x[r] = (b[r] - s) / a[r][r];
    }
    Some(x)
}

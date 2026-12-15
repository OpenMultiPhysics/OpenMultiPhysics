//! Thermodynamic properties of a pure (or pseudo-pure) fluid from its multiparameter Helmholtz-energy
//! equation of state: single-phase properties at (T, ρ), the phase equilibrium (Maxwell criterion) and
//! the flash routines (p–T, p–h, p–s, p–q, T–q, T–ρ).
//!
//! Relations (Span 2000, "Multiparameter Equations of State", Table 3.1), with τ = T_red/T, δ = ρ/ρ_red,
//! R = R_u/M:
//! p = ρRT(1 + δα_δʳ), h = RT(1 + τ(α_τ⁰ + α_τʳ) + δα_δʳ), s = R(τ(α_τ⁰ + α_τʳ) − α⁰ − αʳ),
//! c_v = −Rτ²(α_ττ⁰ + α_ττʳ), c_p = c_v + R(1 + δα_δʳ − δτα_δτʳ)²/(1 + 2δα_δʳ + δ²α_δδʳ),
//! w² = RT(1 + 2δα_δʳ + δ²α_δδʳ − (1 + δα_δʳ − δτα_δτʳ)²/(τ²(α_ττ⁰ + α_ττʳ))).
//!
//! The saturation state at T solves equal pressure and equal Gibbs energy of the two phases with the
//! Newton method of Akasaka (2008), "A reliable and useful method to determine the saturation state from
//! Helmholtz energy equations of state", J. Therm. Sci. Technol. 3:442, started from the ancillary
//! equations; the state at p iterates T with the Clausius–Clapeyron slope.

use super::coeffs::FluidData;
use super::helmholtz::{self, Derivs};

/// Phase of a state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Liquid,
    Gas,
    /// above the critical temperature and pressure
    Supercritical,
    TwoPhase,
}

/// Thermodynamic state. Mass-specific SI units: T [K], p [Pa], ρ [kg/m³], h, u [J/kg], s, c_v, c_p
/// [J/(kg·K)], w [m/s]. In the two-phase region c_v, c_p and w are NaN.
#[derive(Clone, Copy, Debug)]
pub struct Props {
    pub t: f64,
    pub p: f64,
    pub rho: f64,
    pub h: f64,
    pub s: f64,
    pub u: f64,
    pub cv: f64,
    pub cp: f64,
    pub w: f64,
    /// vapor mass fraction (two-phase states only)
    pub q: Option<f64>,
    pub phase: Phase,
}

/// Saturation state: T [K], p [Pa], saturated liquid and vapor densities [kg/m³].
#[derive(Clone, Copy, Debug)]
pub struct Sat {
    pub t: f64,
    pub p: f64,
    pub rho_l: f64,
    pub rho_v: f64,
}

/// Reference state of enthalpy and entropy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Reference {
    /// h = 200 kJ/kg, s = 1 kJ/(kg·K) for the saturated liquid at 0 °C (refrigerants)
    Iir,
    /// h = 0, s = 0 for the saturated liquid at −40 °C
    Ashrae,
    /// h = 0, s = 0 for the saturated liquid at 101.325 kPa
    Nbp,
    /// u = 0, s = 0 for the saturated liquid at the triple point (IAPWS, water)
    TripleLiquid,
    /// the constants of the equation of state as published
    Eos,
}

/// A pure fluid: its coefficients and the derived constants.
#[derive(Debug)]
pub struct PureFluid {
    pub data: &'static FluidData,
    /// specific gas constant [J/(kg·K)]
    pub r: f64,
    /// molar mass [kg/mol]
    pub m: f64,
    /// reducing temperature [K] and mass density [kg/m³]
    pub t_red: f64,
    pub rho_red: f64,
    /// critical point [K], [Pa], [kg/m³]
    pub tc: f64,
    pub pc: f64,
    pub rhoc: f64,
    /// triple-point temperature [K]: lower limit of the saturation curve
    pub t_triple: f64,
    pub reference: Reference,
    /// offsets of h and s [J/kg], [J/(kg·K)] that realize the reference state
    pub(crate) h_off: f64,
    pub(crate) s_off: f64,
    /// upper density bound of the liquid root searches [kg/m³]
    rho_max: f64,
}

const NOT_CONVERGED: &str = "did not converge";

impl PureFluid {
    /// The fluid of `data` with the given reference state of h and s.
    pub fn new(data: &'static FluidData, reference: Reference) -> PureFluid {
        let m = data.molar_mass;
        let rho_trip = data.anc_rhol.eval(data.t_triple) * m;
        let mut f = PureFluid {
            data,
            r: data.r_u / m,
            m,
            t_red: data.t_red,
            rho_red: data.rhom_red * m,
            tc: data.tc,
            pc: data.pc,
            rhoc: data.rhom_c * m,
            t_triple: data.t_triple,
            reference,
            h_off: 0.0,
            s_off: 0.0,
            rho_max: 1.6 * rho_trip.max(data.rhom_c * m * 3.0),
        };
        if data.pseudo_pure {
            // the Maxwell dome of a pseudo-pure equation of state closes at the critical point of the
            // equation itself, slightly off the tabulated mixture critical point: use the former
            if let Some((tc, rhoc, pc)) = f.eos_critical() {
                f.tc = tc;
                f.rhoc = rhoc;
                f.pc = pc;
            }
        }
        let liquid_at = |f: &PureFluid, t: f64| -> Option<Props> {
            let s = f.sat_t(t).ok()?;
            Some(f.props_single(s.t, s.rho_l))
        };
        let offsets: Option<(f64, f64)> = match reference {
            Reference::Iir => liquid_at(&f, 273.15).map(|l| (200e3 - l.h, 1000.0 - l.s)),
            Reference::Ashrae => liquid_at(&f, 233.15).map(|l| (-l.h, -l.s)),
            Reference::Nbp => f.sat_p(101325.0).ok().map(|s| f.props_single(s.t, s.rho_l)).map(|l| (-l.h, -l.s)),
            Reference::TripleLiquid => liquid_at(&f, data.t_triple).map(|l| (-l.u, -l.s)),
            Reference::Eos => Some((0.0, 0.0)),
        };
        if let Some((dh, ds)) = offsets {
            f.h_off = dh;
            f.s_off = ds;
        }
        f
    }

    /// Critical point of the equation of state (T_c [K], ρ_c [kg/m³], p_c [Pa]): the temperature at which
    /// the minimum of (∂p/∂ρ)_T over the density reaches zero (bisection in T, golden-section search in ρ
    /// around the tabulated critical density).
    pub fn eos_critical(&self) -> Option<(f64, f64, f64)> {
        let min_dp = |t: f64| -> (f64, f64) {
            let (mut a, mut b) = (0.5 * self.rhoc, 2.0 * self.rhoc);
            let g = 0.5 * (5f64.sqrt() - 1.0);
            let (mut c, mut d) = (b - g * (b - a), a + g * (b - a));
            let (mut fc, mut fd) = (self.p_dp(t, c).1, self.p_dp(t, d).1);
            for _ in 0..80 {
                if fc < fd {
                    b = d;
                    d = c;
                    fd = fc;
                    c = b - g * (b - a);
                    fc = self.p_dp(t, c).1;
                } else {
                    a = c;
                    c = d;
                    fc = fd;
                    d = a + g * (b - a);
                    fd = self.p_dp(t, d).1;
                }
            }
            let x = 0.5 * (a + b);
            (self.p_dp(t, x).1, x)
        };
        let (mut lo, mut hi) = (0.97 * self.tc, 1.03 * self.tc);
        if !(min_dp(lo).0 < 0.0 && min_dp(hi).0 > 0.0) {
            return None;
        }
        for _ in 0..60 {
            let m = 0.5 * (lo + hi);
            if min_dp(m).0 < 0.0 {
                lo = m;
            } else {
                hi = m;
            }
        }
        let tc = 0.5 * (lo + hi);
        let rhoc = min_dp(tc).1;
        Some((tc, rhoc, self.p(tc, rhoc)))
    }

    /// Reduced variables (τ, δ) of T [K] and ρ [kg/m³].
    #[inline]
    pub fn tau_delta(&self, t: f64, rho: f64) -> (f64, f64) {
        (self.t_red / t, rho / self.rho_red)
    }

    /// Residual Helmholtz energy and derivatives at (T, ρ).
    pub fn alphar(&self, t: f64, rho: f64) -> Derivs {
        let (tau, delta) = self.tau_delta(t, rho);
        helmholtz::residual(self.data.alphar, tau, delta)
    }

    /// Ideal-gas Helmholtz energy and derivatives at (T, ρ).
    pub fn alpha0(&self, t: f64, rho: f64) -> Derivs {
        let (tau, delta) = self.tau_delta(t, rho);
        helmholtz::ideal(self.data.alpha0, tau, delta)
    }

    /// Pressure [Pa] at T [K] and ρ [kg/m³].
    pub fn p(&self, t: f64, rho: f64) -> f64 {
        let ar = self.alphar(t, rho);
        rho * self.r * t * (1.0 + rho / self.rho_red * ar.d)
    }

    /// Pressure and its derivative ∂p/∂ρ at constant T.
    fn p_dp(&self, t: f64, rho: f64) -> (f64, f64) {
        let ar = self.alphar(t, rho);
        let d = rho / self.rho_red;
        (rho * self.r * t * (1.0 + d * ar.d), self.r * t * (1.0 + 2.0 * d * ar.d + d * d * ar.dd))
    }

    /// Enthalpy [J/kg] at (T, ρ) (single phase).
    pub fn h_trho(&self, t: f64, rho: f64) -> f64 {
        let (tau, d) = self.tau_delta(t, rho);
        let a0 = helmholtz::ideal(self.data.alpha0, tau, d);
        let ar = helmholtz::residual(self.data.alphar, tau, d);
        self.r * t * (1.0 + tau * (a0.t + ar.t) + d * ar.d) + self.h_off
    }

    /// All single-phase properties at T [K] and ρ [kg/m³] (no phase-equilibrium check; metastable states
    /// inside the dome are returned as they are).
    pub fn props_single(&self, t: f64, rho: f64) -> Props {
        let (tau, d) = self.tau_delta(t, rho);
        let a0 = helmholtz::ideal(self.data.alpha0, tau, d);
        let ar = helmholtz::residual(self.data.alphar, tau, d);
        let r = self.r;
        let p = rho * r * t * (1.0 + d * ar.d);
        let tt = a0.tt + ar.tt;
        let cv = -r * tau * tau * tt;
        let x1 = 1.0 + d * ar.d - d * tau * ar.dt;
        let x2 = 1.0 + 2.0 * d * ar.d + d * d * ar.dd;
        let cp = cv + r * x1 * x1 / x2;
        let w2 = r * t * (x2 - x1 * x1 / (tau * tau * tt));
        let h = r * t * (1.0 + tau * (a0.t + ar.t) + d * ar.d) + self.h_off;
        let s = r * (tau * (a0.t + ar.t) - a0.a - ar.a) + self.s_off;
        let u = r * t * tau * (a0.t + ar.t) + self.h_off;
        let phase = if t >= self.tc {
            if p >= self.pc {
                Phase::Supercritical
            } else {
                Phase::Gas
            }
        } else if rho > self.rhoc {
            Phase::Liquid
        } else {
            Phase::Gas
        };
        Props { t, p, rho, h, s, u, cv, cp, w: w2.max(0.0).sqrt(), q: None, phase }
    }

    /// Lowest temperature of the saturation solver [K] (slightly below the triple point: supercooled
    /// liquid and its vapor).
    pub fn t_sat_min(&self) -> f64 {
        0.98 * self.t_triple
    }

    /// Saturation state at T [K] (Maxwell criterion). At and above T_c: the critical point.
    pub fn sat_t(&self, t: f64) -> Result<Sat, String> {
        let id = self.data.name;
        if !(t.is_finite()) || t < self.t_sat_min() {
            return Err(format!("{id}: saturation temperature {t} K below the triple point"));
        }
        if t >= self.tc * (1.0 - 1e-10) {
            if t > self.tc * (1.0 + 1e-9) {
                return Err(format!("{id}: no saturation above the critical temperature ({t} K > {} K)", self.tc));
            }
            return Ok(Sat { t: self.tc, p: self.pc, rho_l: self.rhoc, rho_v: self.rhoc });
        }
        let tau = self.t_red / t;
        let rr = self.data.rhom_red;
        let dc = self.rhoc / self.rho_red;
        // starts: the ancillary equations at the same distance from their own critical temperature (a
        // pseudo-pure fluid's equation of state has its critical point slightly off the ancillaries'),
        // then the critical scaling law ρ_l,v ≈ ρ_c(1 ± 2θ^0.35)
        let ta = t * self.data.anc_rhol.t_r / self.tc;
        let th = 1.0 - t / self.tc;
        let starts = [
            ((self.data.anc_rhol.eval(ta) / rr).max(dc * 1.0001), (self.data.anc_rhov.eval(ta) / rr).min(dc * 0.9999)),
            (dc * (1.0 + 2.0 * th.powf(0.35)), (dc * (1.0 - 2.0 * th.powf(0.35))).max(dc * 1e-3)),
        ];
        let mut found = None;
        for (dl0, dv0) in starts {
            if let Some(r) = self.akasaka(tau, dl0, if dv0 > 0.0 { dv0 } else { 1e-6 }) {
                found = Some(r);
                break;
            }
        }
        let Some((dl, dv)) = found else {
            return Err(format!("{id}: saturation at {t} K {NOT_CONVERGED}"));
        };
        let (rho_l, rho_v) = (dl * self.rho_red, dv * self.rho_red);
        // the vapor pressure is the accurate one: the liquid's suffers cancellation in 1 + δα_δʳ at low T
        let p = self.p(t, rho_v);
        if !(p > 0.0) || (self.p(t, rho_l) - p).abs() > 1e-6 * p + 1e-11 * rho_l * self.r * t {
            return Err(format!("{id}: saturation at {t} K {NOT_CONVERGED} (pressure mismatch)"));
        }
        Ok(Sat { t, p, rho_l, rho_v })
    }

    /// Newton iteration of Akasaka (2008) for the reduced saturated densities (δ_l, δ_v) at τ: equal
    /// J = δ(1 + δα_δʳ) (pressure) and K = δα_δʳ + αʳ + ln δ (Gibbs energy) of both phases.
    fn akasaka(&self, tau: f64, mut dl: f64, mut dv: f64) -> Option<(f64, f64)> {
        let jk = |d: f64| {
            let a = helmholtz::residual(self.data.alphar, tau, d);
            let j = d * (1.0 + d * a.d);
            let k = d * a.d + a.a + d.ln();
            let jd = 1.0 + 2.0 * d * a.d + d * d * a.dd;
            let kd = 2.0 * a.d + d * a.dd + 1.0 / d;
            (j, k, jd, kd)
        };
        let mut ok = false;
        for _ in 0..200 {
            let (jl, kl, jdl, kdl) = jk(dl);
            let (jv, kv, jdv, kdv) = jk(dv);
            if (jv - jl).abs() <= 1e-13 * jl.abs() && (kv - kl).abs() <= 1e-13 * (1.0 + kl.abs()) {
                ok = true;
                break;
            }
            let det = jdv * kdl - jdl * kdv;
            if !det.is_finite() || det == 0.0 {
                return None;
            }
            let mut xl = ((kv - kl) * jdv - (jv - jl) * kdv) / det;
            let mut xv = ((kv - kl) * jdl - (jv - jl) * kdl) / det;
            // damping: keep both densities positive and the liquid denser than the vapor
            let mut g = 1.0;
            for _ in 0..40 {
                let (nl, nv) = (dl + g * xl, dv + g * xv);
                if nl > 0.0 && nv > 0.0 && nl > nv * (1.0 + 1e-9) {
                    break;
                }
                g *= 0.5;
            }
            xl *= g;
            xv *= g;
            dl += xl;
            dv += xv;
            if (xl / dl).abs() + (xv / dv).abs() < 1e-13 {
                ok = true;
                break;
            }
        }
        // reject the trivial solution δ_l = δ_v
        if ok && dl > dv * (1.0 + 1e-7) && dv > 0.0 {
            Some((dl, dv))
        } else {
            None
        }
    }

    /// Saturation state at p [Pa]. At and above p_c: the critical point.
    pub fn sat_p(&self, p: f64) -> Result<Sat, String> {
        let id = self.data.name;
        if !(p > 0.0) {
            return Err(format!("{id}: saturation pressure {p} Pa"));
        }
        if p >= self.pc * (1.0 - 1e-10) {
            return Ok(Sat { t: self.tc, p: self.pc, rho_l: self.rhoc, rho_v: self.rhoc });
        }
        // start: the ancillary equation solved for T (secant in 1/T – ln p)
        let anc = |t: f64| self.data.anc_p.eval(t).ln() - p.ln();
        let (mut a, mut b) = (self.t_sat_min(), self.tc * (1.0 - 1e-9));
        let (mut fa, mut fb) = (anc(a), anc(b));
        let mut t = if fa < 0.0 && fb > 0.0 {
            for _ in 0..60 {
                let (ia, ib) = (1.0 / a, 1.0 / b);
                let ic = ia - fa * (ib - ia) / (fb - fa);
                let c = (1.0 / ic).clamp(a.min(b), a.max(b));
                let fc = anc(c);
                if fc.abs() < 1e-13 {
                    a = c;
                    break;
                }
                if (fc < 0.0) == (fa < 0.0) {
                    a = c;
                    fa = fc;
                    fb *= 0.5;
                } else {
                    b = c;
                    fb = fc;
                    fa *= 0.5;
                }
                if (b - a).abs() < 1e-12 * a {
                    break;
                }
            }
            a
        } else if fa >= 0.0 {
            self.t_sat_min()
        } else {
            self.tc * (1.0 - 1e-6)
        };
        let lim = (self.t_sat_min(), self.tc * (1.0 - 1e-9));
        for _ in 0..60 {
            let s = self.sat_t(t)?;
            let f = (s.p / p).ln();
            if f.abs() < 1e-12 {
                return Ok(s);
            }
            // Clausius–Clapeyron: d ln p/dT = Δh/(T·Δv·p)
            let dh = self.h_trho(t, s.rho_v) - self.h_trho(t, s.rho_l);
            let dv = 1.0 / s.rho_v - 1.0 / s.rho_l;
            let slope = dh / (t * dv * s.p);
            let mut tn = t - f / slope;
            if !tn.is_finite() {
                break;
            }
            tn = tn.clamp(lim.0, lim.1);
            if (tn - t).abs() < 1e-13 * t {
                return Ok(s);
            }
            t = tn;
        }
        Err(format!("{id}: saturation at {p} Pa {NOT_CONVERGED}"))
    }

    /// Density [kg/m³] at p [Pa] and T [K]: the stable root (liquid above the saturation pressure, vapor
    /// below it). `branch` forces the liquid (`Some(true)`) or vapor (`Some(false)`) root below T_c; a
    /// forced root that does not exist at (p, T) is clamped to the saturated density.
    pub fn rho_pt(&self, p: f64, t: f64, branch: Option<bool>) -> Result<f64, String> {
        let id = self.data.name;
        if !(p > 0.0 && t > 0.0) {
            return Err(format!("{id}: state p = {p} Pa, T = {t} K"));
        }
        let (mut lo, mut hi, x0);
        if t < self.tc * (1.0 - 1e-10) && t >= self.t_sat_min() {
            let s = self.sat_t(t)?;
            let liquid = branch.unwrap_or(p > s.p);
            if liquid {
                if p <= s.p {
                    return Ok(s.rho_l);
                }
                lo = s.rho_l;
                hi = self.rho_max;
                let (_, dp) = self.p_dp(t, s.rho_l);
                x0 = (s.rho_l + (p - s.p) / dp.max(1e-300)).min(0.5 * (lo + hi));
            } else {
                if p >= s.p {
                    return Ok(s.rho_v);
                }
                lo = 0.0;
                hi = s.rho_v;
                x0 = (p / (self.r * t)).min(s.rho_v);
            }
        } else {
            lo = 0.0;
            hi = self.rho_max;
            let ideal = p / (self.r * t);
            x0 = if ideal < self.rhoc { ideal } else { self.rhoc };
        }
        // the upper bracket must have p(hi) > p
        let mut k = 0;
        while self.p(t, hi) < p && k < 20 {
            lo = hi;
            hi *= 1.3;
            k += 1;
        }
        let mut x = x0.clamp(lo.max(1e-12 * hi), hi);
        for _ in 0..100 {
            let (pc, dp) = self.p_dp(t, x);
            let f = pc - p;
            if f.abs() <= 1e-12 * p {
                return Ok(x);
            }
            if f < 0.0 {
                lo = x;
            } else {
                hi = x;
            }
            let xn = x - f / dp;
            let inside = dp > 0.0 && xn > lo && xn < hi;
            let xn = if inside { xn } else { 0.5 * (lo + hi) };
            if (xn - x).abs() < 1e-14 * x {
                return Ok(xn);
            }
            x = xn;
        }
        if (hi - lo) < 1e-9 * hi {
            return Ok(x);
        }
        Err(format!("{id}: density at {p} Pa, {t} K {NOT_CONVERGED}"))
    }

    /// State at p [Pa] and T [K] (single phase; on the saturation curve the vapor).
    pub fn pt(&self, p: f64, t: f64) -> Result<Props, String> {
        let rho = self.rho_pt(p, t, None)?;
        Ok(self.props_single(t, rho))
    }

    /// Two-phase state of quality q on the saturation state `s`.
    pub fn mix(&self, s: &Sat, q: f64) -> Props {
        let l = self.props_single(s.t, s.rho_l);
        let v = self.props_single(s.t, s.rho_v);
        let lin = |a: f64, b: f64| a + q * (b - a);
        let vol = lin(1.0 / s.rho_l, 1.0 / s.rho_v);
        let crit = s.rho_l == s.rho_v;
        Props {
            t: s.t,
            p: s.p,
            rho: 1.0 / vol,
            h: lin(l.h, v.h),
            s: lin(l.s, v.s),
            u: lin(l.u, v.u),
            cv: f64::NAN,
            cp: f64::NAN,
            w: f64::NAN,
            q: Some(q),
            phase: if crit { Phase::Supercritical } else { Phase::TwoPhase },
        }
    }

    /// Saturated / two-phase state at p [Pa] and vapor quality q ∈ [0, 1].
    pub fn pq(&self, p: f64, q: f64) -> Result<Props, String> {
        let s = self.sat_p(p)?;
        Ok(self.mix(&s, q.clamp(0.0, 1.0)))
    }

    /// Saturated / two-phase state at T [K] and vapor quality q ∈ [0, 1].
    pub fn tq(&self, t: f64, q: f64) -> Result<Props, String> {
        let s = self.sat_t(t)?;
        Ok(self.mix(&s, q.clamp(0.0, 1.0)))
    }

    /// State at T [K] and ρ [kg/m³], split into the two phases inside the saturation dome.
    pub fn trho(&self, t: f64, rho: f64) -> Result<Props, String> {
        if t < self.tc * (1.0 - 1e-10) && t >= self.t_sat_min() {
            let s = self.sat_t(t)?;
            if rho < s.rho_l && rho > s.rho_v {
                let q = (1.0 / rho - 1.0 / s.rho_l) / (1.0 / s.rho_v - 1.0 / s.rho_l);
                return Ok(self.mix(&s, q));
            }
        }
        Ok(self.props_single(t, rho))
    }

    /// Temperature bounds of the single-phase searches [K].
    fn t_bounds(&self) -> (f64, f64) {
        (self.t_triple, (1.5 * self.data.t_max).min(3000.0))
    }

    /// Solves `value(p, T) = target` for T on [lo, hi] (value increasing in T: h or s on an isobar;
    /// `which`: 0 enthalpy, 1 entropy) with a safeguarded Newton iteration (slope c_p or c_p/T) inside the
    /// bracket. `branch` as in [`Self::rho_pt`]; `y_lo`, `y_hi`: known values at the ends (saturated
    /// states, where the root search of the density would be ambiguous).
    #[allow(clippy::too_many_arguments)]
    fn solve_t(&self, p: f64, target: f64, which: u8, mut lo: f64, mut hi: f64, branch: Option<bool>, y_lo: Option<f64>, y_hi: Option<f64>) -> Result<Props, String> {
        let id = self.data.name;
        let what = if which == 0 { "enthalpy" } else { "entropy" };
        let eval = |t: f64| -> Result<(Props, f64, f64), String> {
            let rho = self.rho_pt(p, t, branch)?;
            let st = self.props_single(t, rho);
            let (v, dv) = if which == 0 { (st.h, st.cp) } else { (st.s, st.cp / t) };
            Ok((st, v - target, dv))
        };
        let flo = match y_lo {
            Some(v) => v - target,
            None => eval(lo)?.1,
        };
        let fhi = match y_hi {
            Some(v) => v - target,
            None => eval(hi)?.1,
        };
        if flo > 0.0 {
            return Err(format!("{id}: {what} {target} below the range at {p} Pa (T ≥ {lo:.2} K)"));
        }
        if fhi < 0.0 {
            return Err(format!("{id}: {what} {target} above the range at {p} Pa (T ≤ {hi:.2} K)"));
        }
        // safeguarded Newton (Press et al., Numerical Recipes, rtsafe): the Newton step when it stays inside
        // the bracket and at least halves the previous step, else bisection
        let mut t = lo - flo * (hi - lo) / (fhi - flo);
        let mut step_old = hi - lo;
        for _ in 0..200 {
            if !(t > lo && t < hi) {
                t = 0.5 * (lo + hi);
            }
            let (st, f, df) = eval(t)?;
            let scale = if which == 0 { self.r * t } else { self.r };
            if f.abs() < 1e-10 * scale.max(target.abs()) {
                return Ok(st);
            }
            if f < 0.0 {
                lo = t;
            } else {
                hi = t;
            }
            let tn = t - f / df;
            if df > 0.0 && tn > lo && tn < hi && (tn - t).abs() < 0.5 * step_old {
                step_old = (tn - t).abs();
                t = tn;
            } else {
                let m = 0.5 * (lo + hi);
                step_old = (m - t).abs();
                t = m;
            }
            if hi - lo < 1e-11 * hi {
                return Ok(eval(0.5 * (lo + hi))?.0);
            }
        }
        if hi - lo < 1e-8 * hi {
            return Ok(eval(0.5 * (lo + hi))?.0);
        }
        Err(format!("{id}: T at p = {p} Pa, {what} {target} {NOT_CONVERGED}"))
    }

    fn flash_p(&self, p: f64, target: f64, which: u8) -> Result<Props, String> {
        let (tmin, tmax) = self.t_bounds();
        if p < self.pc * (1.0 - 1e-10) {
            let s = match self.sat_p(p) {
                Ok(s) => s,
                // below the triple-point pressure: vapor only
                Err(e) => {
                    let s0 = self.sat_t(tmin)?;
                    if p < s0.p {
                        return self.solve_t(p, target, which, tmin, tmax, Some(false), None, None);
                    }
                    return Err(e);
                }
            };
            let l = self.props_single(s.t, s.rho_l);
            let v = self.props_single(s.t, s.rho_v);
            let (yl, yv) = if which == 0 { (l.h, v.h) } else { (l.s, v.s) };
            if target < yl {
                return self.solve_t(p, target, which, tmin.min(s.t - 1e-6), s.t, Some(true), None, Some(yl));
            }
            if target > yv {
                return self.solve_t(p, target, which, s.t, tmax, Some(false), Some(yv), None);
            }
            let q = (target - yl) / (yv - yl);
            return Ok(self.mix(&s, q));
        }
        self.solve_t(p, target, which, tmin, tmax, None, None, None)
    }

    /// State at p [Pa] and specific enthalpy h [J/kg].
    pub fn ph(&self, p: f64, h: f64) -> Result<Props, String> {
        self.flash_p(p, h, 0)
    }

    /// State at p [Pa] and specific entropy s [J/(kg·K)].
    pub fn ps(&self, p: f64, s: f64) -> Result<Props, String> {
        self.flash_p(p, s, 1)
    }

    /// Single-phase state at (p, h) by Newton iteration on (T, ρ) from a nearby state (T₀, ρ₀): fast
    /// continuation along a table. `None` when it does not converge to a mechanically stable state on the
    /// side of ρ_c of the start (the caller then uses [`Self::ph`]).
    pub fn ph_near(&self, p: f64, h: f64, t0: f64, rho0: f64) -> Option<Props> {
        let (mut t, mut rho) = (t0, rho0);
        let liquid_side = rho0 > self.rhoc;
        for _ in 0..40 {
            let (tau, d) = self.tau_delta(t, rho);
            let a0 = helmholtz::ideal(self.data.alpha0, tau, d);
            let ar = helmholtz::residual(self.data.alphar, tau, d);
            let r = self.r;
            let pc = rho * r * t * (1.0 + d * ar.d);
            let hc = r * t * (1.0 + tau * (a0.t + ar.t) + d * ar.d) + self.h_off;
            let cv = -r * tau * tau * (a0.tt + ar.tt);
            let p_t = rho * r * (1.0 + d * ar.d - d * tau * ar.dt);
            let p_r = r * t * (1.0 + 2.0 * d * ar.d + d * d * ar.dd);
            let h_t = cv + p_t / rho;
            let h_r = p_r / rho - t * p_t / (rho * rho);
            let (r1, r2) = (pc - p, hc - h);
            if r1.abs() < 1e-10 * p && r2.abs() < 1e-10 * (r * t).max(h.abs()) {
                if p_r <= 0.0 || (t < self.tc && liquid_side != (rho > self.rhoc)) {
                    return None;
                }
                return Some(self.props_single(t, rho));
            }
            let det = p_t * h_r - p_r * h_t;
            if !det.is_finite() || det == 0.0 {
                return None;
            }
            let mut dt = (-r1 * h_r + r2 * p_r) / det;
            let mut dr = (-r2 * p_t + r1 * h_t) / det;
            let g = (0.1 * t / dt.abs().max(1e-300)).min(0.3 * rho / dr.abs().max(1e-300)).min(1.0);
            dt *= g;
            dr *= g;
            t += dt;
            rho += dr;
            if !(t > 0.0 && rho > 0.0) {
                return None;
            }
        }
        None
    }

    /// Critical-point check of the equation of state: (∂p/∂ρ)_T [Pa·m³/kg] at the tabulated critical point
    /// (≈ 0 for a consistent critical point).
    pub fn crit_dpdrho(&self) -> f64 {
        self.p_dp(self.tc, self.rhoc).1
    }
}

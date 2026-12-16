//! Evaluation of the reduced Helmholtz energy α(τ, δ) = α⁰ + αʳ and its derivatives up to second order.
//!
//! Term forms: Span (2000), "Multiparameter Equations of State", Springer, Ch. 3 (polynomial, exponential
//! and Gaussian bell-shaped terms); Wagner & Pruß (2002), J. Phys. Chem. Ref. Data 31:387, Table 6.5
//! (IAPWS-95 non-analytic terms and their derivatives, also used by Span & Wagner 1996 for CO₂);
//! Gao et al. (2023), J. Phys. Chem. Ref. Data (ammonia EOS, GaoB terms); ideal-gas part: the c_p⁰ polynomial and
//! the generalized Planck–Einstein terms of Span (2000), Ch. 3. The terms are implemented here from these
//! publications; only the coefficients come from CoolProp (MIT license; see `THIRD_PARTY_NOTICES.md`).

use super::coeffs::{Ideal, Residual};

/// α and its partial derivatives: `d` = ∂α/∂δ, `t` = ∂α/∂τ, `dd` = ∂²α/∂δ², `dt` = ∂²α/∂δ∂τ, `tt` = ∂²α/∂τ².
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Derivs {
    pub a: f64,
    pub d: f64,
    pub t: f64,
    pub dd: f64,
    pub dt: f64,
    pub tt: f64,
}

impl Derivs {
    /// Adds a separable term f(δ, τ) given f and the logarithmic derivatives A = ∂ln f/∂δ,
    /// A' = ∂A/∂δ, B = ∂ln f/∂τ, B' = ∂B/∂τ.
    #[inline]
    fn add_separable(&mut self, f: f64, a: f64, ap: f64, b: f64, bp: f64) {
        self.a += f;
        self.d += f * a;
        self.t += f * b;
        self.dd += f * (a * a + ap);
        self.dt += f * a * b;
        self.tt += f * (b * b + bp);
    }

    /// Adds `k` times `o` (mixing rules of the mixture model).
    #[inline]
    pub fn add(&mut self, o: &Derivs, k: f64) {
        self.a += k * o.a;
        self.d += k * o.d;
        self.t += k * o.t;
        self.dd += k * o.dd;
        self.dt += k * o.dt;
        self.tt += k * o.tt;
    }
}

/// Residual part αʳ(τ, δ) and its derivatives (δ > 0, τ > 0).
pub fn residual(terms: &[Residual], tau: f64, delta: f64) -> Derivs {
    let mut r = Derivs::default();
    let (ld, lt) = (delta.ln(), tau.ln());
    let (id, it) = (1.0 / delta, 1.0 / tau);
    for term in terms {
        match term {
            Residual::Power { n, d, t, l } => {
                for i in 0..n.len() {
                    let (di, ti, li) = (d[i], t[i], l[i]);
                    let (mut e, mut a, mut ap) = (di * ld + ti * lt, di * id, -di * id * id);
                    if li > 0.0 {
                        let dl = (li * ld).exp();
                        e -= dl;
                        a -= li * dl * id;
                        ap -= li * (li - 1.0) * dl * id * id;
                    }
                    let f = n[i] * e.exp();
                    r.add_separable(f, a, ap, ti * it, -ti * it * it);
                }
            }
            Residual::Gaussian { n, d, t, eta, epsilon, beta, gamma } => {
                for i in 0..n.len() {
                    let (dx, tx) = (delta - epsilon[i], tau - gamma[i]);
                    let e = d[i] * ld + t[i] * lt - eta[i] * dx * dx - beta[i] * tx * tx;
                    let f = n[i] * e.exp();
                    let a = d[i] * id - 2.0 * eta[i] * dx;
                    let ap = -d[i] * id * id - 2.0 * eta[i];
                    let b = t[i] * it - 2.0 * beta[i] * tx;
                    let bp = -t[i] * it * it - 2.0 * beta[i];
                    r.add_separable(f, a, ap, b, bp);
                }
            }
            Residual::GaoB { n, d, t, eta, epsilon, beta, gamma, b } => {
                for i in 0..n.len() {
                    let (dx, tx) = (delta - epsilon[i], tau - gamma[i]);
                    let den = b[i] + beta[i] * tx * tx;
                    let e = d[i] * ld + t[i] * lt + eta[i] * dx * dx + 1.0 / den;
                    let f = n[i] * e.exp();
                    let a = d[i] * id + 2.0 * eta[i] * dx;
                    let ap = -d[i] * id * id + 2.0 * eta[i];
                    // g = 1/den: g' = −2β(τ−γ)/den², g'' = −2β/den² + 8β²(τ−γ)²/den³
                    let g1 = -2.0 * beta[i] * tx / (den * den);
                    let g2 = -2.0 * beta[i] / (den * den) + 8.0 * beta[i] * beta[i] * tx * tx / (den * den * den);
                    r.add_separable(f, a, ap, t[i] * it + g1, -t[i] * it * it + g2);
                }
            }
            Residual::NonAnalytic { n, a, b, beta, big_a, big_b, big_c, big_d } => {
                // keep off the exact critical point, where the derivatives are singular
                let dl = if (delta - 1.0).abs() < 1e-12 { 1.0 + 1e-12 } else { delta };
                let tu = if (tau - 1.0).abs() < 1e-12 { 1.0 + 1e-12 } else { tau };
                let dm = dl - 1.0;
                let dm2 = dm * dm;
                for i in 0..n.len() {
                    let (ai, bi, be, ca, cb, cc, cd) = (a[i], b[i], beta[i], big_a[i], big_b[i], big_c[i], big_d[i]);
                    let theta = (1.0 - tu) + ca * dm2.powf(0.5 / be);
                    let big_delta = theta * theta + cb * dm2.powf(ai);
                    let psi = (-cc * dm2 - cd * (tu - 1.0) * (tu - 1.0)).exp();
                    // derivatives of Δ (Wagner & Pruß 2002, Table 6.5)
                    let q1 = dm2.powf(0.5 / be - 1.0);
                    let dd_d = dm * (ca * theta * 2.0 / be * q1 + 2.0 * cb * ai * dm2.powf(ai - 1.0));
                    let dd_dd = dd_d / dm
                        + dm2
                            * (4.0 * cb * ai * (ai - 1.0) * dm2.powf(ai - 2.0)
                                + 2.0 * ca * ca / (be * be) * q1 * q1
                                + ca * theta * 4.0 / be * (0.5 / be - 1.0) * dm2.powf(0.5 / be - 2.0));
                    // derivatives of Δ^b
                    let db = big_delta.powf(bi);
                    let db1 = big_delta.powf(bi - 1.0);
                    let db2 = big_delta.powf(bi - 2.0);
                    let dbd = bi * db1 * dd_d;
                    let dbdd = bi * (db1 * dd_dd + (bi - 1.0) * db2 * dd_d * dd_d);
                    let dbt = -2.0 * theta * bi * db1;
                    let dbtt = 2.0 * bi * db1 + 4.0 * theta * theta * bi * (bi - 1.0) * db2;
                    let dbdt = -ca * bi * 2.0 / be * db1 * dm * q1 - 2.0 * theta * bi * (bi - 1.0) * db2 * dd_d;
                    // derivatives of ψ
                    let psd = -2.0 * cc * dm * psi;
                    let psdd = (2.0 * cc * dm2 - 1.0) * 2.0 * cc * psi;
                    let pst = -2.0 * cd * (tu - 1.0) * psi;
                    let pstt = (2.0 * cd * (tu - 1.0) * (tu - 1.0) - 1.0) * 2.0 * cd * psi;
                    let psdt = 4.0 * cc * cd * dm * (tu - 1.0) * psi;
                    let ni = n[i];
                    r.a += ni * db * dl * psi;
                    r.d += ni * (db * (psi + dl * psd) + dbd * dl * psi);
                    r.dd += ni * (db * (2.0 * psd + dl * psdd) + 2.0 * dbd * (psi + dl * psd) + dbdd * dl * psi);
                    r.t += ni * dl * (dbt * psi + db * pst);
                    r.tt += ni * dl * (dbtt * psi + 2.0 * dbt * pst + db * pstt);
                    r.dt += ni * (db * (pst + dl * psdt) + dl * dbd * pst + dbt * (psi + dl * psd) + dbdt * dl * psi);
                }
            }
        }
    }
    r
}

/// Ideal-gas part α⁰(τ, δ) and its derivatives (`dt` = 0).
pub fn ideal(terms: &[Ideal], tau: f64, delta: f64) -> Derivs {
    let mut r = Derivs::default();
    for term in terms {
        match term {
            Ideal::Lead { a1, a2 } => {
                r.a += a1 + a2 * tau + delta.ln();
                r.t += a2;
                r.d += 1.0 / delta;
                r.dd -= 1.0 / (delta * delta);
            }
            Ideal::LogTau { a } => {
                r.a += a * tau.ln();
                r.t += a / tau;
                r.tt -= a / (tau * tau);
            }
            Ideal::Power { n, t } => {
                for (ni, ti) in n.iter().zip(t.iter()) {
                    let p = tau.powf(*ti);
                    r.a += ni * p;
                    r.t += ni * ti * p / tau;
                    r.tt += ni * ti * (ti - 1.0) * p / (tau * tau);
                }
            }
            Ideal::PlanckEinstein { n, theta, c, d } => {
                for i in 0..n.len() {
                    let e = (theta[i] * tau).exp();
                    let para = c[i] + d[i] * e;
                    r.a += n[i] * para.ln();
                    r.t += n[i] * theta[i] * d[i] * e / para;
                    r.tt += n[i] * theta[i] * theta[i] * c[i] * d[i] * e / (para * para);
                }
            }
            Ideal::Cp0PolyT { c, t, tc, t0 } => {
                let tau0 = tc / t0;
                for (ci, ti) in c.iter().zip(t.iter()) {
                    if ti.abs() < 1e-14 {
                        r.a += ci - ci * tau / tau0 + ci * (tau / tau0).ln();
                        r.t += ci / tau - ci / tau0;
                        r.tt -= ci / (tau * tau);
                    } else if (ti + 1.0).abs() < 1e-14 {
                        r.a += ci * tau / tc * (tau0 / tau).ln() + ci / tc * (tau - tau0);
                        r.t += ci / tc * (tau0 / tau).ln();
                        r.tt -= ci / (tau * tc);
                    } else {
                        r.a += -ci * tc.powf(*ti) * tau.powf(-ti) / (ti * (ti + 1.0))
                            - ci * t0.powf(ti + 1.0) * tau / (tc * (ti + 1.0))
                            + ci * t0.powf(*ti) / ti;
                        r.t += ci * tc.powf(*ti) * tau.powf(-ti - 1.0) / (ti + 1.0)
                            - ci * tc.powf(*ti) / (tau0.powf(ti + 1.0) * (ti + 1.0));
                        r.tt -= ci * (tc / tau).powf(*ti) / (tau * tau);
                    }
                }
            }
        }
    }
    r
}

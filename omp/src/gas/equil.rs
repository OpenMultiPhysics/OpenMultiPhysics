//! Chemical equilibrium of ideal-gas mixtures by the element-potential method (Gordon & McBride 1994,
//! NASA RP-1311, ch. 2; Reynolds 1986, STANJAN), with a warm start from the previous solution of the same
//! cell or volume.
//!
//! At equilibrium every species satisfies μ_k = R_u T Σ_j a_kj λ_j (λ_j: element potentials), so for an
//! ideal gas its molar concentration is
//!
//!     c_k = (p°/(R_u T)) · exp(−g°_k(T)/(R_u T) + Σ_j a_kj λ_j)
//!
//! and the element balances Σ_k a_kj c_k = ρ b_j (b_j: kmol of element j per kg) close the system; at
//! fixed pressure the unknown ρ is added with Σ_k c_k = p/(R_u T). The residuals are taken in log form,
//! ln(Σ_k a_kj c_k) − ln(ρ b_j), which keeps trace elements well conditioned; Newton with a step limit.
//! Elements absent from the mixture and the species that contain them are left out. The (T, ρ),
//! (T, p) problems are nested in a secant iteration on T for the UV, HP and SP problems.
//!
//! The species data are those of the mechanism ([`Mech`]), the same NASA polynomials Cantera uses, so
//! the solution is Cantera's equilibrium; outside the polynomial ranges the last range is extrapolated
//! (as in the flow solver) instead of iterating with range warnings. A warm-started UV solve costs a few
//! microseconds for H2/O2, against milliseconds for Cantera's ChemEquil near the range limits.

use super::thermo::{Mech, P_REF, RU};

/// Previous solution of one cell or volume: element potentials (all elements of the mechanism), ln ρ and T.
#[derive(Clone, Debug, Default)]
pub struct Warm {
    pub lam: Vec<f64>,
    pub ln_rho: f64,
    pub t: f64,
}

/// Fixed state variable of the inner (constant-temperature) problem.
#[derive(Clone, Copy, Debug)]
enum Fix {
    Rho(f64),
    P(f64),
}

/// Element data of a mechanism for the equilibrium solver.
pub struct Equil {
    /// atoms of every element (columns) in every species (rows)
    a: Vec<Vec<f64>>,
    w: Vec<f64>,
    ne: usize,
    /// false when the mechanism has charged species (electrons): use another solver
    pub ok: bool,
}

/// Solves the small dense system m·x = b (Gaussian elimination, partial pivoting); None when singular.
fn solve_dense(m: &mut [Vec<f64>], b: &mut [f64]) -> Option<Vec<f64>> {
    let n = b.len();
    for c in 0..n {
        let piv = (c..n).max_by(|i, j| m[*i][c].abs().total_cmp(&m[*j][c].abs()))?;
        if m[piv][c].abs() < 1e-300 {
            return None;
        }
        m.swap(c, piv);
        b.swap(c, piv);
        for r in c + 1..n {
            let f = m[r][c] / m[c][c];
            if f != 0.0 {
                for k in c..n {
                    m[r][k] -= f * m[c][k];
                }
                b[r] -= f * b[c];
            }
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|k| m[r][k] * x[k]).sum();
        x[r] = (b[r] - s) / m[r][r];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

impl Equil {
    pub fn new(mech: &Mech) -> Equil {
        let mut names: Vec<String> = vec![];
        for s in &mech.species {
            for (e, _) in &s.elems {
                if !names.contains(e) {
                    names.push(e.clone());
                }
            }
        }
        let ok = !names.iter().any(|e| e == "E" || e == "e");
        let a = mech.species.iter().map(|s| names.iter().map(|e| s.atoms(e)).collect()).collect();
        Equil { a, w: mech.species.iter().map(|s| s.w).collect(), ne: names.len(), ok }
    }

    /// Element moles per unit mass [kmol/kg] of mass fractions y.
    fn elements(&self, y: &[f64]) -> Vec<f64> {
        let mut b = vec![0.0; self.ne];
        for (k, yk) in y.iter().enumerate() {
            let n = yk.max(0.0) / self.w[k];
            for j in 0..self.ne {
                b[j] += self.a[k][j] * n;
            }
        }
        b
    }

    /// Equilibrium at fixed T and ρ (or p): mass fractions and density. `b` element moles per kg, `y0`
    /// a composition guess for a cold start.
    fn solve_t(&self, mech: &Mech, t: f64, fix: Fix, b: &[f64], y0: &[f64], warm: &mut Warm) -> Option<(Vec<f64>, f64)> {
        let ns = self.w.len();
        let bmax = b.iter().cloned().fold(0.0, f64::max);
        if bmax <= 0.0 {
            return None;
        }
        let act: Vec<usize> = (0..self.ne).filter(|j| b[*j] > 1e-16 * bmax).collect();
        let sp: Vec<usize> = (0..ns).filter(|k| (0..self.ne).all(|j| self.a[*k][j] == 0.0 || act.contains(&j))).collect();
        let g: Vec<f64> = sp.iter().map(|k| mech.species[*k].h_rt(t) - mech.species[*k].s_r(t)).collect();
        let ln_c0 = (P_REF / (RU * t)).ln();
        let ne = act.len();
        let n = ne + matches!(fix, Fix::P(_)) as usize;
        // unknowns: λ of the active elements (+ ln ρ at fixed p)
        let mut z = vec![0.0; n];
        let ln_rho_guess = match fix {
            Fix::Rho(r) => r.ln(),
            Fix::P(p) => {
                let nt: f64 = y0.iter().zip(&self.w).map(|(y, w)| y.max(0.0) / w).sum();
                (p / (RU * t * nt.max(1e-30))).ln()
            }
        };
        if warm.lam.len() == self.ne && warm.lam.iter().all(|v| v.is_finite()) {
            for (i, j) in act.iter().enumerate() {
                z[i] = warm.lam[*j];
            }
            if n > ne {
                z[ne] = if warm.ln_rho.is_finite() && warm.ln_rho != 0.0 { warm.ln_rho } else { ln_rho_guess };
            }
        } else {
            // least squares λ from the guess composition: ln c_k + g_k − ln c° = Σ_j a_kj λ_j
            let rho = ln_rho_guess.exp();
            let mut m = vec![vec![0.0; ne]; ne];
            let mut r = vec![0.0; ne];
            for (i, k) in sp.iter().enumerate() {
                if y0[*k] <= 1e-12 {
                    continue;
                }
                let tk = (rho * y0[*k] / self.w[*k]).ln() + g[i] - ln_c0;
                for (p, jp) in act.iter().enumerate() {
                    let ap = self.a[*k][*jp];
                    r[p] += ap * tk;
                    for (q, jq) in act.iter().enumerate() {
                        m[p][q] += ap * self.a[*k][*jq];
                    }
                }
            }
            for (p, row) in m.iter_mut().enumerate() {
                row[p] += 1e-8 * (1.0 + row[p]);
            }
            let x = solve_dense(&mut m, &mut r)?;
            z[..ne].copy_from_slice(&x);
            if n > ne {
                z[ne] = ln_rho_guess;
            }
        }
        let mut c = vec![0.0; sp.len()];
        let mut conv = false;
        for _ in 0..100 {
            for (i, k) in sp.iter().enumerate() {
                let mut e = ln_c0 - g[i];
                for (p, j) in act.iter().enumerate() {
                    e += self.a[*k][*j] * z[p];
                }
                c[i] = e.clamp(-700.0, 300.0).exp();
            }
            let ln_rho = match fix {
                Fix::Rho(r) => r.ln(),
                Fix::P(_) => z[ne],
            };
            let mut res = vec![0.0; n];
            let mut jac = vec![vec![0.0; n]; n];
            for (p, jp) in act.iter().enumerate() {
                let s: f64 = sp.iter().enumerate().map(|(i, k)| self.a[*k][*jp] * c[i]).sum();
                res[p] = s.max(1e-300).ln() - ln_rho - b[*jp].ln();
                for (q, jq) in act.iter().enumerate() {
                    let d: f64 = sp.iter().enumerate().map(|(i, k)| self.a[*k][*jp] * self.a[*k][*jq] * c[i]).sum();
                    jac[p][q] = d / s.max(1e-300);
                }
                if n > ne {
                    jac[p][ne] = -1.0;
                }
            }
            if let Fix::P(pp) = fix {
                let s: f64 = c.iter().sum();
                res[ne] = s.max(1e-300).ln() - (pp / (RU * t)).ln();
                for (q, jq) in act.iter().enumerate() {
                    jac[ne][q] = sp.iter().enumerate().map(|(i, k)| self.a[*k][*jq] * c[i]).sum::<f64>() / s.max(1e-300);
                }
                jac[ne][ne] = 0.0;
            }
            let err = res.iter().fold(0.0f64, |m, r| m.max(r.abs()));
            if err < 1e-11 {
                conv = true;
                break;
            }
            let mut rhs: Vec<f64> = res.iter().map(|r| -r).collect();
            let mut dz = solve_dense(&mut jac, &mut rhs)?;
            let big = dz.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            if big > 3.0 {
                dz.iter_mut().for_each(|v| *v *= 3.0 / big);
            }
            for (zi, d) in z.iter_mut().zip(&dz) {
                *zi += d;
            }
        }
        if !conv {
            return None;
        }
        let rho = match fix {
            Fix::Rho(r) => r,
            Fix::P(_) => z[ne].exp(),
        };
        let mut y = vec![0.0; ns];
        for (i, k) in sp.iter().enumerate() {
            y[*k] = c[i] * self.w[*k] / rho;
        }
        let s: f64 = y.iter().sum();
        if !(s > 0.0 && s.is_finite()) {
            return None;
        }
        y.iter_mut().for_each(|v| *v /= s);
        if warm.lam.len() != self.ne {
            warm.lam = vec![0.0; self.ne];
        }
        for (p, j) in act.iter().enumerate() {
            warm.lam[*j] = z[p];
        }
        warm.ln_rho = rho.ln();
        warm.t = t;
        Some((y, rho))
    }

    /// Secant iteration on T for f(T, Y(T)) = 0 with the inner equilibrium at fixed ρ or p.
    fn outer(&self, mech: &Mech, fix: Fix, y0: &[f64], t_guess: f64, warm: &mut Warm, f: impl Fn(f64, &[f64], f64) -> f64) -> Option<(f64, Vec<f64>)> {
        if !self.ok {
            return None;
        }
        let b = self.elements(y0);
        let mut t0 = if warm.t > 0.0 && warm.lam.len() == self.ne { warm.t } else { t_guess }.clamp(200.0, 6000.0);
        let (y_a, rho_a) = self.solve_t(mech, t0, fix, &b, y0, warm)?;
        let mut f0 = f(t0, &y_a, rho_a);
        // first step with the frozen heat capacity as slope estimate
        let mix = mech.mix(&y_a);
        let mut t1 = (t0 - f0 / mix.cp(t0).max(100.0)).clamp(0.7 * t0, 1.3 * t0).clamp(150.0, 8000.0);
        let mut last = (y_a, rho_a);
        if f0.abs() < 1e-12 {
            return Some((t0, last.0));
        }
        for _ in 0..60 {
            let (y1, rho1) = self.solve_t(mech, t1, fix, &b, y0, warm)?;
            let f1 = f(t1, &y1, rho1);
            last = (y1, rho1);
            if (t1 - t0).abs() < 1e-10 * t1 || f1 == 0.0 {
                return Some((t1, last.0));
            }
            let d = (f1 - f0) / (t1 - t0);
            if d.abs() < 1e-300 || !d.is_finite() {
                return None;
            }
            let t2 = (t1 - f1 / d).clamp(0.7 * t1, 1.3 * t1).clamp(150.0, 8000.0);
            t0 = t1;
            f0 = f1;
            t1 = t2;
        }
        let _ = last;
        None
    }

    /// Equilibrium at fixed density and specific internal energy: (T, Y).
    pub fn uv(&self, mech: &Mech, rho: f64, e: f64, y0: &[f64], t_guess: f64, warm: &mut Warm) -> Option<(f64, Vec<f64>)> {
        self.outer(mech, Fix::Rho(rho), y0, t_guess, warm, |t, y, _| mech.mix(y).e(t) - e)
    }

    /// Equilibrium at fixed pressure and specific enthalpy: (T, Y).
    pub fn hp(&self, mech: &Mech, p: f64, h: f64, y0: &[f64], t_guess: f64, warm: &mut Warm) -> Option<(f64, Vec<f64>)> {
        self.outer(mech, Fix::P(p), y0, t_guess, warm, |t, y, _| mech.mix(y).h(t) - h)
    }

    /// Equilibrium at fixed pressure and specific entropy: (T, Y).
    pub fn sp(&self, mech: &Mech, p: f64, s: f64, y0: &[f64], t_guess: f64, warm: &mut Warm) -> Option<(f64, Vec<f64>)> {
        self.outer(mech, Fix::P(p), y0, t_guess, warm, |t, y, _| entropy(mech, t, p, y) - s)
    }
}

/// Specific entropy of an ideal-gas mixture [J/(kg·K)]: Σ_k (Y_k/W_k)·(s°_k(T) − R_u ln(X_k p/p°)).
pub fn entropy(mech: &Mech, t: f64, p: f64, y: &[f64]) -> f64 {
    let n: Vec<f64> = y.iter().zip(&mech.species).map(|(y, s)| y.max(0.0) / s.w).collect();
    let nt: f64 = n.iter().sum();
    let mix = mech.mix(y);
    let s_x = -RU * n.iter().filter(|v| **v > 0.0).map(|v| v * (v / nt).ln()).sum::<f64>();
    mix.s0(t) - mix.r * (p / P_REF).ln() + s_x
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gaseous H2/O2 at O/F = 6, 7 MPa, 298.15 K: HP equilibrium T = 3595.22 K (independent numpy Gibbs
    /// minimization, same h2o2.yaml data), H2O mass fraction 0.86927, OH 0.06954.
    #[test]
    fn hp_h2o2_matches_prototype() {
        let mech = super::super::thermo::load("h2o2.yaml", "").unwrap();
        let mut y = vec![0.0; mech.n()];
        y[mech.index("O2").unwrap()] = 6.0 / 7.0;
        y[mech.index("H2").unwrap()] = 1.0 / 7.0;
        let h = mech.mix(&y).h(298.15);
        let eq = Equil::new(&mech);
        let mut w = Warm::default();
        let (t, ye) = eq.hp(&mech, 7e6, h, &y, 3000.0, &mut w).unwrap();
        assert!((t - 3595.22).abs() < 0.05, "T {t}");
        assert!((ye[mech.index("H2O").unwrap()] - 0.86927).abs() < 2e-5);
        assert!((ye[mech.index("OH").unwrap()] - 0.06954).abs() < 2e-5);
        // UV at the same state returns the same composition, warm or cold
        let rho = 7e6 / (mech.mix(&ye).r * t);
        let e = mech.mix(&ye).e(t);
        let (t2, y2) = eq.uv(&mech, rho, e, &y, 2500.0, &mut Warm::default()).unwrap();
        assert!((t2 - t).abs() < 1e-4 && (y2[mech.index("OH").unwrap()] - ye[mech.index("OH").unwrap()]).abs() < 1e-8);
        // SP at the chamber entropy and pressure gives the chamber state back
        let s = entropy(&mech, t, 7e6, &ye);
        let (t3, _) = eq.sp(&mech, 7e6, s, &ye, 3300.0, &mut w).unwrap();
        assert!((t3 - t).abs() < 1e-4);
    }
}

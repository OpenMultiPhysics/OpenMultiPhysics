//! Shifting-equilibrium composition of the nozzle flow from a table built once per run.
//!
//! The reactive part of the gas (the species made of the propellant elements; inert species, those that are
//! the only carrier of their elements such as N2 or Ar in an H/O mechanism, are kept apart) is tabulated at
//! chemical equilibrium over temperature and its partial density, for the element composition of the
//! chamber gas: equilibrium at fixed (T, ρ) by the element-potential method (Gordon & McBride 1994, NASA
//! RP-1311, ch. 2; Reynolds 1986, STANJAN), with the NASA polynomials of the mechanism (the data Cantera
//! uses). For each species c_k = (p°/(R_u T)) exp(−g°_k/(R_u T) + Σ_j a_kj λ_j) and the element balances
//! Σ_k a_kj c_k = ρ b_j are solved by Newton on ln Σ_k a_kj c_k − ln(ρ b_j) (convex in λ), continued along T.
//!
//! In the flow, a cell keeps its density and internal energy: the temperature solves
//! Σ_inert Y_k e_k(T) + (1 − Y_inert) e_eq(T, ρ_R) = e with ρ_R = (1 − Y_inert) ρ, and the reactive species
//! take the tabulated equilibrium fractions (bilinear in T and ln ρ_R: a convex combination of states of the
//! same element composition, so the elements are conserved). Cells whose reactive part has another element
//! composition than the table (mixing with a different gas) stay frozen.

use crate::gas::thermo::{Mech, P_REF, RU};
use rayon::prelude::*;

pub struct EqTable {
    #[allow(dead_code)]
    ns: usize,
    /// species of the table (made of the table elements only) and the inert ones
    pub tab: Vec<usize>,
    pub inert: Vec<usize>,
    /// species that are neither in the table nor inert (set to zero by [`EqTable::apply`])
    other: Vec<usize>,
    /// element counts of the table species (row per table species), element names
    a: Vec<Vec<f64>>,
    pub elems: Vec<String>,
    /// kmol of every table element per kg of the reactive part
    pub b: Vec<f64>,
    t0: f64,
    dt: f64,
    nt: usize,
    l0: f64,
    dl: f64,
    nl: usize,
    /// per node (it · nl + il): internal energy of the reactive part [J/kg] and its mass fractions
    e: Vec<f64>,
    y: Vec<f64>,
    w: Vec<f64>,
}

/// Specific internal energy of species k at T [J/kg].
#[inline]
fn e_k(mech: &Mech, k: usize, t: f64) -> f64 {
    let s = &mech.species[k];
    (s.h_rt(t) - 1.0) * RU * t / s.w
}

/// ln Σ_k a_k exp(x_k) over the species with a_k > 0, and the weights a_k exp(x_k − max) / Σ.
fn lse(a: impl Iterator<Item = (f64, f64)>) -> f64 {
    let v: Vec<(f64, f64)> = a.filter(|(a, _)| *a > 0.0).collect();
    let m = v.iter().map(|(_, x)| *x).fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return f64::NEG_INFINITY;
    }
    m + v.iter().map(|(a, x)| a * (x - m).exp()).sum::<f64>().ln()
}

impl EqTable {
    /// Table for the element composition of the reactive part of `y` (the chamber gas). None when the gas
    /// has no reactive part.
    pub fn build(mech: &Mech, y: &[f64]) -> Option<EqTable> {
        let ns = mech.n();
        let mut names: Vec<String> = vec![];
        for s in &mech.species {
            for (e, _) in &s.elems {
                if !names.contains(e) {
                    names.push(e.clone());
                }
            }
        }
        // inert: every element of the species is carried by this species only
        let carriers = |e: &str| mech.species.iter().filter(|s| s.atoms(e) > 0.0).count();
        let inert: Vec<usize> = (0..ns).filter(|k| !mech.species[*k].elems.is_empty() && mech.species[*k].elems.iter().all(|(e, _)| carriers(e) == 1)).collect();
        let frac: f64 = (0..ns).filter(|k| !inert.contains(k)).map(|k| y[k].max(0.0)).sum();
        if frac < 1e-9 {
            return None;
        }
        let bt: Vec<f64> = names.iter().map(|e| (0..ns).filter(|k| !inert.contains(k)).map(|k| y[k].max(0.0) * mech.species[k].atoms(e) / mech.species[k].w).sum::<f64>() / frac).collect();
        let elems: Vec<String> = names.iter().zip(&bt).filter(|(_, b)| **b > 0.0).map(|(e, _)| e.clone()).collect();
        let b: Vec<f64> = bt.iter().copied().filter(|b| *b > 0.0).collect();
        let tab: Vec<usize> = (0..ns).filter(|k| !inert.contains(k) && mech.species[*k].elems.iter().all(|(e, _)| elems.contains(e))).collect();
        if tab.is_empty() || elems.is_empty() {
            return None;
        }
        let a: Vec<Vec<f64>> = tab.iter().map(|k| elems.iter().map(|e| mech.species[*k].atoms(e)).collect()).collect();
        let w: Vec<f64> = tab.iter().map(|k| mech.species[*k].w).collect();
        let (t0, dt, nt) = (200.0, 25.0, 233);
        let (l0, nl) = ((1e-5f64).ln(), 81);
        let dl = ((1e3f64).ln() - l0) / (nl - 1) as f64;
        let ntab = tab.len();
        let ne = elems.len();
        // columns of constant density, continued in T from 3000 K up and down
        let cols: Vec<(Vec<f64>, Vec<f64>)> = (0..nl)
            .into_par_iter()
            .map(|il| {
                let rho = (l0 + dl * il as f64).exp();
                let mut e_col = vec![0.0; nt];
                let mut y_col = vec![0.0; nt * ntab];
                let start = ((3000.0 - t0) / dt) as usize;
                let mut lam: Vec<f64> = b.iter().map(|bj| (rho * bj).ln() - (P_REF / (RU * 3000.0)).ln()).collect();
                let lam_start;
                {
                    let r = tv(mech, &tab, &a, &w, &b, t0 + dt * start as f64, rho, &mut lam);
                    lam_start = lam.clone();
                    store(mech, &tab, &r, t0 + dt * start as f64, &mut e_col[start], &mut y_col[start * ntab..(start + 1) * ntab]);
                }
                for it in start + 1..nt {
                    let t = t0 + dt * it as f64;
                    let r = tv(mech, &tab, &a, &w, &b, t, rho, &mut lam);
                    store(mech, &tab, &r, t, &mut e_col[it], &mut y_col[it * ntab..(it + 1) * ntab]);
                }
                lam = lam_start;
                for it in (0..start).rev() {
                    let t = t0 + dt * it as f64;
                    let r = tv(mech, &tab, &a, &w, &b, t, rho, &mut lam);
                    store(mech, &tab, &r, t, &mut e_col[it], &mut y_col[it * ntab..(it + 1) * ntab]);
                }
                let _ = ne;
                (e_col, y_col)
            })
            .collect();
        let mut e = vec![0.0; nt * nl];
        let mut yv = vec![0.0; nt * nl * ntab];
        for (il, (ec, yc)) in cols.iter().enumerate() {
            for it in 0..nt {
                e[it * nl + il] = ec[it];
                yv[(it * nl + il) * ntab..(it * nl + il + 1) * ntab].copy_from_slice(&yc[it * ntab..(it + 1) * ntab]);
            }
        }
        let other: Vec<usize> = (0..ns).filter(|k| !tab.contains(k) && !inert.contains(k)).collect();
        Some(EqTable { ns, tab, inert, other, a, elems, b, t0, dt, nt, l0, dl, nl, e, y: yv, w })
    }

    /// Number of table nodes.
    pub fn size(&self) -> usize {
        self.nt * self.nl
    }

    /// Whether the reactive part of `y` has the element composition of the table (relative 1e-4).
    pub fn matches(&self, y: &[f64]) -> bool {
        let frac: f64 = 1.0 - self.inert.iter().map(|k| y[*k]).sum::<f64>();
        if frac < 1e-6 {
            return false;
        }
        let in_tab: f64 = self.tab.iter().map(|k| y[*k]).sum();
        if in_tab < frac * (1.0 - 1e-7) {
            return false;
        }
        let bmax = self.b.iter().fold(0.0f64, |a, b| a.max(*b));
        for j in 0..self.b.len() {
            let bj: f64 = self.tab.iter().enumerate().map(|(i, k)| y[*k] * self.a[i][j] / self.w[i]).sum::<f64>() / frac;
            if (bj - self.b[j]).abs() > 1e-4 * bmax {
                return false;
            }
        }
        true
    }

    /// Bilinear weights at (T, l = ln ρ_R): node indices and weights, T clamped to the table.
    #[inline]
    fn at(&self, t: f64, l: f64) -> ([usize; 4], [f64; 4]) {
        let ft = ((t - self.t0) / self.dt).clamp(0.0, (self.nt - 1) as f64 - 1e-9);
        let fl = ((l - self.l0) / self.dl).clamp(0.0, (self.nl - 1) as f64 - 1e-9);
        let (it, il) = (ft as usize, fl as usize);
        let (st, sl) = (ft - it as f64, fl - il as f64);
        let n = |a: usize, b: usize| a * self.nl + b;
        ([n(it, il), n(it + 1, il), n(it, il + 1), n(it + 1, il + 1)], [(1.0 - st) * (1.0 - sl), st * (1.0 - sl), (1.0 - st) * sl, st * sl])
    }

    fn e_tab(&self, t: f64, l: f64) -> f64 {
        let (i, w) = self.at(t, l);
        (0..4).map(|k| w[k] * self.e[i[k]]).sum()
    }

    /// Equilibrium of a cell at its density and internal energy: new mass fractions (in place) and T; None
    /// (unchanged) when the cell is not in the table's element composition or outside its range.
    pub fn apply(&self, mech: &Mech, rho: f64, e: f64, y: &mut [f64], t_guess: f64) -> Option<f64> {
        if !self.matches(y) {
            return None;
        }
        let yi: f64 = self.inert.iter().map(|k| y[*k]).sum();
        let frac = 1.0 - yi;
        let l = (frac * rho).ln();
        if l < self.l0 - 1e-9 || l > self.l0 + self.dl * (self.nl - 1) as f64 + 1e-9 {
            return None;
        }
        // inert species absent from the cell add exactly nothing (their terms are zero)
        let f = |t: f64| -> f64 { self.inert.iter().filter(|k| y[**k] != 0.0).map(|k| y[*k] * e_k(mech, *k, t)).sum::<f64>() + frac * self.e_tab(t, l) - e };
        let (tlo, thi) = (self.t0, self.t0 + self.dt * (self.nt - 1) as f64);
        // bracket by walking the table nodes from the guess, then regula falsi
        let mut a = (((t_guess.clamp(tlo, thi) - self.t0) / self.dt).floor() * self.dt + self.t0).min(thi - self.dt);
        let mut fa = f(a);
        let mut b = a + self.dt;
        let mut fb = f(b);
        let mut guard = 0;
        while fa * fb > 0.0 {
            guard += 1;
            if guard > self.nt {
                return None;
            }
            if fa > 0.0 {
                if a <= tlo + 1e-9 {
                    return None;
                }
                b = a;
                fb = fa;
                a -= self.dt;
                fa = f(a);
            } else {
                if b >= thi - 1e-9 {
                    return None;
                }
                a = b;
                fa = fb;
                b += self.dt;
                fb = f(b);
            }
        }
        let mut t = if (fb - fa).abs() < 1e-30 { 0.5 * (a + b) } else { a - fa * (b - a) / (fb - fa) };
        for _ in 0..3 {
            let ft = f(t);
            if ft.abs() < 1e-9 * e.abs().max(1e3) {
                break;
            }
            if ft * fa < 0.0 {
                b = t;
                fb = ft;
            } else {
                a = t;
                fa = ft;
            }
            t = if (fb - fa).abs() < 1e-30 { 0.5 * (a + b) } else { a - fa * (b - a) / (fb - fa) };
        }
        let (i, w) = self.at(t, l);
        let n = self.tab.len();
        for (s, k) in self.tab.iter().enumerate() {
            y[*k] = frac * (0..4).map(|q| w[q] * self.y[i[q] * n + s]).sum::<f64>();
        }
        for k in &self.other {
            y[*k] = 0.0;
        }
        Some(t)
    }
}

/// Equilibrium at (T, ρ) of the table species: ln c_k [kmol/m³] (λ warm-started and updated).
#[allow(clippy::too_many_arguments)]
fn tv(mech: &Mech, tab: &[usize], a: &[Vec<f64>], _w: &[f64], b: &[f64], t: f64, rho: f64, lam: &mut [f64]) -> Vec<f64> {
    let ne = b.len();
    let lc0 = (P_REF / (RU * t)).ln();
    let g: Vec<f64> = tab.iter().map(|k| mech.species[*k].h_rt(t) - mech.species[*k].s_r(t)).collect();
    let lnc = |lam: &[f64]| -> Vec<f64> { (0..tab.len()).map(|i| lc0 - g[i] + (0..ne).map(|j| a[i][j] * lam[j]).sum::<f64>()).collect() };
    let target: Vec<f64> = b.iter().map(|bj| (rho * bj).ln()).collect();
    for _ in 0..200 {
        let x = lnc(lam);
        let mut fv = vec![0.0; ne];
        let mut jm = vec![vec![0.0; ne]; ne];
        for j in 0..ne {
            let l = lse((0..tab.len()).map(|i| (a[i][j], x[i])));
            fv[j] = l - target[j];
            for (i, xi) in x.iter().enumerate() {
                if a[i][j] > 0.0 {
                    let wgt = a[i][j] * (xi - l).exp();
                    for q in 0..ne {
                        jm[j][q] += wgt * a[i][q];
                    }
                }
            }
        }
        let err = fv.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        if err < 1e-12 {
            break;
        }
        let Some(d) = solve(jm, fv) else { break };
        let big = d.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let s = if big > 2.0 { 2.0 / big } else { 1.0 };
        for j in 0..ne {
            lam[j] -= s * d[j];
        }
    }
    lnc(lam)
}

/// Stores a node: mass fractions of the table species (normalized) and the internal energy.
fn store(mech: &Mech, tab: &[usize], lnc: &[f64], t: f64, e: &mut f64, y: &mut [f64]) {
    let mut sum = 0.0;
    for (i, k) in tab.iter().enumerate() {
        y[i] = lnc[i].exp() * mech.species[*k].w;
        sum += y[i];
    }
    let mut en = 0.0;
    for (i, k) in tab.iter().enumerate() {
        y[i] /= sum;
        en += y[i] * e_k(mech, *k, t);
    }
    *e = en;
}

/// Gaussian elimination with partial pivoting.
fn solve(mut m: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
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
            for k in c..n {
                m[r][k] -= f * m[c][k];
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|k| m[r][k] * x[k]).sum();
        x[r] = (b[r] - s) / m[r][r];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

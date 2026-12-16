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

use super::thermo::{Mech, Mix, P_REF, RU};

/// Largest active element count handled on the stack (covers all standard combustion mechanisms).
const MAX_E: usize = 12;
/// Largest linear system dimension on the stack: `MAX_E` element potentials + optional `ln ρ`.
const MAX_N: usize = MAX_E + 1;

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
    /// atoms of every element (columns) in every species (rows), flattened row-major `[k * ne + j]`
    a: Vec<f64>,
    w: Vec<f64>,
    ne: usize,
    /// false when the mechanism has charged species (electrons): use another solver
    pub ok: bool,
}

/// Stack-allocated Gaussian elimination with partial pivoting for `n <= MAX_N`.
#[inline]
fn solve_dense_stack(m: &mut [[f64; MAX_N]; MAX_N], b: &mut [f64; MAX_N], n: usize) -> Option<[f64; MAX_N]> {
    for c in 0..n {
        let mut piv = c;
        let mut best = m[c][c].abs();
        for (r, row) in m.iter().enumerate().take(n).skip(c + 1) {
            let v = row[c].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best < 1e-300 {
            return None;
        }
        if piv != c {
            m.swap(c, piv);
            b.swap(c, piv);
        }
        let inv_diag = 1.0 / m[c][c];
        for r in c + 1..n {
            let f = m[r][c] * inv_diag;
            if f != 0.0 {
                for k in c + 1..n {
                    m[r][k] -= f * m[c][k];
                }
                b[r] -= f * b[c];
            }
        }
    }
    let mut x = [0.0; MAX_N];
    for r in (0..n).rev() {
        let mut s = 0.0;
        for k in r + 1..n {
            s += m[r][k] * x[k];
        }
        let v = (b[r] - s) / m[r][r];
        if !v.is_finite() {
            return None;
        }
        x[r] = v;
    }
    Some(x)
}

/// Heap fallback Gaussian elimination (partial pivoting) for `n > MAX_N`, operating on flat row-major `m`.
fn solve_dense_flat(m: &mut [f64], b: &mut [f64], x: &mut [f64], n: usize) -> bool {
    for c in 0..n {
        let mut piv = c;
        let mut best = m[c * n + c].abs();
        for r in c + 1..n {
            let v = m[r * n + c].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best < 1e-300 {
            return false;
        }
        if piv != c {
            for k in c..n {
                m.swap(c * n + k, piv * n + k);
            }
            b.swap(c, piv);
        }
        let inv_diag = 1.0 / m[c * n + c];
        for r in c + 1..n {
            let f = m[r * n + c] * inv_diag;
            if f != 0.0 {
                for k in c + 1..n {
                    m[r * n + k] -= f * m[c * n + k];
                }
                b[r] -= f * b[c];
            }
        }
    }
    for r in (0..n).rev() {
        let mut s = 0.0;
        for k in r + 1..n {
            s += m[r * n + k] * x[k];
        }
        let v = (b[r] - s) / m[r * n + r];
        if !v.is_finite() {
            return false;
        }
        x[r] = v;
    }
    true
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
        let ne = names.len();
        let mut a = vec![0.0; mech.species.len() * ne];
        for (k, s) in mech.species.iter().enumerate() {
            for (j, e) in names.iter().enumerate() {
                a[k * ne + j] = s.atoms(e);
            }
        }
        Equil { a, w: mech.species.iter().map(|s| s.w).collect(), ne, ok }
    }

    #[inline(always)]
    fn atom(&self, k: usize, j: usize) -> f64 {
        self.a[k * self.ne + j]
    }

    /// Element moles per unit mass [kmol/kg] of mass fractions y, written into `b`.
    fn elements_into(&self, y: &[f64], b: &mut [f64]) {
        b.fill(0.0);
        let ne = self.ne;
        for (k, &yk) in y.iter().enumerate() {
            if yk <= 0.0 {
                continue;
            }
            let n = yk / self.w[k];
            let row = &self.a[k * ne..(k + 1) * ne];
            for j in 0..ne {
                b[j] += row[j] * n;
            }
        }
    }

    /// Equilibrium at fixed T and ρ (or p): writes mass fractions into `y_out` and returns density.
    /// Uses stack arrays when `act.len() <= MAX_E` so the inner Newton loop performs zero heap allocations.
    fn solve_t_into(
        &self,
        mech: &Mech,
        t: f64,
        fix: Fix,
        act: &[usize],
        ln_b: &[f64],
        sp: &[usize],
        y0: &[f64],
        warm: &mut Warm,
        g: &mut [f64],
        c: &mut [f64],
        y_out: &mut [f64],
    ) -> Option<f64> {
        let ns = self.w.len();
        let ne = act.len();
        let is_p = matches!(fix, Fix::P(_));
        let n = ne + is_p as usize;
        for (i, &k) in sp.iter().enumerate() {
            let s = &mech.species[k];
            g[i] = s.h_rt(t) - s.s_r(t);
        }
        let ln_c0 = (P_REF / (RU * t)).ln();
        let ln_rho_guess = match fix {
            Fix::Rho(r) => r.ln(),
            Fix::P(p) => {
                let nt: f64 = y0.iter().zip(&self.w).map(|(y, w)| y.max(0.0) / w).sum();
                (p / (RU * t * nt.max(1e-30))).ln()
            }
        };
        let ln_p_rt = match fix {
            Fix::P(pp) => (pp / (RU * t)).ln(),
            Fix::Rho(_) => 0.0,
        };
        let ln_rho_fix = match fix {
            Fix::Rho(r) => r.ln(),
            Fix::P(_) => 0.0,
        };

        let rho = if ne <= MAX_E {
            let mut z = [0.0; MAX_N];
            if warm.lam.len() == self.ne && warm.lam.iter().all(|v| v.is_finite()) {
                for (i, &j) in act.iter().enumerate() {
                    z[i] = warm.lam[j];
                }
                if is_p {
                    z[ne] = if warm.ln_rho.is_finite() && warm.ln_rho != 0.0 { warm.ln_rho } else { ln_rho_guess };
                }
            } else {
                let rho_g = ln_rho_guess.exp();
                let mut m = [[0.0; MAX_N]; MAX_N];
                let mut r = [0.0; MAX_N];
                for (i, &k) in sp.iter().enumerate() {
                    if y0[k] <= 1e-12 {
                        continue;
                    }
                    let tk = (rho_g * y0[k] / self.w[k]).ln() + g[i] - ln_c0;
                    for p in 0..ne {
                        let ap = self.atom(k, act[p]);
                        if ap == 0.0 {
                            continue;
                        }
                        r[p] += ap * tk;
                        for q in p..ne {
                            m[p][q] += ap * self.atom(k, act[q]);
                        }
                    }
                }
                for p in 0..ne {
                    for q in p + 1..ne {
                        m[q][p] = m[p][q];
                    }
                    m[p][p] += 1e-8 * (1.0 + m[p][p]);
                }
                let x = solve_dense_stack(&mut m, &mut r, ne)?;
                z[..ne].copy_from_slice(&x[..ne]);
                if is_p {
                    z[ne] = ln_rho_guess;
                }
            }

            let mut conv = false;
            let mut res = [0.0; MAX_N];
            let mut rhs = [0.0; MAX_N];
            let mut jac = [[0.0; MAX_N]; MAX_N];
            let mut s_elem = [0.0; MAX_E];
            for _ in 0..100 {
                let mut s_tot = 0.0;
                for p in 0..ne {
                    s_elem[p] = 0.0;
                    for q in p..ne {
                        jac[p][q] = 0.0;
                    }
                }
                for (i, &k) in sp.iter().enumerate() {
                    let mut e = ln_c0 - g[i];
                    for p in 0..ne {
                        e += self.atom(k, act[p]) * z[p];
                    }
                    let ci = e.clamp(-700.0, 300.0).exp();
                    c[i] = ci;
                    s_tot += ci;
                    for p in 0..ne {
                        let ap = self.atom(k, act[p]);
                        if ap == 0.0 {
                            continue;
                        }
                        let ap_c = ap * ci;
                        s_elem[p] += ap_c;
                        for q in p..ne {
                            jac[p][q] += ap_c * self.atom(k, act[q]);
                        }
                    }
                }
                let ln_rho = if is_p { z[ne] } else { ln_rho_fix };
                let mut err = 0.0f64;
                for p in 0..ne {
                    for q in p + 1..ne {
                        jac[q][p] = jac[p][q];
                    }
                }
                for p in 0..ne {
                    let sp_clamped = s_elem[p].max(1e-300);
                    let rp = sp_clamped.ln() - ln_rho - ln_b[p];
                    res[p] = rp;
                    err = err.max(rp.abs());
                    let inv_s = 1.0 / sp_clamped;
                    for q in 0..ne {
                        jac[p][q] *= inv_s;
                    }
                    if is_p {
                        jac[p][ne] = -1.0;
                    }
                }
                if is_p {
                    let st_clamped = s_tot.max(1e-300);
                    let rp = st_clamped.ln() - ln_p_rt;
                    res[ne] = rp;
                    err = err.max(rp.abs());
                    let inv_st = 1.0 / st_clamped;
                    for q in 0..ne {
                        jac[ne][q] = s_elem[q] * inv_st;
                    }
                    jac[ne][ne] = 0.0;
                }
                if err < 1e-11 {
                    conv = true;
                    break;
                }
                for i in 0..n {
                    rhs[i] = -res[i];
                }
                let mut dz = solve_dense_stack(&mut jac, &mut rhs, n)?;
                let mut big = 0.0f64;
                for &v in &dz[..n] {
                    big = big.max(v.abs());
                }
                if big > 3.0 {
                    let sc = 3.0 / big;
                    for v in &mut dz[..n] {
                        *v *= sc;
                    }
                }
                for i in 0..n {
                    z[i] += dz[i];
                }
            }
            if !conv {
                return None;
            }
            if warm.lam.len() != self.ne {
                warm.lam = vec![0.0; self.ne];
            }
            for (p, &j) in act.iter().enumerate() {
                warm.lam[j] = z[p];
            }
            match fix {
                Fix::Rho(r) => r,
                Fix::P(_) => z[ne].exp(),
            }
        } else {
            let mut z = vec![0.0; n];
            let mut x_tmp = vec![0.0; n];
            if warm.lam.len() == self.ne && warm.lam.iter().all(|v| v.is_finite()) {
                for (i, &j) in act.iter().enumerate() {
                    z[i] = warm.lam[j];
                }
                if is_p {
                    z[ne] = if warm.ln_rho.is_finite() && warm.ln_rho != 0.0 { warm.ln_rho } else { ln_rho_guess };
                }
            } else {
                let rho_g = ln_rho_guess.exp();
                let mut m = vec![0.0; ne * ne];
                let mut r = vec![0.0; ne];
                for (i, &k) in sp.iter().enumerate() {
                    if y0[k] <= 1e-12 {
                        continue;
                    }
                    let tk = (rho_g * y0[k] / self.w[k]).ln() + g[i] - ln_c0;
                    for p in 0..ne {
                        let ap = self.atom(k, act[p]);
                        if ap == 0.0 {
                            continue;
                        }
                        r[p] += ap * tk;
                        for q in 0..ne {
                            m[p * ne + q] += ap * self.atom(k, act[q]);
                        }
                    }
                }
                for p in 0..ne {
                    m[p * ne + p] += 1e-8 * (1.0 + m[p * ne + p]);
                }
                if !solve_dense_flat(&mut m, &mut r, &mut x_tmp[..ne], ne) {
                    return None;
                }
                z[..ne].copy_from_slice(&x_tmp[..ne]);
                if is_p {
                    z[ne] = ln_rho_guess;
                }
            }

            let mut conv = false;
            let mut res = vec![0.0; n];
            let mut rhs = vec![0.0; n];
            let mut jac = vec![0.0; n * n];
            let mut s_elem = vec![0.0; ne];
            for _ in 0..100 {
                let mut s_tot = 0.0;
                s_elem.fill(0.0);
                jac.fill(0.0);
                for (i, &k) in sp.iter().enumerate() {
                    let mut e = ln_c0 - g[i];
                    for p in 0..ne {
                        e += self.atom(k, act[p]) * z[p];
                    }
                    let ci = e.clamp(-700.0, 300.0).exp();
                    c[i] = ci;
                    s_tot += ci;
                    for p in 0..ne {
                        let ap = self.atom(k, act[p]);
                        if ap == 0.0 {
                            continue;
                        }
                        let ap_c = ap * ci;
                        s_elem[p] += ap_c;
                        for q in p..ne {
                            jac[p * n + q] += ap_c * self.atom(k, act[q]);
                        }
                    }
                }
                let ln_rho = if is_p { z[ne] } else { ln_rho_fix };
                let mut err = 0.0f64;
                for p in 0..ne {
                    for q in p + 1..ne {
                        jac[q * n + p] = jac[p * n + q];
                    }
                }
                for p in 0..ne {
                    let sp_clamped = s_elem[p].max(1e-300);
                    let rp = sp_clamped.ln() - ln_rho - ln_b[p];
                    res[p] = rp;
                    err = err.max(rp.abs());
                    let inv_s = 1.0 / sp_clamped;
                    for q in 0..ne {
                        jac[p * n + q] *= inv_s;
                    }
                    if is_p {
                        jac[p * n + ne] = -1.0;
                    }
                }
                if is_p {
                    let st_clamped = s_tot.max(1e-300);
                    let rp = st_clamped.ln() - ln_p_rt;
                    res[ne] = rp;
                    err = err.max(rp.abs());
                    let inv_st = 1.0 / st_clamped;
                    for q in 0..ne {
                        jac[ne * n + q] = s_elem[q] * inv_st;
                    }
                    jac[ne * n + ne] = 0.0;
                }
                if err < 1e-11 {
                    conv = true;
                    break;
                }
                for i in 0..n {
                    rhs[i] = -res[i];
                }
                if !solve_dense_flat(&mut jac, &mut rhs, &mut x_tmp, n) {
                    return None;
                }
                let big = x_tmp.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                if big > 3.0 {
                    let sc = 3.0 / big;
                    x_tmp.iter_mut().for_each(|v| *v *= sc);
                }
                for (zi, &d) in z.iter_mut().zip(&x_tmp) {
                    *zi += d;
                }
            }
            if !conv {
                return None;
            }
            if warm.lam.len() != self.ne {
                warm.lam = vec![0.0; self.ne];
            }
            for (p, &j) in act.iter().enumerate() {
                warm.lam[j] = z[p];
            }
            match fix {
                Fix::Rho(r) => r,
                Fix::P(_) => z[ne].exp(),
            }
        };

        y_out[..ns].fill(0.0);
        let inv_rho = 1.0 / rho;
        let mut s = 0.0;
        for (i, &k) in sp.iter().enumerate() {
            let yk = c[i] * self.w[k] * inv_rho;
            y_out[k] = yk;
            s += yk;
        }
        if !(s > 0.0 && s.is_finite()) {
            return None;
        }
        let inv_s = 1.0 / s;
        for v in y_out[..ns].iter_mut() {
            *v *= inv_s;
        }
        warm.ln_rho = rho.ln();
        warm.t = t;
        Some(rho)
    }

    /// Secant iteration on T for `f(mix, T, Y(T), ρ) = 0` with the inner equilibrium at fixed ρ or p.
    /// Writes the converged mass fractions into `y_out` and returns `T`.
    fn outer_into(
        &self,
        mech: &Mech,
        fix: Fix,
        y0: &[f64],
        t_guess: f64,
        warm: &mut Warm,
        y_out: &mut [f64],
        f: impl Fn(&Mix, f64, &[f64], f64) -> f64,
    ) -> Option<f64> {
        if !self.ok {
            return None;
        }
        let ns = self.w.len();
        let mut b_stack = [0.0; MAX_E];
        let mut b_heap = Vec::new();
        let b: &[f64] = if self.ne <= MAX_E {
            self.elements_into(y0, &mut b_stack[..self.ne]);
            &b_stack[..self.ne]
        } else {
            b_heap.resize(self.ne, 0.0);
            self.elements_into(y0, &mut b_heap);
            &b_heap
        };
        let bmax = b.iter().copied().fold(0.0f64, f64::max);
        if bmax <= 0.0 {
            return None;
        }
        let mut act_stack = [0usize; MAX_E];
        let mut ln_b_stack = [0.0f64; MAX_E];
        let mut act_heap = Vec::new();
        let mut ln_b_heap = Vec::new();
        let (act, ln_b): (&[usize], &[f64]) = if self.ne <= MAX_E {
            let mut n_act = 0;
            for (j, &bj) in b.iter().enumerate() {
                if bj > 1e-16 * bmax {
                    act_stack[n_act] = j;
                    ln_b_stack[n_act] = bj.ln();
                    n_act += 1;
                }
            }
            (&act_stack[..n_act], &ln_b_stack[..n_act])
        } else {
            for (j, &bj) in b.iter().enumerate() {
                if bj > 1e-16 * bmax {
                    act_heap.push(j);
                    ln_b_heap.push(bj.ln());
                }
            }
            (&act_heap, &ln_b_heap)
        };
        let mut sp_stack = [0usize; 64];
        let mut sp_heap = Vec::new();
        let sp: &[usize] = if ns <= 64 {
            let mut n_sp = 0;
            for k in 0..ns {
                if (0..self.ne).all(|j| self.atom(k, j) == 0.0 || act.contains(&j)) {
                    sp_stack[n_sp] = k;
                    n_sp += 1;
                }
            }
            &sp_stack[..n_sp]
        } else {
            for k in 0..ns {
                if (0..self.ne).all(|j| self.atom(k, j) == 0.0 || act.contains(&j)) {
                    sp_heap.push(k);
                }
            }
            &sp_heap
        };
        let mut g_stack = [0.0f64; 64];
        let mut c_stack = [0.0f64; 64];
        let mut g_heap = Vec::new();
        let mut c_heap = Vec::new();
        let (g, c): (&mut [f64], &mut [f64]) = if sp.len() <= 64 {
            (&mut g_stack[..sp.len()], &mut c_stack[..sp.len()])
        } else {
            g_heap.resize(sp.len(), 0.0);
            c_heap.resize(sp.len(), 0.0);
            (&mut g_heap, &mut c_heap)
        };

        let mut t0 = if warm.t > 0.0 && warm.lam.len() == self.ne { warm.t } else { t_guess }.clamp(200.0, 6000.0);
        let rho_a = self.solve_t_into(mech, t0, fix, act, ln_b, sp, y0, warm, g, c, y_out)?;
        let mut mix = mech.mix(&y_out[..ns]);
        let mut f0 = f(&mix, t0, &y_out[..ns], rho_a);
        // first step with the frozen heat capacity as slope estimate
        let mut t1 = (t0 - f0 / mix.cp(t0).max(100.0)).clamp(0.7 * t0, 1.3 * t0).clamp(150.0, 8000.0);
        if f0.abs() < 1e-12 {
            return Some(t0);
        }
        for _ in 0..60 {
            let rho1 = self.solve_t_into(mech, t1, fix, act, ln_b, sp, y0, warm, g, c, y_out)?;
            mech.mix_into(&y_out[..ns], &mut mix);
            let f1 = f(&mix, t1, &y_out[..ns], rho1);
            if (t1 - t0).abs() < 1e-10 * t1 || f1 == 0.0 {
                return Some(t1);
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
        None
    }

    /// Equilibrium at fixed density and specific internal energy, writing `Y` into `y_out` in place.
    pub fn uv_into(
        &self,
        mech: &Mech,
        rho: f64,
        e: f64,
        y0: &[f64],
        t_guess: f64,
        warm: &mut Warm,
        y_out: &mut [f64],
    ) -> Option<f64> {
        self.outer_into(mech, Fix::Rho(rho), y0, t_guess, warm, y_out, |mix, t, _, _| mix.e(t) - e)
    }

    /// Equilibrium at fixed density and specific internal energy: (T, Y).
    pub fn uv(
        &self,
        mech: &Mech,
        rho: f64,
        e: f64,
        y0: &[f64],
        t_guess: f64,
        warm: &mut Warm,
    ) -> Option<(f64, Vec<f64>)> {
        let mut y = vec![0.0; self.w.len()];
        let t = self.uv_into(mech, rho, e, y0, t_guess, warm, &mut y)?;
        Some((t, y))
    }

    /// Equilibrium at fixed pressure and specific enthalpy: (T, Y).
    pub fn hp(
        &self,
        mech: &Mech,
        p: f64,
        h: f64,
        y0: &[f64],
        t_guess: f64,
        warm: &mut Warm,
    ) -> Option<(f64, Vec<f64>)> {
        let mut y = vec![0.0; self.w.len()];
        let t = self.outer_into(mech, Fix::P(p), y0, t_guess, warm, &mut y, |mix, t, _, _| mix.h(t) - h)?;
        Some((t, y))
    }

    /// Equilibrium at fixed pressure and specific entropy: (T, Y).
    pub fn sp(
        &self,
        mech: &Mech,
        p: f64,
        s: f64,
        y0: &[f64],
        t_guess: f64,
        warm: &mut Warm,
    ) -> Option<(f64, Vec<f64>)> {
        let mut y = vec![0.0; self.w.len()];
        let t = self.outer_into(mech, Fix::P(p), y0, t_guess, warm, &mut y, |mix, t, yy, _| {
            entropy_with_mix(mech, mix, t, p, yy) - s
        })?;
        Some((t, y))
    }
}

#[inline]
fn entropy_with_mix(mech: &Mech, mix: &Mix, t: f64, p: f64, y: &[f64]) -> f64 {
    let mut nt = 0.0;
    for (&yk, s) in y.iter().zip(&mech.species) {
        if yk > 0.0 {
            nt += yk / s.w;
        }
    }
    let mut s_x = 0.0;
    if nt > 0.0 {
        let inv_nt = 1.0 / nt;
        for (&yk, s) in y.iter().zip(&mech.species) {
            if yk > 0.0 {
                let v = yk / s.w;
                s_x -= RU * v * (v * inv_nt).ln();
            }
        }
    }
    mix.s0(t) - mix.r * (p / P_REF).ln() + s_x
}

/// Specific entropy of an ideal-gas mixture [J/(kg·K)]: Σ_k (Y_k/W_k)·(s°_k(T) − R_u ln(X_k p/p°)).
pub fn entropy(mech: &Mech, t: f64, p: f64, y: &[f64]) -> f64 {
    let mix = mech.mix(y);
    entropy_with_mix(mech, &mix, t, p, y)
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

//! Generalized symmetric eigenproblems K x = λ M x (K symmetric, M symmetric positive definite)
//! for the eigenvalues closest to a shift σ: shift-invert block subspace iteration with
//! Rayleigh–Ritz projection (Bathe 2014, "Finite Element Procedures", §11.6; Saad 2011,
//! "Numerical Methods for Large Eigenvalue Problems", §5.1). Block size p = nev + max(nev, 8), so
//! repeated eigenvalues (symmetric rooms, cubes) are found with their full multiplicity, which a
//! single-vector Lanczos process misses in exact arithmetic.
//!
//! An optional `deflate` projector removes a known invariant subspace (the gradient null space of
//! the curl–curl operator, see `pde::maxwell`) from every iterate.
//!
//! Small problems (n ≤ 400) are solved densely (Cholesky reduction to a standard problem and the
//! symmetric eigensolver of faer).

use super::direct::{Csr, DirectSolver};
use faer::{Mat, Side};

/// Eigenpairs, eigenvalues ascending, vectors M-orthonormal.
#[derive(Clone, Debug, Default)]
pub struct EigenResult {
    pub values: Vec<f64>,
    pub vectors: Vec<Vec<f64>>,
    pub iterations: usize,
    /// largest relative residual ‖Kx − λMx‖ / ((|λ| + |σ| + ε)‖Mx‖) of the returned pairs
    pub residual: f64,
}

/// Deterministic pseudo-random numbers in [−1, 1) (no external crate, reproducible runs).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

fn mdot(m: &Csr, a: &[f64], b: &[f64]) -> f64 {
    let mb = m.mul(b);
    a.iter().zip(&mb).map(|(x, y)| x * y).sum()
}

/// Dense symmetric eigen-decomposition (ascending) of an n × n matrix.
fn dense_sym_eig(a: &[Vec<f64>]) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    let n = a.len();
    let mat = Mat::<f64>::from_fn(n, n, |i, j| 0.5 * (a[i][j] + a[j][i]));
    let evd = mat.self_adjoint_eigen(Side::Lower).map_err(|e| format!("dense eigensolver failed: {e:?}"))?;
    let s = evd.S().column_vector();
    let u = evd.U();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&i, &j| s[i].partial_cmp(&s[j]).unwrap_or(std::cmp::Ordering::Equal));
    let vals = idx.iter().map(|&i| s[i]).collect();
    let vecs = idx.iter().map(|&i| (0..n).map(|r| u[(r, i)]).collect()).collect();
    Ok((vals, vecs))
}

/// Dense Cholesky factor L (lower) of an SPD matrix.
fn cholesky(a: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, String> {
    let n = a.len();
    let mut l = vec![vec![0.0; n]; n];
    for j in 0..n {
        let mut d = a[j][j];
        for k in 0..j {
            d -= l[j][k] * l[j][k];
        }
        if d <= 0.0 || !d.is_finite() {
            return Err("the mass matrix is not positive definite".into());
        }
        let dj = d.sqrt();
        l[j][j] = dj;
        for i in j + 1..n {
            let mut s = a[i][j];
            for k in 0..j {
                s -= l[i][k] * l[j][k];
            }
            l[i][j] = s / dj;
        }
    }
    Ok(l)
}

/// All eigenpairs of the dense generalized problem K x = λ M x (ascending, M-orthonormal vectors).
pub fn dense_gen_eig(k: &[Vec<f64>], m: &[Vec<f64>]) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    let n = k.len();
    let l = cholesky(m)?;
    // C = L⁻¹ K L⁻ᵀ: solve L Y = K, then L Cᵀ = Yᵀ
    let fwd = |b: &[f64]| -> Vec<f64> {
        let mut x = vec![0.0; n];
        for i in 0..n {
            let mut s = b[i];
            for k2 in 0..i {
                s -= l[i][k2] * x[k2];
            }
            x[i] = s / l[i][i];
        }
        x
    };
    let y: Vec<Vec<f64>> = (0..n).map(|j| fwd(&(0..n).map(|i| k[i][j]).collect::<Vec<_>>())).collect(); // column j of L⁻¹K
    let c: Vec<Vec<f64>> = (0..n).map(|i| fwd(&(0..n).map(|j| y[j][i]).collect::<Vec<_>>())).collect(); // row i of (L⁻¹ (L⁻¹K)ᵀ)
    let (vals, z) = dense_sym_eig(&c)?;
    // x = L⁻ᵀ z
    let back = |b: &[f64]| -> Vec<f64> {
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut s = b[i];
            for k2 in i + 1..n {
                s -= l[k2][i] * x[k2];
            }
            x[i] = s / l[i][i];
        }
        x
    };
    let vecs = z.iter().map(|v| back(v)).collect();
    Ok((vals, vecs))
}

/// The `nev` eigenpairs of K x = λ M x closest to `sigma` (n × n, entries as triplets with
/// duplicates summed), returned in ascending order. `deflate` (optional) projects a vector onto the
/// subspace to search (e.g. M-orthogonally to a null space). `tol`: relative residual.
pub fn sym_eigs(
    n: usize,
    k: &[(u32, u32, f64)],
    m: &[(u32, u32, f64)],
    nev: usize,
    sigma: f64,
    deflate: Option<&dyn Fn(&mut [f64])>,
    tol: f64,
    max_iter: usize,
) -> Result<EigenResult, String> {
    if n == 0 || nev == 0 {
        return Ok(EigenResult::default());
    }
    let kc = Csr::from_triplets(n, k);
    let mc = Csr::from_triplets(n, m);
    let nev = nev.min(n);
    if n <= 400 {
        return dense_path(n, &kc, &mc, nev, sigma, deflate);
    }
    let p = (nev + nev.max(8)).min(n);
    let shifted: Vec<(u32, u32, f64)> =
        k.iter().copied().chain(m.iter().map(|&(i, j, v)| (i, j, -sigma * v))).collect();
    let solver = DirectSolver::factor(n, &shifted, true)?;
    let mut rng = Lcg(0x9E37_79B9_7F4A_7C15);
    let mut q: Vec<Vec<f64>> = (0..p).map(|_| (0..n).map(|_| rng.next()).collect()).collect();
    let mut best = EigenResult::default();
    for it in 1..=max_iter.max(1) {
        // Z = (K − σM)⁻¹ M Q
        let mqv: Vec<Vec<f64>> = q.iter().map(|v| mc.mul(v)).collect();
        let mq = Mat::<f64>::from_fn(n, p, |i, j| mqv[j][i]);
        let zm = solver.solve_mat(&mq);
        let mut z: Vec<Vec<f64>> = (0..p).map(|j| (0..n).map(|i| zm[(i, j)]).collect()).collect();
        if let Some(d) = deflate {
            for v in z.iter_mut() {
                d(v);
            }
        }
        // M-orthonormalize (two passes of modified Gram–Schmidt), refresh lost directions
        for j in 0..p {
            // M-norm before orthogonalization: the loss test below must not depend on the scale of K and M
            // (in SI units the solves return vectors of norm 1/(λ − σ) ~ 1e-11, far below any absolute bound)
            let n0 = mdot(&mc, &z[j], &z[j]).max(0.0).sqrt();
            for _pass in 0..2 {
                for i in 0..j {
                    let h = mdot(&mc, &z[i], &z[j]);
                    let (a, b) = z.split_at_mut(j);
                    for (x, y) in b[0].iter_mut().zip(&a[i]) {
                        *x -= h * y;
                    }
                }
            }
            let mut nrm = mdot(&mc, &z[j], &z[j]).max(0.0).sqrt();
            if !(n0 > 0.0) || nrm < 1e-10 * n0 || !nrm.is_finite() {
                z[j] = (0..n).map(|_| rng.next()).collect();
                if let Some(d) = deflate {
                    d(&mut z[j]);
                }
                for i in 0..j {
                    let h = mdot(&mc, &z[i], &z[j]);
                    let (a, b) = z.split_at_mut(j);
                    for (x, y) in b[0].iter_mut().zip(&a[i]) {
                        *x -= h * y;
                    }
                }
                nrm = mdot(&mc, &z[j], &z[j]).max(1e-300).sqrt();
            }
            for x in z[j].iter_mut() {
                *x /= nrm;
            }
        }
        // Rayleigh–Ritz on span(Z) (Zᵀ M Z = I)
        let kz: Vec<Vec<f64>> = z.iter().map(|v| kc.mul(v)).collect();
        let kr: Vec<Vec<f64>> =
            (0..p).map(|i| (0..p).map(|j| z[i].iter().zip(&kz[j]).map(|(a, b)| a * b).sum()).collect()).collect();
        let (theta, y) = dense_sym_eig(&kr)?;
        let mut order: Vec<usize> = (0..p).collect();
        order.sort_by(|&a, &b| {
            (theta[a] - sigma).abs().partial_cmp(&(theta[b] - sigma).abs()).unwrap_or(std::cmp::Ordering::Equal)
        });
        let xs: Vec<Vec<f64>> = order
            .iter()
            .map(|&c| {
                let mut x = vec![0.0; n];
                for (r, zr) in z.iter().enumerate() {
                    let w = y[c][r];
                    for (xi, zi) in x.iter_mut().zip(zr) {
                        *xi += w * zi;
                    }
                }
                x
            })
            .collect();
        let lam: Vec<f64> = order.iter().map(|&c| theta[c]).collect();
        let lmax = lam.iter().fold(0.0f64, |a, &b| a.max(b.abs()));
        let mut worst = 0.0f64;
        for i in 0..nev {
            let kx = kc.mul(&xs[i]);
            let mx = mc.mul(&xs[i]);
            let r: f64 = kx.iter().zip(&mx).map(|(a, b)| (a - lam[i] * b).powi(2)).sum::<f64>().sqrt();
            let mn: f64 = mx.iter().map(|x| x * x).sum::<f64>().sqrt();
            let sc = (lam[i].abs() + sigma.abs() + 1e-3 * lmax) * mn;
            worst = worst.max(if sc > 0.0 { r / sc } else { r });
        }
        best = sorted_result(&lam[..nev], &xs[..nev], it, worst);
        if worst < tol {
            return Ok(best);
        }
        q = xs;
    }
    Ok(best)
}

fn sorted_result(lam: &[f64], xs: &[Vec<f64>], it: usize, res: f64) -> EigenResult {
    let mut idx: Vec<usize> = (0..lam.len()).collect();
    idx.sort_by(|&a, &b| lam[a].partial_cmp(&lam[b]).unwrap_or(std::cmp::Ordering::Equal));
    EigenResult {
        values: idx.iter().map(|&i| lam[i]).collect(),
        vectors: idx.iter().map(|&i| xs[i].clone()).collect(),
        iterations: it,
        residual: res,
    }
}

fn dense_path(
    n: usize,
    kc: &Csr,
    mc: &Csr,
    nev: usize,
    sigma: f64,
    deflate: Option<&dyn Fn(&mut [f64])>,
) -> Result<EigenResult, String> {
    let dense = |a: &Csr| -> Vec<Vec<f64>> {
        let mut d = vec![vec![0.0; n]; n];
        for i in 0..n {
            for p in a.row_ptr[i]..a.row_ptr[i + 1] {
                d[i][a.col[p] as usize] += a.val[p];
            }
        }
        d
    };
    let (vals, vecs) = dense_gen_eig(&dense(kc), &dense(mc))?;
    // keep the pairs outside the deflated subspace
    let mut keep: Vec<usize> = (0..n)
        .filter(|&i| match deflate {
            None => true,
            Some(d) => {
                let mut v = vecs[i].clone();
                d(&mut v);
                let a: f64 = v.iter().map(|x| x * x).sum();
                let b: f64 = vecs[i].iter().map(|x| x * x).sum();
                a > 0.25 * b
            }
        })
        .collect();
    keep.sort_by(|&a, &b| {
        (vals[a] - sigma).abs().partial_cmp(&(vals[b] - sigma).abs()).unwrap_or(std::cmp::Ordering::Equal)
    });
    keep.truncate(nev);
    let lam: Vec<f64> = keep.iter().map(|&i| vals[i]).collect();
    let xs: Vec<Vec<f64>> = keep.iter().map(|&i| vecs[i].clone()).collect();
    Ok(sorted_result(&lam, &xs, 1, 0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_generalized_diagonal() {
        let k = vec![vec![2.0, 0.0], vec![0.0, 12.0]];
        let m = vec![vec![1.0, 0.0], vec![0.0, 4.0]];
        let (v, _) = dense_gen_eig(&k, &m).unwrap();
        assert!((v[0] - 2.0).abs() < 1e-12 && (v[1] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn subspace_iteration_finds_repeated_eigenvalues() {
        // 1D Laplacian chains, two identical decoupled copies: every eigenvalue is double
        let n1 = 300;
        let mut k = Vec::new();
        let mut m = Vec::new();
        for c in 0..2u32 {
            let o = c * n1 as u32;
            for i in 0..n1 as u32 {
                k.push((o + i, o + i, 2.0));
                m.push((o + i, o + i, 1.0));
                if i + 1 < n1 as u32 {
                    k.push((o + i, o + i + 1, -1.0));
                    k.push((o + i + 1, o + i, -1.0));
                }
            }
        }
        let r = sym_eigs(2 * n1, &k, &m, 4, 0.0, None, 1e-9, 300).unwrap();
        let exact = |j: f64| 2.0 - 2.0 * (j * std::f64::consts::PI / (n1 as f64 + 1.0)).cos();
        assert!((r.values[0] - exact(1.0)).abs() < 1e-9 && (r.values[1] - exact(1.0)).abs() < 1e-9);
        assert!((r.values[2] - exact(2.0)).abs() < 1e-9 && (r.values[3] - exact(2.0)).abs() < 1e-9);
    }
}

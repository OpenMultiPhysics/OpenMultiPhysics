//! Proper orthogonal decomposition (POD) of a snapshot matrix by thin SVD, with energy-based
//! truncation and an optional diagonal (lumped mass / area) inner product.
//!
//! With weights `W = diag(w)` and the (optionally) centered snapshots `X̃ = X − x̄ 1ᵀ`, the thin SVD
//! `W^{1/2} X̃ = Ũ Σ Vᵀ` gives the W-orthonormal basis `Φ = W^{-1/2} Ũ_r` (`Φᵀ W Φ = I`). Coefficients
//! are `a = Φᵀ W (x − x̄)` and the reconstruction is `x ≈ x̄ + Φ a`. The rank `r` is the smallest one
//! whose captured energy `Σ_{k<r} σ_k² / Σ_k σ_k²` reaches `PodOptions::energy`, and the projection
//! error of the training set is exactly the discarded energy (Eckart–Young–Mirsky):
//! `‖W^{1/2}(X̃ − Φ Φᵀ W X̃)‖_F² = Σ_{k≥r} σ_k²`
//! (Holmes, Lumley, Berkooz, Rowley 2012, *Turbulence, Coherent Structures, Dynamical Systems and
//! Symmetry*, 2nd ed., ch. 3; Volkwein 2013, *Proper Orthogonal Decomposition: Theory and Reduced-Order
//! Modelling*, Thm. 1.8).
//!
//! The basis is stored node-major (`basis[i * r + k]`), so evaluating the field at a coefficient vector
//! is one GEMV with `r` contiguous values per node, parallel over node blocks for large fields.

use super::linalg::thin_svd_cols;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Fields at least this large (n_dof · rank) are reconstructed in parallel.
const PAR_WORK: usize = 1 << 17;
/// Nodes per parallel block.
const PAR_CHUNK: usize = 4096;

/// Options of [`Pod::fit`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PodOptions {
    /// captured energy fraction that fixes the rank, in (0, 1] (1: every nonzero mode)
    pub energy: f64,
    /// most modes kept (0: no limit)
    pub max_rank: usize,
    /// subtract the mean snapshot before the SVD
    pub center: bool,
    /// positive weight of every degree of freedom (lumped mass, area or volume); `None`: Euclidean
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<Vec<f64>>,
}

impl Default for PodOptions {
    fn default() -> Self {
        PodOptions { energy: 0.99999, max_rank: 0, center: true, weights: None }
    }
}

/// A truncated POD basis.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pod {
    pub n_dof: usize,
    pub rank: usize,
    /// mean snapshot (zeros when not centered)
    pub mean: Vec<f64>,
    /// basis `Φ`, node-major: `basis[i * rank + k]` is mode `k` at degree of freedom `i`
    pub basis: Vec<f64>,
    /// every singular value of the weighted, centered snapshot matrix (descending)
    pub sigma: Vec<f64>,
    /// captured energy fraction of the kept modes
    pub energy: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<Vec<f64>>,
}

impl Pod {
    /// POD of the snapshots `snaps` (each of the same length).
    pub fn fit(snaps: &[Vec<f64>], opts: &PodOptions) -> Result<Pod, String> {
        let m = snaps.len();
        if m == 0 {
            return Err("POD needs at least one snapshot".into());
        }
        let n = snaps[0].len();
        if n == 0 || snaps.iter().any(|s| s.len() != n) {
            return Err("POD: snapshots are empty or of different length".into());
        }
        if !(opts.energy > 0.0 && opts.energy <= 1.0) {
            return Err(format!("POD energy fraction {} is not in (0, 1]", opts.energy));
        }
        let sw: Option<Vec<f64>> = match &opts.weights {
            Some(w) => {
                if w.len() != n {
                    return Err(format!("POD weights have {} entries, snapshots {n}", w.len()));
                }
                if w.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
                    return Err("POD weights must be positive".into());
                }
                Some(w.iter().map(|v| v.sqrt()).collect())
            }
            None => None,
        };
        let mut mean = vec![0.0_f64; n];
        if opts.center {
            for s in snaps {
                for (mi, v) in mean.iter_mut().zip(s) {
                    *mi += v;
                }
            }
            let inv = 1.0 / m as f64;
            mean.iter_mut().for_each(|v| *v *= inv);
        }
        let cols: Vec<Vec<f64>> = snaps
            .iter()
            .map(|s| {
                (0..n)
                    .map(|i| {
                        let v = s[i] - mean[i];
                        match &sw {
                            Some(w) => v * w[i],
                            None => v,
                        }
                    })
                    .collect()
            })
            .collect();
        let (u, sigma, _v) = thin_svd_cols(&cols)?;
        let total: f64 = sigma.iter().map(|s| s * s).sum();
        let tiny = sigma.first().copied().unwrap_or(0.0) * 1e-13 * (n.max(m) as f64);
        let nonzero = sigma.iter().take_while(|s| **s > tiny).count();
        let mut rank = 0;
        let mut acc = 0.0;
        if total > 0.0 {
            for (k, s) in sigma.iter().enumerate().take(nonzero) {
                acc += s * s;
                rank = k + 1;
                if acc / total >= opts.energy * (1.0 - 1e-14) {
                    break;
                }
            }
        }
        if opts.max_rank > 0 {
            rank = rank.min(opts.max_rank);
        }
        let energy = if total > 0.0 { sigma.iter().take(rank).map(|s| s * s).sum::<f64>() / total } else { 1.0 };
        let mut basis = vec![0.0_f64; n * rank];
        for k in 0..rank {
            for i in 0..n {
                let v = u[k][i];
                basis[i * rank + k] = match &sw {
                    Some(w) => v / w[i],
                    None => v,
                };
            }
        }
        Ok(Pod { n_dof: n, rank, mean, basis, sigma, energy, weights: opts.weights.clone() })
    }

    /// Mode `k` as a full vector.
    pub fn mode(&self, k: usize) -> Vec<f64> {
        (0..self.n_dof).map(|i| self.basis[i * self.rank + k]).collect()
    }

    /// Captured energy fraction of the first `r` modes.
    pub fn energy_fraction(&self, r: usize) -> f64 {
        let total: f64 = self.sigma.iter().map(|s| s * s).sum();
        if total <= 0.0 {
            return 1.0;
        }
        self.sigma.iter().take(r).map(|s| s * s).sum::<f64>() / total
    }

    /// Discarded energy `Σ_{k≥rank} σ_k²`: the squared (weighted) Frobenius projection error of the training set.
    pub fn discarded_energy(&self) -> f64 {
        self.sigma.iter().skip(self.rank).map(|s| s * s).sum()
    }

    /// Coefficients `a = Φᵀ W (x − x̄)`.
    pub fn project(&self, x: &[f64]) -> Vec<f64> {
        let r = self.rank;
        let mut a = vec![0.0_f64; r];
        for i in 0..self.n_dof {
            let mut d = x[i] - self.mean[i];
            if let Some(w) = &self.weights {
                d *= w[i];
            }
            let row = &self.basis[i * r..(i + 1) * r];
            for (ak, p) in a.iter_mut().zip(row) {
                *ak += p * d;
            }
        }
        a
    }

    /// Field `x̄ + Φ a`.
    pub fn reconstruct(&self, a: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.n_dof];
        self.reconstruct_into(a, &mut out);
        out
    }

    /// Field `x̄ + Φ a` into `out` (length `n_dof`), without allocation.
    pub fn reconstruct_into(&self, a: &[f64], out: &mut [f64]) {
        let r = self.rank;
        let kernel = |i0: usize, chunk: &mut [f64]| {
            for (j, o) in chunk.iter_mut().enumerate() {
                let i = i0 + j;
                let row = &self.basis[i * r..(i + 1) * r];
                let mut s = self.mean[i];
                for (p, ak) in row.iter().zip(a) {
                    s += p * ak;
                }
                *o = s;
            }
        };
        if self.n_dof * r.max(1) >= PAR_WORK {
            out[..self.n_dof].par_chunks_mut(PAR_CHUNK).enumerate().for_each(|(c, chunk)| kernel(c * PAR_CHUNK, chunk));
        } else {
            kernel(0, &mut out[..self.n_dof]);
        }
    }

    /// Field and its standard deviation for coefficients with independent variances `var_a`
    /// (`std_i² = Σ_k Φ_ik² var_k + extra_i`, `extra`: an additional per-dof variance such as the
    /// truncation variance).
    pub fn reconstruct_with_std_into(
        &self,
        a: &[f64],
        var_a: &[f64],
        extra: Option<&[f64]>,
        out: &mut [f64],
        std: &mut [f64],
    ) {
        let r = self.rank;
        let kernel = |i0: usize, oc: &mut [f64], sc: &mut [f64]| {
            for j in 0..oc.len() {
                let i = i0 + j;
                let row = &self.basis[i * r..(i + 1) * r];
                let mut s = self.mean[i];
                let mut v = extra.map(|e| e[i]).unwrap_or(0.0);
                for k in 0..r {
                    let p = row[k];
                    s += p * a[k];
                    v += p * p * var_a[k];
                }
                oc[j] = s;
                sc[j] = v.max(0.0).sqrt();
            }
        };
        let n = self.n_dof;
        if n * r.max(1) >= PAR_WORK {
            out[..n]
                .par_chunks_mut(PAR_CHUNK)
                .zip(std[..n].par_chunks_mut(PAR_CHUNK))
                .enumerate()
                .for_each(|(c, (oc, sc))| kernel(c * PAR_CHUNK, oc, sc));
        } else {
            kernel(0, &mut out[..n], &mut std[..n]);
        }
    }

    /// Relative projection error `‖x − x̄ − Φ Φᵀ W (x − x̄)‖ / ‖x‖` (Euclidean) of one field.
    pub fn relative_error(&self, x: &[f64]) -> f64 {
        let xr = self.reconstruct(&self.project(x));
        let num: f64 = x.iter().zip(&xr).map(|(a, b)| (a - b) * (a - b)).sum();
        let den: f64 = x.iter().map(|a| a * a).sum();
        (num / den.max(1e-300)).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_two_data_is_reproduced_exactly() {
        let n = 30;
        let snaps: Vec<Vec<f64>> = (0..8)
            .map(|j| {
                let t = j as f64 * 0.3;
                (0..n).map(|i| (i as f64 * 0.2).sin() * t.cos() + (i as f64 * 0.05).cos() * (2.0 * t).sin()).collect()
            })
            .collect();
        let pod = Pod::fit(&snaps, &PodOptions { energy: 1.0, max_rank: 0, center: false, weights: None }).unwrap();
        assert_eq!(pod.rank, 2);
        for s in &snaps {
            assert!(pod.relative_error(s) < 1e-12);
        }
    }
}

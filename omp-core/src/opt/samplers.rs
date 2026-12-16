//! Design-space coordinate codecs and DOE / QMC samplers (`MaximinLhs`, `Sobol`, `Halton`, `Ccd`).

use crate::opt::schema::{DesignVar, DoeSampler, VarKind};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Bidirectional mapping between normalized unit hypercube `[0, 1]^d` and physical parameter values.
#[derive(Clone, Debug)]
pub struct DomainCodec {
    vars: Vec<DesignVar>,
    sorted_discrete: Vec<Vec<f64>>,
}

impl DomainCodec {
    pub fn new(vars: Vec<DesignVar>) -> Result<Self, String> {
        let mut sorted_discrete = Vec::with_capacity(vars.len());
        for (i, v) in vars.iter().enumerate() {
            if v.param.trim().is_empty() {
                return Err(format!("design variable #{} has an empty parameter name", i + 1));
            }
            match &v.kind {
                VarKind::Continuous { lo, hi, log_scale } => {
                    if !lo.is_finite() || !hi.is_finite() || *lo >= *hi {
                        return Err(format!("variable '{}': invalid continuous bounds [{lo}, {hi}]", v.param));
                    }
                    if *log_scale && *lo <= 0.0 {
                        return Err(format!("variable '{}': log_scale requires lo > 0 (got {lo})", v.param));
                    }
                    sorted_discrete.push(Vec::new());
                }
                VarKind::Integer { lo, hi } => {
                    if lo >= hi {
                        return Err(format!("variable '{}': invalid integer bounds [{lo}, {hi}]", v.param));
                    }
                    sorted_discrete.push(Vec::new());
                }
                VarKind::Discrete(vals) => {
                    if vals.is_empty() || vals.iter().any(|x| !x.is_finite()) {
                        return Err(format!("variable '{}': discrete values must be non-empty and finite", v.param));
                    }
                    let mut s = vals.clone();
                    s.sort_by(|a, b| a.total_cmp(b));
                    s.dedup();
                    sorted_discrete.push(s);
                }
            }
        }
        Ok(Self { vars, sorted_discrete })
    }

    pub fn dim(&self) -> usize {
        self.vars.len()
    }

    pub fn vars(&self) -> &[DesignVar] {
        &self.vars
    }

    pub fn all_continuous(&self) -> bool {
        self.vars.iter().all(|v| matches!(v.kind, VarKind::Continuous { .. }))
    }

    /// Snaps unit coordinates `u in [0, 1]^d` to valid encoded midpoints for integer/discrete
    /// variables; returns `u.to_vec()` unchanged when all variables are continuous.
    pub fn snap_unit(&self, u: &[f64]) -> Vec<f64> {
        if self.all_continuous() { u.to_vec() } else { self.encode(&self.decode(u)) }
    }

    /// Maps unit coordinates `u in [0, 1]^d` to physical parameter values.
    pub fn decode(&self, u: &[f64]) -> Vec<f64> {
        self.vars
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let uj = u.get(i).copied().unwrap_or(0.5).clamp(0.0, 1.0);
                match &v.kind {
                    VarKind::Continuous { lo, hi, log_scale } => {
                        if *log_scale {
                            let l0 = lo.log10();
                            let l1 = hi.log10();
                            10f64.powf(l0 + uj * (l1 - l0)).clamp(*lo, *hi)
                        } else {
                            (*lo + uj * (*hi - *lo)).clamp(*lo, *hi)
                        }
                    }
                    VarKind::Integer { lo, hi } => {
                        let count = (*hi - *lo + 1) as f64;
                        let offset = (uj * count).floor() as i64;
                        (*lo + offset).clamp(*lo, *hi) as f64
                    }
                    VarKind::Discrete(_) => {
                        let vals = &self.sorted_discrete[i];
                        let n = vals.len();
                        let idx = ((uj * n as f64).floor() as usize).min(n - 1);
                        vals[idx]
                    }
                }
            })
            .collect()
    }

    /// Maps physical parameter values `x` back into `[0, 1]^d`.
    pub fn encode(&self, x: &[f64]) -> Vec<f64> {
        self.vars
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let xi = x.get(i).copied().unwrap_or(0.0);
                match &v.kind {
                    VarKind::Continuous { lo, hi, log_scale } => {
                        if *log_scale {
                            let l0 = lo.log10();
                            let l1 = hi.log10();
                            let lx = xi.max(*lo).log10();
                            ((lx - l0) / (l1 - l0)).clamp(0.0, 1.0)
                        } else {
                            ((xi - *lo) / (*hi - *lo)).clamp(0.0, 1.0)
                        }
                    }
                    VarKind::Integer { lo, hi } => {
                        let count = (*hi - *lo + 1) as f64;
                        let k = (xi.round() as i64).clamp(*lo, *hi) - *lo;
                        ((k as f64 + 0.5) / count).clamp(0.0, 1.0)
                    }
                    VarKind::Discrete(_) => {
                        let vals = &self.sorted_discrete[i];
                        let n = vals.len();
                        let mut best_idx = 0usize;
                        let mut best_dist = f64::INFINITY;
                        for (k, &val) in vals.iter().enumerate() {
                            let d = (val - xi).abs();
                            if d < best_dist {
                                best_dist = d;
                                best_idx = k;
                            }
                        }
                        ((best_idx as f64 + 0.5) / n as f64).clamp(0.0, 1.0)
                    }
                }
            })
            .collect()
    }

    /// Returns the unit-space initial vector if any design variable defines `initial`.
    pub fn initial_unit(&self) -> Option<Vec<f64>> {
        if self.vars.iter().all(|v| v.initial.is_none()) {
            return None;
        }
        let phys: Vec<f64> = self
            .vars
            .iter()
            .enumerate()
            .map(|(i, v)| {
                v.initial.unwrap_or_else(|| match &v.kind {
                    VarKind::Continuous { lo, hi, log_scale } => {
                        if *log_scale {
                            10f64.powf(0.5 * (lo.log10() + hi.log10()))
                        } else {
                            0.5 * (*lo + *hi)
                        }
                    }
                    VarKind::Integer { lo, hi } => ((*lo + *hi) as f64 * 0.5).round(),
                    VarKind::Discrete(_) => {
                        let s = &self.sorted_discrete[i];
                        s[s.len() / 2]
                    }
                })
            })
            .collect();
        Some(self.encode(&phys))
    }

    /// Formats physical parameter vector `x` as `(param_name, value)` overrides.
    pub fn overrides(&self, x: &[f64]) -> Vec<(String, f64)> {
        self.vars.iter().enumerate().map(|(i, v)| (v.param.clone(), x.get(i).copied().unwrap_or(0.0))).collect()
    }
}

/// Generates a DOE sample set in `[0, 1]^d` according to `sampler`.
pub fn sample_doe(sampler: DoeSampler, n: usize, d: usize, seed: u64) -> Vec<Vec<f64>> {
    if d == 0 || n == 0 {
        return Vec::new();
    }
    match sampler {
        DoeSampler::MaximinLhs => maximin_lhs(n, d, seed),
        DoeSampler::Sobol => SobolSeq::new(d, true, seed).draw(n),
        DoeSampler::Halton => halton_sequence(n, d, true, seed),
        DoeSampler::Ccd => {
            let n_axial_center = 2 * d + 1;
            if n < n_axial_center {
                return SobolSeq::new(d, true, seed).draw(n);
            }
            let mut pts = ccd_unit(d);
            if n < pts.len() {
                let n_fact_total = pts.len() - n_axial_center;
                let n_fact_keep = n - n_axial_center;
                let half = n_fact_total / 2;
                let bits = n_fact_total.trailing_zeros().saturating_sub(1) as usize;
                let bit_rev = |x: usize| -> usize {
                    let mut r = 0usize;
                    for b in 0..bits {
                        if ((x >> b) & 1) != 0 {
                            r |= 1usize << (bits - 1 - b);
                        }
                    }
                    r
                };
                let mut kept = Vec::with_capacity(n);
                let mut pair_idx = 0usize;
                while kept.len() + 2 <= n_fact_keep && pair_idx < half {
                    let c = bit_rev(pair_idx);
                    kept.push(pts[c].clone());
                    kept.push(pts[(n_fact_total - 1) ^ c].clone());
                    pair_idx += 1;
                }
                if kept.len() < n_fact_keep && pair_idx < half {
                    let c = bit_rev(pair_idx);
                    kept.push(pts[c].clone());
                }
                kept.extend(pts.drain(n_fact_total..));
                kept
            } else if pts.len() < n {
                let extra = SobolSeq::new(d, true, seed ^ 0x9e37_79b9_7f4a_7c15).draw(n - pts.len());
                pts.extend(extra);
                pts
            } else {
                pts
            }
        }
    }
}

/// Fast randomized Latin Hypercube sample in `[0, 1)^d`.
pub fn random_lhs(n: usize, d: usize, rng: &mut impl Rng) -> Vec<Vec<f64>> {
    if n == 0 || d == 0 {
        return Vec::new();
    }
    let mut pts = vec![vec![0.0; d]; n];
    let inv_n = 1.0 / n as f64;
    let mut perm: Vec<usize> = (0..n).collect();
    for j in 0..d {
        // Fisher-Yates shuffle
        for i in (1..n).rev() {
            let k = rng.random_range(0..=i);
            perm.swap(i, k);
        }
        for i in 0..n {
            let jitter: f64 = rng.random();
            pts[i][j] = ((perm[i] as f64) + jitter) * inv_n;
        }
    }
    pts
}

/// Morris–Mitchell (1995) criterion `Phi_q = (sum_{i < j} dist(i, j)^{-q})^{1/q}` and min distance.
fn lhs_phi_q(pts: &[Vec<f64>], q: f64) -> (f64, f64) {
    let n = pts.len();
    if n < 2 {
        return (0.0, 0.0);
    }
    let mut min_d2 = f64::INFINITY;
    let mut sum = 0.0;
    let half_q = 0.5 * q;
    for i in 0..n {
        for j in (i + 1)..n {
            let mut d2 = 0.0;
            for k in 0..pts[i].len() {
                let diff = pts[i][k] - pts[j][k];
                d2 += diff * diff;
            }
            if d2 < min_d2 {
                min_d2 = d2;
            }
            sum += d2.max(1e-24).powf(-half_q);
        }
    }
    (sum.powf(1.0 / q), min_d2.sqrt())
}

/// Maximin Latin Hypercube design optimizing Morris–Mitchell `Phi_q` via pairwise coordinate swaps.
pub fn maximin_lhs(n: usize, d: usize, seed: u64) -> Vec<Vec<f64>> {
    if n == 0 || d == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![vec![0.5; d]];
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n_starts = if n <= 64 { 6 } else { 3 };
    let mut best_pts = random_lhs(n, d, &mut rng);
    let mut best_phi = lhs_phi_q(&best_pts, 20.0).0;

    for _ in 1..n_starts {
        let cand = random_lhs(n, d, &mut rng);
        let phi = lhs_phi_q(&cand, 20.0).0;
        if phi < best_phi {
            best_phi = phi;
            best_pts = cand;
        }
    }

    // Pairwise swap optimization (Jin, Chen & Sudjianto 2005 ESE-style greedy + cooling acceptance)
    let mut cur = best_pts.clone();
    let swaps = (200 * d).clamp(150, 2500);
    let inv_n = 1.0 / n as f64;
    #[inline]
    fn tri_idx(n: usize, i: usize, j: usize) -> usize {
        let (lo, hi) = if i < j { (i, j) } else { (j, i) };
        lo * (2 * n - lo - 1) / 2 + (hi - lo - 1)
    }
    let mut dist2 = vec![0.0f64; n * (n - 1) / 2];
    let mut cur_sum = 0.0f64;
    let mut idx = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            let mut d2 = 0.0f64;
            for k in 0..d {
                let df = cur[i][k] - cur[j][k];
                d2 += df * df;
            }
            dist2[idx] = d2;
            cur_sum += d2.max(1e-24).powi(-10);
            idx += 1;
        }
    }
    let mut cur_phi = cur_sum.max(1e-300).powf(0.05);
    let mut accepted_swaps = 0usize;

    for step in 0..swaps {
        let j = rng.random_range(0..d);
        let a = rng.random_range(0..n);
        let mut b = rng.random_range(0..n - 1);
        if b >= a {
            b += 1;
        }
        let va = cur[a][j];
        let vb = cur[b][j];
        if (va - vb).abs() < 0.5 * inv_n {
            continue;
        }
        // Incremental update of Phi_20 sum over the O(n) pairs touching a or b
        let mut old_partial = 0.0;
        let mut new_partial = 0.0;
        for k in 0..n {
            if k == a || k == b {
                continue;
            }
            let vk = cur[k][j];
            let da = va - vk;
            let db = vb - vk;
            let da2 = da * da;
            let db2 = db * db;
            let d2_ak_old = dist2[tri_idx(n, a, k)];
            let d2_bk_old = dist2[tri_idx(n, b, k)];
            let d2_ak_new = (d2_ak_old - da2 + db2).max(1e-24);
            let d2_bk_new = (d2_bk_old - db2 + da2).max(1e-24);
            old_partial += d2_ak_old.max(1e-24).powi(-10) + d2_bk_old.max(1e-24).powi(-10);
            new_partial += d2_ak_new.powi(-10) + d2_bk_new.powi(-10);
        }
        let mut cand_sum = cur_sum - old_partial + new_partial;
        if cand_sum <= 0.0 {
            cur_sum = dist2.iter().map(|&d2| d2.max(1e-24).powi(-10)).sum();
            cur_phi = cur_sum.max(1e-300).powf(0.05);
            cand_sum = (cur_sum - old_partial + new_partial).max(1e-300);
        }
        let cand_phi = cand_sum.powf(0.05);
        let temp = 1e-3 * cur_phi * (1.0 - step as f64 / swaps as f64);
        let accept =
            cand_phi < cur_phi || (temp > 0.0 && rng.random::<f64>() < ((cur_phi - cand_phi) / (temp + 1e-30)).exp());
        if accept {
            let dominant = old_partial > 0.25 * cur_sum;
            cur[a][j] = vb;
            cur[b][j] = va;
            for k in 0..n {
                if k == a || k == b {
                    continue;
                }
                let vk = cur[k][j];
                let da = va - vk;
                let db = vb - vk;
                let da2 = da * da;
                let db2 = db * db;
                let ia = tri_idx(n, a, k);
                let ib = tri_idx(n, b, k);
                dist2[ia] = (dist2[ia] - da2 + db2).max(0.0);
                dist2[ib] = (dist2[ib] - db2 + da2).max(0.0);
            }
            accepted_swaps += 1;
            if dominant || accepted_swaps % 128 == 0 {
                cur_sum = dist2.iter().map(|&d2| d2.max(1e-24).powi(-10)).sum();
            } else {
                cur_sum = cand_sum;
            }
            cur_phi = cur_sum.max(1e-300).powf(0.05);
            if cur_phi < best_phi {
                best_phi = cur_phi;
                best_pts = cur.clone();
            }
        }
    }
    best_pts
}

/// Verified Joe & Kuo (2008) `new-joe-kuo-6.21201` primitive polynomials and initial direction
/// numbers for Sobol dimensions `d = 2..=128`. Format: `(degree s, poly_coeff a, &[m_1..m_s])`.
static JOE_KUO_128: &[(usize, u32, &[u32])] = &[
    (1, 0, &[1]),                                         // dim 2
    (2, 1, &[1, 3]),                                      // dim 3
    (3, 1, &[1, 3, 1]),                                   // dim 4
    (3, 2, &[1, 1, 1]),                                   // dim 5
    (4, 1, &[1, 1, 3, 3]),                                // dim 6
    (4, 4, &[1, 3, 5, 13]),                               // dim 7
    (5, 2, &[1, 1, 5, 5, 17]),                            // dim 8
    (5, 4, &[1, 1, 5, 5, 5]),                             // dim 9
    (5, 7, &[1, 1, 7, 11, 19]),                           // dim 10
    (5, 11, &[1, 1, 5, 1, 1]),                            // dim 11
    (5, 13, &[1, 1, 1, 3, 11]),                           // dim 12
    (5, 14, &[1, 3, 5, 5, 31]),                           // dim 13
    (6, 1, &[1, 3, 3, 9, 7, 49]),                         // dim 14
    (6, 13, &[1, 1, 1, 15, 21, 21]),                      // dim 15
    (6, 16, &[1, 3, 1, 13, 27, 49]),                      // dim 16
    (6, 19, &[1, 1, 1, 15, 7, 5]),                        // dim 17
    (6, 22, &[1, 3, 1, 15, 13, 25]),                      // dim 18
    (6, 25, &[1, 1, 5, 5, 19, 61]),                       // dim 19
    (7, 1, &[1, 3, 7, 11, 23, 15, 103]),                  // dim 20
    (7, 4, &[1, 3, 7, 13, 13, 15, 69]),                   // dim 21
    (7, 7, &[1, 1, 3, 13, 7, 35, 63]),                    // dim 22
    (7, 8, &[1, 3, 5, 9, 1, 25, 53]),                     // dim 23
    (7, 14, &[1, 3, 1, 13, 9, 35, 107]),                  // dim 24
    (7, 19, &[1, 3, 1, 5, 27, 61, 31]),                   // dim 25
    (7, 21, &[1, 1, 5, 11, 19, 41, 61]),                  // dim 26
    (7, 28, &[1, 3, 5, 3, 3, 13, 69]),                    // dim 27
    (7, 31, &[1, 1, 7, 13, 1, 19, 1]),                    // dim 28
    (7, 32, &[1, 3, 7, 5, 13, 19, 59]),                   // dim 29
    (7, 37, &[1, 1, 3, 9, 25, 29, 41]),                   // dim 30
    (7, 41, &[1, 3, 5, 13, 23, 1, 55]),                   // dim 31
    (7, 42, &[1, 3, 7, 3, 13, 59, 17]),                   // dim 32
    (7, 50, &[1, 3, 1, 3, 5, 53, 69]),                    // dim 33
    (7, 55, &[1, 1, 5, 5, 23, 33, 13]),                   // dim 34
    (7, 56, &[1, 1, 7, 7, 1, 61, 123]),                   // dim 35
    (7, 59, &[1, 1, 7, 9, 13, 61, 49]),                   // dim 36
    (7, 62, &[1, 3, 3, 5, 3, 55, 33]),                    // dim 37
    (8, 14, &[1, 3, 1, 15, 31, 13, 49, 245]),             // dim 38
    (8, 21, &[1, 3, 5, 15, 31, 59, 63, 97]),              // dim 39
    (8, 22, &[1, 3, 1, 11, 11, 11, 77, 249]),             // dim 40
    (8, 38, &[1, 3, 1, 11, 27, 43, 71, 9]),               // dim 41
    (8, 47, &[1, 1, 7, 15, 21, 11, 81, 45]),              // dim 42
    (8, 49, &[1, 3, 7, 3, 25, 31, 65, 79]),               // dim 43
    (8, 50, &[1, 3, 1, 1, 19, 11, 3, 205]),               // dim 44
    (8, 52, &[1, 1, 5, 9, 19, 21, 29, 157]),              // dim 45
    (8, 56, &[1, 3, 7, 11, 1, 33, 89, 185]),              // dim 46
    (8, 67, &[1, 3, 3, 3, 15, 9, 79, 71]),                // dim 47
    (8, 70, &[1, 3, 7, 11, 15, 39, 119, 27]),             // dim 48
    (8, 84, &[1, 1, 3, 1, 11, 31, 97, 225]),              // dim 49
    (8, 97, &[1, 1, 1, 3, 23, 43, 57, 177]),              // dim 50
    (8, 103, &[1, 3, 7, 7, 17, 17, 37, 71]),              // dim 51
    (8, 115, &[1, 3, 1, 5, 27, 63, 123, 213]),            // dim 52
    (8, 122, &[1, 1, 3, 5, 11, 43, 53, 133]),             // dim 53
    (9, 8, &[1, 3, 5, 5, 29, 17, 47, 173, 479]),          // dim 54
    (9, 13, &[1, 3, 3, 11, 3, 1, 109, 9, 69]),            // dim 55
    (9, 16, &[1, 1, 1, 5, 17, 39, 23, 5, 343]),           // dim 56
    (9, 22, &[1, 3, 1, 5, 25, 15, 31, 103, 499]),         // dim 57
    (9, 25, &[1, 1, 1, 11, 11, 17, 63, 105, 183]),        // dim 58
    (9, 44, &[1, 1, 5, 11, 9, 29, 97, 231, 363]),         // dim 59
    (9, 47, &[1, 1, 5, 15, 19, 45, 41, 7, 383]),          // dim 60
    (9, 52, &[1, 3, 7, 7, 31, 19, 83, 137, 221]),         // dim 61
    (9, 55, &[1, 1, 1, 3, 23, 15, 111, 223, 83]),         // dim 62
    (9, 59, &[1, 1, 5, 13, 31, 15, 55, 25, 161]),         // dim 63
    (9, 62, &[1, 1, 3, 13, 25, 47, 39, 87, 257]),         // dim 64
    (9, 67, &[1, 1, 1, 11, 21, 53, 125, 249, 293]),       // dim 65
    (9, 74, &[1, 1, 7, 11, 11, 7, 57, 79, 323]),          // dim 66
    (9, 81, &[1, 1, 5, 5, 17, 13, 81, 3, 131]),           // dim 67
    (9, 82, &[1, 1, 7, 13, 23, 7, 65, 251, 475]),         // dim 68
    (9, 87, &[1, 3, 5, 1, 9, 43, 3, 149, 11]),            // dim 69
    (9, 91, &[1, 1, 3, 13, 31, 13, 13, 255, 487]),        // dim 70
    (9, 94, &[1, 3, 3, 1, 5, 63, 89, 91, 127]),           // dim 71
    (9, 103, &[1, 1, 3, 3, 1, 19, 123, 127, 237]),        // dim 72
    (9, 104, &[1, 1, 5, 7, 23, 31, 37, 243, 289]),        // dim 73
    (9, 109, &[1, 1, 5, 11, 17, 53, 117, 183, 491]),      // dim 74
    (9, 122, &[1, 1, 1, 5, 1, 13, 13, 209, 345]),         // dim 75
    (9, 124, &[1, 1, 3, 15, 1, 57, 115, 7, 33]),          // dim 76
    (9, 137, &[1, 3, 1, 11, 7, 43, 81, 207, 175]),        // dim 77
    (9, 138, &[1, 3, 1, 1, 15, 27, 63, 255, 49]),         // dim 78
    (9, 143, &[1, 3, 5, 3, 27, 61, 105, 171, 305]),       // dim 79
    (9, 145, &[1, 1, 5, 3, 1, 3, 57, 249, 149]),          // dim 80
    (9, 152, &[1, 1, 3, 5, 5, 57, 15, 13, 159]),          // dim 81
    (9, 157, &[1, 1, 1, 11, 7, 11, 105, 141, 225]),       // dim 82
    (9, 167, &[1, 3, 3, 5, 27, 59, 121, 101, 271]),       // dim 83
    (9, 173, &[1, 3, 5, 9, 11, 49, 51, 59, 115]),         // dim 84
    (9, 176, &[1, 1, 7, 1, 23, 45, 125, 71, 419]),        // dim 85
    (9, 181, &[1, 1, 3, 5, 23, 5, 105, 109, 75]),         // dim 86
    (9, 182, &[1, 1, 7, 15, 7, 11, 67, 121, 453]),        // dim 87
    (9, 185, &[1, 3, 7, 3, 9, 13, 31, 27, 449]),          // dim 88
    (9, 191, &[1, 3, 1, 15, 19, 39, 39, 89, 15]),         // dim 89
    (9, 194, &[1, 1, 1, 1, 1, 33, 73, 145, 379]),         // dim 90
    (9, 199, &[1, 3, 1, 15, 15, 43, 29, 13, 483]),        // dim 91
    (9, 218, &[1, 1, 7, 3, 19, 27, 85, 131, 431]),        // dim 92
    (9, 220, &[1, 3, 3, 3, 5, 35, 23, 195, 349]),         // dim 93
    (9, 227, &[1, 3, 3, 7, 9, 27, 39, 59, 297]),          // dim 94
    (9, 229, &[1, 1, 3, 9, 11, 17, 13, 241, 157]),        // dim 95
    (9, 230, &[1, 3, 7, 15, 25, 57, 33, 189, 213]),       // dim 96
    (9, 234, &[1, 1, 7, 1, 9, 55, 73, 83, 217]),          // dim 97
    (9, 236, &[1, 3, 3, 13, 19, 27, 23, 113, 249]),       // dim 98
    (9, 241, &[1, 3, 5, 3, 23, 43, 3, 253, 479]),         // dim 99
    (9, 244, &[1, 1, 5, 5, 11, 5, 45, 117, 217]),         // dim 100
    (9, 253, &[1, 3, 3, 7, 29, 37, 33, 123, 147]),        // dim 101
    (10, 4, &[1, 3, 1, 15, 5, 5, 37, 227, 223, 459]),     // dim 102
    (10, 13, &[1, 1, 7, 5, 5, 39, 63, 255, 135, 487]),    // dim 103
    (10, 19, &[1, 3, 1, 7, 9, 7, 87, 249, 217, 599]),     // dim 104
    (10, 22, &[1, 1, 3, 13, 9, 47, 7, 225, 363, 247]),    // dim 105
    (10, 50, &[1, 3, 7, 13, 19, 13, 9, 67, 9, 737]),      // dim 106
    (10, 55, &[1, 3, 5, 5, 19, 59, 7, 41, 319, 677]),     // dim 107
    (10, 64, &[1, 1, 5, 3, 31, 63, 15, 43, 207, 789]),    // dim 108
    (10, 69, &[1, 1, 7, 9, 13, 39, 3, 47, 497, 169]),     // dim 109
    (10, 98, &[1, 3, 1, 7, 21, 17, 97, 19, 415, 905]),    // dim 110
    (10, 107, &[1, 3, 7, 1, 3, 31, 71, 111, 165, 127]),   // dim 111
    (10, 115, &[1, 1, 5, 11, 1, 61, 83, 119, 203, 847]),  // dim 112
    (10, 121, &[1, 3, 3, 13, 9, 61, 19, 97, 47, 35]),     // dim 113
    (10, 127, &[1, 1, 7, 7, 15, 29, 63, 95, 417, 469]),   // dim 114
    (10, 134, &[1, 3, 1, 9, 25, 9, 71, 57, 213, 385]),    // dim 115
    (10, 140, &[1, 3, 5, 13, 31, 47, 101, 57, 39, 341]),  // dim 116
    (10, 145, &[1, 1, 3, 3, 31, 57, 125, 173, 365, 551]), // dim 117
    (10, 152, &[1, 3, 7, 1, 13, 57, 67, 157, 451, 707]),  // dim 118
    (10, 158, &[1, 1, 1, 7, 21, 13, 105, 89, 429, 965]),  // dim 119
    (10, 161, &[1, 1, 5, 9, 17, 51, 45, 119, 157, 141]),  // dim 120
    (10, 171, &[1, 3, 7, 7, 13, 45, 91, 9, 129, 741]),    // dim 121
    (10, 181, &[1, 3, 7, 1, 23, 57, 67, 141, 151, 571]),  // dim 122
    (10, 194, &[1, 1, 3, 11, 17, 47, 93, 107, 375, 157]), // dim 123
    (10, 199, &[1, 3, 3, 5, 11, 21, 43, 51, 169, 915]),   // dim 124
    (10, 203, &[1, 1, 5, 3, 15, 55, 101, 67, 455, 625]),  // dim 125
    (10, 208, &[1, 3, 5, 9, 1, 23, 29, 47, 345, 595]),    // dim 126
    (10, 227, &[1, 3, 7, 7, 5, 49, 29, 155, 323, 589]),   // dim 127
    (10, 242, &[1, 3, 3, 7, 5, 41, 127, 61, 261, 717]),   // dim 128
];

fn is_primitive_poly_f2(s: usize, a: u32) -> bool {
    let poly: u64 = (1u64 << s) | ((a as u64) << 1) | 1u64;
    let order: u64 = (1u64 << s) - 1;
    let mul = |mut p: u64, mut q: u64| -> u64 {
        let mut r = 0u64;
        while q != 0 {
            if (q & 1) != 0 {
                r ^= p;
            }
            q >>= 1;
            p <<= 1;
            if (p & (1u64 << s)) != 0 {
                p ^= poly;
            }
        }
        r
    };
    let pow_x = |mut e: u64| -> u64 {
        let mut res = 1u64;
        let mut base = 2u64;
        while e != 0 {
            if (e & 1) != 0 {
                res = mul(res, base);
            }
            base = mul(base, base);
            e >>= 1;
        }
        res
    };
    if pow_x(order) != 1 {
        return false;
    }
    let mut n = order;
    let mut d = 2u64;
    while d * d <= n {
        if n % d == 0 {
            if pow_x(order / d) == 1 {
                return false;
            }
            while n % d == 0 {
                n /= d;
            }
        }
        d += 1;
    }
    if n > 1 && pow_x(order / n) == 1 {
        return false;
    }
    true
}

fn fallback_primitive_polys(needed: usize) -> Vec<(usize, u32)> {
    let mut out = Vec::with_capacity(needed);
    let mut s = 11usize;
    while out.len() < needed && s <= 20 {
        let limit = 1u32 << (s - 1);
        for a in 0..limit {
            if is_primitive_poly_f2(s, a) {
                out.push((s, a));
                if out.len() >= needed {
                    break;
                }
            }
        }
        s += 1;
    }
    out
}

/// 32-bit Gray-code Sobol sequence generator (Joe & Kuo 2008 `new-joe-kuo-6.21201` for `d <= 128`,
/// optional Matoušek 1998 affine lower-triangular bit scrambling).
///
/// For `d > 128`, falls back to degree `11..=20` primitive polynomials over `GF(2)` with seeded
/// random odd initial direction numbers (not Property-A / 2D-projection optimized); if `d` ever
/// exceeds all primitive polynomials up to degree 20, higher dimensions reuse unverified degree-11
/// coefficients. Uses 32-bit states (`2^32` distinct points).
#[derive(Clone, Debug)]
pub struct SobolSeq {
    dim: usize,
    v: Vec<[u32; 32]>,
    state: Vec<u32>,
    count: u64,
    scramble: bool,
}

impl SobolSeq {
    pub fn new(dim: usize, scramble: bool, seed: u64) -> Self {
        let mut v = vec![[0u32; 32]; dim];
        if dim >= 1 {
            for k in 0..32 {
                v[0][k] = 1u32 << (31 - k);
            }
        }
        let extra = if dim > 128 { fallback_primitive_polys(dim - 128) } else { Vec::new() };
        let mut fallback_rng = SmallRng::seed_from_u64(0x517c_c1b7_2722_0a95);

        for j in 1..dim {
            if j - 1 < JOE_KUO_128.len() {
                let (s, a, m) = JOE_KUO_128[j - 1];
                for k in 0..s {
                    v[j][k] = m[k] << (31 - k);
                }
                for k in s..32 {
                    let mut vk = v[j][k - s] ^ (v[j][k - s] >> s);
                    for i in 1..s {
                        if ((a >> (s - 1 - i)) & 1) != 0 {
                            vk ^= v[j][k - i];
                        }
                    }
                    v[j][k] = vk;
                }
            } else {
                let (s, a) = extra.get(j - 128).copied().unwrap_or((11, ((j as u32) * 2 + 1) & 1023));
                for k in 0..s {
                    let mask = (1u32 << (k + 1)) - 1;
                    let mk = ((fallback_rng.random::<u32>() & mask) | 1).min(mask);
                    v[j][k] = mk << (31 - k);
                }
                for k in s..32 {
                    let mut vk = v[j][k - s] ^ (v[j][k - s] >> s);
                    for i in 1..s {
                        if ((a >> (s - 1 - i)) & 1) != 0 {
                            vk ^= v[j][k - i];
                        }
                    }
                    v[j][k] = vk;
                }
            }
        }

        let mut shift = vec![0u32; dim];
        if scramble {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            for j in 0..dim {
                // Matoušek affine lower-triangular scramble in MSB-to-LSB bit order:
                // row_mask[r] has bit r = 1 and random bits in r+1..32.
                let mut row_mask = [0u32; 32];
                for r in 0..32 {
                    let hi_bits = if r < 31 { (rng.random::<u32>() >> (r + 1)) << (r + 1) } else { 0 };
                    row_mask[r] = (1u32 << r) | hi_bits;
                }
                for b in 0..32 {
                    let vj = v[j][b];
                    let mut out = 0u32;
                    for r in 0..32 {
                        if ((vj & row_mask[r]).count_ones() & 1) != 0 {
                            out |= 1u32 << r;
                        }
                    }
                    v[j][b] = out;
                }
                shift[j] = rng.random::<u32>();
            }
        }

        let state = shift;
        Self { dim, v, state, count: 0, scramble }
    }

    pub fn skip(&mut self, n: u64) {
        for _ in 0..n {
            let tz = (!self.count).trailing_zeros().min(31) as usize;
            for j in 0..self.dim {
                self.state[j] ^= self.v[j][tz];
            }
            self.count += 1;
        }
    }

    pub fn next_point(&mut self) -> Vec<f64> {
        let scale = 1.0 / 4_294_967_296.0;
        let pt: Vec<f64> = if self.scramble {
            self.state.iter().map(|&s| (s as f64 + 0.5) * scale).collect()
        } else {
            self.state.iter().map(|&s| s as f64 * scale).collect()
        };
        let tz = (!self.count).trailing_zeros().min(31) as usize;
        for j in 0..self.dim {
            self.state[j] ^= self.v[j][tz];
        }
        self.count += 1;
        pt
    }

    pub fn draw(&mut self, n: usize) -> Vec<Vec<f64>> {
        let mut pts = Vec::with_capacity(n);
        for _ in 0..n {
            pts.push(self.next_point());
        }
        pts
    }
}

/// Generates the first `d` prime numbers.
fn first_primes(d: usize) -> Vec<usize> {
    let mut primes = Vec::with_capacity(d);
    let mut cand = 2usize;
    while primes.len() < d {
        let mut is_p = true;
        for &p in &primes {
            if p * p > cand {
                break;
            }
            if cand % p == 0 {
                is_p = false;
                break;
            }
        }
        if is_p {
            primes.push(cand);
        }
        cand += if cand == 2 { 1 } else { 2 };
    }
    primes
}

/// Deterministic digit permutation for prime bases: custom 8-prime tables (`p <= 19`) and a
/// golden-ratio coprime-stride permutation (`step ≈ p / phi`, `gcd(step, p) = 1`) for `p >= 23`.
fn braaten_weller_perm(p: usize) -> Vec<usize> {
    let hardcoded: Option<&[usize]> = match p {
        2 => Some(&[0, 1]),
        3 => Some(&[0, 2, 1]),
        5 => Some(&[0, 3, 2, 4, 1]),
        7 => Some(&[0, 4, 2, 6, 1, 5, 3]),
        11 => Some(&[0, 6, 3, 9, 2, 7, 4, 10, 1, 8, 5]),
        13 => Some(&[0, 7, 4, 10, 2, 8, 5, 12, 1, 9, 6, 3, 11]),
        17 => Some(&[0, 9, 5, 13, 3, 11, 7, 15, 2, 10, 6, 14, 1, 12, 8, 4, 16]),
        19 => Some(&[0, 10, 5, 15, 3, 13, 8, 17, 1, 11, 6, 16, 4, 14, 9, 2, 12, 7, 18]),
        _ => None,
    };
    if let Some(tbl) = hardcoded {
        return tbl.to_vec();
    }
    // Faure–Lemieux style stride permutation preserving 0 -> 0 and spreading residues evenly
    let stride = ((p as f64) * 0.618_033_988_749_894_9).round() as usize;
    let mut step = stride.clamp(2, p - 1);
    while gcd(step, p) != 1 {
        step = (step + 1) % p;
        if step == 0 {
            step = 1;
        }
    }
    let mut perm = vec![0usize; p];
    for r in 1..p {
        perm[r] = (r * step) % p;
    }
    perm
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Generates `n` Halton points in `[0, 1)^d` using prime bases with deterministic digit
/// permutations (custom tables for `p <= 19`, golden-ratio coprime stride for `p >= 23`) and
/// optional Cranley–Patterson random shift scrambling.
pub fn halton_sequence(n: usize, d: usize, scramble: bool, seed: u64) -> Vec<Vec<f64>> {
    if n == 0 || d == 0 {
        return Vec::new();
    }
    let primes = first_primes(d);
    let perms: Vec<Vec<usize>> = primes.iter().map(|&p| braaten_weller_perm(p)).collect();
    let mut shift = vec![0.0; d];
    if scramble {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        for s in &mut shift {
            *s = rng.random::<f64>();
        }
    }
    let mut pts = Vec::with_capacity(n);
    for i in 1..=n {
        let mut pt = Vec::with_capacity(d);
        for j in 0..d {
            let p = primes[j];
            let perm = &perms[j];
            let mut f = 1.0;
            let mut r = 0.0;
            let mut idx = i;
            while idx > 0 {
                f /= p as f64;
                r += f * perm[idx % p] as f64;
                idx /= p;
            }
            if scramble {
                r = (r + shift[j]).fract();
            }
            pt.push(r);
        }
        pts.push(pt);
    }
    pts
}

/// Generates a rotatable Box–Wilson Central Composite Design (CCD) strictly inside `[0, 1]^d`.
///
/// Factorial structure by dimension:
/// - `d <= 4`: full `2^d` factorial;
/// - `d = 5`: `2^{5-1}` Resolution V (`k_base = 4`);
/// - `d = 6`: `2^{6-1}` Resolution VI (`k_base = 5`);
/// - `d = 7`: `2^{7-1}` Resolution VII (`k_base = 6`);
/// - `d = 8`: `2^{8-2}` Resolution V (`k_base = 6`);
/// - `d = 9, 10`: `2^{d-p}` Resolution IV (`k_base = 6`);
/// - `11 <= d <= 32`: `2^{d-(d-6)}` Resolution IV using odd-weight generators (`k_base = 6`);
/// - `d > 32`: falls back to Resolution III by appending even-weight masks of weight `>= 2`.
///
/// Scales the factorial cube by `1 / alpha` where `alpha = n_c^(1/4)` so the `2 * d` axial star
/// points sit on `{0, 1}` while preserving exact rotatability.
pub fn ccd_unit(d: usize) -> Vec<Vec<f64>> {
    if d == 0 {
        return Vec::new();
    }
    let mut pts = Vec::new();
    let k_base = match d {
        1..=4 => d,
        5 => 4,
        6 => 5,
        _ => 6,
    };
    let n_c = 1usize << k_base;
    let alpha = (n_c as f64).powf(0.25);
    let half_cube = 0.5 / alpha;

    let mut generators: Vec<usize> = (0..k_base).map(|j| 1usize << j).collect();
    match d {
        0..=4 => {}
        5 => generators.push(0b1111),
        6 => generators.push(0b11111),
        7 => generators.push(0b111111),
        8 => generators.extend_from_slice(&[0b001111, 0b110011]),
        9 => generators.extend_from_slice(&[0b001111, 0b110101, 0b101011]),
        10 => generators.extend_from_slice(&[0b101110, 0b101101, 0b011011, 0b010111]),
        _ => {
            // 11 <= d <= 32: all odd-weight masks of weight >= 3 guarantee Resolution IV (foldover).
            let mut odd_masks: Vec<usize> =
                (1usize..n_c).filter(|m| m.count_ones() >= 3 && m.count_ones() % 2 == 1).collect();
            odd_masks.sort_by_key(|m| std::cmp::Reverse(m.count_ones()));
            for m in odd_masks {
                if generators.len() >= d {
                    break;
                }
                generators.push(m);
            }
            // d > 32: Resolution III fallback using remaining even-weight masks of weight >= 2.
            if generators.len() < d {
                let mut even_masks: Vec<usize> =
                    (1usize..n_c).filter(|m| m.count_ones() >= 2 && m.count_ones() % 2 == 0).collect();
                even_masks.sort_by_key(|m| std::cmp::Reverse(m.count_ones()));
                for m in even_masks {
                    if generators.len() >= d {
                        break;
                    }
                    generators.push(m);
                }
            }
            while generators.len() < d {
                generators.push((generators.len() % (n_c - 1)) + 1);
            }
        }
    }

    // 1. Factorial points
    for c in 0..n_c {
        let mut p = Vec::with_capacity(d);
        for j in 0..d {
            let parity = (c & generators[j]).count_ones() & 1;
            let sign = if parity == 0 { -1.0 } else { 1.0 };
            p.push(0.5 + sign * half_cube);
        }
        pts.push(p);
    }

    // 2. 2*d axial star points at +/- 0.5 from center (0.0 and 1.0)
    for j in 0..d {
        let mut lo_pt = vec![0.5; d];
        let mut hi_pt = vec![0.5; d];
        lo_pt[j] = 0.0;
        hi_pt[j] = 1.0;
        pts.push(lo_pt);
        pts.push(hi_pt);
    }

    // 3. Center point
    pts.push(vec![0.5; d]);
    pts
}

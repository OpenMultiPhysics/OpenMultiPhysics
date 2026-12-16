//! Cyclic-symmetry modal analysis of one sector (nodal-diameter decomposition).
//!
//! A structure made of N identical sectors (sector angle α = 2π/N about the z axis) has modes with
//! harmonic index (nodal diameter) k = 0 … ⌊N/2⌋ whose displacements on the high-angle boundary
//! equal the low-angle ones rotated by α and multiplied by e^{ikα} (Thomas 1979, "Dynamics of
//! rotationally periodic structures", IJNME 14, 81–102):
//!   u_high = e^{ikα} R(α) u_low.
//! Eliminating the high-side DOFs with u = T x gives the Hermitian problem Tᴴ K T x = ω² Tᴴ M T x,
//! solved as the real symmetric problem of twice the size
//!   [A −B; B A] [xr; xi] = ω² [Am −Bm; Bm Am] [xr; xi]  (Tᴴ K T = A + iB),
//! whose eigenvalues come in pairs (the sine and cosine standing waves). For k = 0 and k = N/2 the
//! constraint is real and the problem keeps its size. Each harmonic 0 < k < N/2 represents two modes
//! of the full structure (repeated frequencies).

use crate::pde::eigen::sym_eigs;

/// Sector boundary pairing: `pairs[i] = (low node, high node)` with x_high = R(α) x_low.
#[derive(Clone, Debug)]
pub struct CyclicSymmetry {
    pub n_sectors: usize,
    pub pairs: Vec<(usize, usize)>,
    /// DOFs per node (2: in-plane [ux, uy]; 3: [ux, uy, uz] with z the symmetry axis)
    pub dofs_per_node: usize,
}

/// Modes of one harmonic index.
#[derive(Clone, Debug)]
pub struct SectorModes {
    pub harmonic: usize,
    /// ω² (rad²/s²), ascending
    pub omega2: Vec<f64>,
    /// natural frequencies (Hz)
    pub freqs_hz: Vec<f64>,
    /// sector mode shapes (real part of the complex mode, all `ndof` sector DOFs, high-side DOFs
    /// from the cyclic constraint), one per frequency, scaled to a largest component of 1
    pub shapes: Vec<Vec<f64>>,
}

#[derive(Clone, Copy, Debug)]
struct Cx {
    re: f64,
    im: f64,
}

/// Lowest `nev` modes of harmonic `harmonic` for sector stiffness `k` and mass `m` (triplets over
/// `ndof` DOFs), with `fixed` DOFs held at zero.
pub fn sector_modes(
    ndof: usize,
    k: &[(u32, u32, f64)],
    m: &[(u32, u32, f64)],
    fixed: &[usize],
    cyc: &CyclicSymmetry,
    harmonic: usize,
    nev: usize,
) -> Result<SectorModes, String> {
    let n = cyc.n_sectors;
    if n < 2 || 2 * harmonic > n {
        return Err(format!("harmonic index must be 0 ≤ k ≤ N/2 (N = {n})"));
    }
    let dpn = cyc.dofs_per_node;
    let alpha = 2.0 * std::f64::consts::PI / n as f64;
    let phase = harmonic as f64 * alpha;
    let real = harmonic == 0 || 2 * harmonic == n;
    let (ca, sa) = (alpha.cos(), alpha.sin());
    let rot = |a: usize, b: usize| -> f64 {
        match (a, b) {
            (0, 0) | (1, 1) => ca,
            (0, 1) => -sa,
            (1, 0) => sa,
            (2, 2) => 1.0,
            _ => 0.0,
        }
    };
    let mut is_fixed = vec![false; ndof];
    for &d in fixed {
        is_fixed[d] = true;
    }
    let mut high_of = vec![usize::MAX; ndof / dpn];
    for &(lo, hi) in &cyc.pairs {
        high_of[hi] = lo;
    }
    // independent DOFs
    let mut red = vec![usize::MAX; ndof];
    let mut nr = 0usize;
    for d in 0..ndof {
        if !is_fixed[d] && high_of[d / dpn] == usize::MAX {
            red[d] = nr;
            nr += 1;
        }
    }
    let (pc, ps) = (phase.cos(), phase.sin());
    let tmap: Vec<Vec<(usize, Cx)>> = (0..ndof)
        .map(|d| {
            if red[d] != usize::MAX {
                return vec![(red[d], Cx { re: 1.0, im: 0.0 })];
            }
            let node = d / dpn;
            let lo = high_of[node];
            if lo == usize::MAX || is_fixed[d] {
                return vec![];
            }
            let a = d % dpn;
            (0..dpn)
                .filter_map(|b| {
                    let r = rot(a, b);
                    let ld = lo * dpn + b;
                    (r != 0.0 && red[ld] != usize::MAX).then(|| (red[ld], Cx { re: pc * r, im: ps * r }))
                })
                .collect()
        })
        .collect();
    let project = |t: &[(u32, u32, f64)]| -> Vec<(u32, u32, f64)> {
        let mut out = Vec::with_capacity(t.len() * if real { 1 } else { 4 });
        for &(i, j, v) in t {
            for &(ri, ci) in &tmap[i as usize] {
                for &(rj, cj) in &tmap[j as usize] {
                    // conj(ci) · v · cj
                    let re = v * (ci.re * cj.re + ci.im * cj.im);
                    let im = v * (ci.re * cj.im - ci.im * cj.re);
                    if real {
                        out.push((ri as u32, rj as u32, re));
                    } else {
                        let (a, b) = (ri as u32, rj as u32);
                        let o = nr as u32;
                        out.push((a, b, re));
                        out.push((a + o, b + o, re));
                        if im != 0.0 {
                            out.push((a, b + o, -im));
                            out.push((a + o, b, im));
                        }
                    }
                }
            }
        }
        out
    };
    let kr = project(k);
    let mr = project(m);
    let size = if real { nr } else { 2 * nr };
    let (tk, tm) = (
        kr.iter().filter(|e| e.0 == e.1).map(|e| e.2).sum::<f64>(),
        mr.iter().filter(|e| e.0 == e.1).map(|e| e.2).sum::<f64>(),
    );
    let sigma = -1e-6 * tk.abs() / tm.abs().max(1e-300);
    let want = if real { nev } else { 2 * nev };
    let res = sym_eigs(size, &kr, &mr, want.min(size), sigma, None, 1e-10, 500)?;
    let mut order: Vec<usize> = (0..res.values.len()).collect();
    order.sort_by(|&a, &b| res.values[a].partial_cmp(&res.values[b]).unwrap_or(std::cmp::Ordering::Equal));
    let picked: Vec<usize> = if real { order } else { order.iter().step_by(2).copied().collect() };
    let omega2: Vec<f64> = picked.iter().map(|&i| res.values[i]).collect();
    let freqs_hz = omega2.iter().map(|w| w.max(0.0).sqrt() / (2.0 * std::f64::consts::PI)).collect();
    let shapes = picked
        .iter()
        .map(|&i| {
            let x = &res.vectors[i];
            let mut u: Vec<f64> = tmap
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|&(r, c)| {
                            let xr = x.get(r).copied().unwrap_or(0.0);
                            let xi = if real { 0.0 } else { x.get(r + nr).copied().unwrap_or(0.0) };
                            c.re * xr - c.im * xi
                        })
                        .sum()
                })
                .collect();
            let m = u.iter().fold(0.0f64, |a, &b| if b.abs() > a.abs() { b } else { a });
            if m != 0.0 {
                u.iter_mut().for_each(|v| *v /= m);
            }
            u
        })
        .collect();
    Ok(SectorModes { harmonic, omega2, freqs_hz, shapes })
}

/// Pairs the nodes of a 2D sector mesh lying on the low boundary (polar angle 0) with those on the
/// high boundary (polar angle α), matched by radius within `tol`.
pub fn pair_sector_nodes(nodes: &[[f64; 2]], n_sectors: usize, tol: f64) -> Vec<(usize, usize)> {
    let alpha = 2.0 * std::f64::consts::PI / n_sectors as f64;
    let (ca, sa) = (alpha.cos(), alpha.sin());
    let low: Vec<usize> = (0..nodes.len()).filter(|&i| nodes[i][1].abs() < tol && nodes[i][0] > tol).collect();
    let mut out = Vec::new();
    for &l in &low {
        let p = nodes[l];
        let target = [ca * p[0] - sa * p[1], sa * p[0] + ca * p[1]];
        if let Some(h) =
            (0..nodes.len()).find(|&i| i != l && (nodes[i][0] - target[0]).hypot(nodes[i][1] - target[1]) < tol)
        {
            out.push((l, h));
        }
    }
    out
}

//! Structural and multiphysics post-processing utilities (pure Rust):
//!
//! * **ASME BPVC Sec. VIII Div. 2 Stress Linearization** ([`linearize_stress_path`],
//!   [`sample_fe_stress_along_path`], [`linearize_fe_stress_path`]) — decomposes a 6-component
//!   Voigt stress tensor $[\sigma_{xx}, \sigma_{yy}, \sigma_{zz}, \tau_{xy}, \tau_{yz}, \tau_{xz}]$
//!   along a Stress Classification Line (SCL) of thickness $t = \|p_{\text{end}} - p_{\text{start}}\|$
//!   into membrane ($P_m$), bending ($P_b$), membrane+bending ($P_m + P_b$), and peak ($F$)
//!   components, with exact cubic principal stresses, Tresca stress intensity, and von Mises
//!   equivalent stress.
//! * **Linear Load-Case Combinations & Envelopes** ([`combine_load_cases`], [`combine_fe_fields`])
//!   — superposes channels, curves, scalar metrics, nodal displacements, and Voigt stress tensors
//!   under `Linear`, `Srss`, `Abs`, `Min`, and `Max` rules, recomputing combined principal and
//!   von Mises stresses from the superposed stress tensor rather than scalar stress addition.
//! * **Modal & FRF Correlation** ([`mac_matrix`], [`mac_matrix_complex`], [`comac`], [`frac`]) —
//!   Modal Assurance Criterion (real and complex), Coordinate MAC (COMAC), and Frequency Response
//!   Assurance Criterion (FRAC), plus extractors from [`CaseResult`] modes and harmonics.
//! * **User Mesh Field Expression Evaluator** ([`eval_mesh_field_expr`]) — compiles any
//!   [`crate::expr`] arithmetic/function expression once and evaluates it over nodal or elemental
//!   mesh fields, returning the derived field vector and min/max/mean/RMS statistics.
//!
//! # Governing equations and conventions
//!
//! * **Voigt stress ordering** (SI units: Pa):
//!   $$\boldsymbol{\sigma} = [\sigma_{xx},\; \sigma_{yy},\; \sigma_{zz},\; \tau_{xy},\; \tau_{yz},\; \tau_{xz}]$$
//! * **ASME Sec. VIII Div. 2 Annex 5-A stress linearization** along $x \in [-t/2, +t/2]$
//!   ($\xi = 2x/t \in [-1, +1]$, $p(\xi) = \frac{1-\xi}{2}p_{\text{start}} + \frac{1+\xi}{2}p_{\text{end}}$):
//!   $$\sigma_{m,ij} = \frac{1}{t}\int_{-t/2}^{t/2} \sigma_{ij}(x)\,dx = \frac{1}{2}\int_{-1}^{1} \sigma_{ij}(\xi)\,d\xi$$
//!   $$\sigma_{b,ij} = \frac{6}{t^2}\int_{-t/2}^{t/2} \sigma_{ij}(x)\,x\,dx = \frac{3}{2}\int_{-1}^{1} \sigma_{ij}(\xi)\,\xi\,d\xi$$
//!   $$\sigma_{m+b,ij}(\pm t/2) = \sigma_{m,ij} \pm \sigma_{b,ij}, \qquad \sigma_{F,ij}(\pm t/2) = \sigma_{ij}(\pm t/2) - (\sigma_{m,ij} \pm \sigma_{b,ij})$$
//!   Composite Simpson 1/3 quadrature (with trailing Simpson 3/8 when the sample count is even)
//!   integrates all polynomials up to degree 3 exactly, giving machine-precision recovery for any
//!   constant + linear + quadratic stress distribution.
//! * **Principal stresses, Tresca intensity, and von Mises stress** (Pa):
//!   $$\sigma_1 \ge \sigma_2 \ge \sigma_3, \qquad S_{\text{int}} = \sigma_1 - \sigma_3$$
//!   $$\sigma_{\text{vM}} = \sqrt{\frac{1}{2}\left[(\sigma_{xx}-\sigma_{yy})^2 + (\sigma_{yy}-\sigma_{zz})^2 + (\sigma_{zz}-\sigma_{xx})^2 + 6(\tau_{xy}^2 + \tau_{yz}^2 + \tau_{xz}^2)\right]}$$
//! * **Modal & FRF correlation** (dimensionless $\in [0, 1]$):
//!   $$\text{MAC}_{ij} = \frac{|\boldsymbol{\phi}_i^H \boldsymbol{\psi}_j|^2}{(\boldsymbol{\phi}_i^H \boldsymbol{\phi}_i)(\boldsymbol{\psi}_j^H \boldsymbol{\psi}_j)}, \qquad \text{COMAC}(q) = \frac{\left(\sum_l |\phi_{q,a_l}\psi_{q,b_l}|\right)^2}{\left(\sum_l \phi_{q,a_l}^2\right)\left(\sum_l \psi_{q,b_l}^2\right)}$$
//!   $$\text{FRAC} = \frac{|\mathbf{H}_a^H \mathbf{H}_b|^2}{(\mathbf{H}_a^H \mathbf{H}_a)(\mathbf{H}_b^H \mathbf{H}_b)}$$

use crate::expr::{self, Node, Op};
use crate::fe::{ElemShape, Mesh};
use crate::run::{CaseResult, ChannelMeta, Curve, Harmonic, Mode};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;

/// Default number of sample points along an ASME Stress Classification Line (odd for Simpson 1/3).
pub const DEFAULT_SCL_SAMPLES: usize = 51;

// --------------------------------------------------------------------------- stress invariants

/// Stress tensor summary with principal stresses, Tresca stress intensity, von Mises equivalent
/// stress, and hydrostatic stress (all in Pa).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StressSummary {
    /// Voigt stress tensor `[sxx, syy, szz, txy, tyz, txz]` [Pa].
    pub tensor: [f64; 6],
    /// Principal stresses sorted descending `[sigma_1, sigma_2, sigma_3]` [Pa].
    pub principals: [f64; 3],
    /// Tresca stress intensity `sigma_1 - sigma_3` [Pa].
    pub stress_intensity: f64,
    /// von Mises equivalent stress [Pa].
    pub von_mises: f64,
    /// Hydrostatic (mean normal) stress `(sxx + syy + szz) / 3` [Pa].
    pub hydrostatic: f64,
}

/// Computes exact sorted principal stresses `[sigma_1, sigma_2, sigma_3]` ($\sigma_1 \ge \sigma_2 \ge \sigma_3$)
/// of a symmetric 3×3 Voigt stress tensor `[sxx, syy, szz, txy, tyz, txz]` using the closed-form
/// Smith (1961) trigonometric eigensolver.
pub fn principal_stresses(s: [f64; 6]) -> [f64; 3] {
    let [sxx, syy, szz, txy, tyz, txz] = s;
    let p1 = txy * txy + txz * txz + tyz * tyz;
    if p1 <= 1e-30 * (sxx * sxx + syy * syy + szz * szz + 1.0) {
        let mut e = [sxx, syy, szz];
        sort_desc3(&mut e);
        return e;
    }
    let q = (sxx + syy + szz) / 3.0;
    let dxx = sxx - q;
    let dyy = syy - q;
    let dzz = szz - q;
    let p2 = dxx * dxx + dyy * dyy + dzz * dzz + 2.0 * p1;
    let p = (p2 / 6.0).sqrt();
    if p == 0.0 || !p.is_finite() {
        return [q, q, q];
    }
    let inv_p = 1.0 / p;
    let b00 = dxx * inv_p;
    let b11 = dyy * inv_p;
    let b22 = dzz * inv_p;
    let b01 = txy * inv_p;
    let b02 = txz * inv_p;
    let b12 = tyz * inv_p;
    let det_b = b00 * (b11 * b22 - b12 * b12)
        - b01 * (b01 * b22 - b12 * b02)
        + b02 * (b01 * b12 - b11 * b02);
    let r = (0.5 * det_b).clamp(-1.0, 1.0);
    let phi = r.acos() / 3.0;
    let eig1 = q + 2.0 * p * phi.cos();
    let eig3 = q + 2.0 * p * (phi + 2.0 * PI / 3.0).cos();
    let eig2 = 3.0 * q - eig1 - eig3;
    let mut e = [eig1, eig2, eig3];
    sort_desc3(&mut e);
    e
}

fn sort_desc3(v: &mut [f64; 3]) {
    if v[0] < v[1] {
        v.swap(0, 1);
    }
    if v[1] < v[2] {
        v.swap(1, 2);
    }
    if v[0] < v[1] {
        v.swap(0, 1);
    }
}

/// Computes von Mises equivalent stress [Pa] from a Voigt tensor `[sxx, syy, szz, txy, tyz, txz]`.
pub fn von_mises_stress(s: [f64; 6]) -> f64 {
    let [sxx, syy, szz, txy, tyz, txz] = s;
    let d1 = sxx - syy;
    let d2 = syy - szz;
    let d3 = szz - sxx;
    (0.5 * (d1 * d1 + d2 * d2 + d3 * d3 + 6.0 * (txy * txy + tyz * tyz + txz * txz))).max(0.0).sqrt()
}

/// Computes Tresca stress intensity $S_{\text{int}} = \sigma_1 - \sigma_3$ [Pa] from a Voigt tensor.
pub fn stress_intensity(s: [f64; 6]) -> f64 {
    let p = principal_stresses(s);
    p[0] - p[2]
}

/// Computes the complete [`StressSummary`] of a Voigt stress tensor `[sxx, syy, szz, txy, tyz, txz]`.
pub fn summarize_stress(tensor: [f64; 6]) -> StressSummary {
    let principals = principal_stresses(tensor);
    let stress_intensity = principals[0] - principals[2];
    let von_mises = von_mises_stress(tensor);
    let hydrostatic = (tensor[0] + tensor[1] + tensor[2]) / 3.0;
    StressSummary { tensor, principals, stress_intensity, von_mises, hydrostatic }
}

// --------------------------------------------------------------------------- 1. ASME Sec. VIII Div. 2 Stress Linearization

/// One sample point along a Stress Classification Line (SCL).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PathSample {
    /// Distance from `p_start` along the line [m] (`0.0..=thickness`).
    pub s: f64,
    /// Centered through-thickness coordinate $x = s - t/2 \in [-t/2, +t/2]$ [m].
    pub x: f64,
    /// Normalized coordinate $\xi = 2x/t \in [-1, +1]$ [-].
    pub xi: f64,
    /// World coordinates [m].
    pub point: [f64; 3],
    /// Total sampled Voigt stress tensor [Pa].
    pub total: [f64; 6],
    /// Linearized (membrane + bending) Voigt stress tensor at this coordinate [Pa].
    pub linearized: [f64; 6],
    /// Peak (nonlinear residual) Voigt stress tensor `total - linearized` [Pa].
    pub peak: [f64; 6],
    /// von Mises stress of the total sampled stress tensor [Pa].
    pub von_mises: f64,
    /// Tresca stress intensity of the total sampled stress tensor [Pa].
    pub stress_intensity: f64,
}

/// Complete ASME Sec. VIII Div. 2 stress linearization result along a Stress Classification Line.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StressLinearizationResult {
    /// Start point of the SCL ($x = -t/2$, $\xi = -1$) [m].
    pub p_start: [f64; 3],
    /// End point of the SCL ($x = +t/2$, $\xi = +1$) [m].
    pub p_end: [f64; 3],
    /// Wall / path thickness $t = \|p_{\text{end}} - p_{\text{start}}\|$ [m].
    pub thickness: f64,
    /// Membrane stress $P_m$ (constant across the section).
    pub membrane: StressSummary,
    /// Bending stress $P_b$ at the end surface $x = +t/2$ (at $x = -t/2$ the tensor is `-bending.tensor`).
    pub bending: StressSummary,
    /// Membrane + bending stress $P_m - P_b$ at `p_start` ($x = -t/2$).
    pub membrane_plus_bending_start: StressSummary,
    /// Membrane + bending stress $P_m + P_b$ at `p_end` ($x = +t/2$).
    pub membrane_plus_bending_end: StressSummary,
    /// Peak stress $F = \sigma(-t/2) - (P_m - P_b)$ at `p_start`.
    pub peak_start: StressSummary,
    /// Peak stress $F = \sigma(+t/2) - (P_m + P_b)$ at `p_end`.
    pub peak_end: StressSummary,
    /// Total stress $P_m + P_b + F$ at `p_start` ($x = -t/2$).
    pub total_start: StressSummary,
    /// Total stress $P_m + P_b + F$ at `p_end` ($x = +t/2$).
    pub total_end: StressSummary,
    /// Sampled profile along the SCL from `p_start` to `p_end`.
    pub samples: Vec<PathSample>,
}

/// Composite Simpson quadrature weights on a uniform grid of `n >= 2` points over `[-1, 1]`.
///
/// * For odd `n >= 3`: exact composite Simpson 1/3 rule (exact for polynomials up to degree 3).
/// * For even `n >= 4`: composite Simpson 1/3 on the first `n - 4` subintervals plus Simpson 3/8
///   on the final 3 subintervals (also exact for all polynomials up to degree 3).
/// * For `n == 2`: trapezoidal rule.
fn simpson_weights_unit_interval(n: usize) -> Vec<f64> {
    let mut w = vec![0.0; n];
    if n < 2 {
        return w;
    }
    let h = 2.0 / (n - 1) as f64;
    if n == 2 {
        w[0] = h * 0.5;
        w[1] = h * 0.5;
        return w;
    }
    let m = n - 1; // number of subintervals
    if m % 2 == 0 {
        w[0] = h / 3.0;
        w[m] = h / 3.0;
        for i in 1..m {
            w[i] = if i % 2 == 1 { 4.0 * h / 3.0 } else { 2.0 * h / 3.0 };
        }
    } else {
        // Composite Simpson 1/3 on [0 .. m-3], Simpson 3/8 on [m-3 .. m]
        let split = m - 3;
        if split >= 2 {
            w[0] += h / 3.0;
            w[split] += h / 3.0;
            for i in 1..split {
                w[i] += if i % 2 == 1 { 4.0 * h / 3.0 } else { 2.0 * h / 3.0 };
            }
        }
        w[split] += 3.0 * h / 8.0;
        w[split + 1] += 9.0 * h / 8.0;
        w[split + 2] += 9.0 * h / 8.0;
        w[split + 3] += 3.0 * h / 8.0;
    }
    w
}

/// Linearizes a 6-component Voigt stress field `[sxx, syy, szz, txy, tyz, txz]` [Pa] along a
/// Stress Classification Line from `p_start` to `p_end` according to ASME BPVC Sec. VIII Div. 2.
///
/// Pass `n_samples == 0` to use [`DEFAULT_SCL_SAMPLES`] (51). Values below 3 are clamped to 3.
pub fn linearize_stress_path<F>(
    p_start: [f64; 3],
    p_end: [f64; 3],
    n_samples: usize,
    mut sampler: F,
) -> Result<StressLinearizationResult, String>
where
    F: FnMut([f64; 3]) -> [f64; 6],
{
    let dx = p_end[0] - p_start[0];
    let dy = p_end[1] - p_start[1];
    let dz = p_end[2] - p_start[2];
    let thickness = (dx * dx + dy * dy + dz * dz).sqrt();
    if !(thickness > 0.0 && thickness.is_finite()) {
        return Err("stress classification line must have positive finite length".into());
    }
    let n = if n_samples == 0 { DEFAULT_SCL_SAMPLES } else { n_samples.max(3) };
    let weights = simpson_weights_unit_interval(n);

    let mut pts = Vec::with_capacity(n);
    let mut xis = Vec::with_capacity(n);
    let mut raw_stresses = Vec::with_capacity(n);

    for i in 0..n {
        let frac = i as f64 / (n - 1) as f64;
        let xi = 2.0 * frac - 1.0;
        let p = [
            p_start[0] + frac * dx,
            p_start[1] + frac * dy,
            p_start[2] + frac * dz,
        ];
        pts.push(p);
        xis.push(xi);
        raw_stresses.push(sampler(p));
    }

    // Membrane: (1/2) * integral_{-1}^{1} sigma(xi) dxi
    // Bending:  (3/2) * integral_{-1}^{1} sigma(xi) * xi dxi
    let mut sm = [0.0f64; 6];
    let mut sb = [0.0f64; 6];
    for i in 0..n {
        let w = weights[i];
        let xi = xis[i];
        let sig = raw_stresses[i];
        for c in 0..6 {
            sm[c] += 0.5 * w * sig[c];
            sb[c] += 1.5 * w * sig[c] * xi;
        }
    }

    let mut mb_start = [0.0f64; 6];
    let mut mb_end = [0.0f64; 6];
    let mut pk_start = [0.0f64; 6];
    let mut pk_end = [0.0f64; 6];
    let tot_start = raw_stresses[0];
    let tot_end = raw_stresses[n - 1];
    for c in 0..6 {
        mb_start[c] = sm[c] - sb[c];
        mb_end[c] = sm[c] + sb[c];
        pk_start[c] = tot_start[c] - mb_start[c];
        pk_end[c] = tot_end[c] - mb_end[c];
    }

    let mut samples = Vec::with_capacity(n);
    for i in 0..n {
        let xi = xis[i];
        let x = 0.5 * thickness * xi;
        let s = 0.5 * thickness * (xi + 1.0);
        let total = raw_stresses[i];
        let mut linearized = [0.0f64; 6];
        let mut peak = [0.0f64; 6];
        for c in 0..6 {
            linearized[c] = sm[c] + sb[c] * xi;
            peak[c] = total[c] - linearized[c];
        }
        samples.push(PathSample {
            s,
            x,
            xi,
            point: pts[i],
            total,
            linearized,
            peak,
            von_mises: von_mises_stress(total),
            stress_intensity: stress_intensity(total),
        });
    }

    Ok(StressLinearizationResult {
        p_start,
        p_end,
        thickness,
        membrane: summarize_stress(sm),
        bending: summarize_stress(sb),
        membrane_plus_bending_start: summarize_stress(mb_start),
        membrane_plus_bending_end: summarize_stress(mb_end),
        peak_start: summarize_stress(pk_start),
        peak_end: summarize_stress(pk_end),
        total_start: summarize_stress(tot_start),
        total_end: summarize_stress(tot_end),
        samples,
    })
}

/// Voigt stress data attached to a 3D/2D FE [`Mesh`].
#[derive(Clone, Debug)]
pub enum FeStressField<'a> {
    /// One Voigt stress tensor per mesh node (`len == mesh.nodes.len()`).
    Nodal(&'a [[f64; 6]]),
    /// One Voigt stress tensor per mesh element (`len == mesh.elems.len()`).
    Elemental(&'a [[f64; 6]]),
}

/// Computes barycentric coordinates of point `p` inside a tetrahedron `(a, b, c, d)`.
/// Returns `Some([l0, l1, l2, l3])` when `p` lies inside (within tolerance `tol`).
fn tet_barycentric(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3], tol: f64) -> Option<[f64; 4]> {
    let sub = |u: [f64; 3], v: [f64; 3]| [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
    let det3 = |c0: [f64; 3], c1: [f64; 3], c2: [f64; 3]| -> f64 {
        c0[0] * (c1[1] * c2[2] - c1[2] * c2[1])
            - c1[0] * (c0[1] * c2[2] - c0[2] * c2[1])
            + c2[0] * (c0[1] * c1[2] - c0[2] * c1[1])
    };
    let e1 = sub(b, a);
    let e2 = sub(c, a);
    let e3 = sub(d, a);
    let vol = det3(e1, e2, e3);
    if vol.abs() < 1e-30 {
        return None;
    }
    let rhs = sub(p, a);
    let inv_vol = 1.0 / vol;
    let l1 = det3(rhs, e2, e3) * inv_vol;
    let l2 = det3(e1, rhs, e3) * inv_vol;
    let l3 = det3(e1, e2, rhs) * inv_vol;
    let l0 = 1.0 - l1 - l2 - l3;
    if l0 >= -tol && l1 >= -tol && l2 >= -tol && l3 >= -tol {
        Some([l0, l1, l2, l3])
    } else {
        None
    }
}

/// Standard 5-tetrahedra decomposition of a Hex8 corner ordering (Chrono / VTK convention).
const HEX_TETS: [[usize; 4]; 5] = [
    [0, 1, 3, 4],
    [1, 2, 3, 6],
    [1, 4, 5, 6],
    [3, 4, 6, 7],
    [1, 3, 4, 6],
];

fn dist2(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

fn eval_fe_stress_at_point(
    mesh: &Mesh,
    field: &FeStressField<'_>,
    elem_bboxes: &[([f64; 3], [f64; 3])],
    elem_centroids: &[[f64; 3]],
    p: [f64; 3],
) -> [f64; 6] {
    let tol = 1e-6;
    let bbox_pad = 1e-6;

    // 1. Exact containment search in 3D solid elements (Tet4/Tet10/Hex8/Hex20)
    for (ei, elem) in mesh.elems.iter().enumerate() {
        let (bmin, bmax) = elem_bboxes[ei];
        if p[0] < bmin[0] - bbox_pad
            || p[0] > bmax[0] + bbox_pad
            || p[1] < bmin[1] - bbox_pad
            || p[1] > bmax[1] + bbox_pad
            || p[2] < bmin[2] - bbox_pad
            || p[2] > bmax[2] + bbox_pad
        {
            continue;
        }
        match mesh.shape {
            ElemShape::Tet4 | ElemShape::Tet10 if elem.len() >= 4 => {
                let ids = [elem[0] as usize, elem[1] as usize, elem[2] as usize, elem[3] as usize];
                if ids.iter().any(|&i| i >= mesh.nodes.len()) {
                    continue;
                }
                if let Some(l) = tet_barycentric(
                    p,
                    mesh.nodes[ids[0]],
                    mesh.nodes[ids[1]],
                    mesh.nodes[ids[2]],
                    mesh.nodes[ids[3]],
                    tol,
                ) {
                    return match field {
                        FeStressField::Elemental(es) => es.get(ei).copied().unwrap_or([0.0; 6]),
                        FeStressField::Nodal(ns) => {
                            let mut out = [0.0; 6];
                            for (k, &nid) in ids.iter().enumerate() {
                                let s = ns.get(nid).copied().unwrap_or([0.0; 6]);
                                for c in 0..6 {
                                    out[c] += l[k] * s[c];
                                }
                            }
                            out
                        }
                    };
                }
            }
            ElemShape::Hex8 | ElemShape::Hex20 if elem.len() >= 8 => {
                for tet in HEX_TETS {
                    let ids = [
                        elem[tet[0]] as usize,
                        elem[tet[1]] as usize,
                        elem[tet[2]] as usize,
                        elem[tet[3]] as usize,
                    ];
                    if ids.iter().any(|&i| i >= mesh.nodes.len()) {
                        continue;
                    }
                    if let Some(l) = tet_barycentric(
                        p,
                        mesh.nodes[ids[0]],
                        mesh.nodes[ids[1]],
                        mesh.nodes[ids[2]],
                        mesh.nodes[ids[3]],
                        tol,
                    ) {
                        return match field {
                            FeStressField::Elemental(es) => es.get(ei).copied().unwrap_or([0.0; 6]),
                            FeStressField::Nodal(ns) => {
                                let mut out = [0.0; 6];
                                for (k, &nid) in ids.iter().enumerate() {
                                    let s = ns.get(nid).copied().unwrap_or([0.0; 6]);
                                    for c in 0..6 {
                                        out[c] += l[k] * s[c];
                                    }
                                }
                                out
                            }
                        };
                    }
                }
            }
            _ => {}
        }
    }

    // 2. Fallback: nearest element centroid (Elemental) or Shepard IDW over nearest 4 nodes (Nodal)
    match field {
        FeStressField::Elemental(es) => {
            let mut best = 0usize;
            let mut best_d2 = f64::INFINITY;
            for (ei, &c) in elem_centroids.iter().enumerate() {
                let d2 = dist2(p, c);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = ei;
                }
            }
            es.get(best).copied().unwrap_or([0.0; 6])
        }
        FeStressField::Nodal(ns) => {
            // Keep up to 4 closest nodes
            let mut nearest: Vec<(f64, usize)> = Vec::with_capacity(5);
            for (ni, &pt) in mesh.nodes.iter().enumerate() {
                let d2 = dist2(p, pt);
                if d2 < 1e-24 {
                    return ns.get(ni).copied().unwrap_or([0.0; 6]);
                }
                if nearest.len() < 4 || d2 < nearest.last().map_or(f64::INFINITY, |x| x.0) {
                    nearest.push((d2, ni));
                    nearest.sort_by(|a, b| a.0.total_cmp(&b.0));
                    if nearest.len() > 4 {
                        nearest.pop();
                    }
                }
            }
            let mut w_sum = 0.0;
            let mut out = [0.0; 6];
            for &(d2, ni) in &nearest {
                let w = 1.0 / d2;
                w_sum += w;
                let s = ns.get(ni).copied().unwrap_or([0.0; 6]);
                for c in 0..6 {
                    out[c] += w * s[c];
                }
            }
            if w_sum > 0.0 {
                for c in &mut out {
                    *c /= w_sum;
                }
            }
            out
        }
    }
}

fn build_elem_accel(mesh: &Mesh) -> (Vec<([f64; 3], [f64; 3])>, Vec<[f64; 3]>) {
    let mut bboxes = Vec::with_capacity(mesh.elems.len());
    let mut centroids = Vec::with_capacity(mesh.elems.len());
    for elem in &mesh.elems {
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        let mut ctr = [0.0; 3];
        let mut cnt = 0.0;
        for &nid in elem {
            if let Some(&pt) = mesh.nodes.get(nid as usize) {
                for k in 0..3 {
                    bmin[k] = bmin[k].min(pt[k]);
                    bmax[k] = bmax[k].max(pt[k]);
                    ctr[k] += pt[k];
                }
                cnt += 1.0;
            }
        }
        if cnt > 0.0 {
            for k in 0..3 {
                ctr[k] /= cnt;
            }
        }
        bboxes.push((bmin, bmax));
        centroids.push(ctr);
    }
    (bboxes, centroids)
}

/// Samples a 3D FE mesh stress field (`Nodal` or `Elemental`) at `n_samples` evenly spaced points
/// along the line segment `[p_start, p_end]`.
pub fn sample_fe_stress_along_path(
    mesh: &Mesh,
    field: &FeStressField<'_>,
    p_start: [f64; 3],
    p_end: [f64; 3],
    n_samples: usize,
) -> Result<Vec<([f64; 3], [f64; 6])>, String> {
    if mesh.nodes.is_empty() || mesh.elems.is_empty() {
        return Err("FE mesh has no nodes or elements".into());
    }
    match field {
        FeStressField::Nodal(ns) if ns.len() != mesh.nodes.len() => {
            return Err(format!(
                "nodal stress length ({}) does not match mesh node count ({})",
                ns.len(),
                mesh.nodes.len()
            ));
        }
        FeStressField::Elemental(es) if es.len() != mesh.elems.len() => {
            return Err(format!(
                "elemental stress length ({}) does not match mesh element count ({})",
                es.len(),
                mesh.elems.len()
            ));
        }
        _ => {}
    }
    let n = if n_samples == 0 { DEFAULT_SCL_SAMPLES } else { n_samples.max(2) };
    let (bboxes, centroids) = build_elem_accel(mesh);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let frac = i as f64 / (n - 1) as f64;
        let p = [
            p_start[0] + frac * (p_end[0] - p_start[0]),
            p_start[1] + frac * (p_end[1] - p_start[1]),
            p_start[2] + frac * (p_end[2] - p_start[2]),
        ];
        let s = eval_fe_stress_at_point(mesh, field, &bboxes, &centroids, p);
        out.push((p, s));
    }
    Ok(out)
}

/// Samples and ASME-linearizes an FE mesh Voigt stress field along `[p_start, p_end]`.
pub fn linearize_fe_stress_path(
    mesh: &Mesh,
    field: &FeStressField<'_>,
    p_start: [f64; 3],
    p_end: [f64; 3],
    n_samples: usize,
) -> Result<StressLinearizationResult, String> {
    if mesh.nodes.is_empty() || mesh.elems.is_empty() {
        return Err("FE mesh has no nodes or elements".into());
    }
    match field {
        FeStressField::Nodal(ns) if ns.len() != mesh.nodes.len() => {
            return Err(format!(
                "nodal stress length ({}) does not match mesh node count ({})",
                ns.len(),
                mesh.nodes.len()
            ));
        }
        FeStressField::Elemental(es) if es.len() != mesh.elems.len() => {
            return Err(format!(
                "elemental stress length ({}) does not match mesh element count ({})",
                es.len(),
                mesh.elems.len()
            ));
        }
        _ => {}
    }
    let (bboxes, centroids) = build_elem_accel(mesh);
    linearize_stress_path(p_start, p_end, n_samples, |p| {
        eval_fe_stress_at_point(mesh, field, &bboxes, &centroids, p)
    })
}

// --------------------------------------------------------------------------- 2. Linear Load-Case Combinations

/// Rule for combining multiple load cases.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CombinationRule {
    /// Algebraic linear superposition: $\sum_k \alpha_k v_k$.
    Linear,
    /// Square root of sum of squares: $\sqrt{\sum_k (\alpha_k v_k)^2}$.
    Srss,
    /// Sum of absolute values: $\sum_k |\alpha_k v_k|$.
    Abs,
    /// Pointwise minimum across scaled cases: $\min_k (\alpha_k v_k)$.
    Min,
    /// Pointwise maximum across scaled cases: $\max_k (\alpha_k v_k)$.
    Max,
}

#[inline]
fn combine_scalars(terms: &[(f64, f64)], rule: CombinationRule) -> f64 {
    if terms.is_empty() {
        return 0.0;
    }
    match rule {
        CombinationRule::Linear => terms.iter().map(|&(f, v)| f * v).sum(),
        CombinationRule::Srss => terms.iter().map(|&(f, v)| (f * v).powi(2)).sum::<f64>().sqrt(),
        CombinationRule::Abs => terms.iter().map(|&(f, v)| (f * v).abs()).sum(),
        CombinationRule::Min => terms.iter().map(|&(f, v)| f * v).fold(f64::INFINITY, f64::min),
        CombinationRule::Max => terms.iter().map(|&(f, v)| f * v).fold(f64::NEG_INFINITY, f64::max),
    }
}

/// Optional per-case FE field snapshot carrying full nodal displacements and Voigt stress tensors.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FeFieldSnapshot {
    /// Nodal displacement vectors `[ux, uy, uz]` [m].
    pub displacements: Vec<[f64; 3]>,
    /// Nodal or elemental Voigt stress tensors `[sxx, syy, szz, txy, tyz, txz]` [Pa].
    pub stresses: Vec<[f64; 6]>,
    /// Additional named scalar fields (e.g. temperature, potential).
    pub scalars: BTreeMap<String, Vec<f64>>,
}

/// Combined FE displacement and stress fields with recomputed invariants.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CombinedFeField {
    pub rule: Option<CombinationRule>,
    /// Combined nodal displacements `[ux, uy, uz]` [m].
    pub displacements: Vec<[f64; 3]>,
    /// Combined displacement magnitudes `|u|` [m].
    pub displacement_mag: Vec<f64>,
    /// Combined Voigt stress tensors `[sxx, syy, szz, txy, tyz, txz]` [Pa].
    pub stresses: Vec<[f64; 6]>,
    /// von Mises stress recomputed from combined Voigt tensors (or combined envelope) [Pa].
    pub von_mises: Vec<f64>,
    /// Principal stresses `[sigma_1, sigma_2, sigma_3]` recomputed from combined Voigt tensors [Pa].
    pub principals: Vec<[f64; 3]>,
    /// Tresca stress intensity `sigma_1 - sigma_3` [Pa].
    pub stress_intensity: Vec<f64>,
    /// Combined named scalar fields.
    pub scalars: BTreeMap<String, Vec<f64>>,
}

/// Combines multiple FE field snapshots under `rule` and recomputes stress invariants
/// (`von_mises`, `principals`, `stress_intensity`) directly from the combined Voigt stress tensors.
pub fn combine_fe_fields(
    fields: &[(f64, &FeFieldSnapshot)],
    rule: CombinationRule,
) -> Result<CombinedFeField, String> {
    if fields.is_empty() {
        return Err("at least one FE field snapshot is required for combination".into());
    }
    let n_disp = fields[0].1.displacements.len();
    let n_stress = fields[0].1.stresses.len();
    for (idx, (_, f)) in fields.iter().enumerate() {
        if f.displacements.len() != n_disp {
            return Err(format!(
                "displacement count mismatch at load case {idx}: expected {n_disp}, got {}",
                f.displacements.len()
            ));
        }
        if f.stresses.len() != n_stress {
            return Err(format!(
                "stress tensor count mismatch at load case {idx}: expected {n_stress}, got {}",
                f.stresses.len()
            ));
        }
    }

    let mut terms = Vec::with_capacity(fields.len());

    // Displacements
    let mut displacements = Vec::with_capacity(n_disp);
    let mut displacement_mag = Vec::with_capacity(n_disp);
    for i in 0..n_disp {
        let mut u = [0.0; 3];
        for c in 0..3 {
            terms.clear();
            for &(fac, f) in fields {
                terms.push((fac, f.displacements[i][c]));
            }
            u[c] = combine_scalars(&terms, rule);
        }
        displacements.push(u);
        displacement_mag.push((u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt());
    }

    // Voigt stress tensors + recomputed invariants
    let mut stresses = Vec::with_capacity(n_stress);
    let mut von_mises = Vec::with_capacity(n_stress);
    let mut principals = Vec::with_capacity(n_stress);
    let mut stress_intensity_vec = Vec::with_capacity(n_stress);
    for i in 0..n_stress {
        let mut sig = [0.0; 6];
        for c in 0..6 {
            terms.clear();
            for &(fac, f) in fields {
                terms.push((fac, f.stresses[i][c]));
            }
            sig[c] = combine_scalars(&terms, rule);
        }
        let sum = summarize_stress(sig);
        stresses.push(sig);
        von_mises.push(sum.von_mises);
        principals.push(sum.principals);
        stress_intensity_vec.push(sum.stress_intensity);
    }

    // Common scalar fields
    let mut scalars = BTreeMap::new();
    for (name, v0) in &fields[0].1.scalars {
        if fields.iter().all(|(_, f)| f.scalars.get(name).is_some_and(|v| v.len() == v0.len())) {
            let mut combined = Vec::with_capacity(v0.len());
            for i in 0..v0.len() {
                terms.clear();
                for &(fac, f) in fields {
                    terms.push((fac, f.scalars[name][i]));
                }
                combined.push(combine_scalars(&terms, rule));
            }
            scalars.insert(name.clone(), combined);
        }
    }

    Ok(CombinedFeField {
        rule: Some(rule),
        displacements,
        displacement_mag,
        stresses,
        von_mises,
        principals,
        stress_intensity: stress_intensity_vec,
        scalars,
    })
}

/// Combined result across weighted load cases.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoadCombinationResult {
    pub rule: CombinationRule,
    /// Load case names and factors used in this combination.
    pub factors: Vec<(String, f64)>,
    /// Shared time / step axis from the primary case.
    pub time: Vec<f64>,
    /// Matched output channel metadata.
    pub channels: Vec<ChannelMeta>,
    /// Combined channel time-series (`data[channel][sample]`).
    pub data: Vec<Vec<f64>>,
    /// Combined x-y curves matched by `(comp, name, x_name)`.
    pub curves: Vec<Curve>,
    /// Combined scalar metrics `(comp, name, value, unit)`.
    pub metrics: Vec<(String, String, f64, String)>,
    /// Combined final-frame nodal displacements `[ux, uy, uz]` [m] extracted from `CaseResult::frames`
    /// (relative to each case's initial frame `frames[0]`).
    pub nodal_displacements: Vec<[f64; 3]>,
    /// Combined final-frame scalar node field from `Snapshot::field`.
    pub nodal_field: Vec<f64>,
    /// Combined final-frame elemental von Mises scalar envelopes per stress part (when full Voigt
    /// tensors are not supplied via [`combine_load_cases_with_fe`]).
    pub stress_envelope: Vec<Vec<f64>>,
    /// Optional full Voigt-tensor FE field combination (populated by [`combine_load_cases_with_fe`]).
    pub fe_field: Option<CombinedFeField>,
}

/// Combines multiple [`CaseResult`] load cases under `rule` (`Linear`, `Srss`, `Abs`, `Min`, `Max`).
///
/// Channels, curves, and metrics present in the first case are matched by `(comp, name)` across all
/// cases; final-frame nodal displacements (relative to `frames[0]`), scalar fields, and elemental
/// stress envelopes are also combined when dimensions match across all cases.
pub fn combine_load_cases(
    cases: &[(f64, &CaseResult)],
    rule: CombinationRule,
) -> Result<LoadCombinationResult, String> {
    combine_load_cases_with_fe(cases, None, rule)
}

/// Combines multiple [`CaseResult`] load cases together with optional full-tensor
/// [`FeFieldSnapshot`]s so that von Mises and principal stresses are recomputed from the
/// superposed Voigt stress tensor.
pub fn combine_load_cases_with_fe(
    cases: &[(f64, &CaseResult)],
    fe_snapshots: Option<&[(f64, &FeFieldSnapshot)]>,
    rule: CombinationRule,
) -> Result<LoadCombinationResult, String> {
    if cases.is_empty() {
        return Err("at least one load case is required for combination".into());
    }
    let base = cases[0].1;
    let factors: Vec<(String, f64)> = cases.iter().map(|&(f, r)| (r.case_name.clone(), f)).collect();
    let time = base.time.clone();

    // Index lookup maps per case for channels, curves, and metrics
    let ch_maps: Vec<HashMap<(&str, &str), usize>> = cases
        .iter()
        .map(|(_, r)| {
            r.channels
                .iter()
                .enumerate()
                .map(|(i, c)| ((c.comp.as_str(), c.name.as_str()), i))
                .collect()
        })
        .collect();

    let mut channels = Vec::new();
    let mut data = Vec::new();
    let mut terms = Vec::with_capacity(cases.len());

    for (ci, ch) in base.channels.iter().enumerate() {
        let Some(base_series) = base.data.get(ci) else { continue };
        let key = (ch.comp.as_str(), ch.name.as_str());
        let mut n_pts = base_series.len();
        for (k, (_, r)) in cases.iter().enumerate() {
            if let Some(&idx) = ch_maps[k].get(&key)
                && let Some(s) = r.data.get(idx)
            {
                n_pts = n_pts.min(s.len());
            }
        }
        let mut out = Vec::with_capacity(n_pts);
        for t_i in 0..n_pts {
            terms.clear();
            for (k, &(fac, r)) in cases.iter().enumerate() {
                if let Some(&idx) = ch_maps[k].get(&key)
                    && let Some(v) = r.data.get(idx).and_then(|s| s.get(t_i)).copied()
                {
                    terms.push((fac, v));
                }
            }
            out.push(combine_scalars(&terms, rule));
        }
        channels.push(ch.clone());
        data.push(out);
    }

    // Curves matched by (comp, name, x_name)
    let mut curves = Vec::new();
    for base_c in &base.curves {
        let mut n_pts = base_c.y.len();
        let matched: Vec<Option<&Curve>> = cases
            .iter()
            .map(|(_, r)| {
                r.curves
                    .iter()
                    .find(|c| c.comp == base_c.comp && c.name == base_c.name && c.x_name == base_c.x_name)
            })
            .collect();
        for mc in matched.iter().flatten() {
            n_pts = n_pts.min(mc.y.len());
        }
        let mut y_out = Vec::with_capacity(n_pts);
        for i in 0..n_pts {
            terms.clear();
            for (k, &(fac, _)) in cases.iter().enumerate() {
                if let Some(mc) = matched[k] {
                    terms.push((fac, mc.y[i]));
                }
            }
            y_out.push(combine_scalars(&terms, rule));
        }
        let mut c = base_c.clone();
        c.x.truncate(n_pts);
        c.y = y_out;
        curves.push(c);
    }

    // Scalar metrics matched by (comp, name)
    let mut metrics = Vec::new();
    for (comp, name, _, unit) in &base.metrics {
        terms.clear();
        for &(fac, r) in cases {
            if let Some((_, _, v, _)) = r.metrics.iter().find(|(c, n, _, _)| c == comp && n == name) {
                terms.push((fac, *v));
            }
        }
        metrics.push((comp.clone(), name.clone(), combine_scalars(&terms, rule), unit.clone()));
    }

    // Final-frame nodal displacements relative to each case's initial frame
    let mut nodal_displacements = Vec::new();
    if cases.iter().all(|(_, r)| !r.frames.is_empty()) {
        let n_nodes = cases
            .iter()
            .map(|(_, r)| r.frames.last().map_or(0, |f| f.nodes.len()).min(r.frames[0].nodes.len()))
            .min()
            .unwrap_or(0);
        nodal_displacements.reserve(n_nodes);
        for ni in 0..n_nodes {
            let mut u = [0.0; 3];
            for c in 0..3 {
                terms.clear();
                for &(fac, r) in cases {
                    let f0 = &r.frames[0];
                    let f1 = r.frames.last().unwrap();
                    let du = f1.nodes[ni][c] as f64 - f0.nodes[ni][c] as f64;
                    terms.push((fac, du));
                }
                u[c] = combine_scalars(&terms, rule);
            }
            nodal_displacements.push(u);
        }
    }

    // Final-frame nodal scalar field
    let mut nodal_field = Vec::new();
    if cases.iter().all(|(_, r)| r.frames.last().is_some_and(|f| !f.field.is_empty())) {
        let n_f = cases
            .iter()
            .map(|(_, r)| r.frames.last().map_or(0, |f| f.field.len()))
            .min()
            .unwrap_or(0);
        nodal_field.reserve(n_f);
        for i in 0..n_f {
            terms.clear();
            for &(fac, r) in cases {
                terms.push((fac, r.frames.last().unwrap().field[i] as f64));
            }
            nodal_field.push(combine_scalars(&terms, rule));
        }
    }

    // Final-frame elemental scalar stress envelopes
    let mut stress_envelope = Vec::new();
    if cases.iter().all(|(_, r)| r.frames.last().is_some_and(|f| !f.stress.is_empty())) {
        let n_parts = cases
            .iter()
            .map(|(_, r)| r.frames.last().map_or(0, |f| f.stress.len()))
            .min()
            .unwrap_or(0);
        for pi in 0..n_parts {
            let n_el = cases
                .iter()
                .map(|(_, r)| r.frames.last().unwrap().stress[pi].len())
                .min()
                .unwrap_or(0);
            let mut part_out = Vec::with_capacity(n_el);
            for ei in 0..n_el {
                terms.clear();
                for &(fac, r) in cases {
                    terms.push((fac, r.frames.last().unwrap().stress[pi][ei] as f64));
                }
                part_out.push(combine_scalars(&terms, rule));
            }
            stress_envelope.push(part_out);
        }
    }

    let fe_field = match fe_snapshots {
        Some(snaps) => Some(combine_fe_fields(snaps, rule)?),
        None => None,
    };

    Ok(LoadCombinationResult {
        rule,
        factors,
        time,
        channels,
        data,
        curves,
        metrics,
        nodal_displacements,
        nodal_field,
        stress_envelope,
        fe_field,
    })
}

// --------------------------------------------------------------------------- 3. Modal & FRF Correlation (MAC, COMAC, FRAC)

/// Computes the real Modal Assurance Criterion (MAC) matrix between mode sets `modes_a` and
/// `modes_b`:
/// $$\text{MAC}_{ij} = \frac{(\boldsymbol{\phi}_i^T \boldsymbol{\psi}_j)^2}{(\boldsymbol{\phi}_i^T \boldsymbol{\phi}_i)(\boldsymbol{\psi}_j^T \boldsymbol{\psi}_j)} \in [0, 1]$$
///
/// Returns a `modes_a.len() × modes_b.len()` matrix. Zero-norm or mismatched-empty vectors yield `0.0`.
pub fn mac_matrix(modes_a: &[Vec<f64>], modes_b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let mut out = vec![vec![0.0; modes_b.len()]; modes_a.len()];
    for (i, a) in modes_a.iter().enumerate() {
        let na: f64 = a.iter().map(|&x| x * x).sum();
        if na <= 0.0 {
            continue;
        }
        for (j, b) in modes_b.iter().enumerate() {
            let n = a.len().min(b.len());
            if n == 0 {
                continue;
            }
            let nb: f64 = b[..n].iter().map(|&x| x * x).sum();
            let na_sub: f64 = if n == a.len() { na } else { a[..n].iter().map(|&x| x * x).sum() };
            if na_sub <= 0.0 || nb <= 0.0 {
                continue;
            }
            let dot: f64 = a[..n].iter().zip(&b[..n]).map(|(&x, &y)| x * y).sum();
            out[i][j] = ((dot * dot) / (na_sub * nb)).clamp(0.0, 1.0);
        }
    }
    out
}

/// Alias for [`mac_matrix`].
pub fn compute_mac(modes_a: &[Vec<f64>], modes_b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    mac_matrix(modes_a, modes_b)
}

/// Computes the complex Modal Assurance Criterion (MAC) matrix for damped / complex mode shapes:
/// $$\text{MAC}_{ij} = \frac{|\boldsymbol{\phi}_i^H \boldsymbol{\psi}_j|^2}{(\boldsymbol{\phi}_i^H \boldsymbol{\phi}_i)(\boldsymbol{\psi}_j^H \boldsymbol{\psi}_j)} \in [0, 1]$$
pub fn mac_matrix_complex(modes_a: &[Vec<Complex64>], modes_b: &[Vec<Complex64>]) -> Vec<Vec<f64>> {
    let mut out = vec![vec![0.0; modes_b.len()]; modes_a.len()];
    for (i, a) in modes_a.iter().enumerate() {
        for (j, b) in modes_b.iter().enumerate() {
            let n = a.len().min(b.len());
            if n == 0 {
                continue;
            }
            let na: f64 = a[..n].iter().map(|z| z.norm_sqr()).sum();
            let nb: f64 = b[..n].iter().map(|z| z.norm_sqr()).sum();
            if na <= 0.0 || nb <= 0.0 {
                continue;
            }
            let inner: Complex64 = a[..n].iter().zip(&b[..n]).map(|(x, y)| x.conj() * y).sum();
            out[i][j] = (inner.norm_sqr() / (na * nb)).clamp(0.0, 1.0);
        }
    }
    out
}

/// Computes the Coordinate Modal Assurance Criterion (COMAC) per DOF over matched mode index pairs
/// `(idx_a, idx_b)` (Lieven & Ewins, 1988):
/// $$\text{COMAC}(q) = \frac{\left(\sum_l |\phi_{q,a_l}\,\psi_{q,b_l}|\right)^2}{\left(\sum_l \phi_{q,a_l}^2\right)\left(\sum_l \psi_{q,b_l}^2\right)} \in [0, 1]$$
pub fn comac(
    modes_a: &[Vec<f64>],
    modes_b: &[Vec<f64>],
    matched_pairs: &[(usize, usize)],
) -> Vec<f64> {
    let valid_pairs: Vec<(&[f64], &[f64])> = matched_pairs
        .iter()
        .filter_map(|&(ia, ib)| Some((modes_a.get(ia)?.as_slice(), modes_b.get(ib)?.as_slice())))
        .collect();
    if valid_pairs.is_empty() {
        return Vec::new();
    }
    let n_dof = valid_pairs
        .iter()
        .map(|(a, b)| a.len().min(b.len()))
        .min()
        .unwrap_or(0);
    let mut out = vec![0.0; n_dof];
    for q in 0..n_dof {
        let mut num = 0.0;
        let mut da = 0.0;
        let mut db = 0.0;
        for &(a, b) in &valid_pairs {
            let va = a[q];
            let vb = b[q];
            num += (va * vb).abs();
            da += va * va;
            db += vb * vb;
        }
        if da > 0.0 && db > 0.0 {
            out[q] = ((num * num) / (da * db)).clamp(0.0, 1.0);
        }
    }
    out
}

/// Computes the Frequency Response Assurance Criterion (FRAC) between two complex FRF vectors:
/// $$\text{FRAC} = \frac{|\mathbf{H}_a^H \mathbf{H}_b|^2}{(\mathbf{H}_a^H \mathbf{H}_a)(\mathbf{H}_b^H \mathbf{H}_b)} \in [0, 1]$$
pub fn frac(h_a: &[Complex64], h_b: &[Complex64]) -> f64 {
    let n = h_a.len().min(h_b.len());
    if n == 0 {
        return 0.0;
    }
    let na: f64 = h_a[..n].iter().map(|z| z.norm_sqr()).sum();
    let nb: f64 = h_b[..n].iter().map(|z| z.norm_sqr()).sum();
    if na <= 0.0 || nb <= 0.0 {
        return 0.0;
    }
    let inner: Complex64 = h_a[..n].iter().zip(&h_b[..n]).map(|(x, y)| x.conj() * y).sum();
    (inner.norm_sqr() / (na * nb)).clamp(0.0, 1.0)
}

/// Alias for [`frac`].
pub fn compute_frac(h_a: &[Complex64], h_b: &[Complex64]) -> f64 {
    frac(h_a, h_b)
}

/// Extracts real nodal mode-shape displacement vectors from `CaseResult::modes` (using the peak
/// excursion frame relative to `frames[0]`, flattened as `[ux0, uy0, uz0, ux1, ...]`).
pub fn extract_mode_vectors(modes: &[Mode]) -> Vec<Vec<f64>> {
    modes
        .iter()
        .map(|m| {
            if m.frames.len() < 2 {
                return Vec::new();
            }
            let f0 = &m.frames[0];
            // Pick the frame with maximum L2 nodal displacement from frame 0
            let mut best_k = 1usize;
            let mut best_norm2 = -1.0f64;
            for (k, fk) in m.frames.iter().enumerate().skip(1) {
                let n = f0.nodes.len().min(fk.nodes.len());
                let mut s = 0.0;
                for i in 0..n {
                    for c in 0..3 {
                        let d = fk.nodes[i][c] as f64 - f0.nodes[i][c] as f64;
                        s += d * d;
                    }
                }
                if s > best_norm2 {
                    best_norm2 = s;
                    best_k = k;
                }
            }
            let fk = &m.frames[best_k];
            let n = f0.nodes.len().min(fk.nodes.len());
            let mut v = Vec::with_capacity(n * 3);
            for i in 0..n {
                for c in 0..3 {
                    v.push(fk.nodes[i][c] as f64 - f0.nodes[i][c] as f64);
                }
            }
            v
        })
        .collect()
}

/// Extracts a complex FRF vector across frequencies for FE node `node_idx` and DOF `dof` (`0..3`)
/// from `CaseResult::harmonics`.
pub fn extract_frf_complex(harmonics: &[Harmonic], node_idx: usize, dof: usize) -> Vec<Complex64> {
    if dof >= 3 {
        return Vec::new();
    }
    harmonics
        .iter()
        .map(|h| {
            h.nodes
                .get(node_idx)
                .map(|u| Complex64::new(u[dof][0] as f64, u[dof][1] as f64))
                .unwrap_or_else(|| Complex64::new(0.0, 0.0))
        })
        .collect()
}

// --------------------------------------------------------------------------- 4. User Mesh Field Expression Evaluator

/// Result of evaluating a user expression over a nodal or elemental mesh field map.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FieldExprResult {
    /// Original expression string.
    pub expression: String,
    /// Evaluated scalar value per mesh entity (node or element).
    pub values: Vec<f64>,
    /// Minimum finite value (NaN if no finite values).
    pub min: f64,
    /// Maximum finite value (NaN if no finite values).
    pub max: f64,
    /// Arithmetic mean of finite values.
    pub mean: f64,
    /// Root-mean-square $\sqrt{\frac{1}{N}\sum v_i^2}$ of finite values.
    pub rms: f64,
    /// Number of evaluated entities.
    pub count: usize,
}

/// Compiled expression tree with variable names resolved to direct indices into the field slice array.
enum CompiledExpr {
    Num(f64),
    Field(usize),
    Neg(Box<CompiledExpr>),
    Bin(Op, Box<CompiledExpr>, Box<CompiledExpr>),
    Call(String, Vec<CompiledExpr>),
    Unit(Box<CompiledExpr>, f64, f64),
}

fn compile_expr(node: &Node, index: &HashMap<&str, usize>) -> Result<CompiledExpr, String> {
    match node {
        Node::Num(v) | Node::Const(v) => Ok(CompiledExpr::Num(*v)),
        Node::Var(name) => {
            let &idx = index.get(name.as_str()).ok_or_else(|| {
                let mut avail: Vec<&str> = index.keys().copied().collect();
                avail.sort_unstable();
                format!("unknown mesh field '{name}' (available: {})", avail.join(", "))
            })?;
            Ok(CompiledExpr::Field(idx))
        }
        Node::Neg(a) => Ok(CompiledExpr::Neg(Box::new(compile_expr(a, index)?))),
        Node::Bin(op, a, b) => Ok(CompiledExpr::Bin(
            *op,
            Box::new(compile_expr(a, index)?),
            Box::new(compile_expr(b, index)?),
        )),
        Node::Call(f, args) => {
            let mut cargs = Vec::with_capacity(args.len());
            for a in args {
                cargs.push(compile_expr(a, index)?);
            }
            Ok(CompiledExpr::Call(f.clone(), cargs))
        }
        Node::Unit(a, u, _) => Ok(CompiledExpr::Unit(
            Box::new(compile_expr(a, index)?),
            u.factor,
            u.offset,
        )),
        Node::Str(_) => Err("string literals are not supported in mesh field expressions".into()),
    }
}

fn eval_compiled(expr: &CompiledExpr, cols: &[&[f64]], row: usize) -> f64 {
    match expr {
        CompiledExpr::Num(v) => *v,
        CompiledExpr::Field(ci) => cols[*ci][row],
        CompiledExpr::Neg(a) => -eval_compiled(a, cols, row),
        CompiledExpr::Unit(a, factor, offset) => eval_compiled(a, cols, row) * factor + offset,
        CompiledExpr::Bin(op, a, b) => {
            let x = eval_compiled(a, cols, row);
            let y = eval_compiled(b, cols, row);
            match op {
                Op::Add => x + y,
                Op::Sub => x - y,
                Op::Mul => x * y,
                Op::Div => x / y,
                Op::Pow => x.powf(y),
            }
        }
        CompiledExpr::Call(name, args) => {
            let b = |cond: bool| if cond { 1.0 } else { 0.0 };
            let mut vals = [0.0f64; 16];
            let n = args.len().min(16);
            for i in 0..n {
                vals[i] = eval_compiled(&args[i], cols, row);
            }
            let a = &vals[..n];
            match name.as_str() {
                "sqrt" => a[0].sqrt(),
                "abs" => a[0].abs(),
                "sin" => a[0].sin(),
                "cos" => a[0].cos(),
                "tan" => a[0].tan(),
                "asin" => a[0].asin(),
                "acos" => a[0].acos(),
                "atan" => a[0].atan(),
                "sinh" => a[0].sinh(),
                "cosh" => a[0].cosh(),
                "tanh" => a[0].tanh(),
                "atan2" => a[0].atan2(a[1]),
                "exp" => a[0].exp(),
                "ln" => a[0].ln(),
                "log10" => a[0].log10(),
                "floor" => a[0].floor(),
                "ceil" => a[0].ceil(),
                "round" => a[0].round(),
                "sign" => {
                    if a[0] > 0.0 {
                        1.0
                    } else if a[0] < 0.0 {
                        -1.0
                    } else {
                        0.0
                    }
                }
                "min" => a.iter().copied().fold(f64::INFINITY, f64::min),
                "max" => a.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                "pow" => a[0].powf(a[1]),
                "hypot" => a[0].hypot(a[1]),
                "eq" => b((a[0] - a[1]).abs() < 1e-9),
                "ne" => b((a[0] - a[1]).abs() >= 1e-9),
                "lt" => b(a[0] < a[1]),
                "gt" => b(a[0] > a[1]),
                "le" => b(a[0] <= a[1]),
                "ge" => b(a[0] >= a[1]),
                "if" => {
                    if a[0] != 0.0 {
                        a[1]
                    } else {
                        a[2]
                    }
                }
                _ => f64::NAN,
            }
        }
    }
}

/// Evaluates any [`crate::expr`] expression (for example
/// `"sqrt(sxx^2 + syy^2 - sxx*syy + 3*txy^2) / 250e6"`, `"ux^2 + uy^2 + uz^2"`, or `"T - 293.15"`)
/// across nodal or elemental mesh fields stored in `fields`.
///
/// All vectors in `fields` must share the same length `count`. Constant expressions with a
/// non-empty `fields` map broadcast to `count` entries; with an empty map they return a 1-element
/// result.
pub fn eval_mesh_field_expr(
    expr_text: &str,
    fields: &BTreeMap<String, Vec<f64>>,
) -> Result<FieldExprResult, String> {
    let ast = expr::parse(expr_text.trim()).map_err(|e| format!("expression syntax error at {}: {}", e.pos, e.msg))?;

    let mut cols: Vec<&[f64]> = Vec::with_capacity(fields.len());
    let mut index: HashMap<&str, usize> = HashMap::with_capacity(fields.len());
    let mut count: Option<usize> = None;

    for (name, vec) in fields {
        match count {
            None => count = Some(vec.len()),
            Some(n) if n != vec.len() => {
                return Err(format!(
                    "mesh field '{name}' has length {}, expected {n}",
                    vec.len()
                ));
            }
            _ => {}
        }
        let idx = cols.len();
        cols.push(vec.as_slice());
        index.insert(name.as_str(), idx);
    }

    let compiled = compile_expr(&ast, &index)?;
    let n = count.unwrap_or(1);

    let mut values = Vec::with_capacity(n);
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    let mut sum = 0.0;
    let mut sum_sq = 0.0;
    let mut finite_count = 0usize;

    for i in 0..n {
        let v = eval_compiled(&compiled, &cols, i);
        values.push(v);
        if v.is_finite() {
            min = min.min(v);
            max = max.max(v);
            sum += v;
            sum_sq += v * v;
            finite_count += 1;
        }
    }

    let (min, max, mean, rms) = if finite_count > 0 {
        let fc = finite_count as f64;
        (min, max, sum / fc, (sum_sq / fc).sqrt())
    } else {
        (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
    };

    Ok(FieldExprResult {
        expression: expr_text.to_string(),
        values,
        min,
        max,
        mean,
        rms,
        count: n,
    })
}

// --------------------------------------------------------------------------- unit tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asme_sec_viii_exact_linear_bending_quadratic_recovery() {
        // Test profile: sigma_xx(x) = 100 + 200*(2x/t) + 50*(4x^2/t^2 - 1/3) [MPa -> Pa]
        // Analytic decomposition:
        //   P_m = 100 MPa
        //   P_b = 200 MPa (at x = +t/2; -200 MPa at x = -t/2)
        //   P_m + P_b at +t/2 = 300 MPa; at -t/2 = -100 MPa
        //   Peak F at +/- t/2 = 50*(1 - 1/3) = 100/3 MPa
        let p_start = [0.0, 0.0, 0.0];
        let p_end = [0.02, 0.0, 0.0]; // t = 20 mm
        let t = 0.02;
        let res = linearize_stress_path(p_start, p_end, 51, |p| {
            let x = p[0] - 0.5 * t;
            let xi = 2.0 * x / t;
            let sxx = 100.0e6 + 200.0e6 * xi + 50.0e6 * (xi * xi - 1.0 / 3.0);
            let syy = 40.0e6 - 30.0e6 * xi;
            let txy = 15.0e6 * (1.0 - xi * xi); // parabolic shear: mean = 10 MPa, bending = 0
            [sxx, syy, 0.0, txy, 0.0, 0.0]
        })
        .unwrap();

        assert!((res.thickness - t).abs() < 1e-15);
        assert!((res.membrane.tensor[0] - 100.0e6).abs() < 1e-4);
        assert!((res.bending.tensor[0] - 200.0e6).abs() < 1e-4);
        assert!((res.membrane_plus_bending_end.tensor[0] - 300.0e6).abs() < 1e-4);
        assert!((res.membrane_plus_bending_start.tensor[0] - (-100.0e6)).abs() < 1e-4);
        let expected_peak = 100.0e6 / 3.0;
        assert!((res.peak_end.tensor[0] - expected_peak).abs() < 1e-4);
        assert!((res.peak_start.tensor[0] - expected_peak).abs() < 1e-4);

        // Relative error < 1e-10
        assert!((res.membrane.tensor[0] - 100.0e6).abs() / 100.0e6 < 1e-10);
        assert!((res.bending.tensor[0] - 200.0e6).abs() / 200.0e6 < 1e-10);

        // Parabolic shear: integral_{-1}^1 (1 - xi^2) dxi = 4/3 => mean = 15 * (2/3) = 10 MPa
        assert!((res.membrane.tensor[3] - 10.0e6).abs() / 10.0e6 < 1e-10);
        assert!(res.bending.tensor[3].abs() < 1e-6);

        // Also verify even sample count (Simpson 1/3 + 3/8) retains <1e-10 accuracy
        let res_even = linearize_stress_path(p_start, p_end, 50, |p| {
            let x = p[0] - 0.5 * t;
            let xi = 2.0 * x / t;
            let sxx = 100.0e6 + 200.0e6 * xi + 50.0e6 * (xi * xi - 1.0 / 3.0);
            [sxx, 0.0, 0.0, 0.0, 0.0, 0.0]
        })
        .unwrap();
        assert!((res_even.membrane.tensor[0] - 100.0e6).abs() / 100.0e6 < 1e-10);
        assert!((res_even.bending.tensor[0] - 200.0e6).abs() / 200.0e6 < 1e-10);
    }

    #[test]
    fn principal_stresses_and_invariants_exact() {
        // Pure shear tau_xy = 100 MPa => principals [100, 0, -100], Tresca = 200, vM = sqrt(3)*100
        let s = summarize_stress([0.0, 0.0, 0.0, 100.0e6, 0.0, 0.0]);
        assert!((s.principals[0] - 100.0e6).abs() < 1e-6);
        assert!(s.principals[1].abs() < 1e-6);
        assert!((s.principals[2] + 100.0e6).abs() < 1e-6);
        assert!((s.stress_intensity - 200.0e6).abs() < 1e-6);
        assert!((s.von_mises - 3.0_f64.sqrt() * 100.0e6).abs() < 1e-4);
    }

    #[test]
    fn fe_mesh_stress_path_sampling_linear_exact() {
        // Unit cube Hex8 with linear nodal stress sigma_xx(x) = 10 + 20*x
        let mut mesh = Mesh::default();
        mesh.shape = ElemShape::Hex8;
        mesh.nodes = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        mesh.elems = vec![vec![0, 1, 2, 3, 4, 5, 6, 7]];
        let nodal: Vec<[f64; 6]> = mesh
            .nodes
            .iter()
            .map(|p| [10.0 + 20.0 * p[0], 0.0, 0.0, 0.0, 0.0, 0.0])
            .collect();
        let res = linearize_fe_stress_path(
            &mesh,
            &FeStressField::Nodal(&nodal),
            [0.0, 0.5, 0.5],
            [1.0, 0.5, 0.5],
            21,
        )
        .unwrap();
        // sigma_xx(x) on [0, 1]: mean = 20, bending at x=1 = +10
        assert!((res.membrane.tensor[0] - 20.0).abs() < 1e-10);
        assert!((res.bending.tensor[0] - 10.0).abs() < 1e-10);
    }

    #[test]
    fn load_case_combination_recomputes_von_mises_from_tensor() {
        // Case 1: uniaxial sigma_xx = 100 MPa; Case 2: uniaxial sigma_yy = 100 MPa
        // Combined Linear (1.0, 1.0): equibiaxial (100, 100, 0) => vM = 100 MPa (NOT 200 MPa!)
        let f1 = FeFieldSnapshot {
            displacements: vec![[1e-3, 0.0, 0.0]],
            stresses: vec![[100e6, 0.0, 0.0, 0.0, 0.0, 0.0]],
            scalars: BTreeMap::new(),
        };
        let f2 = FeFieldSnapshot {
            displacements: vec![[0.0, 2e-3, 0.0]],
            stresses: vec![[0.0, 100e6, 0.0, 0.0, 0.0, 0.0]],
            scalars: BTreeMap::new(),
        };
        let comb = combine_fe_fields(&[(1.0, &f1), (1.0, &f2)], CombinationRule::Linear).unwrap();
        assert!((comb.von_mises[0] - 100e6).abs() < 1e-4);
        assert!((comb.principals[0][0] - 100e6).abs() < 1e-4);
        assert!((comb.principals[0][1] - 100e6).abs() < 1e-4);
        assert!(comb.principals[0][2].abs() < 1e-4);
        assert!((comb.displacement_mag[0] - (1e-6_f64 + 4e-6_f64).sqrt()).abs() < 1e-12);
    }

    #[test]
    fn mac_comac_and_frac_identities() {
        let m1 = vec![1.0, 0.0, 0.0];
        let m2 = vec![0.0, 1.0, 0.0];
        let m1_scaled = vec![-3.5, 0.0, 0.0];

        let mac = mac_matrix(&[m1.clone(), m2.clone()], &[m1_scaled, m2.clone()]);
        assert!((mac[0][0] - 1.0).abs() < 1e-12);
        assert!(mac[0][1].abs() < 1e-12);
        assert!(mac[1][0].abs() < 1e-12);
        assert!((mac[1][1] - 1.0).abs() < 1e-12);

        let cm = comac(&[m1, m2.clone()], &[vec![2.0, 0.0, 0.0], vec![0.0, -5.0, 0.0]], &[(0, 0), (1, 1)]);
        assert!((cm[0] - 1.0).abs() < 1e-12);
        assert!((cm[1] - 1.0).abs() < 1e-12);

        // Complex FRAC: scaled complex FRF => FRAC == 1.0
        let h_a = vec![
            Complex64::new(1.0, 2.0),
            Complex64::new(-0.5, 3.0),
            Complex64::new(4.0, -1.0),
        ];
        let scale = Complex64::new(0.0, 2.5);
        let h_b: Vec<Complex64> = h_a.iter().map(|z| z * scale).collect();
        assert!((frac(&h_a, &h_b) - 1.0).abs() < 1e-12);

        // Complex MAC
        let cmac = mac_matrix_complex(&[h_a.clone()], &[h_b]);
        assert!((cmac[0][0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn mesh_field_expr_evaluator() {
        let mut fields = BTreeMap::new();
        fields.insert("sxx".into(), vec![250e6, 0.0, 100e6]);
        fields.insert("syy".into(), vec![0.0, 250e6, 100e6]);
        fields.insert("txy".into(), vec![0.0, 0.0, 0.0]);
        let res = eval_mesh_field_expr("sqrt(sxx^2 + syy^2 - sxx*syy + 3*txy^2) / 250e6", &fields).unwrap();
        assert_eq!(res.count, 3);
        assert!((res.values[0] - 1.0).abs() < 1e-12);
        assert!((res.values[1] - 1.0).abs() < 1e-12);
        assert!((res.values[2] - 0.4).abs() < 1e-12);
        assert!((res.min - 0.4).abs() < 1e-12);
        assert!((res.max - 1.0).abs() < 1e-12);
    }
}

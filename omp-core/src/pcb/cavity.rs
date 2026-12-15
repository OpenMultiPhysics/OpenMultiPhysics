//! L1 2D Helmholtz Plane-Pair Cavity Impedance Macromodel (`Z_ij(f)`).
//!
//! # Governing Equations
//! For a parallel power/ground plane pair of separation `d` [m] filled with dielectric `(ε_r, tan δ)`
//! and conductor conductivity `σ` [S/m], the vertical electric field / inter-plane voltage `V(x, y)`
//! satisfies the 2D Helmholtz equation with homogeneous Neumann (magnetic wall) perimeter conditions:
//! `(∇² + k²) V(x, y) = -j ω μ_0 d J_z(x, y)`
//! where the complex wavenumber with dielectric and conductor skin losses is:
//! `k² = ω² μ_0 ε_0 ε_r [1 - j (tan δ + δ_s / d)]`, `δ_s = √(2 / (ω μ_0 σ))`.
//!
//! Two solvers are provided:
//! 1. **Rectangular analytic double-cosine modal series** (Okoshi 1985; Lei, Techentin & Gilbert 1999):
//!    resonant frequencies `f_{mn} = (c / (2 √ε_r)) √((m/a)² + (n/b)²)` with exact port-width `sinc`
//!    summation convergence.
//! 2. **General 2D Tri3 FEM complex Helmholtz solver** (`faer` sparse complex LU): handles arbitrary
//!    board cutouts/slots and computes the exact multi-port impedance matrix `Z_ij(f)` at VRM,
//!    decoupling capacitor, and IC load port locations.

use super::board::{BBox2, Point2, point_in_poly};
use super::l0::{C0, EPS0, MU0};
use faer::Mat;
use faer::linalg::solvers::Solve;
use faer::sparse::linalg::solvers::{Lu, SymbolicLu};
use faer::sparse::{SparseColMat, Triplet};
use num_complex::Complex64 as C64;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Physical specification of a power/ground plane-pair cavity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CavitySpec {
    pub bbox_mm: BBox2,
    /// Dielectric thickness `d` between the plane pair [mm].
    pub d_mm: f64,
    /// Dielectric relative permittivity `ε_r`.
    pub eps_r: f64,
    /// Dielectric loss tangent `tan δ`.
    pub tan_d: f64,
    /// Copper conductivity `σ` [S/m] (default 5.8e7).
    pub conductivity_s_m: f64,
    /// Optional cutout holes [mm] in the plane pair (triggers FEM solver when non-empty).
    #[serde(default)]
    pub cutouts_mm: Vec<Vec<Point2>>,
}

/// Port location on the plane pair (VRM, decap, or IC load).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CavityPort {
    pub name: String,
    pub pos_mm: Point2,
    /// Effective square port pad width [mm] (prevents logarithmic point-source singularity).
    pub port_width_mm: f64,
}

/// Multi-port cavity impedance matrix `Z(f)` evaluated across a frequency sweep.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CavityImpedanceSweep {
    pub freqs_hz: Vec<f64>,
    pub n_ports: usize,
    /// Row-major `n_ports × n_ports` complex impedance `Z_ij(f)` stored as `(re, im)` [Ω].
    pub z_matrices: Vec<Vec<(f64, f64)>>,
}

/// Analytic rectangular plane-pair cavity resonance frequency `f_{mn}` [Hz].
///
/// `f_{mn} = (c / (2 √ε_r)) * √((m / a)² + (n / b)²)`
pub fn rectangular_cavity_mode_hz(a_mm: f64, b_mm: f64, eps_r: f64, m: usize, n: usize) -> f64 {
    let a = a_mm.max(1e-3) * 1e-3;
    let b = b_mm.max(1e-3) * 1e-3;
    let c_eff = C0 / eps_r.max(1.0).sqrt();
    0.5 * c_eff * ((m as f64 / a).powi(2) + (n as f64 / b).powi(2)).sqrt()
}

/// Evaluates rectangular plane-pair port impedance matrix `Z_ij(f)` [Ω] via double-cosine modal
/// expansion (Lei, Techentin & Gilbert, IEEE Trans. MTT 1999) truncated at `m <= m_max`, `n <= n_max`.
pub fn cavity_z_rectangular_modal(
    spec: &CavitySpec,
    ports: &[CavityPort],
    freq_hz: f64,
    m_max: usize,
    n_max: usize,
) -> Vec<C64> {
    let np = ports.len();
    let mut z = vec![C64::new(0.0, 0.0); np * np];
    if np == 0 || freq_hz <= 0.0 {
        return z;
    }

    let a = spec.bbox_mm.width().max(1e-3) * 1e-3;
    let b = spec.bbox_mm.height().max(1e-3) * 1e-3;
    let d = spec.d_mm.max(1e-4) * 1e-3;
    let omega = 2.0 * PI * freq_hz;
    let delta_s = (2.0 / (omega * MU0 * spec.conductivity_s_m.max(1e5))).sqrt();
    let loss_tot = spec.tan_d.max(0.0) + delta_s / d;
    let k0_sq = omega * omega * MU0 * EPS0 * spec.eps_r.max(1.0);
    // Complex k^2 = k0^2 * (1 - j * loss_tot) with time convention exp(+j ω t).
    let k_sq = C64::new(k0_sq, -k0_sq * loss_tot);
    let pref = C64::new(0.0, omega * MU0 * d / (a * b));

    // Precompute port local coordinates and mode spatial factors.
    let p_local: Vec<(f64, f64, f64)> = ports
        .iter()
        .map(|p| {
            (
                (p.pos_mm[0] - spec.bbox_mm.min[0]).clamp(0.0, spec.bbox_mm.width()) * 1e-3,
                (p.pos_mm[1] - spec.bbox_mm.min[1]).clamp(0.0, spec.bbox_mm.height()) * 1e-3,
                p.port_width_mm.max(0.1) * 1e-3,
            )
        })
        .collect();

    let sinc = |x: f64| if x.abs() < 1e-9 { 1.0 } else { x.sin() / x };

    for m in 0..=m_max {
        let kx = PI * (m as f64) / a;
        let chi_m = if m == 0 { 1.0 } else { 2.0 };
        let fx: Vec<f64> = p_local
            .iter()
            .map(|&(px, _, pw)| (kx * px).cos() * sinc(0.5 * kx * pw))
            .collect();

        for n in 0..=n_max {
            let ky = PI * (n as f64) / b;
            let chi_n = if n == 0 { 1.0 } else { 2.0 };
            let denom = C64::new(kx * kx + ky * ky, 0.0) - k_sq;
            let coeff = pref * (chi_m * chi_n) / denom;
            let fy: Vec<f64> = p_local
                .iter()
                .map(|&(_, py, pw)| (ky * py).cos() * sinc(0.5 * ky * pw))
                .collect();

            for i in 0..np {
                let fi = fx[i] * fy[i];
                for j in i..np {
                    let contrib = coeff * (fi * fx[j] * fy[j]);
                    z[i * np + j] += contrib;
                }
            }
        }
    }

    for i in 0..np {
        for j in (i + 1)..np {
            z[j * np + i] = z[i * np + j];
        }
    }
    z
}

/// General 2D Tri3 FEM complex Helmholtz solver supporting arbitrary plane cutouts.
///
/// Solves `(K - k² M) v = j ω μ_0 d · i_port` for each port excitation (multi-RHS in a single
/// complex sparse LU factorization per frequency).
pub fn cavity_z_fem(
    spec: &CavitySpec,
    ports: &[CavityPort],
    freq_hz: f64,
    nx: usize,
    ny: usize,
) -> Result<Vec<C64>, String> {
    let np = ports.len();
    if np == 0 {
        return Ok(vec![]);
    }
    let nx = nx.max(6);
    let ny = ny.max(6);
    let w_mm = spec.bbox_mm.width().max(1.0);
    let h_mm = spec.bbox_mm.height().max(1.0);
    let dx_mm = w_mm / ((nx - 1) as f64);
    let dy_mm = h_mm / ((ny - 1) as f64);
    let dx_m = dx_mm * 1e-3;
    let dy_m = dy_mm * 1e-3;
    let d_m = spec.d_mm.max(1e-4) * 1e-3;
    let n_total = nx * ny;
    let node_id = |ix: usize, iy: usize| iy * nx + ix;

    // Identify active cells (outside plane cutouts).
    let mut cell_active = vec![true; (nx - 1) * (ny - 1)];
    let mut node_active = vec![false; n_total];
    for iy in 0..(ny - 1) {
        for ix in 0..(nx - 1) {
            let cx = spec.bbox_mm.min[0] + (ix as f64 + 0.5) * dx_mm;
            let cy = spec.bbox_mm.min[1] + (iy as f64 + 0.5) * dy_mm;
            let in_hole = spec.cutouts_mm.iter().any(|h| point_in_poly([cx, cy], h));
            if in_hole {
                cell_active[iy * (nx - 1) + ix] = false;
            } else {
                node_active[node_id(ix, iy)] = true;
                node_active[node_id(ix + 1, iy)] = true;
                node_active[node_id(ix, iy + 1)] = true;
                node_active[node_id(ix + 1, iy + 1)] = true;
            }
        }
    }

    let mut unk_map = vec![usize::MAX; n_total];
    let mut n_unk = 0usize;
    for id in 0..n_total {
        if node_active[id] {
            unk_map[id] = n_unk;
            n_unk += 1;
        }
    }
    if n_unk == 0 {
        return Err("cavity FEM mesh has no active nodes".into());
    }

    let omega = 2.0 * PI * freq_hz.max(1.0);
    let delta_s = (2.0 / (omega * MU0 * spec.conductivity_s_m.max(1e5))).sqrt();
    let loss_tot = (spec.tan_d.max(0.0) + delta_s / d_m).max(1e-5);
    let k0_sq = omega * omega * MU0 * EPS0 * spec.eps_r.max(1.0);
    let k_sq = C64::new(k0_sq, -k0_sq * loss_tot);

    let area = 0.5 * dx_m * dy_m;
    let inv_4a = 1.0 / (4.0 * area);
    let b1 = [-dy_m, dy_m, 0.0];
    let c1 = [0.0, -dx_m, dx_m];
    let b2 = [0.0, dy_m, -dy_m];
    let c2 = [-dx_m, 0.0, dx_m];

    let mut triplets: Vec<Triplet<usize, usize, C64>> = Vec::with_capacity(n_unk * 18);
    let mut stamp = |nodes: [usize; 3], b: [f64; 3], c: [f64; 3]| {
        for i in 0..3 {
            let ui = unk_map[nodes[i]];
            for j in 0..3 {
                let uj = unk_map[nodes[j]];
                let k_ij = (b[i] * b[j] + c[i] * c[j]) * inv_4a;
                let m_ij = if i == j { area / 6.0 } else { area / 12.0 };
                let val = C64::new(k_ij, 0.0) - k_sq * m_ij;
                triplets.push(Triplet::new(ui, uj, val));
            }
        }
    };

    for iy in 0..(ny - 1) {
        for ix in 0..(nx - 1) {
            if !cell_active[iy * (nx - 1) + ix] {
                continue;
            }
            let n00 = node_id(ix, iy);
            let n10 = node_id(ix + 1, iy);
            let n01 = node_id(ix, iy + 1);
            let n11 = node_id(ix + 1, iy + 1);
            stamp([n00, n10, n11], b1, c1);
            stamp([n00, n11, n01], b2, c2);
        }
    }

    let a_mat = SparseColMat::<usize, C64>::try_new_from_triplets(n_unk, n_unk, &triplets)
        .map_err(|e| format!("cavity FEM assembly failed: {e:?}"))?;
    let sym = SymbolicLu::try_new(a_mat.symbolic())
        .map_err(|e| format!("cavity FEM symbolic LU failed: {e:?}"))?;
    let lu = Lu::try_new_with_symbolic(sym, a_mat.as_ref())
        .map_err(|e| format!("cavity FEM numeric LU failed: {e:?}"))?;

    // Map each port to its nearest active node(s) with unit total injected current.
    let mut port_weights: Vec<Vec<(usize, f64)>> = Vec::with_capacity(np);
    for port in ports {
        let mut pts = Vec::new();
        let rad = 0.5 * port.port_width_mm.max(dx_mm.max(dy_mm));
        for iy in 0..ny {
            for ix in 0..nx {
                let id = node_id(ix, iy);
                if !node_active[id] {
                    continue;
                }
                let px = spec.bbox_mm.min[0] + (ix as f64) * dx_mm;
                let py = spec.bbox_mm.min[1] + (iy as f64) * dy_mm;
                if (px - port.pos_mm[0]).hypot(py - port.pos_mm[1]) <= rad {
                    pts.push((unk_map[id], 1.0));
                }
            }
        }
        if pts.is_empty() {
            let mut best = (0usize, f64::INFINITY);
            for iy in 0..ny {
                for ix in 0..nx {
                    let id = node_id(ix, iy);
                    if !node_active[id] {
                        continue;
                    }
                    let px = spec.bbox_mm.min[0] + (ix as f64) * dx_mm;
                    let py = spec.bbox_mm.min[1] + (iy as f64) * dy_mm;
                    let dist = (px - port.pos_mm[0]).hypot(py - port.pos_mm[1]);
                    if dist < best.1 {
                        best = (unk_map[id], dist);
                    }
                }
            }
            pts.push((best.0, 1.0));
        }
        let s: f64 = pts.iter().map(|&(_, w)| w).sum();
        for item in &mut pts {
            item.1 /= s;
        }
        port_weights.push(pts);
    }

    // RHS: `j ω μ_0 d * w_port` (corresponds to `(K - k² M) V = +j ω μ_0 d I`).
    let rhs_scale = C64::new(0.0, omega * MU0 * d_m);
    let mut rhs = Mat::<C64>::from_fn(n_unk, np, |_, _| C64::new(0.0, 0.0));
    for (p, wlist) in port_weights.iter().enumerate() {
        for &(u, w) in wlist {
            rhs[(u, p)] = rhs_scale * w;
        }
    }

    let sol = Solve::solve(&lu, &rhs);
    let mut z = vec![C64::new(0.0, 0.0); np * np];
    for j in 0..np {
        for i in 0..np {
            let mut v_i = C64::new(0.0, 0.0);
            for &(u, w) in &port_weights[i] {
                v_i += sol[(u, j)] * w;
            }
            z[i * np + j] = v_i;
        }
    }
    Ok(z)
}

/// Evaluates a full cavity impedance frequency sweep, automatically choosing the fast rectangular
/// modal solver when there are no cutouts and the 2D Tri3 FEM Helmholtz solver when cutouts exist.
pub fn sweep_cavity_impedance(
    spec: &CavitySpec,
    ports: &[CavityPort],
    freqs_hz: &[f64],
) -> Result<CavityImpedanceSweep, String> {
    let mut z_matrices = Vec::with_capacity(freqs_hz.len());
    for &f in freqs_hz {
        let z = if spec.cutouts_mm.is_empty() {
            cavity_z_rectangular_modal(spec, ports, f, 12, 12)
        } else {
            cavity_z_fem(spec, ports, f, 20, 16)?
        };
        z_matrices.push(z.into_iter().map(|c| (c.re, c.im)).collect());
    }
    Ok(CavityImpedanceSweep {
        freqs_hz: freqs_hz.to_vec(),
        n_ports: ports.len(),
        z_matrices,
    })
}

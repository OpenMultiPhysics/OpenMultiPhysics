//! L1 2D Cross-Section Quasi-TEM Field Solver (`C`, `C_0` → `Z_0`, `ε_eff`, `L`, `R(f)`, `G(f)`).
//!
//! # Governing Equations
//! - **2D Electrostatic Laplace PDE** in the transverse `(x, y)` plane:
//!   `∇ · (ε(x, y) ∇φ) = 0` with Dirichlet potentials `φ = 1 V` on signal conductor `k`, `0 V` on
//!   all other signal conductors and ground planes, and homogeneous Neumann on open outer walls.
//! - **Maxwell capacitance matrix** `C_ij` [F/m] via variational energy identity:
//!   `C_ij = ∫_Ω ε(x, y) ∇φ_i · ∇φ_j dΩ` (exact symmetric positive-definite Galerkin form!).
//! - **Vacuum capacitance matrix** `C_0` [F/m] from the identical mesh with `ε_r = 1`.
//! - **External inductance matrix** (quasi-TEM exact identity):
//!   `L = μ_0 ε_0 C_0⁻¹` [H/m].
//! - **Wideband conductor resistance `R(f)`** [Ω/m]: smooth transition from DC `R_dc = ρ / (w t)`
//!   to high-frequency skin-effect resistance `R_s(f) = √(π f μ_0 ρ)` multiplied by either
//!   Hammerstad–Bekkadal surface-roughness factor `K_H = 1 + (2/π) atan(1.4 (R_q/δ)²)` or
//!   Huray snowball surface-roughness factor `K_Huray = 1 + 3/2 * N_s * (4π a²/A) / (1 + δ/a + δ²/(2a²))`.
//! - **Causal Djordjevic–Sarkar dielectric model** (`ε_r(f)`, `tan δ(f)`, `G(f) = ω C(f) tan δ(f)`):
//!   preserves Kramers–Kronig causality across wide frequency bands.

use super::l0::{C0, EPS0, MU0};
use faer::Mat;
use faer::linalg::solvers::Solve;
use faer::sparse::linalg::solvers::{Lu, SymbolicLu};
use faer::sparse::{SparseColMat, Triplet};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Conductor surface roughness model for high-frequency skin-effect loss `R(f)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum RoughnessModel {
    Smooth,
    /// Hammerstad & Bekkadal (1975) RMS roughness `rq_um` [µm].
    Hammerstad {
        rq_um: f64,
    },
    /// Huray (2010) snowball model: sphere radius `a_um` [µm] and matte-surface ratio `sr` (typically 2–6).
    Huray {
        a_um: f64,
        sr: f64,
    },
}

/// Rectangular conductor trace in the 2D cross section (`x` horizontal, `y` vertical above bottom ground).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct XsecConductor {
    /// Center x-coordinate [mm].
    pub x_center_mm: f64,
    /// Bottom y-coordinate [mm] measured from bottom reference plane `y = 0`.
    pub y_bottom_mm: f64,
    /// Width [mm].
    pub width_mm: f64,
    /// Thickness [mm].
    pub thickness_mm: f64,
    /// Bulk conductivity [S/m] (copper ≈ 5.8e7 S/m).
    pub conductivity_s_m: f64,
    pub roughness: RoughnessModel,
}

/// Horizontal dielectric slab `[y_min_mm, y_max_mm]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct XsecDielectric {
    pub y_min_mm: f64,
    pub y_max_mm: f64,
    pub eps_r: f64,
    pub tan_d: f64,
    pub f_ref_hz: f64,
}

/// Complete 2D cross-section geometry for quasi-TEM RLGC extraction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct XsecGeometry {
    /// Width of the computational box [mm] (centered at `x = 0`).
    pub box_width_mm: f64,
    /// Height of the computational box [mm] (`y ∈ [0, box_height_mm]`).
    pub box_height_mm: f64,
    /// Bottom reference plane (`y = 0`) grounded (`φ = 0`).
    pub bottom_ground: bool,
    /// Top reference plane (`y = box_height_mm`) grounded (true for stripline, false for microstrip).
    pub top_ground: bool,
    pub dielectrics: Vec<XsecDielectric>,
    pub conductors: Vec<XsecConductor>,
}

/// Open-air box `(width, height)` [mm] of a microstrip-like cross-section whose outermost conductor edge is at
/// `|x| = x_edge_mm` over a substrate of height `h_mm` and a trace of thickness `t_mm`.
///
/// The open walls carry a zero normal field, which is exact only at infinity. The far field of a strip over a
/// ground plane is a dipole (error of the capacitance ~ `1/R^2`), and a box closer than a few `h` raises
/// `eps_eff` by several percent, so the box reaches `OPEN_BOX_MARGIN_H` substrate heights beyond the outermost
/// conductor edge sideways and above the trace (a 48h x 32h box is within 0.2 % of the open-space value; the
/// graded mesh keeps the node count growing only logarithmically with the box size).
const OPEN_BOX_MARGIN_H: f64 = 32.0;

fn open_box_mm(x_edge_mm: f64, h_mm: f64, t_mm: f64) -> (f64, f64) {
    let margin = OPEN_BOX_MARGIN_H * h_mm;
    (2.0 * (x_edge_mm + margin), h_mm + t_mm + margin)
}

impl XsecGeometry {
    /// Standard single microstrip geometry (width `w_mm`, substrate `h_mm`, thickness `t_mm`).
    pub fn microstrip(w_mm: f64, h_mm: f64, t_mm: f64, eps_r: f64, tan_d: f64) -> Self {
        let (box_w, box_h) = open_box_mm(0.5 * w_mm, h_mm, t_mm);
        Self {
            box_width_mm: box_w,
            box_height_mm: box_h,
            bottom_ground: true,
            top_ground: false,
            dielectrics: vec![XsecDielectric { y_min_mm: 0.0, y_max_mm: h_mm, eps_r, tan_d, f_ref_hz: 1.0e9 }],
            conductors: vec![XsecConductor {
                x_center_mm: 0.0,
                y_bottom_mm: h_mm,
                width_mm: w_mm,
                thickness_mm: t_mm,
                conductivity_s_m: 5.8e7,
                roughness: RoughnessModel::Hammerstad { rq_um: 1.0 },
            }],
        }
    }

    /// Standard centered stripline geometry (width `w_mm`, plane separation `b_mm`, thickness `t_mm`).
    pub fn stripline(w_mm: f64, b_mm: f64, t_mm: f64, eps_r: f64, tan_d: f64) -> Self {
        let box_w = (8.0 * b_mm).max(8.0 * w_mm);
        Self {
            box_width_mm: box_w,
            box_height_mm: b_mm,
            bottom_ground: true,
            top_ground: true,
            dielectrics: vec![XsecDielectric { y_min_mm: 0.0, y_max_mm: b_mm, eps_r, tan_d, f_ref_hz: 1.0e9 }],
            conductors: vec![XsecConductor {
                x_center_mm: 0.0,
                y_bottom_mm: 0.5 * (b_mm - t_mm),
                width_mm: w_mm,
                thickness_mm: t_mm,
                conductivity_s_m: 5.8e7,
                roughness: RoughnessModel::Hammerstad { rq_um: 1.0 },
            }],
        }
    }

    /// Edge-coupled differential microstrip pair (`w_mm`, gap `s_mm`, substrate `h_mm`, `t_mm`).
    pub fn coupled_microstrip(w_mm: f64, s_mm: f64, h_mm: f64, t_mm: f64, eps_r: f64, tan_d: f64) -> Self {
        let pitch = w_mm + s_mm;
        let (box_w, box_h) = open_box_mm(0.5 * pitch + 0.5 * w_mm, h_mm, t_mm);
        Self {
            box_width_mm: box_w,
            box_height_mm: box_h,
            bottom_ground: true,
            top_ground: false,
            dielectrics: vec![XsecDielectric { y_min_mm: 0.0, y_max_mm: h_mm, eps_r, tan_d, f_ref_hz: 1.0e9 }],
            conductors: vec![
                XsecConductor {
                    x_center_mm: -0.5 * pitch,
                    y_bottom_mm: h_mm,
                    width_mm: w_mm,
                    thickness_mm: t_mm,
                    conductivity_s_m: 5.8e7,
                    roughness: RoughnessModel::Hammerstad { rq_um: 1.0 },
                },
                XsecConductor {
                    x_center_mm: 0.5 * pitch,
                    y_bottom_mm: h_mm,
                    width_mm: w_mm,
                    thickness_mm: t_mm,
                    conductivity_s_m: 5.8e7,
                    roughness: RoughnessModel::Hammerstad { rq_um: 1.0 },
                },
            ],
        }
    }

    fn eps_r_at_y(&self, y_mm: f64) -> f64 {
        for d in &self.dielectrics {
            if y_mm >= d.y_min_mm - 1e-9 && y_mm <= d.y_max_mm + 1e-9 {
                return d.eps_r;
            }
        }
        1.0
    }

    fn conductor_at(&self, x_mm: f64, y_mm: f64) -> Option<usize> {
        for (i, c) in self.conductors.iter().enumerate() {
            let x0 = c.x_center_mm - 0.5 * c.width_mm;
            let x1 = c.x_center_mm + 0.5 * c.width_mm;
            let y0 = c.y_bottom_mm;
            let y1 = c.y_bottom_mm + c.thickness_mm;
            if x_mm >= x0 - 1e-7 && x_mm <= x1 + 1e-7 && y_mm >= y0 - 1e-7 && y_mm <= y1 + 1e-7 {
                return Some(i);
            }
        }
        None
    }
}

/// Static quasi-TEM 2D FEM extraction result (Maxwell `C`, vacuum `C_0`, `L`, `Z_0`, `ε_eff`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct XsecQuasiTem {
    /// Number of signal conductors `N`.
    pub n_cond: usize,
    /// Maxwell capacitance matrix `C` [F/m] (row-major `N × N`).
    pub c_mat: Vec<f64>,
    /// Vacuum capacitance matrix `C_0` [F/m] (row-major `N × N`).
    pub c0_mat: Vec<f64>,
    /// External inductance matrix `L = μ_0 ε_0 C_0⁻¹` [H/m] (row-major `N × N`).
    pub l_mat: Vec<f64>,
    /// Single-ended characteristic impedance `Z_0` [Ω] (conductor 0 when `N = 1`, else `sqrt(L_00 / C_00)`).
    pub z0_ohm: f64,
    /// Effective relative permittivity `ε_eff` (conductor 0).
    pub eps_eff: f64,
    /// For `N = 2` symmetric pair: `(Z_even, Z_odd, Z_diff, Z_cm)` [Ω].
    pub diff_modes: Option<(f64, f64, f64, f64)>,
}

/// Frequency-dependent per-unit-length RLGC spectrum for a single or coupled transmission line.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RlgcSpectrum {
    pub freqs_hz: Vec<f64>,
    /// Resistance `R(f)` [Ω/m] (diagonal per conductor, or flattened `N×N` per freq).
    pub r_ohm_per_m: Vec<Vec<f64>>,
    /// Inductance `L(f)` [H/m] (flattened `N×N` per freq, including internal skin inductance).
    pub l_h_per_m: Vec<Vec<f64>>,
    /// Conductance `G(f)` [S/m] (flattened `N×N` per freq).
    pub g_s_per_m: Vec<Vec<f64>>,
    /// Capacitance `C(f)` [F/m] (flattened `N×N` per freq).
    pub c_f_per_m: Vec<Vec<f64>>,
    /// Conductor 0 `|Z_0(f)|` [Ω].
    pub z0_mag_ohm: Vec<f64>,
    /// Attenuation constant `α(f)` [dB/m].
    pub alpha_db_per_m: Vec<f64>,
}

/// Solves the 2D quasi-TEM electrostatic problem on a graded Tri3 mesh conforming to all conductor
/// edges and dielectric interfaces.
///
/// `refine` controls mesh density around conductors (typical `4..8`; higher = finer mesh).
pub fn solve_xsec_quasi_tem(geom: &XsecGeometry, refine: usize) -> Result<XsecQuasiTem, String> {
    let n_cond = geom.conductors.len();
    if n_cond == 0 {
        return Err("XsecGeometry must contain at least one signal conductor".into());
    }
    let refine = refine.clamp(2, 16);

    // Build non-uniform 1D coordinate lines `xs`, `ys` conforming strictly to every conductor
    // boundary and dielectric interface, with geometric grading outward into the box.
    let xs = build_graded_axis_x(geom, refine);
    let ys = build_graded_axis_y(geom, refine);
    let nx = xs.len();
    let ny = ys.len();
    let n_nodes = nx * ny;
    let idx = |ix: usize, iy: usize| iy * nx + ix;

    // Classify Dirichlet nodes: `-1` = free, `0` = ground, `1..=n_cond` = signal conductor `k`.
    let mut node_bc = vec![-1_i32; n_nodes];
    for iy in 0..ny {
        for ix in 0..nx {
            let id = idx(ix, iy);
            if (geom.bottom_ground && iy == 0) || (geom.top_ground && iy == ny - 1) {
                node_bc[id] = 0;
            }
            if let Some(ci) = geom.conductor_at(xs[ix], ys[iy]) {
                node_bc[id] = (ci + 1) as i32;
            }
        }
    }

    // Build Tri3 elements (2 triangles per grid cell) and precompute element stiffness for unit ε.
    let n_cells = (nx - 1) * (ny - 1);
    let mut tris: Vec<([usize; 3], f64, f64)> = Vec::with_capacity(2 * n_cells);
    for iy in 0..(ny - 1) {
        let ym = 0.5 * (ys[iy] + ys[iy + 1]);
        let er = geom.eps_r_at_y(ym);
        let dy = (ys[iy + 1] - ys[iy]) * 1e-3;
        for ix in 0..(nx - 1) {
            let xm = 0.5 * (xs[ix] + xs[ix + 1]);
            // Skip elements strictly inside conductors (zero electric field inside PEC).
            if geom.conductor_at(xm, ym).is_some() {
                continue;
            }
            let dx = (xs[ix + 1] - xs[ix]) * 1e-3;
            let n00 = idx(ix, iy);
            let n10 = idx(ix + 1, iy);
            let n01 = idx(ix, iy + 1);
            let n11 = idx(ix + 1, iy + 1);
            let area = 0.5 * dx * dy;
            if (ix + iy) % 2 == 0 {
                tris.push(([n00, n10, n11], er, area));
                tris.push(([n00, n11, n01], er, area));
            } else {
                tris.push(([n00, n10, n01], er, area));
                tris.push(([n10, n11, n01], er, area));
            }
        }
    }

    let c_mat = solve_capacitance_matrix(n_nodes, n_cond, &xs, &ys, &node_bc, &tris, false)?;
    let c0_mat = solve_capacitance_matrix(n_nodes, n_cond, &xs, &ys, &node_bc, &tris, true)?;

    // External inductance matrix `L = μ_0 ε_0 C_0⁻¹`.
    let c0_inv = invert_small_matrix(&c0_mat, n_cond)?;
    let scale = MU0 * EPS0;
    let l_mat: Vec<f64> = c0_inv.iter().map(|&v| v * scale).collect();

    let z0_ohm = (l_mat[0] / c_mat[0].max(1e-18)).sqrt();
    let eps_eff = (c_mat[0] / c0_mat[0].max(1e-18)).max(1.0);

    let diff_modes = if n_cond == 2 {
        let c_even = c_mat[0] + c_mat[1];
        let c_odd = (c_mat[0] - c_mat[1]).max(1e-18);
        let l_even = l_mat[0] + l_mat[1];
        let l_odd = (l_mat[0] - l_mat[1]).max(1e-18);
        let z_even = (l_even / c_even.max(1e-18)).sqrt();
        let z_odd = (l_odd / c_odd).sqrt();
        Some((z_even, z_odd, 2.0 * z_odd, 0.5 * z_even))
    } else {
        None
    };

    Ok(XsecQuasiTem { n_cond, c_mat, c0_mat, l_mat, z0_ohm, eps_eff, diff_modes })
}

fn solve_capacitance_matrix(
    n_nodes: usize,
    n_cond: usize,
    xs: &[f64],
    ys: &[f64],
    node_bc: &[i32],
    tris: &[([usize; 3], f64, f64)],
    vacuum: bool,
) -> Result<Vec<f64>, String> {
    let nx = xs.len();
    // Map free nodes to compact unknowns `0..n_free`.
    let mut free_map = vec![usize::MAX; n_nodes];
    let mut n_free = 0usize;
    for (id, &bc) in node_bc.iter().enumerate() {
        if bc < 0 {
            free_map[id] = n_free;
            n_free += 1;
        }
    }
    if n_free == 0 {
        return Err("cross-section mesh has no free nodes".into());
    }

    let mut triplets: Vec<Triplet<usize, usize, f64>> = Vec::with_capacity(tris.len() * 9);
    let mut rhs = Mat::<f64>::zeros(n_free, n_cond);

    // Precompute element 3x3 stiffness matrices for energy calculation after solve.
    let mut elem_ke: Vec<([usize; 3], [[f64; 3]; 3])> = Vec::with_capacity(tris.len());

    for &(nodes, er, area) in tris {
        let eps = EPS0 * if vacuum { 1.0 } else { er };
        let mut px = [0.0; 3];
        let mut py = [0.0; 3];
        for k in 0..3 {
            let ix = nodes[k] % nx;
            let iy = nodes[k] / nx;
            px[k] = xs[ix] * 1e-3;
            py[k] = ys[iy] * 1e-3;
        }
        let b = [py[1] - py[2], py[2] - py[0], py[0] - py[1]];
        let c = [px[2] - px[1], px[0] - px[2], px[1] - px[0]];
        let inv4a = eps / (4.0 * area).max(1e-24);

        let mut ke = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                ke[i][j] = (b[i] * b[j] + c[i] * c[j]) * inv4a;
            }
        }
        elem_ke.push((nodes, ke));

        for i in 0..3 {
            let fi = free_map[nodes[i]];
            if fi == usize::MAX {
                continue;
            }
            for j in 0..3 {
                let fj = free_map[nodes[j]];
                let val = ke[i][j];
                if fj != usize::MAX {
                    triplets.push(Triplet::new(fi, fj, val));
                } else {
                    let bc = node_bc[nodes[j]];
                    if bc >= 1 {
                        let col = (bc - 1) as usize;
                        rhs[(fi, col)] -= val;
                    }
                }
            }
        }
    }

    let a_mat = SparseColMat::<usize, f64>::try_new_from_triplets(n_free, n_free, &triplets)
        .map_err(|e| format!("xsec sparse assembly failed: {e:?}"))?;
    let sym = SymbolicLu::try_new(a_mat.symbolic()).map_err(|e| format!("xsec symbolic LU failed: {e:?}"))?;
    let lu = Lu::try_new_with_symbolic(sym, a_mat.as_ref()).map_err(|e| format!("xsec numeric LU failed: {e:?}"))?;
    let sol = Solve::solve(&lu, &rhs);

    // Reconstruct full nodal potentials for each conductor excitation.
    let mut phi = vec![vec![0.0_f64; n_nodes]; n_cond];
    for col in 0..n_cond {
        for id in 0..n_nodes {
            let f_id = free_map[id];
            if f_id != usize::MAX {
                phi[col][id] = sol[(f_id, col)];
            } else if node_bc[id] == (col as i32 + 1) {
                phi[col][id] = 1.0;
            }
        }
    }

    // Assemble symmetric Maxwell capacitance matrix via `C_pq = phi_p^T K phi_q`.
    let mut c_mat = vec![0.0_f64; n_cond * n_cond];
    for &(nodes, ke) in &elem_ke {
        for p in 0..n_cond {
            let mut k_phi_p = [0.0; 3];
            for i in 0..3 {
                k_phi_p[i] = ke[i][0] * phi[p][nodes[0]] + ke[i][1] * phi[p][nodes[1]] + ke[i][2] * phi[p][nodes[2]];
            }
            for q in p..n_cond {
                let e_pq =
                    phi[q][nodes[0]] * k_phi_p[0] + phi[q][nodes[1]] * k_phi_p[1] + phi[q][nodes[2]] * k_phi_p[2];
                c_mat[p * n_cond + q] += e_pq;
            }
        }
    }
    for p in 0..n_cond {
        for q in (p + 1)..n_cond {
            c_mat[q * n_cond + p] = c_mat[p * n_cond + q];
        }
    }
    Ok(c_mat)
}

/// Exact 2D axisymmetric/Cartesian coaxial cable FEM + analytic benchmark helper.
///
/// Analytic coaxial formulas:
/// - `C = 2π ε_0 ε_r / ln(b / a)` [F/m]
/// - `L = (μ_0 / 2π) ln(b / a)` [H/m]
/// - `Z_0 = (60 / √ε_r) ln(b / a)` [Ω]
///
/// This function also solves the 2D polar-ring Tri3 FEM Laplace PDE (`r ∈ [a, b]`, `θ ∈ [0, 2π)`)
/// with `faer` sparse LU to validate the 2D FEM capacitance/inductance extraction directly.
pub fn solve_coax_2d_fem(
    r_inner_m: f64,
    r_outer_m: f64,
    eps_r: f64,
    n_radial: usize,
    n_theta: usize,
) -> Result<(f64, f64, f64), String> {
    let nr = n_radial.max(6);
    let nt = n_theta.max(24);
    let n_nodes = (nr + 1) * nt;
    let idx = |ir: usize, it: usize| ir * nt + (it % nt);

    // Log-spaced radial nodes match exact 1/r radial electric field variation.
    let rs: Vec<f64> = (0..=nr).map(|i| r_inner_m * (r_outer_m / r_inner_m).powf(i as f64 / nr as f64)).collect();
    let mut px = vec![0.0; n_nodes];
    let mut py = vec![0.0; n_nodes];
    for ir in 0..=nr {
        for it in 0..nt {
            let th = 2.0 * PI * (it as f64) / (nt as f64);
            let id = idx(ir, it);
            px[id] = rs[ir] * th.cos();
            py[id] = rs[ir] * th.sin();
        }
    }

    // Inner ring (`ir = 0`) at `1 V`, outer ring (`ir = nr`) at `0 V`.
    let mut free_map = vec![usize::MAX; n_nodes];
    let mut n_free = 0usize;
    for ir in 1..nr {
        for it in 0..nt {
            free_map[idx(ir, it)] = n_free;
            n_free += 1;
        }
    }

    let mut tris = Vec::with_capacity(2 * nr * nt);
    for ir in 0..nr {
        for it in 0..nt {
            let a = idx(ir, it);
            let b = idx(ir + 1, it);
            let c = idx(ir + 1, it + 1);
            let d = idx(ir, it + 1);
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }

    let solve_c = |er_val: f64| -> Result<f64, String> {
        let eps = EPS0 * er_val;
        let mut trips = Vec::with_capacity(tris.len() * 9);
        let mut rhs = Mat::<f64>::zeros(n_free, 1);
        let mut elem_ke = Vec::with_capacity(tris.len());
        for &n in &tris {
            let area = 0.5
                * ((px[n[1]] - px[n[0]]) * (py[n[2]] - py[n[0]]) - (px[n[2]] - px[n[0]]) * (py[n[1]] - py[n[0]])).abs();
            let b = [py[n[1]] - py[n[2]], py[n[2]] - py[n[0]], py[n[0]] - py[n[1]]];
            let c = [px[n[2]] - px[n[1]], px[n[0]] - px[n[2]], px[n[1]] - px[n[0]]];
            let inv4a = eps / (4.0 * area).max(1e-30);
            let mut ke = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    ke[i][j] = (b[i] * b[j] + c[i] * c[j]) * inv4a;
                }
            }
            elem_ke.push((n, ke));
            for i in 0..3 {
                let fi = free_map[n[i]];
                if fi == usize::MAX {
                    continue;
                }
                for j in 0..3 {
                    let fj = free_map[n[j]];
                    if fj != usize::MAX {
                        trips.push(Triplet::new(fi, fj, ke[i][j]));
                    } else if n[j] < nt {
                        rhs[(fi, 0)] -= ke[i][j];
                    }
                }
            }
        }
        let a_mat = SparseColMat::<usize, f64>::try_new_from_triplets(n_free, n_free, &trips)
            .map_err(|e| format!("coax sparse assembly failed: {e:?}"))?;
        let sym = SymbolicLu::try_new(a_mat.symbolic()).map_err(|e| format!("coax symbolic LU failed: {e:?}"))?;
        let lu =
            Lu::try_new_with_symbolic(sym, a_mat.as_ref()).map_err(|e| format!("coax numeric LU failed: {e:?}"))?;
        let sol = Solve::solve(&lu, &rhs);
        let mut phi = vec![0.0_f64; n_nodes];
        for it in 0..nt {
            phi[idx(0, it)] = 1.0;
        }
        for id in 0..n_nodes {
            if free_map[id] != usize::MAX {
                phi[id] = sol[(free_map[id], 0)];
            }
        }
        let mut cap = 0.0;
        for &(n, ke) in &elem_ke {
            for i in 0..3 {
                for j in 0..3 {
                    cap += phi[n[i]] * ke[i][j] * phi[n[j]];
                }
            }
        }
        Ok(cap)
    };

    let c_val = solve_c(eps_r)?;
    let c0_val = solve_c(1.0)?;
    let l_val = MU0 * EPS0 / c0_val;
    let z0 = (l_val / c_val).sqrt();
    Ok((c_val, l_val, z0))
}

/// Computes wideband frequency-dependent RLGC matrices from a static quasi-TEM cross-section solve
/// using DC + skin-effect + surface-roughness `R(f)` and causal Djordjevic–Sarkar `C(f), G(f)`.
pub fn compute_rlgc_spectrum(geom: &XsecGeometry, qtem: &XsecQuasiTem, freqs_hz: &[f64]) -> RlgcSpectrum {
    let n = qtem.n_cond;
    let (er_ref, td_ref, f_ref) =
        geom.dielectrics.first().map(|d| (d.eps_r, d.tan_d, d.f_ref_hz.max(1.0))).unwrap_or((4.2, 0.02, 1.0e9));

    let mut r_list = Vec::with_capacity(freqs_hz.len());
    let mut l_list = Vec::with_capacity(freqs_hz.len());
    let mut g_list = Vec::with_capacity(freqs_hz.len());
    let mut c_list = Vec::with_capacity(freqs_hz.len());
    let mut z0_mag = Vec::with_capacity(freqs_hz.len());
    let mut alpha_db = Vec::with_capacity(freqs_hz.len());

    for &f in freqs_hz {
        let f_pos = f.max(1.0);
        let omega = 2.0 * PI * f_pos;

        // Djordjevic–Sarkar wideband causal dielectric scaling.
        let (er_f, td_f) = djordjevic_sarkar(er_ref, td_ref, f_ref, f_pos);
        // Scale excess permittivity `(ε_eff - 1)` proportionally with `(er_f - 1)/(er_ref - 1)`.
        let excess_ratio = if er_ref > 1.001 { ((er_f - 1.0) / (er_ref - 1.0)).clamp(0.5, 1.5) } else { 1.0 };

        let mut c_f = vec![0.0; n * n];
        let mut g_f = vec![0.0; n * n];
        for i in 0..(n * n) {
            let c_air = qtem.c0_mat[i];
            let c_die = qtem.c_mat[i] - c_air;
            c_f[i] = c_air + c_die * excess_ratio;
            // Dielectric loss applies strictly to the dielectric portion of electric energy.
            g_f[i] = omega * (c_die * excess_ratio) * td_f;
        }

        let mut r_f = vec![0.0; n * n];
        let mut l_f = qtem.l_mat.clone();
        for (k, cond) in geom.conductors.iter().enumerate() {
            let w_m = cond.width_mm.max(1e-3) * 1e-3;
            let t_m = cond.thickness_mm.max(1e-4) * 1e-3;
            let sigma = cond.conductivity_s_m.max(1.0e5);
            let rho = 1.0 / sigma;
            let r_dc = rho / (w_m * t_m);
            let delta = (rho / (PI * f_pos * MU0)).sqrt();
            let rs = (PI * f_pos * MU0 * rho).sqrt();
            let k_rough = roughness_factor(cond.roughness, delta);
            // High-frequency trace + return-plane resistance (perimeter `2*(w+t)` with crowding factor 1.25).
            let r_ac = 1.25 * rs * k_rough / (2.0 * (w_m + t_m));
            let r_tot = (r_dc * r_dc + r_ac * r_ac).sqrt();
            r_f[k * n + k] = r_tot;
            // Internal skin inductance `L_int ≈ R_ac / ω` (causal surface impedance `Z_s = (1+j) R_s`).
            l_f[k * n + k] += r_ac / omega;
        }

        let r0 = r_f[0];
        let l0 = l_f[0];
        let g0 = g_f[0];
        let c0 = c_f[0];
        let z_c = num_complex::Complex64::new(r0, omega * l0);
        let y_c = num_complex::Complex64::new(g0, omega * c0);
        let z0_c = (z_c / y_c).sqrt();
        let gamma_c = (z_c * y_c).sqrt();
        z0_mag.push(z0_c.norm());
        alpha_db.push(8.685_889_638 * gamma_c.re.max(0.0));

        r_list.push(r_f);
        l_list.push(l_f);
        g_list.push(g_f);
        c_list.push(c_f);
    }

    RlgcSpectrum {
        freqs_hz: freqs_hz.to_vec(),
        r_ohm_per_m: r_list,
        l_h_per_m: l_list,
        g_s_per_m: g_list,
        c_f_per_m: c_list,
        z0_mag_ohm: z0_mag,
        alpha_db_per_m: alpha_db,
    }
}

/// Causal Djordjevic–Sarkar (2001) wideband complex permittivity `(ε_r'(f), tan δ(f))`
/// using poles spanning `f1 = 10 kHz` to `f2 = 100 GHz`.
pub fn djordjevic_sarkar(eps_r_ref: f64, tan_d_ref: f64, f_ref_hz: f64, freq_hz: f64) -> (f64, f64) {
    let f1 = 1.0e4_f64;
    let f2 = 1.0e11_f64;
    let m2_m1 = (f2 / f1).ln();
    let delta_e = (eps_r_ref * tan_d_ref * m2_m1) / (0.5 * PI);
    let log_ratio = |f: f64| -> f64 { 0.5 * ((f2 * f2 + f * f) / (f1 * f1 + f * f)).ln() };
    let eps_inf = eps_r_ref - (delta_e / m2_m1) * log_ratio(f_ref_hz);
    let er_prime = (eps_inf + (delta_e / m2_m1) * log_ratio(freq_hz)).max(1.0);
    let er_double = (delta_e / m2_m1) * ((freq_hz / f1).atan() - (freq_hz / f2).atan());
    let td = (er_double / er_prime).max(0.0);
    (er_prime, td)
}

/// Surface roughness resistance multiplier `K_R >= 1.0` at skin depth `delta_m` [m].
pub fn roughness_factor(model: RoughnessModel, delta_m: f64) -> f64 {
    let d = delta_m.max(1e-10);
    match model {
        RoughnessModel::Smooth => 1.0,
        RoughnessModel::Hammerstad { rq_um } => {
            let rq = rq_um.max(0.0) * 1e-6;
            1.0 + (2.0 / PI) * (1.4 * (rq / d).powi(2)).atan()
        }
        RoughnessModel::Huray { a_um, sr } => {
            let a = a_um.max(0.05) * 1e-6;
            let ratio = d / a;
            1.0 + 1.5 * sr.max(0.0) / (1.0 + ratio + 0.5 * ratio * ratio)
        }
    }
}

/// Waveguide/quasi-TEM upper frequency validity bound (first transverse resonance / surface-wave
/// mode `f_max = c / (4 h sqrt(ε_r - 1))`) [Hz].
pub fn quasi_tem_validity_limit_hz(h_mm: f64, eps_r: f64) -> f64 {
    let h_m = h_mm.max(0.02) * 1e-3;
    C0 / (4.0 * h_m * (eps_r - 1.0).max(0.1).sqrt())
}

fn build_graded_axis_x(geom: &XsecGeometry, refine: usize) -> Vec<f64> {
    let half_w = 0.5 * geom.box_width_mm;
    let mut key_pts = vec![-half_w, half_w];
    for c in &geom.conductors {
        key_pts.push(c.x_center_mm - 0.5 * c.width_mm);
        key_pts.push(c.x_center_mm + 0.5 * c.width_mm);
    }
    key_pts.sort_by(|a, b| a.total_cmp(b));
    key_pts.dedup_by(|a, b| (*a - *b).abs() < 1e-6);

    let min_w = geom.conductors.iter().map(|c| c.width_mm).fold(f64::INFINITY, f64::min).max(0.05);
    let min_t = geom.conductors.iter().map(|c| c.thickness_mm).fold(f64::INFINITY, f64::min).max(0.015);
    let h_fine = (min_w / (2.0 * refine as f64)).min(min_t / (0.5 * refine as f64).max(1.0)).max(0.004);
    subdivide_graded(&key_pts, h_fine, 1.22)
}

fn build_graded_axis_y(geom: &XsecGeometry, refine: usize) -> Vec<f64> {
    let mut key_pts = vec![0.0, geom.box_height_mm];
    for d in &geom.dielectrics {
        key_pts.push(d.y_min_mm);
        key_pts.push(d.y_max_mm);
    }
    for c in &geom.conductors {
        key_pts.push(c.y_bottom_mm);
        key_pts.push(c.y_bottom_mm + c.thickness_mm);
    }
    key_pts.sort_by(|a, b| a.total_cmp(b));
    key_pts.dedup_by(|a, b| (*a - *b).abs() < 1e-6);

    let min_t = geom.conductors.iter().map(|c| c.thickness_mm).fold(f64::INFINITY, f64::min).max(0.015);
    let h_fine = (min_t / (refine as f64)).max(0.004);
    subdivide_graded(&key_pts, h_fine, 1.22)
}

fn subdivide_graded(keys: &[f64], h_fine: f64, ratio: f64) -> Vec<f64> {
    let mut out = vec![keys[0]];
    for w in keys.windows(2) {
        let a = w[0];
        let b = w[1];
        let len = b - a;
        if len <= 1e-7 {
            continue;
        }
        if len <= 2.5 * h_fine {
            let n = ((len / h_fine).ceil() as usize).clamp(1, 6);
            for k in 1..=n {
                out.push(a + len * (k as f64 / n as f64));
            }
        } else {
            // Symmetric geometric grading from both ends toward the midpoint.
            let mut left = vec![a];
            let mut right = vec![b];
            let mut step = h_fine;
            let mut xl = a;
            let mut xr = b;
            while xr - xl > 2.2 * step {
                xl += step;
                xr -= step;
                left.push(xl);
                right.push(xr);
                step = (step * ratio).min(0.25 * len);
            }
            if xr - xl > 1.2 * step {
                left.push(0.5 * (xl + xr));
            }
            right.reverse();
            out.extend_from_slice(&left[1..]);
            out.extend_from_slice(&right);
        }
    }
    out
}

fn invert_small_matrix(m: &[f64], n: usize) -> Result<Vec<f64>, String> {
    if n == 1 {
        if m[0].abs() < 1e-24 {
            return Err("singular 1x1 capacitance matrix".into());
        }
        return Ok(vec![1.0 / m[0]]);
    }
    let a = Mat::<f64>::from_fn(n, n, |i, j| m[i * n + j]);
    let eye = Mat::<f64>::from_fn(n, n, |i, j| if i == j { 1.0 } else { 0.0 });
    let lu = a.partial_piv_lu();
    let inv = Solve::solve(&lu, &eye);
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = inv[(i, j)];
        }
    }
    Ok(out)
}

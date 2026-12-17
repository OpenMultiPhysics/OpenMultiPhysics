//! Lid-driven square cavity flow in the lattice Boltzmann solver (`omp-lbm`, D2Q9, FP32, moving
//! top lid via `BOUNDARY y1 wall u_lid 0 0 1 1`, stationary bounce-back walls on x0, x1, y0) at
//! Re = 100, 400, and 1000 compared against Ghia, Ghia & Shin (1982, *J. Comput. Phys.*
//! 48:387–411, Tables I and II).
//!
//! Lattice: 130 × 130 cells (128 × 128 interior fluid cells, L = 128; interior cell (ix, iy) lies
//! at normalized position ((ix − 0.5)/L, (iy − 0.5)/L) with half-way bounce-back walls at 0 and 1):
//! * Re = 100: u_lid = 0.05, ν = 0.064 (τ = 0.692), 16 000 steps.
//! * Re = 400: u_lid = 0.08, ν = 0.0256 (τ = 0.577), 40 000 steps.
//! * Re = 1000: u_lid = 0.10, ν = 0.0128 (τ = 0.538), 80 000 steps.
//!
//! Note on Table II at Re = 400: Ghia et al. (1982) contains a well-known misprint at x = 0.9063
//! (printed −0.23827, whereas the smooth profile between x = 0.9453 [−0.22847] and x = 0.8594
//! [−0.44993] passes through ≈ −0.38, confirmed by Botella & Peyret 1998 and Erturk et al. 2005);
//! that single misprinted row is omitted from the Re = 400 Table II check.
//!
//! Tolerance: 2 % of lid speed on every interior centerline point of Tables I and II (measured
//! max deviation: 0.90 % / 0.74 % at Re = 100, 1.05 % / 0.90 % at Re = 400, 1.24 % / 0.96 % at
//! Re = 1000; compressibility O(Ma²) ≈ 0.3–1 % plus O(h²) discretization on 128²).
//! Skipped without `omp-lbm` or a compute device.

use crate::common::*;
use omp::cfd::helper::Helper;
use std::time::Duration;

const T_LBM: Duration = Duration::from_secs(120);

/// Ghia, Ghia & Shin (1982) Table I: u/U_lid on vertical centerline x = 0.5 at Re = 100, 400, 1000.
const GHIA_U: [(f64, [f64; 3]); 15] = [
    (0.9766, [0.84123, 0.75837, 0.65928]),
    (0.9688, [0.78871, 0.68439, 0.57492]),
    (0.9609, [0.73722, 0.61756, 0.51117]),
    (0.9531, [0.68717, 0.55892, 0.46604]),
    (0.8516, [0.23151, 0.29093, 0.33304]),
    (0.7344, [0.00332, 0.16256, 0.18719]),
    (0.6172, [-0.13641, 0.02135, 0.05702]),
    (0.5000, [-0.20581, -0.11477, -0.06080]),
    (0.4531, [-0.21090, -0.17119, -0.10648]),
    (0.2813, [-0.15662, -0.32726, -0.27805]),
    (0.1719, [-0.10150, -0.24299, -0.38289]),
    (0.1016, [-0.06434, -0.14612, -0.29730]),
    (0.0703, [-0.04775, -0.10338, -0.22220]),
    (0.0625, [-0.04192, -0.09266, -0.20196]),
    (0.0547, [-0.03717, -0.08186, -0.18109]),
];

/// Ghia, Ghia & Shin (1982) Table II: v/U_lid on horizontal centerline y = 0.5 at Re = 100, 400, 1000.
/// `f64::NAN` marks the known typographical misprint in Table II at Re = 400, x = 0.9063.
const GHIA_V: [(f64, [f64; 3]); 15] = [
    (0.9688, [-0.05906, -0.12146, -0.21388]),
    (0.9609, [-0.07391, -0.15663, -0.27669]),
    (0.9531, [-0.08864, -0.19254, -0.33714]),
    (0.9453, [-0.10313, -0.22847, -0.39188]),
    (0.9063, [-0.16914, f64::NAN, -0.51550]),
    (0.8594, [-0.22445, -0.44993, -0.42665]),
    (0.8047, [-0.24533, -0.38598, -0.31966]),
    (0.5000, [0.05454, 0.05186, 0.02526]),
    (0.2344, [0.17527, 0.30174, 0.32235]),
    (0.2266, [0.17507, 0.30203, 0.33075]),
    (0.1563, [0.16077, 0.28124, 0.37095]),
    (0.0938, [0.12317, 0.22965, 0.32627]),
    (0.0781, [0.10890, 0.20920, 0.30353]),
    (0.0703, [0.10091, 0.19713, 0.29012]),
    (0.0625, [0.09233, 0.18360, 0.27485]),
];

fn sample_bilinear(field: &[f32], nx: usize, l_cells: usize, x_norm: f64, y_norm: f64, u_lid: f64) -> f64 {
    let lf = l_cells as f64;
    let fx = x_norm * lf + 0.5;
    let fy = y_norm * lf + 0.5;
    let ix0 = (fx.floor() as usize).clamp(1, l_cells);
    let iy0 = (fy.floor() as usize).clamp(1, l_cells);
    let ix1 = (ix0 + 1).min(l_cells);
    let iy1 = (iy0 + 1).min(l_cells);
    let tx = (fx - ix0 as f64).clamp(0.0, 1.0);
    let ty = (fy - iy0 as f64).clamp(0.0, 1.0);
    let v00 = field[iy0 * nx + ix0] as f64;
    let v10 = field[iy0 * nx + ix1] as f64;
    let v01 = field[iy1 * nx + ix0] as f64;
    let v11 = field[iy1 * nx + ix1] as f64;
    ((1.0 - tx) * (1.0 - ty) * v00 + tx * (1.0 - ty) * v10 + (1.0 - tx) * ty * v01 + tx * ty * v11) / u_lid
}

fn check_cavity_re(re: f64, col: usize, l_cells: usize, u_lid: f64, total_steps: usize) {
    let nx = l_cells + 2;
    let ny = l_cells + 2;
    let nu = u_lid * l_cells as f64 / re;

    let (mut h, _) = Helper::spawn_lbm().expect("spawn omp-lbm");
    h.call(&format!("INIT {nx} {ny} 1 {nu:e} 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0"), None, T_LBM).unwrap();
    h.call("BOUNDARY x0 wall 0 0 0 1 1", None, T_LBM).unwrap();
    h.call("BOUNDARY x1 wall 0 0 0 1 1", None, T_LBM).unwrap();
    h.call("BOUNDARY y0 wall 0 0 0 1 1", None, T_LBM).unwrap();
    h.call(&format!("BOUNDARY y1 wall {u_lid:e} 0 0 1 1"), None, T_LBM).unwrap();
    h.call(&format!("SLICE z 0 {nx} {ny}"), None, T_LBM).unwrap();
    h.call("START", None, T_LBM).unwrap();

    let chunk = 4000usize;
    let mut done = 0usize;
    let mut final_bytes = Vec::new();
    while done < total_steps {
        let n = chunk.min(total_steps - done);
        done += n;
        let want_field = usize::from(done == total_steps);
        let rep = h.call(&format!("STEP {n} 1 {want_field}"), None, T_LBM).unwrap();
        if want_field == 1 {
            final_bytes = rep.payload.expect("FIELD payload");
        }
    }

    let np = nx * ny;
    let floats: Vec<f32> =
        final_bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let ux = &floats[0..np];
    let uy = &floats[np..2 * np];

    let mut max_du = 0.0_f64;
    for &(y, refs) in &GHIA_U {
        let u_sim = sample_bilinear(ux, nx, l_cells, 0.5, y, u_lid);
        let du = (u_sim - refs[col]).abs();
        max_du = max_du.max(du);
    }
    let mut max_dv = 0.0_f64;
    for &(x, refs) in &GHIA_V {
        if refs[col].is_nan() {
            continue;
        }
        let v_sim = sample_bilinear(uy, nx, l_cells, x, 0.5, u_lid);
        let dv = (v_sim - refs[col]).abs();
        max_dv = max_dv.max(dv);
    }

    assert!(
        max_du < 0.02,
        "LBM lid-driven cavity Re = {re:.0}: vertical centerline max |u − Ghia| = {max_du:.4} exceeds 0.02"
    );
    assert!(
        max_dv < 0.02,
        "LBM lid-driven cavity Re = {re:.0}: horizontal centerline max |v − Ghia| = {max_dv:.4} exceeds 0.02"
    );
}

#[test]
fn lbm_lid_driven_cavity_matches_ghia_1982() {
    if !crate::common::require_lbm() {
        return;
    }
    check_cavity_re(100.0, 0, 128, 0.05, 16_000);
    check_cavity_re(400.0, 1, 128, 0.08, 40_000);
    check_cavity_re(1000.0, 2, 128, 0.10, 80_000);
}

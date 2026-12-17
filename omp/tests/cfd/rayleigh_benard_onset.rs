//! Rayleigh–Bénard thermal convection instability onset between two horizontal rigid (no-slip,
//! isothermal) plates in the lattice Boltzmann solver (`omp-lbm`, 2D D2Q9 + D2Q5 thermal lattice
//! with Boussinesq buoyancy, periodic horizontal boundaries).
//!
//! Analytic reference (Pellew & Southwell 1940, *Proc. R. Soc. Lond. A* 176:312–343;
//! Chandrasekhar 1961, *Hydrodynamic and Hydromagnetic Stability*, Ch. II, Table III):
//! * Between rigid no-slip isothermal walls separated by height H, the linear stability threshold
//!   is Ra_c = 1707.762 at critical wavenumber a_c = k_c H = 3.117 (wavelength λ_c = 2.016 H).
//! * In a horizontally periodic box of width L_x = 2 H (fundamental wavenumber a = π = 3.1416),
//!   the exact marginal Rayleigh number is Ra_c(π) = 1707.94 (within 0.01 % of 1707.76).
//!
//! Setup: `ny = 102` (H = 100 interior fluid cells between bottom/top bounce-back walls, `nx = 200`
//! periodic), Pr = 0.71, ν = 0.10 (τ = 0.80), α = ν/Pr (passed as `2 α` to `omp-lbm` D2Q5 where
//! τ_T = 2 α_arg + 0.5 and c_{s,T}² = 1/4 gives diffusivity α_arg/2 = α). After the linear
//! conduction profile settles, a small horizontal cosine vertical body-force impulse (`VFORCE`)
//! seeds the fundamental roll mode cos(2π x / L_x) and its exponential growth rate
//! σ(Ra) = d/dt ln |û_y(k_x, t)| is measured at Ra_sub = 1656 (−3 %) and Ra_sup = 1759 (+3 %).
//!
//! Criterion: σ(Ra_sub) < 0 (subcritical decays), σ(Ra_sup) > 0 (supercritical grows), and the
//! linearly interpolated neutral threshold Ra_c matches 1707.76 within 3 % (measured 1689.1,
//! −1.09 %; the remaining ~1 % is the 1-cell offset between the bounce-back velocity wall and
//! the fixed-temperature cell layer `ny − 3` vs `ny − 2`).
//! Skipped without `omp-lbm` or a compute device.

use crate::common::*;
use omp::cfd::helper::Helper;
use std::f64::consts::PI;
use std::time::Duration;

const T_LBM: Duration = Duration::from_secs(120);
const RA_CRIT_EXACT: f64 = 1707.76;

/// Measures the exponential growth rate σ [1/LBM-step] of the fundamental convection roll mode
/// cos(2π x / L_x) at mid-height for Rayleigh number `ra`.
fn measure_growth_rate(ra: f64) -> f64 {
    let ny = 102usize;
    let h_cells = ny - 2; // 100 interior fluid cells
    let nx = 2 * h_cells;
    let pr = 0.71_f64;
    let nu = 0.10_f64;
    let alpha = nu / pr;
    let alpha_arg = 2.0 * alpha; // D2Q5 c_s^2 = 1/4, tau_T = 2 * alpha_arg + 0.5 => diffusivity = alpha
    let g_lat = 1.0e-4_f64;
    let beta = ra * nu * alpha / (g_lat * (h_cells as f64).powi(3));

    let (mut h, _) = Helper::spawn_lbm().expect("spawn omp-lbm");
    h.call(
        &format!(
            "INIT {nx} {ny} 1 {nu:e} 0 {:e} 0 {alpha_arg:e} {beta:e} -1 lattice=D2Q9 fp=FP32 thermal=1",
            -g_lat
        ),
        None,
        T_LBM,
    )
    .unwrap();
    h.call("BOUNDARY y0 twall 0 0 0 1 1.5", None, T_LBM).unwrap();
    h.call("BOUNDARY y1 twall 0 0 0 1 0.5", None, T_LBM).unwrap();
    h.call(&format!("SLICE z 0 {nx} {ny}"), None, T_LBM).unwrap();
    h.call("START", None, T_LBM).unwrap();

    // Establish quiescent linear conduction profile (~0.85 H²/α, > 8 fundamental diffusion times)
    h.call("STEP 60000 1 0", None, T_LBM).unwrap();

    // Seed small fundamental cosine roll perturbation via VFORCE at mid-height
    let iy_mid = ny / 2;
    let mut vf = Vec::with_capacity(nx * 6);
    for ix in 0..nx {
        let fy_kick = 2.0e-4_f64 * (2.0 * PI * ix as f64 / nx as f64).cos();
        vf.extend_from_slice(&[ix as f32, iy_mid as f32, 0.0, 0.0, fy_kick as f32, 0.0]);
    }
    h.call(&format!("VFORCE 1 {nx}"), Some(&vf), T_LBM).unwrap();
    h.call("STEP 40 1 0", None, T_LBM).unwrap();
    h.call("VFORCE 1 0", None, T_LBM).unwrap();

    let chunk = 4500usize;
    let mut t_vals = Vec::with_capacity(8);
    let mut amps = Vec::with_capacity(8);
    let np = nx * ny;
    for k in 1..=8 {
        let rep = h.call(&format!("STEP {chunk} 1 1"), None, T_LBM).unwrap();
        let bytes = rep.payload.expect("FIELD payload");
        let floats: Vec<f32> =
            bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let uy = &floats[np..2 * np];
        let mode_amp: f64 = (0..nx)
            .map(|ix| uy[iy_mid * nx + ix] as f64 * (2.0 * PI * ix as f64 / nx as f64).cos())
            .sum::<f64>()
            * (2.0 / nx as f64);
        t_vals.push((k * chunk) as f64);
        amps.push(mode_amp.abs());
    }

    // Measure exponential rate over the latter half once higher vertical modes have decayed
    let (a0, a1) = (amps[3].max(1e-30), amps[7].max(1e-30));
    (a1 / a0).ln() / (t_vals[7] - t_vals[3])
}

#[test]
fn rayleigh_benard_critical_onset() {
    if !crate::common::require_lbm() {
        return;
    }
    let ra_sub = RA_CRIT_EXACT * 0.97; // 1656.5 (-3%)
    let ra_sup = RA_CRIT_EXACT * 1.03; // 1759.0 (+3%)
    let sigma_sub = measure_growth_rate(ra_sub);
    let sigma_sup = measure_growth_rate(ra_sup);

    assert!(
        sigma_sub < 0.0,
        "subcritical Ra = {ra_sub:.1} must decay (σ < 0), got σ = {sigma_sub:+.4e}"
    );
    assert!(
        sigma_sup > 0.0,
        "supercritical Ra = {ra_sup:.1} must grow (σ > 0), got σ = {sigma_sup:+.4e}"
    );

    let ra_c = ra_sub + (ra_sup - ra_sub) * (-sigma_sub) / (sigma_sup - sigma_sub);
    assert_rel_close(ra_c, RA_CRIT_EXACT, 0.03, "Rayleigh–Bénard critical Ra_c (rigid isothermal plates)");
}

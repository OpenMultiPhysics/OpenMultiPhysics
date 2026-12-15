//! Hydrostatic pressure in an SPH water tank: `p(y) = rho * g * (H - y)`.
//!
//! Source: textbook hydrostatics (a liquid at rest has `dp/dy = -rho g`). Example `sph_hydrostatic_tank`:
//! `rho = 998.2 kg/m^3`, `g = 9.81 m/s^2`, `H = 0.100 m`, probes at `y = 0.01, 0.03, 0.05, 0.07 m`,
//! so `p = 881, 685, 490, 294 Pa` and `dp/dy = -9792 Pa/m`. The liquid mass is `rho * V = 0.4991 kg`.
//!
//! Tolerances: with instantaneous local kernel-gradient quadrature calibration (`gamma_i / c_i^2`),
//! consistent boundary reference density `rho_ref`, and centered `f64` density-excess upload on GPU
//! (preventing `f32` cancellation at small `dt`), the hydrostatic gradient `dp/dy` at `cfl = 0.2`
//! matches `-rho g` within 2.0 % (GPU ~0.1 %, CPU ~1.6 %) and deep/mid-probe pressures (`y <= 0.05 m`)
//! match `rho g (H - y)` within 1.5 to 2.0 % (3.0 % at `y = 0.07 m`, where `dx / 2 = 1.25 mm` is
//! 4.2 % of the 0.03 m depth). At `cfl = 0.05` (4x smaller `dt`, 16x smaller `g dt^2 / dx` relative
//! to `dfsph_tol = 1e-4`), a 5 % band guards against the -16 % `f32` cancellation regression on GPU
//! while accommodating small-`dt` tolerance variance on both CPU and GPU.

use crate::common::*;

/// Mean of `y` over the samples with `t >= t0`.
fn mean_after(t: &[f64], y: &[f64], t0: f64) -> f64 {
    let v: Vec<f64> = t.iter().zip(y).filter(|(t, _)| **t >= t0).map(|(_, y)| *y).collect();
    v.iter().sum::<f64>() / v.len() as f64
}

fn check_hydrostatic_profile(r: &CaseResult, label: &str, probe_tols: [f64; 3], grad_tol: f64) {
    const RHO: f64 = 998.2;
    const G: f64 = 9.81;
    const H: f64 = 0.10;
    const YS: [f64; 4] = [0.01, 0.03, 0.05, 0.07];

    let mass = last(r, "Tank", "liquid mass");
    assert_rel_close(mass, RHO * 0.10 * 0.10 * 0.05, 1e-3, &format!("{label} liquid mass"));

    let mut means = Vec::new();
    for (k, y) in YS.iter().enumerate() {
        let name = format!("Probe {}", k + 1);
        let phi = last(r, &name, "fill fraction φ");
        assert!(phi > 0.9, "{label} {name}: probe not inside the liquid, phi = {phi}");
        let pm = mean_after(&r.time, &channel(r, &name, "pressure"), 0.3);
        let expected = RHO * G * (H - y);
        let tol = if *y <= 0.015 {
            probe_tols[0]
        } else if *y <= 0.055 {
            probe_tols[1]
        } else {
            probe_tols[2]
        };
        assert!(
            rel(pm, expected) < tol,
            "{label} {name} (y = {y} m): mean pressure {pm:.1} Pa vs rho g (H - y) = {expected:.1} Pa (tol {:.1}%)",
            tol * 100.0
        );
        means.push(pm);
    }

    // Gradient from the least-squares line through the four probe means: dp/dy = -rho g.
    let ybar = YS.iter().sum::<f64>() / 4.0;
    let pbar = means.iter().sum::<f64>() / 4.0;
    let slope = YS.iter().zip(&means).map(|(y, p)| (y - ybar) * (p - pbar)).sum::<f64>()
        / YS.iter().map(|y| (y - ybar) * (y - ybar)).sum::<f64>();
    assert!(
        rel(-slope, RHO * G) < grad_tol,
        "{label}: pressure gradient {slope:.0} Pa/m vs -rho g = {:.0} Pa/m (tol {:.1}%)",
        -RHO * G,
        grad_tol * 100.0
    );
}

#[test]
fn sph_hydrostatic_pressure_profile() {
    let p = demo_id("sph_hydrostatic_tank");
    let r = run(&p, 0);
    check_hydrostatic_profile(&r, "cfl=0.2", [0.015, 0.02, 0.03], 0.02);
}

#[test]
fn sph_hydrostatic_pressure_small_cfl() {
    // Regression test for small-dt DFSPH hydrostatic accuracy (catches f32 density-excess
    // cancellation in the GPU solver when `dt * Drho/Dt << rho_tgt` at `cfl = 0.05`).
    let mut p = demo_id("sph_hydrostatic_tank");
    set_attr(&mut p, "sph_domain", "cfl", n(0.05));
    let r = run(&p, 0);
    check_hydrostatic_profile(&r, "cfl=0.05", [0.05, 0.05, 0.05], 0.05);
}

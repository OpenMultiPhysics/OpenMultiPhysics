//! Taylor-Green vortex decay: grid convergence of the lattice-Boltzmann viscous decay rate.
//!
//! Reference: the 2D Taylor-Green vortex u = U0 (cos kx sin ky, -sin kx cos ky), k = 2 pi / N, is an exact solution
//! of the incompressible Navier-Stokes equations on the periodic box: the convective term is a pure gradient (absorbed
//! by the pressure) and the field is an eigenfunction of the Laplacian with eigenvalue -2 k^2, so the amplitude decays
//! as exp(-2 nu k^2 t) (Taylor and Green, 1937; Krueger et al., The Lattice Boltzmann Method, 2017, ch. 5).
//!
//! The protocol has no command for a non-uniform initial velocity. The vortex is therefore built with the same
//! property: a volume force f = 2 nu k^2 u_TG (one `VFORCE` set, a point force in every cell) accelerates the fluid
//! from rest. The forced response of the eigenmode is the eigenmode (U0 (1 - exp(-2 nu k^2 t)) u_TG/U0, the nonlinear
//! term stays a gradient), so no other mode is excited except the weak density-driven harmonics of order Ma^2. After
//! 1.5 decay times the force is removed with `VFORCE id 0`, a quarter of a decay time later (the non-equilibrium
//! populations of the force switch-off have relaxed, tau = 1.4) the velocity at two probe cells is read, and one
//! decay time after that again. The measured rate is ln(u1 / u2) / (t2 - t1) and is compared with 2 nu k^2.
//!
//! Grids N = 32, 64, 128 (periodic, D2Q9, BGK, FP32) in diffusive scaling: nu = 0.3 (tau = 1.4) fixed, so the decay
//! time grows as N^2, and the velocity U0 = 0.02 * 32 / N shrinks with N so that the compressibility error (Ma^2)
//! scales like the lattice error (k dx)^2 instead of leaving a floor. The probe cells (0, N/4) and (N/4, 0) hold the
//! maxima of u_x and u_y of the vortex.
//!
//! Tolerances: the scheme is second order, error = C (k dx)^2 with C of order one, so the relative rate error is
//! below (2 pi / N)^2 on every grid, and the observed order between consecutive grids must lie in 2 +/- 0.3.
//! At nu = 0.1 the N = 128 error (about 1e-5) is in the FP32 round-off range of the long run and the order is not
//! measurable; at tau = 1.4 the errors (1e-2 .. 6e-4) stay far above that floor.
//!
//! Skipped visibly (`OMP-SKIP` line) when no compute device is present; `OMP_REQUIRE_LBM=1` turns the skip into a
//! failure. Run: about 3 s in release mode.

mod common;

use common::*;
use std::f64::consts::PI;

const NU: f64 = 0.3;

/// Relative error of the measured decay rate on an `n x n` periodic grid (mean over the two probes).
fn decay_rate_error(n: usize) -> f64 {
    let k = 2.0 * PI / n as f64;
    let u0 = 0.02 * 32.0 / n as f64;
    let rate = 2.0 * NU * k * k;

    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT {n} {n} 1 {NU} 0 0 0 0 0 0"));
    for face in ["x0", "x1", "y0", "y1"] {
        cli.send(&format!("BOUNDARY {face} periodic 0 0 0 1 1"));
    }
    // force f = 2 nu k^2 u_TG(x, y) in every cell; the cell (i, j) has its center at (i + 0.5, j + 0.5) and the
    // vortex phase is counted from the cell index, so the probe cells below sit exactly on the maxima
    let mut forces = Vec::with_capacity(6 * n * n);
    for j in 0..n {
        for i in 0..n {
            let (x, y) = (i as f64, j as f64);
            let ux = u0 * (k * x).cos() * (k * y).sin();
            let uy = -u0 * (k * x).sin() * (k * y).cos();
            forces.extend_from_slice(&[
                i as f32 + 0.5,
                j as f32 + 0.5,
                0.5,
                (rate * ux) as f32,
                (rate * uy) as f32,
                0.0,
            ]);
        }
    }
    cli.send_payload(&format!("VFORCE 0 {}", n * n), &forces);
    let q = n as f32 / 4.0;
    cli.send_payload("PROBES 2", &[0.5, q + 0.5, 0.5, q + 0.5, 0.5, 0.5]);
    cli.send("START");

    let td = 1.0 / rate;
    cli.send(&format!("STEP {} 1 0", (1.5 * td).round() as u64));
    cli.send("VFORCE 0 0");
    let n1 = (0.25 * td).round() as u64;
    let n2 = (1.0 * td).round() as u64;
    let r1 = cli.send(&format!("STEP {n1} 1 0"));
    let r2 = cli.send(&format!("STEP {n2} 1 0"));
    cli.quit();

    // probe 0 holds u_x = U0 amplitude, probe 1 holds u_y = -U0 amplitude
    let mut err = 0.0;
    for (idx, comp) in [(0usize, 1usize), (1, 2)] {
        let a1 = probe(&r1, idx)[comp].abs();
        let a2 = probe(&r2, idx)[comp].abs();
        assert!(a1 > 0.0 && a2 > 0.0 && a2 < a1, "N = {n}, probe {idx}: amplitudes {a1} then {a2} do not decay");
        let measured = (a1 / a2).ln() / n2 as f64;
        err += (measured / rate - 1.0).abs();
    }
    err / 2.0
}

#[test]
fn taylor_green_decay_rate_is_second_order() {
    if !require_device("taylor_green_decay_rate_is_second_order") {
        return;
    }
    let grids = [32usize, 64, 128];
    let e: Vec<f64> = grids.iter().map(|&n| decay_rate_error(n)).collect();
    for (&n, &err) in grids.iter().zip(&e) {
        let bound = (2.0 * PI / n as f64).powi(2);
        assert!(err < bound, "N = {n}: decay-rate error {err:.3e} exceeds (k dx)^2 = {bound:.3e}");
    }
    for w in 0..2 {
        assert!(e[w + 1] < e[w], "errors must fall with refinement: {e:?}");
        let order = (e[w] / e[w + 1]).log2();
        assert!(
            (1.7..=2.3).contains(&order),
            "order between N = {} and N = {} is {order:.2} (errors {:.3e}, {:.3e}), expected 2 +/- 0.3",
            grids[w],
            grids[w + 1],
            e[w],
            e[w + 1]
        );
    }
}

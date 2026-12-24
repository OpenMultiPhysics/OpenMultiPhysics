//! Finite-volume solver (`omp::pde::fvm`): PISO time accuracy on the start-up of plane Poiseuille flow.
//!
//! Periodic channel H = 0.1 m, ν = 1e-3 m²/s, at rest at t = 0, constant body force g = 0.012 m/s²
//! (steady bulk velocity g H² / (12 ν) = 0.01 m/s). Exact bulk velocity (series solution of the diffusion
//! equation, e.g. Bird, Stewart & Lightfoot 2002 §4.1 for the analogous tube problem):
//! U_b(t) = U_∞ [1 − Σ_{n odd} 96/(n⁴π⁴) exp(−n²π² ν t / H²)], evaluated at t = 0.05 H²/ν = 0.5 s.
//! 40 cells across the channel; the spatial error (≈1.2e-3) is removed by comparing two step sizes:
//! the time error of BDF2 must drop by more than 3× from 10 to 20 steps (prototype: −3.6e-3 → −7e-4, ratio
//! 5; Euler: ratio 2). Plus |error| < 3e-3 with 40 steps.

use crate::common::assert_abs_below;
use omp::pde::fvm::mesh::{V3, graded, structured_2d};
use omp::pde::fvm::ops::TimeScheme;
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal};

fn run(nsteps: usize) -> f64 {
    let (l, h, nu, g) = (0.05, 0.1, 1e-3, 0.012);
    let mesh = structured_2d(&graded(4, l, 1.0), &graded(40, h, 1.0), 1.0, &|_, _| true)
        .build(
            &|c: V3, _n: V3| {
                if c[0] < 1e-9 {
                    "left".into()
                } else if c[0] > l - 1e-9 {
                    "right".into()
                } else {
                    "wall".into()
                }
            },
            &[("left".into(), "right".into(), [l, 0.0, 0.0])],
        )
        .unwrap();
    let bcs = vec![PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic }];
    let set =
        Settings { rho: 1.0, mu: nu, body_force: [g, 0.0, 0.0], time_scheme: TimeScheme::Bdf2, ..Settings::default() };
    let mut s = FlowSolver::new(mesh, set, bcs, Init { u: [0.0; 3], p: 0.0, k: 0.0, omega: 1.0, t: 0.0 }).unwrap();
    let t_end = 0.05 * h * h / nu;
    for _ in 0..nsteps {
        s.step(t_end / nsteps as f64);
    }
    let ub: f64 = (0..s.mesh.n_cells()).map(|i| s.f.u[0][i] * s.mesh.cell_volume[i]).sum::<f64>() / s.mesh.volume();
    let pi = std::f64::consts::PI;
    let sum: f64 = (1..400)
        .step_by(2)
        .map(|n| {
            let n = n as f64;
            96.0 / (pi.powi(4) * n.powi(4)) * (-n * n * pi * pi * nu * t_end / (h * h)).exp()
        })
        .sum();
    let ex = g * h * h / (12.0 * nu) * (1.0 - sum);
    println!("{nsteps} steps: Ub {ub:.8e}, exact {ex:.8e}, rel error {:.3e}", ub / ex - 1.0);
    ub / ex - 1.0
}

#[test]
fn fvm_transient_startup_bdf2() {
    let e10 = run(10);
    let e20 = run(20);
    let e40 = run(40);
    // the spatial error is common to all runs: differences isolate the time error
    let r = (e10 - e40).abs() / (e20 - e40).abs();
    println!("time-error ratio (e10 − e40)/(e20 − e40) = {r:.2} (second order: 5, first order: 3)");
    assert!(r > 4.0, "BDF2 time order: ratio {r}");
    assert_abs_below(e40, 0.0, 3e-3, "error with 40 steps");
}

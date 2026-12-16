//! Finite-volume solver (`omp::pde::fvm`): lid-driven square cavity at Re = U L / ν = 100 against
//! Ghia, Ghia & Shin (1982, J. Comput. Phys. 48:387, Tables I and II).
//!
//! 64 × 64 uniform quadrilaterals, SIMPLEC, linear-upwind convection, α_u = 0.9. Compared at the
//! 15 interior points of each table: u/U on the vertical centreline and v/U on the horizontal one.
//! Prototype: max |u − Ghia| = 0.0043, max |v − Ghia| = 0.0092, minimum centreline u = −0.2134
//! (Ghia −0.2109). Ghia's own data come from a 129² second-order solution and are rounded to 5 digits;
//! the remaining differences are the O(h²) error of the 64² mesh (32²: 0.0027 / 0.0072, so the
//! comparison sits at the accuracy of the reference itself). Asserted: 0.01 (u) and 0.015 (v).

use omp::pde::fvm::cases::{self, GHIA_RE100_U, GHIA_RE100_V};
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal};

#[test]
fn fvm_cavity_ghia_re100() {
    let mesh = cases::cavity(1.0, 1.0, 64, 64, 1.0, 1.0).unwrap();
    let bcs: Vec<PatchBc> = mesh
        .patches
        .iter()
        .map(|p| PatchBc::Wall {
            u: if p.name == "lid" { [1.0, 0.0, 0.0] } else { [0.0; 3] },
            thermal: Thermal::Adiabatic,
        })
        .collect();
    let set = Settings { rho: 1.0, mu: 0.01, alpha_u: 0.9, ..Settings::default() };
    let mut s = FlowSolver::new(mesh, set, bcs, Init { u: [0.0; 3], p: 0.0, k: 0.0, omega: 1.0, t: 0.0 }).unwrap();
    let (it, conv) = s.solve_steady(5000, 1e-6, &mut |_, _| true);
    assert!(conv, "not converged after {it} iterations");
    let pu: Vec<[f64; 3]> = GHIA_RE100_U[1..16].iter().map(|&(y, _)| [0.5, y, 0.0]).collect();
    let pv: Vec<[f64; 3]> = GHIA_RE100_V[1..16].iter().map(|&(x, _)| [x, 0.5, 0.0]).collect();
    let us = s.sample_many(0, &pu);
    let vs = s.sample_many(1, &pv);
    let eu = us.iter().zip(&GHIA_RE100_U[1..16]).map(|(a, b)| (a - b.1).abs()).fold(0.0, f64::max);
    let ev = vs.iter().zip(&GHIA_RE100_V[1..16]).map(|(a, b)| (a - b.1).abs()).fold(0.0, f64::max);
    println!(
        "{it} iterations: max |u − Ghia| {eu:.4}, max |v − Ghia| {ev:.4}, u(0.5, 0.4531) = {:.5} (Ghia −0.21090)",
        us[8]
    );
    assert!(eu < 0.01, "u deviation {eu}");
    assert!(ev < 0.015, "v deviation {ev}");
    assert!((us[8] + 0.2109).abs() < 0.01);
}

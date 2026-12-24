//! Finite-volume solver (`omp::pde::fvm`): steady laminar plane Poiseuille flow on quadrilaterals.
//!
//! Channel L = 2 m, H = 0.1 m, ν = 1e-3 m²/s, mean velocity U = 0.1 m/s (Re_Dh = 20) with the exact
//! parabolic profile u = 6 U (y/H)(1 − y/H) at the inlet and a pressure outlet. Exact solution
//! (White 2006, *Viscous Fluid Flow*, §3-3.3): the inlet profile is kept everywhere, −dp/dx = 12 μ U / H².
//!
//! Second-order spatial convergence is checked on ny = 10, 20 (nx = 5 ny): the pressure gradient between
//! x = 0.5 and 1.5 m (sampled at mid-height) has relative errors −1.47e-2 and −3.73e-3 in the prototype
//! (ratio 3.94, order 1.98). Asserted: error at ny = 20 below 6e-3 and ratio above 3.3 (order > 1.7).
//! Velocity profile at x = 1.5 m within 1 % of the centreline velocity at ny = 20. Mass: every cell
//! balances to 1e-10 of its throughput after the final tight pressure solve.

use crate::common::assert_abs_below;
use omp::pde::fvm::cases;
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal};

fn run(ny: usize) -> (f64, f64, f64) {
    let (l, h, ub, mu) = (2.0, 0.1, 0.1, 1e-3);
    let mesh = cases::channel(l, h, 5 * ny, ny, 1.0, false, false, 1.0).unwrap();
    let bcs: Vec<PatchBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "inlet" => PatchBc::Inlet {
                u: p.faces()
                    .map(|f| {
                        let y = mesh.face_center[f][1] / h;
                        [6.0 * ub * y * (1.0 - y), 0.0, 0.0]
                    })
                    .collect(),
                k: 0.0,
                omega: 1.0,
                t: 300.0,
            },
            "outlet" => PatchBc::Outlet { p: 0.0 },
            _ => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic },
        })
        .collect();
    let set = Settings { rho: 1.0, mu, ..Settings::default() };
    let mut s =
        FlowSolver::new(mesh, set, bcs, Init { u: [ub, 0.0, 0.0], p: 0.0, k: 0.0, omega: 1.0, t: 300.0 }).unwrap();
    let (it, conv) = s.solve_steady(5000, 1e-7, &mut |_, _| true);
    assert!(conv, "not converged after {it} iterations");
    let dpe = 12.0 * mu * ub / (h * h);
    let dp = (s.sample(3, [0.5, 0.5 * h, 0.0]) - s.sample(3, [1.5, 0.5 * h, 0.0])) / 1.0;
    let mut emax: f64 = 0.0;
    for j in 0..20 {
        let y = h * (j as f64 + 0.5) / 20.0;
        let ue = 6.0 * ub * (y / h) * (1.0 - y / h);
        emax = emax.max((s.sample(0, [1.5, y, 0.0]) - ue).abs() / (1.5 * ub));
    }
    println!(
        "ny {ny}: {it} iterations, dp/dx rel error {:.3e}, profile error {:.3e}, mass imbalance {:.1e}",
        dp / dpe - 1.0,
        emax,
        s.max_mass_imbalance()
    );
    (dp / dpe - 1.0, emax, s.max_mass_imbalance())
}

#[test]
fn fvm_poiseuille_quads() {
    let (e1, _, _) = run(10);
    let (e2, prof, imb) = run(20);
    assert_abs_below(e2, 0.0, 6e-3, "pressure gradient error");
    assert!(e1.abs() / e2.abs() > 3.3, "convergence ratio {}", e1.abs() / e2.abs());
    assert!(prof < 0.01, "profile error {prof}");
    assert!(imb < 1e-10, "mass imbalance {imb}");
}

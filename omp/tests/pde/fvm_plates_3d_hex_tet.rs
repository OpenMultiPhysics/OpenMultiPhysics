//! Finite-volume solver (`omp::pde::fvm`): 3D polyhedral path. Periodic flow between parallel plates on
//! hexahedra and on tetrahedra (Kuhn split, skewed faces), symmetry planes at the side walls z = 0, W.
//!
//! H = 0.1 m, L = 0.1 m (periodic), W = 0.05 m, ν = 1e-3 m²/s, body force g = 0.012 m/s². Exact bulk
//! velocity g H² / (12 ν) = 0.01 m/s (plane Poiseuille, White 2006 §3-3.3), zero spanwise velocity.
//! Cell-centred second-order error of the bulk velocity: prototype hex n = 5, 10: 8e-2, 2e-2; tets
//! n = 5, 10: 3.9e-2, 9.3e-3. Asserted: hex error at n = 10 < 2.5e-2 with ratio > 3.5 and max |w| < 1e-10;
//! tet error at n = 10 < 1.2e-2 with ratio > 3.5.

use omp::pde::fvm::mesh::{V3, graded, structured_3d};
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal};

fn run(n: usize, tets: bool) -> (f64, f64) {
    let (l, h, w, nu, g) = (0.1, 0.1, 0.05, 1e-3, 0.012);
    let mesh = structured_3d(&graded(n, l, 1.0), &graded(n, h, 1.0), &graded((n / 2).max(1), w, 1.0), tets)
        .build(
            &|c: V3, _n: V3| {
                if c[0] < 1e-9 {
                    "left".into()
                } else if c[0] > l - 1e-9 {
                    "right".into()
                } else if c[2] < 1e-9 || c[2] > w - 1e-9 {
                    "sym".into()
                } else {
                    "wall".into()
                }
            },
            &[("left".into(), "right".into(), [l, 0.0, 0.0])],
        )
        .unwrap();
    let bcs: Vec<PatchBc> = mesh
        .patches
        .iter()
        .map(|p| {
            if p.name == "sym" { PatchBc::Symmetry } else { PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic } }
        })
        .collect();
    let set = Settings {
        rho: 1.0,
        mu: nu,
        body_force: [g, 0.0, 0.0],
        n_nonorth: if tets { 1 } else { 0 },
        ..Settings::default()
    };
    let mut s = FlowSolver::new(mesh, set, bcs, Init { u: [0.0; 3], p: 0.0, k: 0.0, omega: 1.0, t: 0.0 }).unwrap();
    let (it, conv) = s.solve_steady(5000, 1e-8, &mut |_, _| true);
    assert!(conv, "not converged after {it} iterations");
    let ub: f64 = (0..s.mesh.n_cells()).map(|i| s.f.u[0][i] * s.mesh.cell_volume[i]).sum::<f64>() / s.mesh.volume();
    let wmax = s.f.u[2].iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let e = ub / (g * h * h / (12.0 * nu)) - 1.0;
    println!(
        "n {n} tets {tets}: {} cells, {it} iterations, Ub rel error {e:.3e}, max |w| {wmax:.1e}",
        s.mesh.n_cells()
    );
    (e, wmax)
}

#[test]
fn fvm_plates_3d_hex_tet() {
    let (h5, _) = run(5, false);
    let (h10, w10) = run(10, false);
    assert!(h10.abs() < 2.5e-2 && h5.abs() / h10.abs() > 3.5, "hex errors {h5} {h10}");
    assert!(w10 < 1e-10, "spanwise velocity {w10}");
    let (t5, _) = run(5, true);
    let (t10, _) = run(10, true);
    assert!(t10.abs() < 1.2e-2 && t5.abs() / t10.abs() > 3.5, "tet errors {t5} {t10}");
}

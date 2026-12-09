//! Finite-volume solver (`omp::pde::fvm`): turbulent backward-facing step of Driver & Seegmiller (1985,
//! AIAA J. 23(2):163) with GEKO (default coefficients), automatic wall treatment.
//!
//! Same case and mesh as `fvm_backward_step_sst` (Re_h = 37 400, expansion ratio 9/8, 1/7 power-law
//! inlet, 3 170 cells). Measured reattachment x_r = 6.26 ± 0.10 h; SST on this mesh: 6.51 h. GEKO with
//! its default C_SEP = 1.75 is calibrated to behave close to SST in separated flows; the band is wider
//! than the SST test's because no GEKO prototype of this 2D case was run (the 1D channel and flat-plate
//! prototypes put GEKO within 2 % of SST). Asserted: convergence within 3 000 iterations, band 5.4–7.4 h, and negative floor shear over 2 h < x < 5 h.

use omp::pde::fvm::cases;
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal, Turbulence, WallTreatment};

#[test]
fn fvm_backward_step_geko() {
    let (hs, ht, u0) = (1.0, 9.0, 1.0);
    let mesh = cases::backward_step(hs, ht, 4.0, 30.0, 15, 1.0).unwrap();
    println!("{} cells", mesh.n_cells());
    let (k, w) = cases::inlet_k_omega(u0, 0.02, 0.1);
    let bcs: Vec<PatchBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "inlet" => PatchBc::Inlet {
                u: p.faces().map(|f| {
                    let y = mesh.face_center[f][1];
                    let d = (y - hs).min(ht - y);
                    [u0 * (d / 1.5).min(1.0).powf(1.0 / 7.0), 0.0, 0.0]
                }).collect(),
                k,
                omega: w,
                t: 0.0,
            },
            "outlet" => PatchBc::Outlet { p: 0.0 },
            _ => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic },
        })
        .collect();
    let set = Settings { rho: 1.0, mu: 1.0 / 37400.0, turbulence: Turbulence::Geko, wall: WallTreatment::Automatic, ..Settings::default() };
    let mut s = FlowSolver::new(mesh, set, bcs, Init { u: [u0, 0.0, 0.0], p: 0.0, k: 1e-3, omega: 1.0, t: 0.0 }).unwrap();
    let (it, conv) = s.solve_steady(3000, 1e-5, &mut |_, _| true);
    assert!(conv, "not converged after {it} iterations");
    let fl = s.mesh.patch("floor").unwrap();
    let samples: Vec<(f64, f64)> = s.mesh.patches[fl].faces().map(|f| (s.mesh.face_center[f][0], s.wall_shear(f)[0])).collect();
    let xr = cases::reattachment(&samples, hs);
    let behind = samples.iter().filter(|p| p.0 > 2.0 && p.0 < 5.0).all(|p| p.1 < 0.0);
    println!("{it} iterations: reattachment x_r / h = {xr:.3} (Driver & Seegmiller 6.26 ± 0.10)");
    assert!(behind, "no recirculation behind the step");
    assert!(xr > 5.4 && xr < 7.4, "reattachment {xr}");
}

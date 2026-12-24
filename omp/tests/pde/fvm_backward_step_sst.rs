//! Finite-volume solver (`omp::pde::fvm`): turbulent backward-facing step of Driver & Seegmiller (1985,
//! AIAA J. 23(2):163) with k-ω SST, automatic wall treatment.
//!
//! Re_h = U h / ν = 37 400, expansion ratio 9/8, 1/7 power-law inlet profile with δ = 1.5 h at x = −4 h,
//! 2 % turbulence intensity, outlet at x = 30 h (built-in `cases::backward_step` mesh, 15 cells across
//! the step: 3 170 cells). Measured reattachment x_r = 6.26 ± 0.10 h; SST results in the literature lie
//! at 6.2–6.6 h (NASA Turbulence Modeling Resource, 2DBFS verification case). Prototype on this mesh:
//! 6.51 h after 372 iterations to residuals 1e-5 (12 680 cells: 6.73 h, 1 062 iterations). Asserted:
//! convergence within 3 000 iterations, band 5.6–6.9 h (experiment ±10 %) and ±5 % around the recorded 6.51 h (regression guard), and the primary recirculation: negative floor shear
//! over 2 h < x < 5 h. The first ~1.2 h behind the step carry positive shear from the counter-rotating
//! secondary corner eddy (prototype: τ_x > 0 up to x = 1.16 h, sign change at 1.2 h); a corner eddy of order
//! one step height is a normal feature of the step flow and of its RANS solutions, so that region is not probed.

use crate::common::assert_abs_below;
use omp::pde::fvm::cases;
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal, Turbulence, WallTreatment};

#[test]
fn fvm_backward_step_sst() {
    let (hs, ht, u0) = (1.0, 9.0, 1.0);
    let mesh = cases::backward_step(hs, ht, 4.0, 30.0, 15, 1.0).unwrap();
    println!("{} cells", mesh.n_cells());
    let (k, w) = cases::inlet_k_omega(u0, 0.02, 0.1);
    let bcs: Vec<PatchBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "inlet" => PatchBc::Inlet {
                u: p.faces()
                    .map(|f| {
                        let y = mesh.face_center[f][1];
                        let d = (y - hs).min(ht - y);
                        [u0 * (d / 1.5).min(1.0).powf(1.0 / 7.0), 0.0, 0.0]
                    })
                    .collect(),
                k,
                omega: w,
                t: 0.0,
            },
            "outlet" => PatchBc::Outlet { p: 0.0 },
            _ => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic },
        })
        .collect();
    let set = Settings {
        rho: 1.0,
        mu: 1.0 / 37400.0,
        turbulence: Turbulence::KOmegaSst,
        wall: WallTreatment::Automatic,
        ..Settings::default()
    };
    let mut s =
        FlowSolver::new(mesh, set, bcs, Init { u: [u0, 0.0, 0.0], p: 0.0, k: 1e-3, omega: 1.0, t: 0.0 }).unwrap();
    let (it, conv) = s.solve_steady(3000, 1e-5, &mut |_, _| true);
    assert!(conv, "not converged after {it} iterations");
    let fl = s.mesh.patch("floor").unwrap();
    let samples: Vec<(f64, f64)> =
        s.mesh.patches[fl].faces().map(|f| (s.mesh.face_center[f][0], s.wall_shear(f)[0])).collect();
    let xr = cases::reattachment(&samples, hs);
    let behind = samples.iter().filter(|p| p.0 > 2.0 && p.0 < 5.0).all(|p| p.1 < 0.0);
    println!("{it} iterations: reattachment x_r / h = {xr:.3} (Driver & Seegmiller 6.26 ± 0.10)");
    crate::common::measure("xr_over_h_sst", xr, 6.26);
    assert!(behind, "no recirculation behind the step");
    // experiment sanity: within 10 % of 6.26 (the SST value is +4.0 % on this 3 170-cell mesh, a model-form offset)
    assert!(xr > 0.9 * 6.26 && xr < 1.1 * 6.26, "reattachment {xr}");
    // regression guard (not a reference): the SST result on this mesh, 6.510 h
    assert_abs_below(xr / 6.51, 1.0, 0.05, &format!("SST reattachment {xr} moved from the recorded 6.51 h"));
}

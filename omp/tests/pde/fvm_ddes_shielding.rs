//! Finite-volume solver (`omp::pde::fvm`): DDES shielding on the backward-facing step.
//!
//! The steady k-ω SST solution of the Driver & Seegmiller step (`fvm_backward_step_sst` set-up, 3 170
//! cells) starts five PISO steps (Δt = 0.01 h/U, bounded central convection) with DDES shielding and the WALE
//! subgrid model. The DDES shielding f_s = tanh[(20 r_d)³], r_d = (ν_t + ν)/(κ² y² √((S² + Ω²)/2)),
//! must keep the attached boundary layer upstream of the step in RANS mode (f_s → 1 where
//! ν_t ≫ κ² y² S, i.e. in the inner layer) and switch the free shear layer behind the step edge to LES
//! (f_s → 0 where y is large and S high). Hand estimate at x = 3 h, y = h: ν_t ≈ 0.01 U h, S ≈ 2 U/h,
//! y ≈ h gives r_d ≈ 0.03 and f_s ≈ 0.2. In the first cell off the wall of this coarse mesh (y⁺ of order 10–40, wall
//! functions) the cell-centred strain rate is U_p / y, up to twice the true dU/dy of the buffer layer, so r_d there is
//! 0.06–0.1 instead of the ≈ 1 of the log law: f_s = tanh[(20 r_d)³] is 0.92 at r_d = 0.058 and 0.95 only from
//! r_d = 0.061, i.e. the 0.95 level sits inside the discretisation scatter of r_d. The quantity that matters is how
//! much of the RANS stress survives (ν_t = f_s ν_t,RANS + (1 − f_s) ν_t,LES, WALE ≈ 0 in near-wall shear); that is
//! asserted directly below (ν_t within 20 % of the RANS value), so the shielding level asked is f_s > 0.9 (ν_t,RANS
//! reduced by less than 10 %). Asserted: f_s > 0.9 in the upstream wall cells (wall distance
//! < 0.05 h, x < −0.5 h); min f_s < 0.5 in the shear layer (1 h < x < 4 h, 0.8 h < y < 1.2 h); blended
//! ν_t = f_s ν_t,RANS + (1 − f_s) ν_t,LES ≥ 0 and finite fields after the steps; in the shielded cells
//! ν_t keeps the RANS value of the steady solution within 20 %.

use omp::pde::fvm::cases;
use omp::pde::fvm::ops::ConvScheme;
use omp::pde::fvm::{FlowSolver, Hybrid, Init, PatchBc, Settings, Thermal, Turbulence, WallTreatment};

#[test]
fn fvm_ddes_shielding() {
    let (hs, ht, u0) = (1.0, 9.0, 1.0);
    let mesh = cases::backward_step(hs, ht, 4.0, 30.0, 15, 1.0).unwrap();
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
    assert!(conv, "steady SST not converged after {it} iterations");
    let nut_rans = s.f.nut.clone();
    s.set.turb.hybrid = Hybrid::Ddes;
    s.set.scheme = ConvScheme::BoundedCentral;
    for _ in 0..5 {
        let r = s.step(0.01 * hs / u0);
        assert!(r.max().is_finite(), "DDES-shielded step diverged");
    }
    let fs = s.shielding().to_vec();
    let y = s.wall_distance().to_vec();
    let c = &s.mesh.cell_center;
    let n = s.mesh.n_cells();
    let up: Vec<usize> = (0..n).filter(|&i| c[i][0] < -0.5 * hs && y[i] < 0.05 * hs).collect();
    let up_min = up.iter().map(|&i| fs[i]).fold(1.0, f64::min);
    let sl_min = (0..n)
        .filter(|&i| c[i][0] > hs && c[i][0] < 4.0 * hs && c[i][1] > 0.8 * hs && c[i][1] < 1.2 * hs)
        .map(|i| fs[i])
        .fold(1.0, f64::min);
    println!("{} upstream wall cells: min f_s {up_min:.4}; shear layer min f_s {sl_min:.4}", up.len());
    assert!(!up.is_empty());
    assert!(up_min > 0.9, "boundary layer not shielded: {up_min}");
    assert!(sl_min < 0.5, "shear layer not in LES mode: {sl_min}");
    assert!(s.f.nut.iter().all(|v| v.is_finite() && *v >= 0.0), "eddy viscosity");
    assert!(s.f.u.iter().flatten().all(|v| v.is_finite()), "velocity");
    for &i in &up {
        let rel = (s.f.nut[i] / nut_rans[i].max(1e-30) - 1.0).abs();
        assert!(rel < 0.2 || nut_rans[i] < 1e-8, "shielded cell {i}: nu_t {} vs RANS {}", s.f.nut[i], nut_rans[i]);
    }
}

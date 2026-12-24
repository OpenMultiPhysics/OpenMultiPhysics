//! Finite-volume solver (`omp::pde::fvm`): k-ω SST in a fully developed (streamwise periodic) channel at
//! Re_τ = u_τ δ / ν = 395, wall-resolved (first-cell y⁺ = 0.5), automatic wall treatment.
//!
//! Units: δ = 1 m (half height), u_τ = 1 m/s, ν = 1/395 m²/s, driving body force 1/δ = 1 m/s² so that
//! the exact wall shear stress (global momentum balance) is τ_w/ρ = u_τ² = 1. References: bulk velocity
//! U_b⁺ = 17.55 from the DNS of Moser, Kim & Mansour (1999, Phys. Fluids 11:943); log law
//! u⁺ = ln(y⁺)/0.41 + 5.2. Prototype: τ_w = 0.998, U_b⁺ = 17.65, u⁺(50) = 14.82 (log law 14.74),
//! u⁺(100) = 16.96 (16.43). Asserted: τ_w within 1 %, U_b⁺ within 3 % of the DNS (RANS model error of
//! SST at this Re_τ is about 1 %), u⁺ within 5 % of the log law at y⁺ = 50 and 100.

use crate::common::assert_abs_below;
use omp::pde::fvm::mesh::{V3, graded, graded_two_sided, growth_for_first_cell, structured_2d};
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal, Turbulence, WallTreatment};

#[test]
fn fvm_sst_channel_loglaw() {
    let (re_tau, ny, y1p, l) = (395.0, 80usize, 0.5, 0.4);
    let nu = 1.0 / re_tau;
    let half = ny / 2;
    let q = growth_for_first_cell(half, 1.0, y1p * nu);
    let ys = graded_two_sided(ny, 2.0, q.powi(half as i32 - 1));
    let mesh = structured_2d(&graded(4, l, 1.0), &ys, 1.0, &|_, _| true)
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
    assert_eq!(mesh.patches.len(), 1, "periodic patches merged");
    let bcs = vec![PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic }];
    let set = Settings {
        rho: 1.0,
        mu: nu,
        body_force: [1.0, 0.0, 0.0],
        turbulence: Turbulence::KOmegaSst,
        wall: WallTreatment::Automatic,
        alpha_u: 0.9,
        ..Settings::default()
    };
    let mut s =
        FlowSolver::new(mesh, set, bcs, Init { u: [15.0, 0.0, 0.0], p: 0.0, k: 1.0, omega: 10.0, t: 0.0 }).unwrap();
    let (it, conv) = s.solve_steady(6000, 1e-6, &mut |_, _| true);
    assert!(conv, "not converged after {it} iterations");
    let ub: f64 = (0..s.mesh.n_cells()).map(|i| s.f.u[0][i] * s.mesh.cell_volume[i]).sum::<f64>() / s.mesh.volume();
    let w = s.mesh.patch("wall").unwrap();
    let faces: Vec<usize> = s.mesh.patches[w].faces().collect();
    let tau = faces.iter().map(|&f| s.wall_shear(f)[0].abs()).sum::<f64>() / faces.len() as f64;
    println!("{it} iterations: tau_w {tau:.4}, Ub+ {ub:.3} (DNS 17.55)");
    assert_abs_below(tau, 1.0, 0.01, "wall shear");
    assert_abs_below(ub / 17.55, 1.0, 0.03, &format!("bulk velocity {ub}"));
    for yp in [50.0, 100.0] {
        let u = s.sample(0, [0.2, yp * nu, 0.0]);
        let log = yp.ln() / 0.41 + 5.2;
        println!("y+ {yp}: u+ {u:.3}, log law {log:.3}");
        assert_abs_below(u / log, 1.0, 0.05, &format!("u+ at y+ {yp}: {u} vs {log}"));
    }
}

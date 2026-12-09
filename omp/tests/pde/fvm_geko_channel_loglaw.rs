//! Finite-volume solver (`omp::pde::fvm`): GEKO (generalised k-ω, default coefficients C_SEP = 1.75,
//! C_NW = 0.5, C_MIX = 0.3, C_JET = 0.9) in the fully developed channel at Re_τ = 395,
//! against the DNS and against k-ω SST on the same mesh.
//!
//! Same set-up as `fvm_sst_channel_loglaw` (δ = 1, u_τ = 1, ν = 1/395, first-cell y⁺ = 0.5, automatic wall
//! treatment). The global momentum balance fixes τ_w/ρ = u_τ² = 1 exactly. References: U_b⁺ = 17.55 (DNS of
//! Moser, Kim & Mansour 1999), log law u⁺ = ln(y⁺)/0.41 + 5.2. Prototype (1D cell-centred channel with the
//! same discrete closure, 60 cells, y₁⁺ = 0.5): SST U_b⁺ 17.87, GEKO 18.13 (+1.5 % vs SST), GEKO u⁺(50) =
//! 14.90 (log law 14.74), u⁺(100) = 17.14 (16.43). Asserted: τ_w within 1 %, GEKO U_b⁺ within 5 % of the
//! DNS and within 3 % of SST ("defaults close to SST" in an equilibrium boundary layer), u⁺ within 6 %
//! of the log law at y⁺ = 50 and 100.

use omp::pde::fvm::mesh::{graded, graded_two_sided, growth_for_first_cell, structured_2d, V3};
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal, Turbulence, WallTreatment};

fn channel(model: Turbulence) -> FlowSolver {
    let (re_tau, ny, y1p, l) = (395.0, 80usize, 0.5, 0.4);
    let nu = 1.0 / re_tau;
    let half = ny / 2;
    let q = growth_for_first_cell(half, 1.0, y1p * nu);
    let ys = graded_two_sided(ny, 2.0, q.powi(half as i32 - 1));
    let mesh = structured_2d(&graded(4, l, 1.0), &ys, 1.0, &|_, _| true)
        .build(&|c: V3, _n: V3| if c[0] < 1e-9 { "left".into() } else if c[0] > l - 1e-9 { "right".into() } else { "wall".into() }, &[("left".into(), "right".into(), [l, 0.0, 0.0])])
        .unwrap();
    let bcs = vec![PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic }];
    let set = Settings { rho: 1.0, mu: nu, body_force: [1.0, 0.0, 0.0], turbulence: model, wall: WallTreatment::Automatic, alpha_u: 0.9, ..Settings::default() };
    let mut s = FlowSolver::new(mesh, set, bcs, Init { u: [15.0, 0.0, 0.0], p: 0.0, k: 1.0, omega: 10.0, t: 0.0 }).unwrap();
    let (it, conv) = s.solve_steady(6000, 1e-6, &mut |_, _| true);
    assert!(conv, "{model:?}: not converged after {it} iterations");
    s
}

fn bulk(s: &FlowSolver) -> f64 {
    (0..s.mesh.n_cells()).map(|i| s.f.u[0][i] * s.mesh.cell_volume[i]).sum::<f64>() / s.mesh.volume()
}

#[test]
fn fvm_geko_channel_loglaw() {
    let nu = 1.0 / 395.0;
    let sst = channel(Turbulence::KOmegaSst);
    let s = channel(Turbulence::Geko);
    let (ub_sst, ub) = (bulk(&sst), bulk(&s));
    let w = s.mesh.patch("wall").unwrap();
    let faces: Vec<usize> = s.mesh.patches[w].faces().collect();
    let tau = faces.iter().map(|&f| s.wall_shear(f)[0].abs()).sum::<f64>() / faces.len() as f64;
    println!("GEKO: tau_w {tau:.4}, Ub+ {ub:.3} (SST {ub_sst:.3}, DNS 17.55)");
    assert!((tau - 1.0).abs() < 0.01, "wall shear {tau}");
    assert!((ub / 17.55 - 1.0).abs() < 0.05, "bulk velocity {ub}");
    assert!((ub / ub_sst - 1.0).abs() < 0.03, "GEKO {ub} vs SST {ub_sst}");
    for yp in [50.0, 100.0] {
        let u = s.sample(0, [0.2, yp * nu, 0.0]);
        let log = yp.ln() / 0.41 + 5.2;
        println!("y+ {yp}: u+ {u:.3}, log law {log:.3}");
        assert!((u / log - 1.0).abs() < 0.06, "u+ at y+ {yp}: {u} vs {log}");
    }
}

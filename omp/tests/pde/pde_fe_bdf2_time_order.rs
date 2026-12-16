//! BDF2 time integration of the heat equation u̇ = Δu on the unit square (P2, 16 × 16), u = 0 on the
//! boundary, u(0) = sin(πx) sin(πy): exact u = e^{−2π²t} sin(πx) sin(πy).
//!
//! * Temporal order: with the same mesh, the differences to a reference run with Δt/32 fall by a
//!   factor 4 per halving of Δt (rates within 0.2 of 2 for Δt = T/20 → T/40 → T/80, T = 0.05 s;
//!   prototype 2.08, 2.05). The first step is backward Euler (local error O(Δt²)), which keeps the
//!   global order 2.
//! * Accuracy: the centre value at T matches e^{−2π²T} = 0.37271 to 2e-4 relative at Δt = T/80.

use omp::pde::assembly::{point_value, transient_bdf2};
use omp::pde::mesh::SimplexMesh;
use omp::pde::space::{Space, SpaceKind};
use omp::pde::weakform::{Bc, Coef, ScalarPde};
use std::f64::consts::PI;

#[test]
fn pde_fe_bdf2_time_order() {
    let m = SimplexMesh::rectangle(0.0, 0.0, 1.0, 1.0, 16, 16).unwrap();
    let sp = Space::new(&m, SpaceKind::P2);
    let mut pde = ScalarPde::<f64>::poisson(Coef::constant(1.0), Coef::constant(0.0));
    for t in 0..4 {
        pde = pde.with_bc(t, Bc::Dirichlet(Coef::constant(0.0)));
    }
    let u0: Vec<f64> = sp.dof_points(&m).iter().map(|x| (PI * x[0]).sin() * (PI * x[1]).sin()).collect();
    let t_end = 0.05;
    let run = |nsteps: usize| {
        transient_bdf2(&m, &sp, &pde, &u0, 0.0, t_end, t_end / nsteps as f64, true, &mut |_, _| true).unwrap()
    };
    let reference = run(20 * 32);
    let diff = |u: &[f64]| u.iter().zip(&reference).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    let e: Vec<f64> = [20, 40, 80].iter().map(|&n| diff(&run(n))).collect();
    let r1 = (e[0] / e[1]).log2();
    let r2 = (e[1] / e[2]).log2();
    println!("BDF2 errors {e:?}, rates {r1:.3} {r2:.3}");
    assert!((r1 - 2.0).abs() < 0.2 && (r2 - 2.0).abs() < 0.2, "rates {r1} {r2}");
    let u80 = run(80);
    let c = point_value(&m, &sp, &u80, [0.5, 0.5, 0.0]).unwrap();
    let exact = (-2.0 * PI * PI * t_end).exp();
    assert!(((c - exact) / exact).abs() < 2e-4, "centre {c} vs {exact}");
}

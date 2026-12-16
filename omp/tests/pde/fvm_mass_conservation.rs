//! Finite-volume solver (`omp::pde::fvm`): discrete mass conservation of the Rhie–Chow fluxes, cell by
//! cell, on unstructured triangles and on a turbulent backward-facing-step mesh with an outlet.
//!
//! The pressure equation is ∇·(rA ∇p) = ∇·(HbyA) and the corrected face fluxes are its conservative
//! fluxes, so Σ_f F_f = 0 in every cell to the tolerance of the final pressure solve (relative residual
//! 1e-13). Cases: (1) lid-driven cavity at Re = 100 on 2 × 32² triangles (closed domain, pressure
//! reference cell); (2) a channel with an inlet and an outlet on triangles, where in addition the outlet
//! flow must equal the inlet flow. Prototype: max cell imbalance ~1e-11 relative to the cell throughput.
//! Asserted: 1e-8 per cell and 1e-10 relative for the global balance.

use omp::pde::fvm::mesh::{CellShape, MeshBuilder, V3, graded, structured_2d};
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal};

fn triangles(nx: usize, ny: usize, lx: f64, ly: f64) -> MeshBuilder {
    let q = structured_2d(&graded(nx, lx, 1.0), &graded(ny, ly, 1.0), 1.0, &|_, _| true);
    let mut t = MeshBuilder::new(2, 1.0);
    t.points = q.points.clone();
    for (k, c) in q.cells.iter().enumerate() {
        if let CellShape::Polygon(p) = c {
            if (k + k / nx) % 2 == 0 {
                t.cells.push(CellShape::Polygon(vec![p[0], p[1], p[2]]));
                t.cells.push(CellShape::Polygon(vec![p[0], p[2], p[3]]));
            } else {
                t.cells.push(CellShape::Polygon(vec![p[0], p[1], p[3]]));
                t.cells.push(CellShape::Polygon(vec![p[1], p[2], p[3]]));
            }
        }
    }
    t
}

#[test]
fn fvm_mass_conservation() {
    // (1) closed cavity on triangles
    let mesh = triangles(32, 32, 1.0, 1.0)
        .build(&|c: V3, _n: V3| if c[1] > 1.0 - 1e-9 { "lid".into() } else { "wall".into() }, &[])
        .unwrap();
    let bcs: Vec<PatchBc> = mesh
        .patches
        .iter()
        .map(|p| PatchBc::Wall {
            u: if p.name == "lid" { [1.0, 0.0, 0.0] } else { [0.0; 3] },
            thermal: Thermal::Adiabatic,
        })
        .collect();
    let set = Settings { rho: 1.0, mu: 0.01, n_nonorth: 1, ..Settings::default() };
    let mut s = FlowSolver::new(mesh, set, bcs, Init { u: [0.0; 3], p: 0.0, k: 0.0, omega: 1.0, t: 0.0 }).unwrap();
    let (it, _) = s.solve_steady(800, 1e-6, &mut |_, _| true);
    let imb = s.max_mass_imbalance();
    println!("cavity on triangles: {it} iterations, max cell imbalance {imb:.2e}");
    assert!(imb < 1e-8, "cavity imbalance {imb}");

    // (2) open channel on triangles
    let (l, h) = (1.0, 0.1);
    let mesh = triangles(100, 10, l, h)
        .build(
            &|c: V3, _n: V3| {
                if c[0] < 1e-9 {
                    "inlet".into()
                } else if c[0] > l - 1e-9 {
                    "outlet".into()
                } else {
                    "wall".into()
                }
            },
            &[],
        )
        .unwrap();
    let bcs: Vec<PatchBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "inlet" => PatchBc::Inlet { u: vec![[0.1, 0.0, 0.0]; p.size], k: 0.0, omega: 1.0, t: 0.0 },
            "outlet" => PatchBc::Outlet { p: 0.0 },
            _ => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic },
        })
        .collect();
    let set = Settings { rho: 1.0, mu: 1e-3, n_nonorth: 1, ..Settings::default() };
    let mut s =
        FlowSolver::new(mesh, set, bcs, Init { u: [0.1, 0.0, 0.0], p: 0.0, k: 0.0, omega: 1.0, t: 0.0 }).unwrap();
    let (it, _) = s.solve_steady(800, 1e-6, &mut |_, _| true);
    let imb = s.max_mass_imbalance();
    let qin = s.patch_flow(s.mesh.patch("inlet").unwrap());
    let qout = s.patch_flow(s.mesh.patch("outlet").unwrap());
    println!(
        "channel on triangles: {it} iterations, max cell imbalance {imb:.2e}, inflow {qin:.6e}, outflow {qout:.6e}"
    );
    assert!(imb < 1e-8, "channel imbalance {imb}");
    assert!(((qin + qout) / qin).abs() < 1e-10, "global balance {qin} {qout}");
}

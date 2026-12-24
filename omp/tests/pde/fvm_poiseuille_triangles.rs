//! Finite-volume solver (`omp::pde::fvm`): plane Poiseuille flow on triangles (unstructured, skewed
//! faces: tests the skewness-corrected interpolation, least-squares gradients and the conservative
//! Gauss pressure-gradient force).
//!
//! Same channel as `fvm_poiseuille_quads` (L = 2 m, H = 0.1 m, ν = 1e-3 m²/s, U = 0.1 m/s, exact
//! −dp/dx = 12 μ U / H², White 2006 §3-3.3) on quadrilaterals split into two triangles with alternating
//! diagonals (aspect ratio 1). Prototype: relative pressure-gradient errors −4.1e-2, −1.05e-2 at
//! ny = 5, 10 (second order). Asserted: |error| < 1.6e-2 at ny = 10 and ratio > 3 (order > 1.6);
//! per-cell mass imbalance below 1e-9.

use crate::common::assert_abs_below;
use omp::pde::fvm::mesh::{CellShape, MeshBuilder, V3, graded, structured_2d};
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal};

fn run(ny: usize) -> (f64, f64) {
    let (l, h, ub, mu) = (2.0, 0.1, 0.1, 1e-3);
    let nx = 20 * ny;
    let q = structured_2d(&graded(nx, l, 1.0), &graded(ny, h, 1.0), 1.0, &|_, _| true);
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
    let e = 1e-9;
    let mesh = t
        .build(
            &|c: V3, _n: V3| {
                if c[0] < e {
                    "inlet".into()
                } else if c[0] > l - e {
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
    let set = Settings { rho: 1.0, mu, n_nonorth: 1, ..Settings::default() };
    let mut s =
        FlowSolver::new(mesh, set, bcs, Init { u: [ub, 0.0, 0.0], p: 0.0, k: 0.0, omega: 1.0, t: 300.0 }).unwrap();
    let (it, conv) = s.solve_steady(5000, 1e-7, &mut |_, _| true);
    assert!(conv, "not converged after {it} iterations");
    let dpe = 12.0 * mu * ub / (h * h);
    let dp = s.sample(3, [0.5, 0.5 * h, 0.0]) - s.sample(3, [1.5, 0.5 * h, 0.0]);
    println!(
        "ny {ny}: {} cells, {it} iterations, dp/dx rel error {:.3e}, mass imbalance {:.1e}",
        s.mesh.n_cells(),
        dp / dpe - 1.0,
        s.max_mass_imbalance()
    );
    (dp / dpe - 1.0, s.max_mass_imbalance())
}

#[test]
fn fvm_poiseuille_triangles() {
    let (e1, _) = run(5);
    let (e2, imb) = run(10);
    assert_abs_below(e2, 0.0, 1.6e-2, "pressure gradient error");
    assert!(e1.abs() / e2.abs() > 3.0, "convergence ratio {}", e1.abs() / e2.abs());
    assert!(imb < 1e-9, "mass imbalance {imb}");
}

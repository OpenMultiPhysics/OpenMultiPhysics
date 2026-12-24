//! Lowest-order Nédélec (Whitney) edge elements on the unit square with a perfectly conducting
//! boundary (n×E = 0): ∇×∇×E = λ E. Exact nonzero eigenvalues λ = π²(m² + n²), m, n ≥ 0 not both
//! zero: π² × (1, 1, 2, 4, 4, 5, 5, 8) (Boffi 2010, Acta Numerica 19, §17).
//!
//! Checks on a 16 × 16 mesh (736 interior edges):
//! * the dense spectrum has exactly (n − 1)² = 225 zero eigenvalues (the gradients of the interior
//!   P1 hat functions, discrete exact sequence) and no spurious nonzero eigenvalue: every nonzero
//!   eigenvalue below 8.5π² is within 1 % of an exact one, in the right multiplicity
//!   (prototype: 0.9989, 0.9989, 2.0021, 3.9828, 3.9828, 4.9988, 4.9988, 8.0333);
//! * the iterative solver with gradient deflation (`maxwell_eigen`) returns the same first six
//!   nonzero eigenvalues (no zero modes) to 1e-8 relative.

use crate::common::assert_abs_below;
use omp::pde::maxwell::{assemble_curl_curl, cavity_spectrum_dense, maxwell_eigen};
use omp::pde::mesh::SimplexMesh;
use omp::pde::space::{Space, SpaceKind};
use omp::pde::weakform::Coef;
use std::f64::consts::PI;

#[test]
fn pde_fe_nedelec_square_cavity() {
    let n = 16;
    let m = SimplexMesh::rectangle(0.0, 0.0, 1.0, 1.0, n, n).unwrap();
    let sp = Space::new(&m, SpaceKind::Nedelec1);
    let sys = assemble_curl_curl(&m, &sp, &Coef::constant(1.0), &Coef::constant(1.0)).unwrap();
    let (vals, nfree_v) = cavity_spectrum_dense(&m, &sys, None).unwrap();
    assert_eq!(nfree_v, (n - 1) * (n - 1));
    let lmax = vals.last().copied().unwrap();
    let nzero = vals.iter().filter(|&&v| v.abs() < 1e-8 * lmax).count();
    assert_eq!(nzero, (n - 1) * (n - 1), "zero modes");
    let nonzero: Vec<f64> =
        vals.iter().copied().filter(|&v| v.abs() >= 1e-8 * lmax && v < 8.5 * PI * PI).map(|v| v / (PI * PI)).collect();
    println!("nonzero/π²: {nonzero:?}");
    let exact = [1.0, 1.0, 2.0, 4.0, 4.0, 5.0, 5.0, 8.0];
    assert_eq!(nonzero.len(), exact.len(), "spurious or missing modes below 8.5π²");
    for (a, e) in nonzero.iter().zip(exact) {
        assert_abs_below(a / e, 1.0, 0.01, &format!("{a} vs {e}"));
    }
    let r = maxwell_eigen(&m, &sys, None, 6, 1e-10).unwrap();
    for (a, b) in r.values.iter().zip(&nonzero) {
        assert_abs_below(a / (PI * PI) / b, 1.0, 1e-8, &format!("deflated {a} vs dense {b}"));
    }
}

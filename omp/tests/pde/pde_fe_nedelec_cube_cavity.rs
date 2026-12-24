//! Lowest-order Nédélec edge elements on tetrahedra: PEC unit-cube cavity ∇×∇×E = λ E. Exact
//! eigenvalues λ = π²(m² + n² + p²) with at most one index zero: 2π² (three modes), 3π² (two modes),
//! 5π² (six), ... (Monk 2003, §1.4 / Boffi 2010, §17).
//!
//! Kuhn meshes of n³ cubes × 6 tetrahedra:
//! * n = 4 (316 interior edges), dense spectrum: exactly (n − 1)³ = 27 zero eigenvalues, then
//!   1.9212, 2.0207, 2.0207, 3.063, 3.063 × π² (numpy prototype of the same discretization, checked
//!   to 1e-3);
//! * n = 6 with the deflated iterative eigensolver (1206 edges): the five lowest nonzero eigenvalues
//!   1.9632, 2.0102, 2.0102, 3.033, 3.033 × π² (prototype, 1e-3), i.e. closer to (2, 2, 2, 3, 3) than
//!   at n = 4 (convergence, no spurious modes).

use crate::common::assert_abs_below;
use omp::pde::maxwell::{assemble_curl_curl, cavity_spectrum_dense, maxwell_eigen};
use omp::pde::mesh::SimplexMesh;
use omp::pde::space::{Space, SpaceKind};
use omp::pde::weakform::Coef;
use std::f64::consts::PI;

#[test]
fn pde_fe_nedelec_cube_cavity() {
    let m4 = SimplexMesh::brick([0.0; 3], [1.0; 3], [4, 4, 4]).unwrap();
    let sp4 = Space::new(&m4, SpaceKind::Nedelec1);
    let s4 = assemble_curl_curl(&m4, &sp4, &Coef::constant(1.0), &Coef::constant(1.0)).unwrap();
    let (vals, nfv) = cavity_spectrum_dense(&m4, &s4, None).unwrap();
    assert_eq!(nfv, 27);
    let lmax = vals.last().copied().unwrap();
    let nzero = vals.iter().filter(|&&v| v.abs() < 1e-8 * lmax).count();
    assert_eq!(nzero, 27, "zero modes");
    let first: Vec<f64> = vals[nzero..nzero + 5].iter().map(|v| v / (PI * PI)).collect();
    println!("n = 4: {first:?}");
    for (a, e) in first.iter().zip([1.9212, 2.0207, 2.0207, 3.063, 3.063]) {
        assert_abs_below(*a, e, 1e-3, &format!("{a} vs prototype {e}"));
    }
    let m6 = SimplexMesh::brick([0.0; 3], [1.0; 3], [6, 6, 6]).unwrap();
    let sp6 = Space::new(&m6, SpaceKind::Nedelec1);
    let s6 = assemble_curl_curl(&m6, &sp6, &Coef::constant(1.0), &Coef::constant(1.0)).unwrap();
    let r = maxwell_eigen(&m6, &s6, None, 5, 1e-10).unwrap();
    let v6: Vec<f64> = r.values.iter().map(|v| v / (PI * PI)).collect();
    println!("n = 6 (deflated subspace iteration, {} iterations): {v6:?}", r.iterations);
    let exact = [2.0, 2.0, 2.0, 3.0, 3.0];
    for ((a, p), e) in v6.iter().zip([1.9632, 2.0102, 2.0102, 3.033, 3.033]).zip(exact) {
        assert_abs_below(*a, p, 1e-3, &format!("{a} vs prototype {p}"));
        assert!(*a > 1.0, "spurious mode {a}");
        let _ = e;
    }
    let err4: f64 = first.iter().zip(exact).map(|(a, e)| (a - e).abs()).sum();
    let err6: f64 = v6.iter().zip(exact).map(|(a, e)| (a - e).abs()).sum();
    assert!(err6 < err4, "no convergence: {err4} → {err6}");
}

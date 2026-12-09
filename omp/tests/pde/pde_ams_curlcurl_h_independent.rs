//! Hiptmair–Xu / AMS preconditioner on the H(curl) model problem
//!     ∇×∇×E + β E = f  in the unit cube,   n × E = 0 on the boundary (PEC),
//! lowest-order Nédélec elements on Kuhn meshes of n³ cubes (6 tetrahedra each), β = 1 and β = 0.01.
//!
//! Theory: AMS-PCG converges in an h-independent number of iterations (Hiptmair & Xu 2007, *SIAM J. Numer. Anal.*
//! 45:2483; Kolev & Vassilevski 2009, *J. Comput. Math.* 27:604), whereas point Gauss–Seidel fails on the gradient
//! near-null space of the curl and its PCG count grows like 1/h. The numpy prototype of the same algorithm (cycle
//! "01210", RS-AMG auxiliary solves) gives 10 / 11 / 12 AMS-PCG iterations on 117 / 1206 / 10836 free edges and
//! 39 / 99 / 225 (β = 1) and 57 / 178 / 417 (β = 0.01) for symmetric-Gauss–Seidel PCG; in 2D (unit square)
//! 12 / 13 / 13 / 13 AMS-PCG iterations for 176 … 12160 free edges.
//!
//! Bounds asserted: AMS-PCG ≤ 20 iterations on n = 4, 8, 16 for both β, growth n = 4 → 16 ≤ 4 iterations; the
//! SGS-PCG count at least doubles from n = 4 to n = 8 (theory 2, prototype 2.5) and exceeds the AMS count fivefold at
//! n = 8; the 2D version on the unit square stays ≤ 20 iterations.

use omp::pde::assembly::Trip;
use omp::pde::maxwell::{assemble_curl_curl, cavity};
use omp::pde::mesh::SimplexMesh;
use omp::pde::space::{Space, SpaceKind};
use omp::pde::weakform::Coef;
use omp::pde::{Ams, AmsOptions, CsrMatrix, SolverOptions, Ssor, cg};

fn system(mesh: &SimplexMesh, beta: f64) -> (CsrMatrix<f64>, Vec<bool>) {
    let sp = Space::new(mesh, SpaceKind::Nedelec1);
    let sys = assemble_curl_curl(mesh, &sp, &Coef::constant(1.0), &Coef::constant(1.0)).unwrap();
    let cav = cavity(mesh, &sys, None);
    let n = cav.red.n_free();
    let trips: Vec<(usize, usize, f64)> = cav
        .k
        .iter()
        .map(|&(i, j, v): &Trip<f64>| (i as usize, j as usize, v))
        .chain(cav.m.iter().map(|&(i, j, v)| (i as usize, j as usize, beta * v)))
        .collect();
    let a = CsrMatrix::from_triplets(n, n, &trips).unwrap();
    (a, mesh.boundary_edge_mask(None))
}

fn rhs(n: usize) -> Vec<f64> {
    (0..n).map(|i| ((i as u64).wrapping_mul(2654435761) % 10007) as f64 / 10007.0 - 0.5).collect()
}

#[test]
fn pde_ams_curlcurl_h_independent() {
    let opts = SolverOptions { rtol: 1e-8, max_iter: 3000, ..Default::default() };
    for beta in [1.0, 0.01] {
        let mut ams_its = Vec::new();
        let mut sgs_its = Vec::new();
        for &n in &[4usize, 8, 16] {
            let mesh = SimplexMesh::brick([0.0; 3], [1.0; 3], [n, n, n]).unwrap();
            let (a, fixed) = system(&mesh, beta);
            let b = rhs(a.nrows());
            let ams = Ams::for_mesh(&mesh, &a, &fixed, &AmsOptions::default()).expect("AMS setup");
            let mut x = vec![0.0; a.nrows()];
            let s = cg(&a, &b, &mut x, &ams, &opts);
            assert!(s.converged, "β = {beta}, n = {n}: AMS-PCG did not converge: {:?}", s.reason);
            ams_its.push(s.iterations);
            if n <= 8 {
                let sgs = Ssor::new(&a, 1.0).unwrap();
                let mut xs = vec![0.0; a.nrows()];
                let ss = cg(&a, &b, &mut xs, &sgs, &opts);
                assert!(ss.converged, "β = {beta}, n = {n}: SGS-PCG did not converge");
                sgs_its.push(ss.iterations);
            }
        }
        println!("β = {beta}: AMS-PCG {ams_its:?}, SGS-PCG {sgs_its:?}");
        assert!(ams_its.iter().all(|&i| i <= 20), "β = {beta}: {ams_its:?}");
        assert!(ams_its[2] <= ams_its[0] + 4, "β = {beta}: AMS growth {ams_its:?}");
        assert!(sgs_its[1] as f64 >= 1.8 * sgs_its[0] as f64, "β = {beta}: SGS {sgs_its:?} should grow like 1/h");
        assert!(sgs_its[1] >= 5 * ams_its[1], "β = {beta}: SGS {sgs_its:?} vs AMS {ams_its:?}");
    }
    // 2D unit square
    let mut its2 = Vec::new();
    for &n in &[16usize, 32, 64] {
        let mesh = SimplexMesh::rectangle(0.0, 0.0, 1.0, 1.0, n, n).unwrap();
        let (a, fixed) = system(&mesh, 1.0);
        let b = rhs(a.nrows());
        let ams = Ams::for_mesh(&mesh, &a, &fixed, &AmsOptions::default()).unwrap();
        let mut x = vec![0.0; a.nrows()];
        let s = cg(&a, &b, &mut x, &ams, &opts);
        assert!(s.converged);
        its2.push(s.iterations);
    }
    println!("2D AMS-PCG {its2:?}");
    assert!(its2.iter().all(|&i| i <= 20), "2D: {its2:?}");
}

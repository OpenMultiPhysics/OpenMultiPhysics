//! Steady heat conduction −∇·(k ∇T) = q on the unit square with k(x) = 1 + x [W/(m·K)] and T = 0 on the boundary,
//! discretized with linear triangles (structured mesh, N × N cells split into 2 N² triangles), assembled by
//! triplets, Dirichlet rows eliminated symmetrically and solved with CG + smoothed-aggregation AMG.
//!
//! Manufactured solution T = sin(πx) sin(πy) [K] gives q = (1 + x) 2π² sin(πx) sin(πy) − π cos(πx) sin(πy)
//! [W/m³]. P1 elements converge at second order in the nodal max norm on uniform meshes (Strang & Fix 1973, §1.6;
//! Brenner & Scott 2008, §8.2), so the error ratio between N = 128 and N = 256 must be ≈ 4. The variable
//! conductivity keeps the stiffness matrix off the constant-coefficient case, and the AMG iteration count must
//! stay bounded as the mesh is refined. Prototype (release, rtol 1e-10): max errors 8.009e-4 / 2.003e-4 /
//! 5.007e-5 / 1.252e-5 K for N = 32 / 64 / 128 / 256 (observed order 2.000), CG+AMG 12 / 13 / 14 / 15 iterations.
//! Asserted: order in [1.8, 2.2], error(N = 256) < 2e-5 K, ≤ 18 iterations on every mesh.

use omp::pde::{Amg, AmgOptions, CsrMatrix, SolverOptions, cg};
use std::f64::consts::PI;

/// Assembles and solves on an N × N cell mesh; returns (max nodal error [K], CG iterations).
fn solve(nc: usize) -> (f64, usize) {
    let np = nc + 1;
    let h = 1.0 / nc as f64;
    let node = |i: usize, j: usize| i + np * j;
    let xy = |p: usize| ((p % np) as f64 * h, (p / np) as f64 * h);
    let kfun = |x: f64| 1.0 + x;
    let qfun = |x: f64, y: f64| {
        (1.0 + x) * 2.0 * PI * PI * (PI * x).sin() * (PI * y).sin() - PI * (PI * x).cos() * (PI * y).sin()
    };
    let n = np * np;
    let mut trips: Vec<(usize, usize, f64)> = Vec::with_capacity(18 * nc * nc);
    let mut rhs = vec![0.0; n];
    for j in 0..nc {
        for i in 0..nc {
            let (a, b, c, d) = (node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1));
            for tri in [[a, b, c], [a, c, d]] {
                let p: Vec<(f64, f64)> = tri.iter().map(|&v| xy(v)).collect();
                let two_area = (p[1].0 - p[0].0) * (p[2].1 - p[0].1) - (p[2].0 - p[0].0) * (p[1].1 - p[0].1);
                let area = 0.5 * two_area;
                let g = [
                    ((p[1].1 - p[2].1) / two_area, (p[2].0 - p[1].0) / two_area),
                    ((p[2].1 - p[0].1) / two_area, (p[0].0 - p[2].0) / two_area),
                    ((p[0].1 - p[1].1) / two_area, (p[1].0 - p[0].0) / two_area),
                ];
                let cx = (p[0].0 + p[1].0 + p[2].0) / 3.0;
                let ke = kfun(cx) * area;
                for r in 0..3 {
                    for s in 0..3 {
                        trips.push((tri[r], tri[s], ke * (g[r].0 * g[s].0 + g[r].1 * g[s].1)));
                    }
                    // vertex quadrature of the load (second-order accurate)
                    rhs[tri[r]] += area / 3.0 * qfun(p[r].0, p[r].1);
                }
            }
        }
    }
    let mut k = CsrMatrix::from_triplets(n, n, &trips).unwrap();
    let fixed: Vec<(usize, f64)> =
        (0..n).filter(|&p| p % np == 0 || p % np == nc || p / np == 0 || p / np == nc).map(|p| (p, 0.0)).collect();
    k.apply_dirichlet(&mut rhs, &fixed);
    // symmetric after elimination: CG applies
    let kt = k.transpose();
    let asym = k.add_scaled(1.0, &kt, -1.0).unwrap().values().iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(asym < 1e-12, "stiffness not symmetric after Dirichlet elimination: {asym:e}");
    let amg = Amg::new(&k, &AmgOptions::default()).unwrap();
    let mut t = vec![0.0; n];
    let s = cg(&k, &rhs, &mut t, &amg, &SolverOptions::new(1e-10, 200));
    assert!(s.converged, "N = {nc}: CG+AMG {:?}", s.reason);
    let err = (0..n)
        .map(|p| {
            let (x, y) = xy(p);
            (t[p] - (PI * x).sin() * (PI * y).sin()).abs()
        })
        .fold(0.0, f64::max);
    (err, s.iterations)
}

#[test]
fn pde_fe_heat_p1_mms_amg() {
    let mut errs = Vec::new();
    let mut its = Vec::new();
    for nc in [32usize, 64, 128, 256] {
        let (e, it) = solve(nc);
        errs.push(e);
        its.push(it);
    }
    println!("max nodal errors {errs:?}, CG+AMG iterations {its:?}");
    let order = (errs[2] / errs[3]).log2();
    assert!((1.8..=2.2).contains(&order), "observed order {order} between N = 128 and 256 (expected 2)");
    assert!(errs[3] < 2e-5, "error on N = 256: {} K", errs[3]);
    assert!(its.iter().all(|&i| i <= 18), "AMG iterations {its:?} (bound 18)");
}

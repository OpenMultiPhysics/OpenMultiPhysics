//! RBF interpolation (Wendland C2, compact support, linear polynomial augmentation): the
//! interpolant reproduces the data, is exact for linear fields at scattered points, and converges
//! on a smooth function when the data are refined.
//!
//! Reference: f = sin(x + y) cos(z) + x y z on the unit cube, grids of 4^3, 6^3 and 8^3 points,
//! support radius 1 (fixed), maximum error at 300 pseudo-random points. Wendland C2 interpolation of
//! a smooth function converges at least with h^2: the error must fall monotonically and by a factor
//! of at least 4 from the 4^3 to the 8^3 grid (h shrinks by 7/3).

use omp::post3d::rbf::{Kernel, Poly, RbfInterpolator};
use omp::post3d::unit_hash;

fn f(p: [f64; 3]) -> f64 {
    (p[0] + p[1]).sin() * p[2].cos() + p[0] * p[1] * p[2]
}

fn grid(n: usize) -> Vec<[f64; 3]> {
    let mut v = Vec::new();
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                let s = (n - 1) as f64;
                v.push([i as f64 / s, j as f64 / s, k as f64 / s]);
            }
        }
    }
    v
}

fn test_points() -> Vec<[f64; 3]> {
    (0..300)
        .map(|i| [0.03 + 0.94 * unit_hash(5, i, 0), 0.03 + 0.94 * unit_hash(5, i, 1), 0.03 + 0.94 * unit_hash(5, i, 2)])
        .collect()
}

#[test]
fn wendland_c2_converges_and_reproduces_data() {
    let tp = test_points();
    let mut errs = Vec::new();
    for n in [4usize, 6, 8] {
        let pts = grid(n);
        let vals: Vec<f64> = pts.iter().map(|p| f(*p)).collect();
        let rbf = RbfInterpolator::fit(&pts, &[vals.clone()], Kernel::WendlandC2, 1.0, Poly::Linear).unwrap();
        // interpolation property
        let at_nodes = pts.iter().zip(&vals).map(|(p, v)| (rbf.eval_scalar(*p) - v).abs()).fold(0.0, f64::max);
        assert!(at_nodes < 1e-7, "n={n}: data residual {at_nodes:e}");
        let e = tp.iter().map(|p| (rbf.eval_scalar(*p) - f(*p)).abs()).fold(0.0, f64::max);
        errs.push(e);
    }
    assert!(errs[0] > errs[1] && errs[1] > errs[2], "errors {errs:?}");
    assert!(errs[2] < errs[0] / 4.0, "errors {errs:?}");
    assert!(errs[2] < 1e-2, "errors {errs:?}");
}

#[test]
fn linear_field_at_scattered_points_is_exact_and_vectors_work() {
    let pts: Vec<[f64; 3]> = (0..120).map(|i| [unit_hash(9, i, 0), unit_hash(9, i, 1), unit_hash(9, i, 2)]).collect();
    let lin = |p: [f64; 3]| 1.0 + 2.0 * p[0] - p[1] + 3.0 * p[2];
    let cols =
        vec![pts.iter().map(|p| lin(*p)).collect::<Vec<f64>>(), pts.iter().map(|p| p[0] * 2.0).collect::<Vec<f64>>()];
    for kernel in [Kernel::WendlandC2, Kernel::WendlandC4, Kernel::Polyharmonic] {
        let radius = if kernel.compact() { 0.6 } else { 1.0 };
        let rbf = RbfInterpolator::fit(&pts, &cols, kernel, radius, Poly::Linear).unwrap();
        assert_eq!(rbf.n_comp(), 2);
        for i in 0..40 {
            let x = [0.1 + 0.8 * unit_hash(3, i, 0), 0.1 + 0.8 * unit_hash(3, i, 1), 0.1 + 0.8 * unit_hash(3, i, 2)];
            let v = rbf.eval(x);
            assert!((v[0] - lin(x)).abs() < 1e-8, "{kernel:?}: {} vs {}", v[0], lin(x));
            assert!((v[1] - 2.0 * x[0]).abs() < 1e-8);
        }
    }
    // duplicate centres make the system singular: reported, not silently wrong
    let dup = vec![[0.0; 3], [0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    assert!(RbfInterpolator::fit(&dup, &[vec![1.0; 5]], Kernel::Gaussian, 1.0, Poly::None).is_err());
}

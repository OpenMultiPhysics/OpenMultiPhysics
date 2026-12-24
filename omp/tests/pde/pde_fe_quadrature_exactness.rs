//! Quadrature rules of `omp::pde::quad` integrate every monomial up to their degree exactly on the
//! reference triangle and tetrahedron: ∫ x^p y^q = p! q! / (p + q + 2)!, ∫ x^p y^q z^r =
//! p! q! r! / (p + q + r + 3)! (Stroud 1971). Tolerance 1e-13: the hard-coded Dunavant weights carry
//! 15 significant digits.

use crate::common::assert_abs_below;
use omp::pde::quad::{segment, tetrahedron, triangle};

fn fact(n: usize) -> f64 {
    (1..=n).map(|k| k as f64).product()
}

#[test]
fn pde_fe_quadrature_exactness() {
    for deg in 1..=9 {
        let q = segment(deg);
        for p in 0..=deg {
            let num: f64 = q.pts.iter().zip(&q.w).map(|(x, w)| w * x[0].powi(p as i32)).sum();
            assert_abs_below(num, 1.0 / (p as f64 + 1.0), 1e-14, &format!("segment deg {deg} x^{p}"));
        }
    }
    for deg in 1..=10 {
        let q = triangle(deg);
        assert!(q.w.iter().all(|&w| w > 0.0), "triangle rule {deg} has a non-positive weight");
        for p in 0..=deg {
            for r in 0..=(deg - p) {
                let exact = fact(p) * fact(r) / fact(p + r + 2);
                let num: f64 = q.pts.iter().zip(&q.w).map(|(x, w)| w * x[0].powi(p as i32) * x[1].powi(r as i32)).sum();
                assert_abs_below(num, exact, 1e-13, &format!("triangle deg {deg} x^{p} y^{r}"));
            }
        }
    }
    for deg in 1..=7 {
        let q = tetrahedron(deg);
        assert!(q.w.iter().all(|&w| w > 0.0));
        for p in 0..=deg {
            for r in 0..=(deg - p) {
                for s in 0..=(deg - p - r) {
                    let exact = fact(p) * fact(r) * fact(s) / fact(p + r + s + 3);
                    let num: f64 = q
                        .pts
                        .iter()
                        .zip(&q.w)
                        .map(|(x, w)| w * x[0].powi(p as i32) * x[1].powi(r as i32) * x[2].powi(s as i32))
                        .sum();
                    assert_abs_below(num, exact, 1e-13, &format!("tetrahedron deg {deg}"));
                }
            }
        }
    }
}

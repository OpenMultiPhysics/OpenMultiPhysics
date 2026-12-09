//! S2S view factors of a closed box by BVH ray casting: summation `Σ_j F_ij = 1`, reciprocity
//! `A_i F_ij = A_j F_ji`, agreement with the closed forms, and the exactness of the enforcement.
//!
//! Box 1 × 2 × 3 m, 6 faces. Every cosine-weighted ray leaves the closed box and hits exactly one face, so the
//! raw row sums are 1 up to rays slipping through shared edges (`f_env < 2e-3`). The raw Halton / Monte-Carlo
//! estimate with 2e5 rays per face has a standard error `√(F(1 − F)/N) ≤ 1e-3`: reciprocity of the raw
//! estimate holds to 1.5 % of the largest exchange area, the closed-form factors (opposite faces: Howell C-11;
//! adjacent faces: C-14) to 4e-3 absolute (four standard errors). After `enforce_reciprocity(true)`
//! reciprocity and summation hold to rounding error (1e-10).

use omp::radiation::*;

#[test]
fn s2s_view_factors_reciprocity_and_summation() {
    let l = [1.0, 2.0, 3.0];
    let scene = Scene::new(&box_surfaces(l, [0.8; 6], [0.5; 6])).unwrap();
    let mut vf = view_factors_raycast(&scene, 200_000);
    let exact = box_view_factors(l);
    for i in 0..6 {
        assert!((vf.area[i] - exact.area[i]).abs() < 1e-12, "area {i}: {} vs {}", vf.area[i], exact.area[i]);
        let s = vf.row_sum(i);
        assert!((s - 1.0).abs() < 2e-3 && vf.f_env[i] < 2e-3, "row {i}: sum {s}, env {}", vf.f_env[i]);
        for j in 0..6 {
            let (a, b) = (vf.get(i, j), exact.get(i, j));
            assert!((a - b).abs() < 4e-3, "F[{i}][{j}] = {a} vs closed form {b}");
        }
    }
    // exact closed forms are themselves reciprocal and closed
    assert!(exact.reciprocity_error() < 1e-12, "closed forms: {}", exact.reciprocity_error());
    for i in 0..6 {
        assert!((exact.row_sum(i) - 1.0).abs() < 1e-12, "closed form row {i}: {}", exact.row_sum(i));
    }
    let raw_err = vf.reciprocity_error();
    assert!(raw_err < 1.5e-2, "raw reciprocity error {raw_err}");
    assert!(vf.is_closed(0.01));
    vf.enforce_reciprocity(true);
    assert!(vf.reciprocity_error() < 1e-10, "enforced reciprocity error {}", vf.reciprocity_error());
    for i in 0..6 {
        assert!((vf.row_sum(i) - 1.0).abs() < 1e-10, "enforced row {i}: {}", vf.row_sum(i));
        for j in 0..6 {
            assert!((vf.get(i, j) - exact.get(i, j)).abs() < 4e-3, "enforced F[{i}][{j}]");
        }
    }
}

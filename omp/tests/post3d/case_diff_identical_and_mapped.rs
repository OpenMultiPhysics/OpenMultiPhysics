//! Case difference: identical cases give exactly zero, an offset gives the offset in every norm, and
//! the same smooth field on two different meshes differs by the mapping error only (zero for a
//! linear field).

use crate::util::*;
use omp::post3d::case_diff::{diff_field, same_mesh};
use omp::post3d::mapper::MapMethod;

#[test]
fn identical_cases_have_zero_difference() {
    let a = mesh_a();
    let f = nodal(&a, smooth);
    let r = diff_field("T", &a, &f, &a.clone(), &f.clone(), None).unwrap();
    assert!(r.same_mesh && r.method == "direct");
    assert!(r.diff.iter().all(|d| *d == 0.0));
    assert_eq!((r.l1, r.l2, r.linf, r.rel_l2), (0.0, 0.0, 0.0, 0.0));

    // constant offset 2: every norm equals 2, the relative norm is 2 / ||f||_2
    let g: Vec<f64> = f.iter().map(|v| v - 2.0).collect();
    let r = diff_field("T", &a, &f, &a, &g, None).unwrap();
    assert!((r.l1 - 2.0).abs() < 1e-12 && (r.l2 - 2.0).abs() < 1e-12 && (r.linf - 2.0).abs() < 1e-12);
    assert!(r.rel_l2 > 0.0 && r.rel_l2 < 2.0);
    assert!((r.max_value - 2.0).abs() < 1e-12);
}

#[test]
fn different_meshes_are_mapped_before_the_difference() {
    let (a, b) = (mesh_a(), mesh_b());
    assert!(!same_mesh(&a, &b));
    // same linear field on both meshes: consistent mapping is exact
    let fa = nodal(&a, lin);
    let fb = nodal(&b, lin);
    let r = diff_field("T", &a, &fa, &b, &fb, None).unwrap();
    assert!(!r.same_mesh && r.method == "consistent" && r.n_outside == 0);
    assert!(r.linf < 1e-12, "linear field, consistent: {:e}", r.linf);
    let r = diff_field("T", &a, &fa, &b, &fb, Some(MapMethod::ConservativeL2)).unwrap();
    assert!(r.linf < 1e-8, "linear field, L2: {:e}", r.linf);

    // smooth field: the difference is the interpolation error of mesh B, small and nonzero
    let fa = nodal(&a, smooth);
    let fb = nodal(&b, smooth);
    let r = diff_field("T", &a, &fa, &b, &fb, None).unwrap();
    assert!(r.linf > 1e-5 && r.linf < 0.15, "interpolation error {:e}", r.linf);
    assert!(r.rel_l2 < 0.05, "relative L2 {}", r.rel_l2);
    // a real change (offset on B) is found with the right size
    let fb2: Vec<f64> = fb.iter().map(|v| v + 1.0).collect();
    let r2 = diff_field("T", &a, &fa, &b, &fb2, None).unwrap();
    assert!((r2.l1 - 1.0).abs() < 0.05, "mean |diff| {}", r2.l1);
}

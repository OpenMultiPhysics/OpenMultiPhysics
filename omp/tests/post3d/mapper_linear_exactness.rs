//! Consistent (shape-function) mapping reproduces a linear field exactly on a non-matching mesh,
//! the L2 conservative projection does too (a linear field lies in the target space), RBF mapping
//! with linear augmentation as well; nearest-node mapping is only first-order accurate.
//!
//! Reference: f = 2 + x - 3y + z/2, |grad f| = sqrt(10.25).

use crate::util::*;
use omp::post3d::mapper::{map_nodal, MapMethod};

#[test]
fn linear_fields_are_reproduced_by_consistent_mappings() {
    let (a, b) = (mesh_a(), mesh_b());
    let f = nodal(&a, lin);
    let exact: Vec<f64> = nodal(&b, lin);
    let maxerr = |v: &[f64]| v.iter().zip(&exact).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);

    let c = map_nodal(&a, &f, &b, MapMethod::Consistent, None).unwrap();
    assert_eq!(c.n_outside, 0, "all nodes of B lie in A (same box)");
    assert!(maxerr(&c.values) < 1e-12, "consistent {:e}", maxerr(&c.values));

    let l2 = map_nodal(&a, &f, &b, MapMethod::ConservativeL2, None).unwrap();
    assert!(maxerr(&l2.values) < 1e-9, "L2 projection {:e}", maxerr(&l2.values));

    let r = map_nodal(&a, &f, &b, MapMethod::Rbf, Some(1.0)).unwrap();
    assert!(maxerr(&r.values) < 1e-8, "RBF {:e}", maxerr(&r.values));

    let n = map_nodal(&a, &f, &b, MapMethod::Nearest, None).unwrap();
    let h = 0.7; // longest edge of mesh A with jitter
    assert!(maxerr(&n.values) < 10.25f64.sqrt() * h, "nearest {:e}", maxerr(&n.values));
    assert!(maxerr(&n.values) > 1e-3, "nearest is not exact");

    // a constant field is preserved by every method, also the lumped conservative one
    let one = vec![3.25; a.n_nodes()];
    for m in [MapMethod::Consistent, MapMethod::ConservativeLumped, MapMethod::ConservativeL2, MapMethod::Nearest] {
        let r = map_nodal(&a, &one, &b, m, None).unwrap();
        assert!(r.values.iter().all(|v| (v - 3.25).abs() < 1e-9), "{:?}", m);
    }
}

//! Conservative supermesh mapping between two non-matching tetrahedral meshes of the unit cube
//! conserves the integral of a smooth nodal field and of a cell field to round-off.
//!
//! Reference: the supermesh of two meshes that fill the same box has the volume of the box; for a
//! P1 field the load vector b_a = int phi_a f dV sums to int f dV exactly (products of two linear
//! functions are integrated exactly on every intersection tet), so both the lumped and the L2
//! projection preserve the integral. Tolerance 1e-11 (the requirement is 1e-10): round-off of the
//! clipping and summation only.

use crate::util::*;
use omp::post3d::mapper::{MapMethod, Supermesh, map_nodal};

#[test]
fn supermesh_fills_the_box_and_conserves_integrals() {
    let a = mesh_a();
    let b = mesh_b();
    assert!(rel(a.volume(), 1.0) < 1e-12 && rel(b.volume(), 1.0) < 1e-12);
    let sm = Supermesh::build(&a, &b);
    assert!(sm.n_pairs() > a.n_tets(), "meshes are non-matching: every tet overlaps several");
    assert!(rel(sm.volume(), 1.0) < 1e-11, "supermesh volume {}", sm.volume());
    assert!(sm.uncovered_src_volume() < 1e-11 && sm.uncovered_dst_volume() < 1e-11);

    let f = nodal(&a, smooth);
    for method in [MapMethod::ConservativeLumped, MapMethod::ConservativeL2] {
        let r = map_nodal(&a, &f, &b, method, None).unwrap();
        assert!(
            r.rel_conservation_error < 1e-11,
            "{:?}: relative integral error {:e}",
            method,
            r.rel_conservation_error
        );
        assert!(r.integral_src.abs() > 0.5, "the integral is not trivially zero");
        // and back again: still conserved
        let back = map_nodal(&b, &r.values, &a, method, None).unwrap();
        assert!(
            rel(back.integral_dst, r.integral_src) < 1e-11,
            "{:?}: round trip {:e}",
            method,
            rel(back.integral_dst, r.integral_src)
        );
    }

    // cell (piecewise constant) field: sum V_ij q_i is preserved
    let cen = a.element_centroids();
    let q: Vec<f64> = cen.iter().map(|p| smooth(*p)).collect();
    let qb = sm.map_cell(&q, 0.0);
    let int_a: f64 = a.volumes().iter().zip(&q).map(|(v, q)| v * q).sum();
    let int_b: f64 = sm.covered_dst().iter().zip(&qb).map(|(v, q)| v * q).sum();
    assert!(rel(int_b, int_a) < 1e-11, "cell integral {int_b} vs {int_a}");
}

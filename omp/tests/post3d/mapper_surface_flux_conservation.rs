//! Surface flux mapping between the non-matching top faces (z = 1) of two meshes of the unit cube:
//! the total flux int q dA is preserved to round-off, for a linear flux (exact value 2.5 W) and for a
//! non-polynomial one, in the nodal (consistent load) and the per-triangle forms.
//!
//! Reference: q(x, y) = 1 + x + 2y integrates to 1 + 1/2 + 1 = 2.5 over the unit square.

use crate::util::*;
use omp::post3d::mapper::{Orient, SurfMesh, SurfOpts, SurfSupermesh};

fn top(m: &omp::post3d::TetMesh) -> SurfMesh {
    SurfMesh::from_boundary(m, &|c, n| (c[2] - 1.0).abs() < 1e-9 && n[2] > 0.9)
}

#[test]
fn surface_flux_is_conserved_between_nonmatching_faces() {
    let (a, b) = (mesh_a(), mesh_b());
    let (sa, sb) = (top(&a), top(&b));
    assert!(sa.tris.len() == 4 * 3 * 2 && sb.tris.len() == 6 * 5 * 2);
    assert!(rel(sa.area(), 1.0) < 1e-12 && rel(sb.area(), 1.0) < 1e-12);
    let opts = SurfOpts { dist_tol: 1e-9, min_cos: 0.99, orient: Orient::Same };
    let ss = SurfSupermesh::build(&sa, &sb, &opts);
    assert!(ss.n_pairs() > sa.tris.len());
    assert!(ss.uncovered_src_area() < 1e-12);

    // linear flux density: exact total 2.5
    let q: Vec<f64> = a.nodes.iter().map(|p| 1.0 + p[0] + 2.0 * p[1]).collect();
    let load = ss.nodal_load(&sa, &sb, &q);
    let total: f64 = load.iter().sum();
    assert!(rel(total, 2.5) < 1e-12, "total {total}");

    // non-polynomial flux density: preserved to round-off
    let q2: Vec<f64> = a.nodes.iter().map(|p| (3.0 * p[0]).sin() * p[1] + p[0] * p[0]).collect();
    let want = sa.integrate_nodal(&q2);
    let got: f64 = ss.nodal_load(&sa, &sb, &q2).iter().sum();
    assert!(rel(got, want) < 1e-12, "nonlinear flux {got} vs {want}");
    // nodal loads outside the target face are zero
    let on_face: std::collections::HashSet<u32> = sb.tris.iter().flatten().copied().collect();
    for (i, l) in ss.nodal_load(&sa, &sb, &q2).iter().enumerate() {
        if !on_face.contains(&(i as u32)) {
            assert_eq!(*l, 0.0);
        }
    }

    // per-triangle forms: extensive (force) and intensive (pressure)
    let areas = sa.areas();
    let f_tri: Vec<f64> = (0..sa.tris.len()).map(|i| 10.0 + i as f64).collect();
    let f_dst = ss.map_extensive(&f_tri);
    assert!(rel(f_dst.iter().sum::<f64>(), f_tri.iter().sum::<f64>()) < 1e-12);
    let p_tri: Vec<f64> = (0..sa.tris.len()).map(|i| 1e5 * (1.0 + 0.01 * i as f64)).collect();
    let p_dst = ss.map_intensive(&p_tri);
    let int_src: f64 = p_tri.iter().zip(&areas).map(|(p, a)| p * a).sum();
    let int_dst: f64 = p_dst.iter().zip(&sb.areas()).map(|(p, a)| p * a).sum();
    assert!(rel(int_dst, int_src) < 1e-12, "force {int_dst} vs {int_src}");

    // opposite orientation finds nothing on the same-facing faces
    let none = SurfSupermesh::build(&sa, &sb, &SurfOpts { orient: Orient::Opposite, ..opts });
    assert_eq!(none.n_pairs(), 0);
}

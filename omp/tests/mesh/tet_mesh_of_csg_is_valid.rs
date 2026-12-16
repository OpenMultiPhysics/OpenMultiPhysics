//! Mesher check: tet mesh of csg is valid.

use crate::common::*;

#[test]
fn tet_mesh_of_csg_is_valid() {
    let p = part(
        PartDim::Solid,
        vec![
            u(Shape::Box { center: [0.0; 3], size: [0.2, 0.1, 0.1], rot: [0.0; 3] }),
            s(Shape::Cylinder { a: [0.0, 0.0, -0.1], b: [0.0, 0.0, 0.1], r: 0.03 }),
        ],
    );
    let t = Instant::now();
    let m = fe::mesh(&p, &MeshParams { shape: ElemShape::Tet4, size: 0.02, min_size: 0.006, growth: 1.4 }).unwrap();
    println!("tet mesh: {} in {:?}", m.stats(), t.elapsed());
    let mut vol = 0.0;
    for e in &m.elems {
        let v =
            tet_volume(m.nodes[e[0] as usize], m.nodes[e[1] as usize], m.nodes[e[2] as usize], m.nodes[e[3] as usize]);
        assert!(v > 0.0, "inverted tetrahedron");
        vol += v;
    }
    let exact = 0.2 * 0.1 * 0.1 - std::f64::consts::PI * 0.03f64.powi(2) * 0.1;
    assert!((vol - exact).abs() / exact < 0.015, "volume {vol} vs {exact}");
    // the hole surface is resolved: boundary nodes lie on the geometry
    let solid = fe::geom::Solid::new(&p.features).unwrap();
    let worst =
        m.nodes.iter().zip(&m.boundary).filter(|(_, b)| **b).map(|(x, _)| solid.sdf(*x).abs()).fold(0.0, f64::max);
    assert!(worst < 1e-3, "boundary node off the surface by {worst}");
}

//! Mesher check: a plate with a hole meshed with elements as large as the hole (the jagged,
//! spiky boundary of an unresolved geometry) is refined automatically towards the boundary until
//! the surface nodes lie on the true surface; a hexahedral mesh, which cannot be graded, is
//! reported as jagged with a suggested element size.

mod common;
use common::*;

fn plate() -> FePart {
    part(
        PartDim::Solid,
        vec![
            u(Shape::Box { center: [0.0, 0.0, 0.0], size: [1.0, 1.0, 0.25], rot: [0.0; 3] }),
            s(Shape::Cylinder { a: [0.0, 0.0, -0.2], b: [0.0, 0.0, 0.2], r: 0.18 }),
        ],
    )
}

#[test]
fn mesh_boundary_not_jagged() {
    let coarse = MeshParams { shape: ElemShape::Tet4, size: 0.2, min_size: 0.2, growth: 1.3 };
    let m = fe::mesh(&plate(), &coarse).unwrap();
    eprintln!("tet: jagged {:.4}, {} elements, warnings {:?}", m.jagged, m.elems.len(), m.warnings);
    assert!(m.jagged <= omp::fe::mesh3d::JAGGED_FRACTION, "still jagged: {}", m.jagged);
    assert!(m.warnings.iter().any(|w| w.contains("refined automatically")), "{:?}", m.warnings);
    // all elements valid
    for e in &m.elems {
        let p: Vec<[f64; 3]> = e.iter().take(4).map(|i| m.nodes[*i as usize]).collect();
        assert!(tet_volume(p[0], p[1], p[2], p[3]) > 0.0);
    }
    let hex = MeshParams { shape: ElemShape::Hex8, size: 0.2, min_size: 0.2, growth: 1.3 };
    let mh = fe::mesh(&plate(), &hex).unwrap();
    eprintln!("hex: jagged {:.4}, warnings {:?}", mh.jagged, mh.warnings);
    if mh.jagged > omp::fe::mesh3d::JAGGED_FRACTION {
        assert!(mh.warnings.iter().any(|w| w.contains("jagged boundary")), "{:?}", mh.warnings);
    }
}

//! Mesher check: graded line mesh.

use crate::common::*;

#[test]
fn graded_line_mesh() {
    let p = part(PartDim::Line, vec![u(Shape::Line { a: [0.0; 3], b: [1.0, 0.0, 0.0] })]);
    let m = fe::mesh(&p, &MeshParams { shape: ElemShape::Seg2, size: 0.1, min_size: 0.01, growth: 1.5 }).unwrap();
    let lens: Vec<f64> =
        m.elems.iter().map(|e| (m.nodes[e[1] as usize][0] - m.nodes[e[0] as usize][0]).abs()).collect();
    assert!(lens.iter().cloned().fold(f64::INFINITY, f64::min) < 0.02);
    assert!(lens.iter().cloned().fold(0.0, f64::max) <= 0.1 + 1e-9);
}

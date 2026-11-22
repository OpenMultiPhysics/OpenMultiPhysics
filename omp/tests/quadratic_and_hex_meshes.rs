//! Mesher check: quadratic and hex meshes.

mod common;
use common::*;

#[test]
fn quadratic_and_hex_meshes() {
    let p = part(PartDim::Solid, vec![u(Shape::Sphere { center: [0.0; 3], r: 0.1 })]);
    let m10 = fe::mesh(&p, &MeshParams { shape: ElemShape::Tet10, size: 0.04, min_size: 0.04, growth: 1.3 }).unwrap();
    assert!(m10.elems.iter().all(|e| e.len() == 10));
    let m8 = fe::mesh(&p, &MeshParams { shape: ElemShape::Hex8, size: 0.03, min_size: 0.03, growth: 1.3 }).unwrap();
    assert!(m8.elems.len() > 50);
    let m20 = fe::mesh(&p, &MeshParams { shape: ElemShape::Hex20, size: 0.05, min_size: 0.05, growth: 1.3 }).unwrap();
    assert!(m20.elems.iter().all(|e| e.len() == 20));
}

//! Mesher check: shell with hole meshes quickly.

use crate::common::*;

#[test]
fn shell_with_hole_meshes_quickly() {
    let p = part(
        PartDim::Shell,
        vec![
            u(Shape::Rect { center: [0.2, 0.1], size: [0.4, 0.2], angle: 0.0 }),
            s(Shape::Circle { center: [0.2, 0.1], r: 0.05 }),
        ],
    );
    let t = Instant::now();
    let m = fe::mesh(&p, &MeshParams { shape: ElemShape::Quad4, size: 0.03, min_size: 0.01, growth: 1.3 }).unwrap();
    println!("shell: {} in {:?}", m.stats(), t.elapsed());
    assert!(t.elapsed().as_secs_f64() < 5.0);
    let area: f64 = (0..m.elems.len()).map(|e| m.elem_area(e)).sum();
    let exact = 0.08 - std::f64::consts::PI * 0.0025;
    assert!((area - exact).abs() / exact < 0.03, "area {area} vs {exact}");
}

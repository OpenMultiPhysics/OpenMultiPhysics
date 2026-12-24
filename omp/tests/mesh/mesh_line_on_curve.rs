//! Mesher check (lines): the nodes of an arc (270°, r 0.3) and of a helix (3 turns, r 0.3, pitch
//! 0.1), and the mid nodes of 3-node elements on them, lie exactly on the curve (they were
//! interpolated on a polyline of 2° / 5° chords: up to 1.3e-3 off the radius), and the elements
//! have nearly equal length.

use crate::common::*;

#[test]
fn mesh_line_on_curve() {
    let r = 0.3;
    for (name, sh) in [
        ("arc", Shape::Arc { center: [0.0; 3], start: [r, 0.0, 0.0], axis: [0.0, 0.0, 1.0], angle: 270.0 }),
        ("helix", Shape::Helix { center: [0.0; 3], axis: [0.0, 0.0, 1.0], radius: r, pitch: 0.1, turns: 3.0 }),
    ] {
        for shape in [ElemShape::Seg2, ElemShape::Seg3] {
            let p = part(PartDim::Line, vec![u(sh.clone())]);
            let m = fe::mesh(&p, &MeshParams { shape, size: 0.05, min_size: 0.05, growth: 1.3 }).unwrap();
            let off = m.nodes.iter().map(|x| ((x[0] * x[0] + x[1] * x[1]).sqrt() - r).abs()).fold(0.0, f64::max);
            let lens: Vec<f64> =
                m.elems.iter().map(|e| fe::geom::dist(m.nodes[e[0] as usize], m.nodes[e[1] as usize])).collect();
            let (lo, hi) = lens.iter().fold((f64::INFINITY, 0.0f64), |a, l| (a.0.min(*l), a.1.max(*l)));
            println!(
                "{name} {shape:?}: {} elements, nodes off the radius ≤ {off:.2e}, element lengths {lo:.5}…{hi:.5}",
                m.elems.len()
            );
            assert!(off < 1e-12, "{name} {shape:?}: node {off:.2e} off the curve");
            assert!(hi / lo < 1.001, "{name} {shape:?}: uneven elements");
            if shape == ElemShape::Seg3 {
                // the mid node halfway along the arc between the end nodes
                for e in &m.elems {
                    let (a, b, c) = (m.nodes[e[0] as usize], m.nodes[e[1] as usize], m.nodes[e[2] as usize]);
                    assert_abs_below(
                        fe::geom::dist(a, c),
                        fe::geom::dist(c, b),
                        1e-9,
                        &format!("{name}: mid node distance to the two end nodes"),
                    );
                }
            }
        }
    }
}

//! Mesher check (shells): boundary nodes of triangle and quad meshes of curved outlines lie on the
//! outline. A disc (Tri3, Quad4, Quad8 at R/5, R/10, R/20): every boundary node, mid-side nodes
//! of the 8-node quads included, on the circle; every element positively oriented; the area
//! error of the polygon converges at second order (the error at R/20 below a tenth of that at
//! R/5; nodes off the circle gave first order). A plate with a hole and a plate with a rounded
//! corner (Tri3, Quad4): nodes on the sides, the hole and the fillet, sharp corners kept (every
//! boundary edge on one piece of the outline). A brush painted on the hole with a radius of one
//! element size selects exactly the hole edges and their nodes.

use crate::common::*;
use std::f64::consts::PI;

fn area2(m: &fe::Mesh) -> (f64, usize) {
    let tri =
        |a: [f64; 3], b: [f64; 3], c: [f64; 3]| 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
    let mut a = 0.0;
    let mut bad = 0;
    for e in &m.elems {
        let p = |k: usize| m.nodes[e[k] as usize];
        let parts = if m.shape.linear() == ElemShape::Tri3 {
            vec![tri(p(0), p(1), p(2))]
        } else {
            vec![tri(p(0), p(1), p(2)), tri(p(0), p(2), p(3)), tri(p(0), p(1), p(3)), tri(p(1), p(2), p(3))]
        };
        if parts.iter().any(|x| *x <= 0.0) {
            bad += 1;
        }
        a += parts[0] + if parts.len() > 1 { parts[1] } else { 0.0 };
    }
    (a, bad)
}

fn off(m: &fe::Mesh, surf: &dyn Fn([f64; 3]) -> f64) -> f64 {
    m.nodes.iter().zip(&m.boundary).filter(|(_, b)| **b).map(|(x, _)| surf(*x).abs()).fold(0.0, f64::max)
}

#[test]
fn mesh2d_outline_conforming() {
    let r = 0.5;
    let disc = part(PartDim::Shell, vec![u(Shape::Circle { center: [0.0, 0.0], r })]);
    let circ = |x: [f64; 3]| (x[0] * x[0] + x[1] * x[1]).sqrt() - r;
    for shape in [ElemShape::Tri3, ElemShape::Quad4, ElemShape::Quad8] {
        let mut err = vec![];
        for h in [0.1, 0.05, 0.025] {
            let m = fe::mesh(&disc, &MeshParams { shape, size: h, min_size: h, growth: 1.3 }).unwrap();
            let (a, bad) = area2(&m);
            let d = off(&m, &circ);
            err.push((a / (PI * r * r) - 1.0).abs());
            println!(
                "disc {shape:?} h {h}: {} elements, boundary nodes off ≤ {d:.2e}, area error {:.3e}, {bad} inverted",
                m.elems.len(),
                err[err.len() - 1]
            );
            assert!(d < 1e-12, "{shape:?} h {h}: boundary node {d:.3e} off the circle");
            assert_eq!(bad, 0, "{shape:?} h {h}: inverted elements");
            assert!(m.face_patch.iter().all(|k| *k != u32::MAX), "{shape:?} h {h}: boundary edge off the outline");
        }
        assert!(err[2] < err[0] / 10.0, "{shape:?}: area error {err:?} not second order");
    }
    // plate 1 × 0.5 with a hole (r 0.12 at (0.1, 0)); plate with a rounded corner (r 0.1)
    let hole = part(
        PartDim::Shell,
        vec![
            u(Shape::Rect { center: [0.0, 0.0], size: [1.0, 0.5], angle: 0.0 }),
            s(Shape::Circle { center: [0.1, 0.0], r: 0.12 }),
        ],
    );
    let hole_s = |x: [f64; 3]| {
        [x[0].abs() - 0.5, x[1].abs() - 0.25, ((x[0] - 0.1).powi(2) + x[1] * x[1]).sqrt() - 0.12]
            .iter()
            .map(|v| v.abs())
            .fold(f64::INFINITY, f64::min)
    };
    let fillet = part(
        PartDim::Shell,
        vec![
            u(Shape::Rect { center: [0.0, 0.0], size: [1.0, 0.5], angle: 0.0 }),
            s(Shape::Rect { center: [0.45, 0.2], size: [0.1, 0.1], angle: 0.0 }),
            u(Shape::Circle { center: [0.4, 0.15], r: 0.1 }),
        ],
    );
    let fillet_s = |x: [f64; 3]| {
        [x[0] + 0.5, 0.5 - x[0], x[1] + 0.25, 0.25 - x[1], ((x[0] - 0.4).powi(2) + (x[1] - 0.15).powi(2)).sqrt() - 0.1]
            .iter()
            .map(|v| v.abs())
            .fold(f64::INFINITY, f64::min)
    };
    let cases: [(&str, &FePart, &dyn Fn([f64; 3]) -> f64, f64); 2] = [
        ("plate with hole", &hole, &hole_s, 0.5 - PI * 0.0144),
        ("rounded corner", &fillet, &fillet_s, 0.5 - 0.01 + PI * 0.01 / 4.0),
    ];
    for (name, p, surf, exact) in cases {
        for shape in [ElemShape::Tri3, ElemShape::Quad4] {
            let h = 0.05;
            let m = fe::mesh(p, &MeshParams { shape, size: h, min_size: h, growth: 1.3 }).unwrap();
            let (a, bad) = area2(&m);
            let d = off(&m, surf);
            println!(
                "{name} {shape:?}: {} elements, boundary nodes off ≤ {d:.2e}, area {:+.3} %, {bad} inverted",
                m.elems.len(),
                100.0 * (a / exact - 1.0)
            );
            assert!(d < 1e-12, "{name} {shape:?}: boundary node {d:.3e} off the outline");
            assert_eq!(bad, 0, "{name} {shape:?}: inverted elements");
            assert!(m.face_patch.iter().all(|k| *k != u32::MAX), "{name} {shape:?}: boundary edge across a corner");
            assert!(rel(a, exact) < 0.005, "{name} {shape:?}: area {a} vs {exact}");
        }
    }
    // the hole edges by a brush of one element size
    for shape in [ElemShape::Tri3, ElemShape::Quad4] {
        let h = 0.05;
        let m = fe::mesh(&hole, &MeshParams { shape, size: h, min_size: h, growth: 1.3 }).unwrap();
        let on_hole = |i: u32| {
            let x = m.nodes[i as usize];
            (((x[0] - 0.1).powi(2) + x[1] * x[1]).sqrt() - 0.12).abs() < 1e-9
        };
        let pts: Vec<[f64; 3]> = (0..720)
            .map(|k| {
                let t = (k as f64 * 0.5).to_radians();
                [0.1 + 0.12 * t.cos(), 0.12 * t.sin(), 0.0]
            })
            .collect();
        let area =
            fe::Area { name: "hole".into(), sel: vec![fe::Selector::Paint { pts, radius: h }], surface_only: true };
        let (nodes, edges) = m.select_area(&area, PartDim::Shell);
        let all = m.bfaces.iter().filter(|f| f.nodes[..2].iter().all(|n| on_hole(*n))).count();
        let wrong = nodes.iter().filter(|n| !on_hole(**n)).count();
        println!("hole edges {shape:?}: {} selected of {all}, {wrong} nodes off the hole", edges.len());
        assert_eq!(edges.len(), all, "{shape:?}: hole edges");
        assert_eq!(wrong, 0, "{shape:?}: nodes off the hole selected");
    }
}

//! Periodic node and facet pairing under a translation and a rotation.
//!
//! A hexahedral lattice box [-0.1, 0.1] x [-0.05, 0.05]^2 with spacing 0.025 has 5 x 5 nodes and 4 x 4
//! facets on each x face, which map onto each other under the translation (0.2, 0, 0). A polar
//! quadrilateral sector (r in [1, 2], 0..90 deg) maps its edge at 0 deg onto its edge at 90 deg by the
//! rotation of 90 deg about the z axis. A wrong offset is reported with the unmatched node.

use crate::common::*;
use omp::fe::periodic::{PeriodicSpec, PeriodicTransform, match_periodic};

fn plane_x(x: f64) -> Vec<Selector> {
    vec![Selector::Plane { point: [x, 0.0, 0.0], normal: [1.0, 0.0, 0.0], tol: 1e-9 }]
}

fn sector(nr: usize, nt: usize) -> fe::Mesh {
    let mut nodes = vec![];
    for j in 0..=nt {
        for i in 0..=nr {
            let r = 1.0 + i as f64 / nr as f64;
            let t = std::f64::consts::FRAC_PI_2 * j as f64 / nt as f64;
            nodes.push([r * t.cos(), r * t.sin(), 0.0]);
        }
    }
    let id = |i: usize, j: usize| (j * (nr + 1) + i) as u32;
    let mut elems = vec![];
    for j in 0..nt {
        for i in 0..nr {
            elems.push(vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    let mut m = fe::Mesh { nodes, elems, shape: ElemShape::Quad4, ..Default::default() };
    m.finalize();
    m
}

#[test]
fn periodic_translation_pairs_the_faces_of_a_lattice_box() {
    let p = part(PartDim::Solid, vec![u(Shape::Box { center: [0.0; 3], size: [0.2, 0.1, 0.1], rot: [0.0; 3] })]);
    let m = fe::mesh(&p, &MeshParams { shape: ElemShape::Hex8, size: 0.025, min_size: 0.025, growth: 1.3 }).unwrap();
    let spec = PeriodicSpec {
        name: "x".into(),
        src: plane_x(-0.1),
        dst: plane_x(0.1),
        transform: PeriodicTransform::Translation { d: [0.2, 0.0, 0.0] },
        tol: 0.0,
    };
    let pairs = match_periodic(&m, &spec).unwrap();
    assert_eq!(pairs.nodes.len(), 25);
    assert_eq!(pairs.facets.len(), 16);
    assert!(pairs.max_error < 1e-9, "{}", pairs.max_error);
    for (s, d) in &pairs.nodes {
        let (a, b) = (m.nodes[*s as usize], m.nodes[*d as usize]);
        assert!((b[0] - a[0] - 0.2).abs() < 1e-9 && (b[1] - a[1]).abs() < 1e-9 && (b[2] - a[2]).abs() < 1e-9);
    }
    // one to one
    let mut dst: Vec<u32> = pairs.nodes.iter().map(|p| p.1).collect();
    dst.sort_unstable();
    dst.dedup();
    assert_eq!(dst.len(), 25);
    // the reverse mapping pairs the same nodes
    let rev = PeriodicSpec {
        name: "x back".into(),
        src: plane_x(0.1),
        dst: plane_x(-0.1),
        transform: spec.transform.inverse(),
        tol: 0.0,
    };
    let back = match_periodic(&m, &rev).unwrap();
    let mut fwd: Vec<(u32, u32)> = pairs.nodes.iter().map(|(a, b)| (*b, *a)).collect();
    let mut bk = back.nodes.clone();
    fwd.sort_unstable();
    bk.sort_unstable();
    assert_eq!(fwd, bk);
    // a wrong offset: no partner
    let bad = PeriodicSpec { transform: PeriodicTransform::Translation { d: [0.21, 0.0, 0.0] }, ..spec.clone() };
    let e = match_periodic(&m, &bad).unwrap_err();
    assert!(e.contains("no periodic partner"), "{e}");
    // faces that select nothing
    let none = PeriodicSpec { src: plane_x(5.0), ..spec };
    assert!(match_periodic(&m, &none).unwrap_err().contains("selects no nodes"));
}

#[test]
fn periodic_rotation_pairs_the_edges_of_a_sector() {
    let m = sector(4, 6);
    let src = vec![Selector::Plane { point: [0.0; 3], normal: [0.0, 1.0, 0.0], tol: 1e-9 }];
    let dst = vec![Selector::Plane { point: [0.0; 3], normal: [1.0, 0.0, 0.0], tol: 1e-9 }];
    let spec = PeriodicSpec {
        name: "sector".into(),
        src,
        dst,
        transform: PeriodicTransform::Rotation { point: [0.0; 3], axis: [0.0, 0.0, 1.0], angle_deg: 90.0 },
        tol: 0.0,
    };
    let pairs = match_periodic(&m, &spec).unwrap();
    assert_eq!(pairs.nodes.len(), 5);
    assert_eq!(pairs.facets.len(), 4);
    assert!(pairs.max_error < 1e-9, "{}", pairs.max_error);
    // the node at r = 1.5 on the x axis goes to the node at r = 1.5 on the y axis
    for (s, d) in &pairs.nodes {
        let (a, b) = (m.nodes[*s as usize], m.nodes[*d as usize]);
        assert_abs_below(a[0].hypot(a[1]), b[0].hypot(b[1]), 1e-9, "a[0].hypot(a[1]) vs b[0].hypot(b[1])");
        assert!(b[0].abs() < 1e-9 && a[1].abs() < 1e-9);
    }
    // rotating the wrong way finds nothing
    let wrong = PeriodicSpec {
        transform: PeriodicTransform::Rotation { point: [0.0; 3], axis: [0.0, 0.0, 1.0], angle_deg: -90.0 },
        ..spec
    };
    assert!(match_periodic(&m, &wrong).is_err());
}

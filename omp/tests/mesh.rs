//! Mesher checks: element validity, boundary conformity and grading.

use omp::fe::{self, BoolOp, ElemShape, FePart, Feature, MeshParams, PartDim, Plane, Shape, tet_volume};
use std::time::Instant;

fn part(dim: PartDim, features: Vec<Feature>) -> FePart {
    FePart { dim, features, plane: Plane::default(), areas: vec![] }
}
fn u(shape: Shape) -> Feature {
    Feature { op: BoolOp::Union, shape }
}
fn s(shape: Shape) -> Feature {
    Feature { op: BoolOp::Subtract, shape }
}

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
        let v = tet_volume(m.nodes[e[0] as usize], m.nodes[e[1] as usize], m.nodes[e[2] as usize], m.nodes[e[3] as usize]);
        assert!(v > 0.0, "inverted tetrahedron");
        vol += v;
    }
    let exact = 0.2 * 0.1 * 0.1 - std::f64::consts::PI * 0.03f64.powi(2) * 0.1;
    assert!((vol - exact).abs() / exact < 0.03, "volume {vol} vs {exact}");
    // the hole surface is resolved: boundary nodes lie on the geometry
    let solid = fe::geom::Solid::new(&p.features).unwrap();
    let worst = m.nodes.iter().zip(&m.boundary).filter(|(_, b)| **b).map(|(x, _)| solid.sdf(*x).abs()).fold(0.0, f64::max);
    assert!(worst < 0.006, "boundary node off the surface by {worst}");
}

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

#[test]
fn shell_with_hole_meshes_quickly() {
    let p = part(PartDim::Shell, vec![u(Shape::Rect { center: [0.2, 0.1], size: [0.4, 0.2], angle: 0.0 }), s(Shape::Circle { center: [0.2, 0.1], r: 0.05 })]);
    let t = Instant::now();
    let m = fe::mesh(&p, &MeshParams { shape: ElemShape::Quad4, size: 0.03, min_size: 0.01, growth: 1.3 }).unwrap();
    println!("shell: {} in {:?}", m.stats(), t.elapsed());
    assert!(t.elapsed().as_secs_f64() < 5.0);
    let area: f64 = (0..m.elems.len()).map(|e| m.elem_area(e)).sum();
    let exact = 0.08 - std::f64::consts::PI * 0.0025;
    assert!((area - exact).abs() / exact < 0.03, "area {area} vs {exact}");
}

#[test]
fn graded_line_mesh() {
    let p = part(PartDim::Line, vec![u(Shape::Line { a: [0.0; 3], b: [1.0, 0.0, 0.0] })]);
    let m = fe::mesh(&p, &MeshParams { shape: ElemShape::Seg2, size: 0.1, min_size: 0.01, growth: 1.5 }).unwrap();
    let lens: Vec<f64> = m.elems.iter().map(|e| (m.nodes[e[1] as usize][0] - m.nodes[e[0] as usize][0]).abs()).collect();
    assert!(lens.iter().cloned().fold(f64::INFINITY, f64::min) < 0.02);
    assert!(lens.iter().cloned().fold(0.0, f64::max) <= 0.1 + 1e-9);
}

#[test]
fn cad_step_import() {
    if !omp::chrono::cad_available() {
        eprintln!("skipped: built without OpenCASCADE");
        return;
    }
    let path = format!("{}/cascade/assembly.stp", omp::chrono::data_dir().trim_end_matches('/'));
    let (v, t) = omp::fe::io::read_surface(&path).expect("STEP import");
    assert!(t.len() > 100, "{} triangles", t.len());
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in &v {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let diag = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt();
    println!("{} vertices, {} triangles, bounding box {lo:?} .. {hi:?} (diag {diag:.3} m)", v.len(), t.len());
    // metres (STEP files are converted from their own units)
    assert!(diag > 0.01 && diag < 100.0);
    // a body built from the STEP file
    let obj = omp::fe::io::surface_as_obj(&path).unwrap();
    assert!(std::path::Path::new(&obj).exists());
}

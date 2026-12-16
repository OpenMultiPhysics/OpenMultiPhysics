//! Mesh quality metrics and histograms of known elements.
//!
//! Closed-form values: the equilateral triangle (skewness 0, aspect 1, angles 60), the right
//! isosceles triangle (45/45/90: equiangle skewness (90 - 60)/(180 - 60) = 0.25), the regular
//! tetrahedron (dihedral angle arccos(1/3) = 70.5288 deg, all skewness 0), the cube-corner tetrahedron
//! (volume 1/6, circumradius sqrt(3)/2: equivolume skewness 1 - (1/6)/(8 sqrt(3)/27 R^3) = 0.5, face angles
//! 45...90, dihedral angles 54.7356 (arccos(1/sqrt 3)) and 90), the unit cube, a warped quadrilateral
//! (planes of the two triangle splits differ by arccos(0.8) = 36.87 deg) and the equilateral prism;
//! degenerate and inverted elements; histograms of a structured mesh; the quality line of `Mesh::stats`.

use crate::common::*;
use omp::fe::quality::{CellKind, elem_quality, mesh_report, prism_qualities};
use std::f64::consts::PI;

const S3: f64 = 1.732_050_807_568_877_2;

fn close(a: f64, b: f64, tol: f64, what: &str) {
    assert!((a - b).abs() <= tol, "{what}: {a} vs {b}");
}

#[test]
fn e7a_quality_of_triangles() {
    let eq = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, S3 / 2.0, 0.0]];
    let q = elem_quality(CellKind::Tri, &eq, None);
    close(q.skew_equiangle, 0.0, 1e-12, "equilateral skew");
    close(q.skew_equivolume, 0.0, 1e-12, "equilateral equivolume skew");
    close(q.aspect_ratio, 1.0, 1e-12, "equilateral aspect");
    close(q.min_angle_deg, 60.0, 1e-9, "min angle");
    close(q.max_angle_deg, 60.0, 1e-9, "max angle");
    close(q.orthogonal_quality, 1.0, 1e-12, "orthogonal quality");
    close(q.jacobian_ratio, 1.0, 1e-12, "jacobian ratio");
    close(q.scaled_jacobian, S3 / 2.0, 1e-12, "scaled Jacobian = sin 60");
    close(q.measure, S3 / 4.0, 1e-12, "area");

    let right = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let q = elem_quality(CellKind::Tri, &right, None);
    close(q.skew_equiangle, 0.25, 1e-12, "right isosceles skew");
    close(q.min_angle_deg, 45.0, 1e-9, "right isosceles min angle");
    close(q.max_angle_deg, 90.0, 1e-9, "right isosceles max angle");
    // aspect: l_max (sum l) / (4 sqrt3 A) = sqrt2 (2 + sqrt2) / (4 sqrt3 / 2)
    close(q.aspect_ratio, 2f64.sqrt() * (2.0 + 2f64.sqrt()) / (2.0 * S3), 1e-12, "right isosceles aspect");
    // equivolume: circumradius sqrt2/2, A_opt = 3 sqrt3 / 4 R^2, skew = 1 - 0.5 / A_opt
    let a_opt = 3.0 * S3 / 4.0 * 0.5;
    close(q.skew_equivolume, (a_opt - 0.5) / a_opt, 1e-12, "right isosceles equivolume skew");
}

#[test]
fn e7a_quality_of_degenerate_and_inverted_triangles() {
    // three collinear points: zero area, a 180 degree angle
    let flat = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    let q = elem_quality(CellKind::Tri, &flat, Some([0.0, 0.0, 1.0]));
    assert!(q.aspect_ratio.is_infinite(), "flat triangle aspect {}", q.aspect_ratio);
    close(q.skew_equiangle, 1.0, 1e-9, "flat triangle skew");
    close(q.skew_equivolume, 1.0, 1e-12, "flat triangle equivolume skew");
    close(q.max_angle_deg, 180.0, 1e-6, "flat triangle max angle");
    assert!(q.scaled_jacobian <= 1e-12 && q.measure == 0.0);
    // clockwise against the reference normal: inverted
    let cw = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]];
    let q = elem_quality(CellKind::Tri, &cw, Some([0.0, 0.0, 1.0]));
    assert!(
        q.measure < 0.0 && q.scaled_jacobian < 0.0 && q.jacobian_ratio < 0.0,
        "inverted triangle must show negative Jacobians: {q:?}"
    );
    // a mesh with one such element reports it
    // three counter-clockwise triangles and one clockwise one (the reference normal is the area-weighted majority)
    let m = mesh_of(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0]],
        vec![vec![0, 1, 2], vec![0, 2, 3], vec![1, 4, 5], vec![1, 2, 5]],
        ElemShape::Tri3,
    );
    let rep = mesh_report(&m);
    assert_eq!(rep.n_inverted, 1, "{:?}", rep.warnings);
    assert!(rep.warnings.iter().any(|w| w.contains("inverted")));
}

fn mesh_of(nodes: Vec<[f64; 3]>, elems: Vec<Vec<u32>>, shape: ElemShape) -> fe::Mesh {
    let mut m = fe::Mesh { nodes, elems, shape, ..Default::default() };
    m.finalize();
    m
}

#[test]
fn e7a_quality_of_tetrahedra() {
    // regular tetrahedron inscribed in a cube
    // counter-clockwise seen from the first vertex: positive volume 8/3
    let reg = [[1.0, 1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, -1.0], [-1.0, -1.0, 1.0]];
    let q = elem_quality(CellKind::Tet, &reg, None);
    close(q.skew_equiangle, 0.0, 1e-12, "regular tet skew");
    close(q.skew_equivolume, 0.0, 1e-12, "regular tet equivolume skew");
    close(q.aspect_ratio, 1.0, 1e-12, "regular tet aspect");
    close(q.orthogonal_quality, 1.0, 1e-12, "regular tet orthogonal quality");
    close(q.min_dihedral_deg, (1.0f64 / 3.0).acos().to_degrees(), 1e-9, "regular tet dihedral");
    close(q.max_dihedral_deg, (1.0f64 / 3.0).acos().to_degrees(), 1e-9, "regular tet dihedral");
    close(q.min_angle_deg, 60.0, 1e-9, "regular tet face angle");
    close(q.jacobian_ratio, 1.0, 1e-12, "regular tet jacobian ratio");
    close(q.measure, 8.0 / 3.0, 1e-12, "regular tet volume");

    // right isosceles (cube-corner) tetrahedron
    let rt = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let q = elem_quality(CellKind::Tet, &rt, None);
    close(q.measure, 1.0 / 6.0, 1e-15, "cube-corner tet volume");
    close(q.skew_equiangle, 0.25, 1e-12, "cube-corner tet skew");
    close(q.skew_equivolume, 0.5, 1e-12, "cube-corner tet equivolume skew");
    close(q.min_angle_deg, 45.0, 1e-9, "cube-corner tet min face angle");
    close(q.max_angle_deg, 90.0, 1e-9, "cube-corner tet max face angle");
    close(q.min_dihedral_deg, (1.0f64 / 3f64.sqrt()).acos().to_degrees(), 1e-9, "cube-corner tet min dihedral");
    close(q.max_dihedral_deg, 90.0, 1e-9, "cube-corner tet max dihedral");
    // l_max sum(A) / (6 sqrt6 V) = sqrt2 (3/2 + sqrt3/2) / sqrt6
    close(q.aspect_ratio, 3f64.sqrt() / 2.0 + 0.5, 1e-12, "cube-corner tet aspect");

    // a flat tetrahedron (four coplanar points) and an inverted one
    let flat = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]];
    let q = elem_quality(CellKind::Tet, &flat, None);
    assert!(q.aspect_ratio.is_infinite() && q.scaled_jacobian.abs() < 1e-12 && q.measure == 0.0, "{q:?}");
    let inv = [rt[0], rt[2], rt[1], rt[3]];
    let q = elem_quality(CellKind::Tet, &inv, None);
    assert!(q.measure < 0.0 && q.scaled_jacobian < 0.0, "{q:?}");
}

#[test]
fn e7a_quality_of_quads_hexahedra_and_prisms() {
    // unit square: everything ideal
    let sq = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
    let q = elem_quality(CellKind::Quad, &sq, None);
    close(q.aspect_ratio, 1.0, 1e-12, "square aspect");
    close(q.skew_equiangle, 0.0, 1e-12, "square skew");
    close(q.orthogonal_quality, 1.0, 1e-12, "square orthogonal quality");
    close(q.scaled_jacobian, 1.0, 1e-12, "square scaled Jacobian");
    close(q.warping_deg, 0.0, 1e-9, "square warping");
    close(q.measure, 1.0, 1e-12, "square area");
    // 4 : 1 rectangle: aspect 4
    let rect = [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
    close(elem_quality(CellKind::Quad, &rect, None).aspect_ratio, 4.0, 1e-12, "rectangle aspect");
    // warped quadrilateral: the split along the diagonal 0-2 gives normals (0,-.5,1) and (-.5,0,1)
    let warped = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.5], [0.0, 1.0, 0.0]];
    let q = elem_quality(CellKind::Quad, &warped, None);
    close(q.warping_deg, 0.8f64.acos().to_degrees(), 1e-9, "warped quad");

    // unit cube
    let cube: Vec<[f64; 3]> = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let q = elem_quality(CellKind::Hex, &cube, None);
    close(q.aspect_ratio, 1.0, 1e-12, "cube aspect");
    close(q.skew_equiangle, 0.0, 1e-12, "cube skew");
    close(q.orthogonal_quality, 1.0, 1e-12, "cube orthogonal quality");
    close(q.scaled_jacobian, 1.0, 1e-12, "cube scaled Jacobian");
    close(q.jacobian_ratio, 1.0, 1e-12, "cube jacobian ratio");
    close(q.min_dihedral_deg, 90.0, 1e-9, "cube dihedral");
    close(q.max_dihedral_deg, 90.0, 1e-9, "cube dihedral");
    close(q.warping_deg, 0.0, 1e-9, "cube warping");
    close(q.measure, 1.0, 1e-12, "cube volume");
    // 10 x 1 x 1 brick: aspect 10, still orthogonal
    let brick: Vec<[f64; 3]> = cube.iter().map(|p| [10.0 * p[0], p[1], p[2]]).collect();
    let q = elem_quality(CellKind::Hex, &brick, None);
    close(q.aspect_ratio, 10.0, 1e-12, "brick aspect");
    close(q.skew_equiangle, 0.0, 1e-12, "brick skew");
    close(q.measure, 10.0, 1e-12, "brick volume");
    // an inverted cube (mirrored order of the top face)
    let inv: Vec<[f64; 3]> = cube.iter().map(|p| [p[0], p[1], -p[2]]).collect();
    let q = elem_quality(CellKind::Hex, &inv, None);
    assert!(q.scaled_jacobian < 0.0 && q.measure < 0.0, "{q:?}");

    // equilateral prism, side 1, height 1
    let pr: Vec<[f64; 3]> = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, S3 / 2.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [0.5, S3 / 2.0, 1.0],
    ];
    let q = elem_quality(CellKind::Prism, &pr, None);
    close(q.aspect_ratio, 1.0, 1e-12, "prism aspect");
    close(q.skew_equiangle, 0.0, 1e-12, "prism skew");
    close(q.measure, S3 / 4.0, 1e-12, "prism volume");
    close(q.min_dihedral_deg, 60.0, 1e-9, "prism min dihedral");
    close(q.max_dihedral_deg, 90.0, 1e-9, "prism max dihedral");
    close(q.scaled_jacobian, S3 / 2.0, 1e-12, "prism scaled Jacobian");
    // a thin layer (height 0.01): aspect 100
    let thin: Vec<[f64; 3]> = pr.iter().map(|p| [p[0], p[1], p[2] * 0.01]).collect();
    close(elem_quality(CellKind::Prism, &thin, None).aspect_ratio, 100.0, 1e-9, "thin prism aspect");
    let qs = prism_qualities(&thin, &[[0, 1, 2, 3, 4, 5]]);
    assert_eq!(qs.len(), 1);
    let _ = PI;
}

/// Structured right-triangle mesh of the unit square.
fn tri_grid(n: usize) -> fe::Mesh {
    let mut nodes = vec![];
    for j in 0..=n {
        for i in 0..=n {
            nodes.push([i as f64 / n as f64, j as f64 / n as f64, 0.0]);
        }
    }
    let id = |i: usize, j: usize| (j * (n + 1) + i) as u32;
    let mut elems = vec![];
    for j in 0..n {
        for i in 0..n {
            elems.push(vec![id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            elems.push(vec![id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    mesh_of(nodes, elems, ElemShape::Tri3)
}

#[test]
fn e7a_quality_histograms_of_a_structured_mesh() {
    let m = tri_grid(4);
    let rep = mesh_report(&m);
    assert_eq!(rep.n_elems, 32);
    assert_eq!(rep.n_inverted, 0);
    assert_eq!(rep.kind, Some(CellKind::Tri));
    for s in &rep.stats {
        assert_eq!(s.counts.iter().sum::<usize>(), s.n, "histogram of {} must count every element", s.key);
    }
    // right isosceles triangles everywhere: one bin of the skewness histogram holds all of them
    let skew = rep.stat("skewness").unwrap();
    assert_eq!(skew.counts.iter().filter(|c| **c > 0).count(), 1, "{:?}", skew.counts);
    close(skew.min, 0.25, 1e-12, "min skew");
    close(skew.max, 0.25, 1e-12, "max skew");
    close(skew.mean, 0.25, 1e-12, "mean skew");
    let ang = rep.stat("min_angle_deg").unwrap();
    close(ang.min, 45.0, 1e-9, "min angle");
    // dihedral metrics are not defined for 2D cells
    assert_eq!(rep.stat("min_dihedral_deg").unwrap().n, 0);
    // the text and JSON forms
    let lines = rep.log_lines();
    assert!(lines[0].contains("32 triangle"), "{lines:?}");
    assert!(lines.iter().any(|l| l.contains("skewness (equiangle)")));
    assert!(rep.summary_line().contains("max skew 0.250"), "{}", rep.summary_line());
    let j = rep.to_json();
    assert_eq!(j["n_elems"], 32);
    assert!(
        j["metrics"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["key"] == "orthogonal_quality" && m["hist"].as_array().unwrap().len() == 10)
    );
    // the same line is in the mesh statistics of the run log
    assert!(m.stats().contains("quality (triangle)"), "{}", m.stats());
}

#[test]
fn e7a_quality_report_of_a_meshed_part() {
    // a box and a ball meshed with tetrahedra and hexahedra: valid, with the plausible ranges
    let box_part = part(PartDim::Solid, vec![u(Shape::Box { center: [0.0; 3], size: [0.2, 0.1, 0.1], rot: [0.0; 3] })]);
    let m =
        fe::mesh(&box_part, &MeshParams { shape: ElemShape::Hex8, size: 0.025, min_size: 0.025, growth: 1.3 }).unwrap();
    let rep = m.quality_report();
    assert_eq!(rep.n_inverted, 0, "{:?}", rep.warnings);
    assert!(
        rep.stat("scaled_jacobian").unwrap().min > 0.95,
        "hex lattice scaled Jacobian {:?}",
        rep.stat("scaled_jacobian").unwrap().min
    );
    assert!(rep.stat("aspect_ratio").unwrap().max < 1.5);
    let ball = part(PartDim::Solid, vec![u(Shape::Sphere { center: [0.0; 3], r: 0.05 })]);
    let m = fe::mesh(&ball, &MeshParams { shape: ElemShape::Tet4, size: 0.015, min_size: 0.015, growth: 1.3 }).unwrap();
    let rep = m.quality_report();
    assert_eq!(rep.n_inverted, 0, "{:?}", rep.warnings);
    assert_eq!(rep.kind, Some(CellKind::Tet));
    assert!(rep.stat("min_dihedral_deg").unwrap().n == rep.n_elems);
    assert!(rep.stat("orthogonal_quality").unwrap().min > 0.0);
    assert!(m.stats().contains("quality (tetrahedron)"));
}

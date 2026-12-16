//! Swept meshing. A Quad4 / Tri3 profile mesh swept along a line, a revolution, a polyline or
//! towards a target surface gives hexahedra / tetrahedra of the exact volume of the swept body
//! (translation, linear target) or of the straight-sided cells (revolution: the sum of
//! 1/2 (r_out^2 - r_in^2) sin(dtheta) h per cell, which tends to Pappus' A r_c theta).

use crate::common::*;
use omp::fe::quality::mesh_elem_qualities;
use omp::fe::sweep::{SweepPath, layer_fractions, sweep, sweep_between};

fn close(a: f64, b: f64, tol: f64, what: &str) {
    assert!((a - b).abs() <= tol, "{what}: {a} vs {b}");
}

/// Structured Quad4 mesh of [x0,x1] x [y0,y1] in the plane z = 0.
fn quad_grid(nx: usize, ny: usize, x0: f64, x1: f64, y0: f64, y1: f64) -> fe::Mesh {
    let mut nodes = vec![];
    for j in 0..=ny {
        for i in 0..=nx {
            nodes.push([x0 + (x1 - x0) * i as f64 / nx as f64, y0 + (y1 - y0) * j as f64 / ny as f64, 0.0]);
        }
    }
    let id = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
    let mut elems = vec![];
    for j in 0..ny {
        for i in 0..nx {
            elems.push(vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    let mut m = fe::Mesh { nodes, elems, shape: ElemShape::Quad4, ..Default::default() };
    m.finalize();
    m
}

fn tri_grid(n: usize) -> fe::Mesh {
    let mut m = quad_grid(n, n, 0.0, 1.0, 0.0, 1.0);
    let mut elems = vec![];
    for e in &m.elems {
        elems.push(vec![e[0], e[1], e[2]]);
        elems.push(vec![e[0], e[2], e[3]]);
    }
    m.elems = elems;
    m.shape = ElemShape::Tri3;
    m.finalize();
    m
}

fn volume(m: &fe::Mesh) -> f64 {
    let (_, qs) = mesh_elem_qualities(m).unwrap();
    assert!(qs.iter().all(|q| q.measure > 0.0 && q.scaled_jacobian > 0.0), "swept cell with a non-positive Jacobian");
    qs.iter().map(|q| q.measure).sum()
}

#[test]
fn e7a_sweep_layer_fractions() {
    let s = layer_fractions(4, 1.0);
    for (k, v) in s.iter().enumerate() {
        close(*v, k as f64 / 4.0, 1e-15, "uniform");
    }
    let s = layer_fractions(5, 1.5);
    assert_eq!(s.len(), 6);
    close(s[0], 0.0, 0.0, "start");
    close(s[5], 1.0, 0.0, "end");
    for k in 1..5 {
        close((s[k + 1] - s[k]) / (s[k] - s[k - 1]), 1.5, 1e-12, "grading ratio");
    }
}

#[test]
fn e7a_sweep_along_a_line_has_the_exact_volume() {
    let prof = quad_grid(3, 2, 0.0, 0.3, 0.0, 0.2);
    let m = sweep(&prof, &SweepPath::Line { dir: [0.0, 0.0, 0.1] }, 4, 1.0).unwrap();
    assert_eq!(m.shape, ElemShape::Hex8);
    assert_eq!(m.elems.len(), 6 * 4);
    assert_eq!(m.nodes.len(), 12 * 5);
    close(volume(&m), 0.3 * 0.2 * 0.1, 1e-14, "volume");
    // graded layers and the opposite direction give the same volume with positive cells
    let g = sweep(&prof, &SweepPath::Line { dir: [0.0, 0.0, -0.1] }, 5, 1.4).unwrap();
    close(volume(&g), 0.006, 1e-14, "volume (graded, reversed)");
    let zs: Vec<f64> = (0..=5).map(|k| g.nodes[k * 12][2]).collect();
    close(zs[5], -0.1, 1e-15, "end of the path");
    close((zs[2] - zs[1]) / (zs[1] - zs[0]), 1.4, 1e-12, "layer grading");
    // errors
    assert!(sweep(&prof, &SweepPath::Line { dir: [0.0; 3] }, 3, 1.0).is_err());
    assert!(sweep(&prof, &SweepPath::Line { dir: [0.0, 0.0, 1.0] }, 0, 1.0).is_err());
    assert!(sweep(&m, &SweepPath::Line { dir: [0.0, 0.0, 1.0] }, 2, 1.0).is_err(), "a hexahedral mesh is no profile");
}

#[test]
fn e7a_sweep_by_revolution_matches_pappus() {
    // section [1,2] x [0,0.5] revolved by 90 degrees about the y axis
    let prof = quad_grid(3, 2, 1.0, 2.0, 0.0, 0.5);
    let n = 8usize;
    let m =
        sweep(&prof, &SweepPath::Revolve { point: [0.0; 3], axis: [0.0, 1.0, 0.0], angle_deg: 90.0 }, n, 1.0).unwrap();
    let dth = std::f64::consts::FRAC_PI_2 / n as f64;
    let straight = n as f64 * 0.5 * dth.sin() * 0.5 * (4.0 - 1.0);
    close(volume(&m), straight, 1e-12, "straight-sided cells");
    let pappus = 0.5 * 1.5 * std::f64::consts::FRAC_PI_2;
    assert!((volume(&m) - pappus).abs() / pappus < 0.01, "{} vs Pappus {pappus}", volume(&m));
    // the end section is the rotated start section (x -> z)
    let last = &m.nodes[n * prof.nodes.len()..];
    for (p, q) in prof.nodes.iter().zip(last) {
        close(q[0], 0.0, 1e-12, "x after 90 degrees");
        close(q[2], -p[0], 1e-12, "z after 90 degrees");
        close(q[1], p[1], 1e-12, "y");
    }
    // finer layers approach Pappus
    let m2 =
        sweep(&prof, &SweepPath::Revolve { point: [0.0; 3], axis: [0.0, 1.0, 0.0], angle_deg: 90.0 }, 32, 1.0).unwrap();
    assert!((volume(&m2) - pappus).abs() < (volume(&m) - pappus).abs());
}

#[test]
fn e7a_sweep_of_triangles_is_conforming() {
    let prof = tri_grid(2);
    let layers = 3usize;
    let m = sweep(&prof, &SweepPath::Line { dir: [0.0, 0.0, 0.3] }, layers, 1.0).unwrap();
    assert_eq!(m.shape, ElemShape::Tet4);
    assert_eq!(m.elems.len(), prof.elems.len() * layers * 3);
    close(volume(&m), 0.3, 1e-13, "volume");
    // no hanging faces: the boundary is the two end caps and the side quads, each cut once
    let perimeter = 4 * 2;
    assert_eq!(m.bfaces.len(), 2 * prof.elems.len() + 2 * layers * perimeter, "boundary of the swept tetrahedra");
}

#[test]
fn e7a_sweep_between_surfaces_and_along_a_polyline() {
    let prof = quad_grid(3, 2, 0.0, 0.3, 0.0, 0.2);
    // target: the tilted plane z = 0.1 + 0.1 x: the height is linear, trilinear cells are exact
    let target: Vec<[f64; 3]> = prof.nodes.iter().map(|p| [p[0], p[1], 0.1 + 0.1 * p[0]]).collect();
    let m = sweep_between(&prof, &target, 3, 1.0).unwrap();
    close(volume(&m), 0.2 * (0.1 * 0.3 + 0.05 * 0.09), 1e-14, "volume between a plane and a tilted plane");
    assert!(sweep_between(&prof, &target[..5], 3, 1.0).is_err());

    // straight polyline: same as the line sweep
    let thin = quad_grid(4, 2, -0.05, 0.05, 0.0, 0.04);
    let path = SweepPath::Polyline { pts: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.05], [0.0, 0.0, 0.2]] };
    let m = sweep(&thin, &path, 6, 1.0).unwrap();
    close(volume(&m), 0.1 * 0.04 * 0.2, 1e-13, "straight polyline");
    // a 45 degree bend in the xz plane: volume close to area * path length, all cells valid
    let bent = SweepPath::Polyline { pts: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.1], [0.1, 0.0, 0.2]] };
    let m = sweep(&thin, &bent, 16, 1.0).unwrap();
    let len = 0.1 + 0.1 * 2f64.sqrt();
    let v = volume(&m);
    assert!((v - 0.1 * 0.04 * len).abs() / (0.1 * 0.04 * len) < 0.03, "bend volume {v} vs {}", 0.1 * 0.04 * len);
    // the last section is perpendicular to the last segment direction (1, 0, 1)/sqrt2
    let nb = thin.nodes.len();
    let c0 = m.nodes[16 * nb + 12]; // some node of the last level
    let c1 = m.nodes[16 * nb + 13];
    let d = [c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2]];
    close(d[0] * 1.0 + d[2] * 1.0, 0.0, 1e-9, "section normal to the path");
}

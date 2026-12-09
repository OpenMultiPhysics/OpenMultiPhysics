//! Shared meshes and fields of the post3d tests.
#![allow(dead_code)]

use omp::post3d::TetMesh;

pub type V3 = [f64; 3];

/// Relative difference |a - b| / |b|.
pub fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

/// Unit cube, 4 x 3 x 3 cells, jittered interior, one tetrahedral split.
pub fn mesh_a() -> TetMesh {
    TetMesh::box_mesh([4, 3, 3], [0.0; 3], [1.0; 3], 0.2, 1, false)
}

/// The same cube, 6 x 5 x 4 cells, mirrored split diagonals, other jitter: no face matches mesh A.
pub fn mesh_b() -> TetMesh {
    TetMesh::box_mesh([6, 5, 4], [0.0; 3], [1.0; 3], 0.2, 7, true)
}

pub fn lin(p: V3) -> f64 {
    2.0 + p[0] - 3.0 * p[1] + 0.5 * p[2]
}

pub fn smooth(p: V3) -> f64 {
    (2.0 * p[0]).sin() + p[1] * p[1] + p[2].exp() + p[0] * p[1] * p[2]
}

pub fn nodal(m: &TetMesh, f: impl Fn(V3) -> f64) -> Vec<f64> {
    m.nodes.iter().map(|p| f(*p)).collect()
}

//! 3D geometry builders producing wave based models made of convex subdomains.

use crate::geom::{FaceGeom, V3, polygon_normal};
use crate::model::{Bc, Face, Subdomain};
use serde::{Deserialize, Serialize};

/// Axis aligned box. `bcs` order: x−, x+, y−, y+, z−, z+.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BoxSpec {
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub bcs: [Bc; 6],
}

impl BoxSpec {
    pub fn rigid(min: [f64; 3], max: [f64; 3]) -> Self {
        BoxSpec { min, max, bcs: std::array::from_fn(|_| Bc::Rigid) }
    }
    pub fn with_bc(mut self, face: usize, bc: Bc) -> Self {
        self.bcs[face] = bc;
        self
    }
}

fn poly(verts: Vec<V3>, bc: Bc) -> Face {
    Face { geom: FaceGeom::Polygon { verts: verts.into_iter().map(|v| v.arr()).collect() }, bc }
}

fn face_rect(axis: usize, coord: f64, u: (f64, f64), v: (f64, f64)) -> Vec<V3> {
    let (ua, va) = ((axis + 1) % 3, (axis + 2) % 3);
    let mk = |a: f64, b: f64| {
        let mut p = [0.0; 3];
        p[axis] = coord;
        p[ua] = a;
        p[va] = b;
        V3::from_arr(p)
    };
    vec![mk(u.0, v.0), mk(u.1, v.0), mk(u.1, v.1), mk(u.0, v.1)]
}

/// Assemble a set of touching axis-aligned boxes into a multi-domain model. Faces shared
/// (partially) by two boxes are split so that interfaces match exactly; the remaining
/// face parts receive the box face boundary conditions.
pub fn boxes(specs: &[BoxSpec]) -> Vec<Subdomain> {
    let tol = 1e-9;
    let mut subs = Vec::new();
    for (bi, b) in specs.iter().enumerate() {
        let mut faces = Vec::new();
        for axis in 0..3 {
            let (ua, va) = ((axis + 1) % 3, (axis + 2) % 3);
            for side in 0..2 {
                let coord = if side == 0 { b.min[axis] } else { b.max[axis] };
                let bc = b.bcs[2 * axis + side].clone();
                let urange = (b.min[ua], b.max[ua]);
                let vrange = (b.min[va], b.max[va]);
                // all box faces lying on this plane
                let mut ucuts = vec![urange.0, urange.1];
                let mut vcuts = vec![vrange.0, vrange.1];
                let mut neighbours: Vec<((f64, f64), (f64, f64))> = Vec::new();
                for (oi, o) in specs.iter().enumerate() {
                    if oi == bi {
                        continue;
                    }
                    for oside in 0..2 {
                        let oc = if oside == 0 { o.min[axis] } else { o.max[axis] };
                        if (oc - coord).abs() > tol {
                            continue;
                        }
                        for x in [o.min[ua], o.max[ua]] {
                            if x > urange.0 + tol && x < urange.1 - tol {
                                ucuts.push(x);
                            }
                        }
                        for x in [o.min[va], o.max[va]] {
                            if x > vrange.0 + tol && x < vrange.1 - tol {
                                vcuts.push(x);
                            }
                        }
                        if oside != side {
                            neighbours.push(((o.min[ua], o.max[ua]), (o.min[va], o.max[va])));
                        }
                    }
                }
                ucuts.sort_by(|a, b| a.partial_cmp(b).unwrap());
                vcuts.sort_by(|a, b| a.partial_cmp(b).unwrap());
                ucuts.dedup_by(|a, b| (*a - *b).abs() < tol);
                vcuts.dedup_by(|a, b| (*a - *b).abs() < tol);
                for i in 0..ucuts.len() - 1 {
                    for j in 0..vcuts.len() - 1 {
                        let (u0, u1, v0, v1) = (ucuts[i], ucuts[i + 1], vcuts[j], vcuts[j + 1]);
                        let (uc, vc) = (0.5 * (u0 + u1), 0.5 * (v0 + v1));
                        let shared = neighbours.iter().any(|(ur, vr)| uc > ur.0 && uc < ur.1 && vc > vr.0 && vc < vr.1);
                        let fbc = if shared { Bc::Interface } else { bc.clone() };
                        faces.push(poly(face_rect(axis, coord, (u0, u1), (v0, v1)), fbc));
                    }
                }
            }
        }
        subs.push(Subdomain { faces });
    }
    subs
}

/// Convex hexahedron from 8 corner points (0–3 bottom loop, 4–7 top loop).
/// `bcs` order: bottom(0123), top(4567), 0154, 1265, 2376, 3047.
pub fn hexahedron(p: [[f64; 3]; 8], bcs: [Bc; 6]) -> Subdomain {
    let loops = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];
    let faces = loops
        .iter()
        .zip(bcs)
        .map(|(l, bc)| Face { geom: FaceGeom::Polygon { verts: l.iter().map(|&i| p[i]).collect() }, bc })
        .collect();
    Subdomain { faces }
}

/// A convex polyhedral obstacle given by its faces (vertex loops) and face BCs.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConvexObstacle {
    pub faces: Vec<(Vec<[f64; 3]>, Bc)>,
}

impl ConvexObstacle {
    /// Axis aligned cuboid with uniform BC; each face split in `split × split` patches.
    pub fn cuboid(min: [f64; 3], max: [f64; 3], bc: Bc, split: usize) -> Self {
        let split = split.max(1);
        let mut faces = Vec::new();
        for axis in 0..3 {
            let (ua, va) = ((axis + 1) % 3, (axis + 2) % 3);
            for coord in [min[axis], max[axis]] {
                for i in 0..split {
                    for j in 0..split {
                        let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
                        let u0 = lerp(min[ua], max[ua], i as f64 / split as f64);
                        let u1 = lerp(min[ua], max[ua], (i + 1) as f64 / split as f64);
                        let v0 = lerp(min[va], max[va], j as f64 / split as f64);
                        let v1 = lerp(min[va], max[va], (j + 1) as f64 / split as f64);
                        let verts = face_rect(axis, coord, (u0, u1), (v0, v1)).into_iter().map(|v| v.arr()).collect();
                        faces.push((verts, bc.clone()));
                    }
                }
            }
        }
        ConvexObstacle { faces }
    }
}

/// Sector partition of the region between a convex polyhedral obstacle and the truncation
/// sphere (`c`, `r`), with `c` inside the obstacle: for each obstacle face the convex
/// region `cone(face) ∩ {beyond face plane} ∩ ball` becomes one subdomain, bounded by the
/// face itself, planar side walls through `c` and a patch of the truncation sphere.
pub fn sector_partition(obs: &ConvexObstacle, c: [f64; 3], r: f64) -> Result<Vec<Subdomain>, String> {
    let cv = V3::from_arr(c);
    let mut subs = Vec::new();
    for (verts, bc) in &obs.faces {
        for v in verts {
            if V3::from_arr(*v).dist(cv) >= r {
                return Err("obstacle extends beyond the truncation sphere".into());
            }
        }
        let n = polygon_normal(verts);
        let d = (V3::from_arr(verts[0]) - cv).dot(n);
        if d.abs() < 1e-9 {
            return Err("the sphere centre must lie strictly inside the obstacle".into());
        }
        let mut faces = vec![Face { geom: FaceGeom::Polygon { verts: verts.clone() }, bc: bc.clone() }];
        for i in 0..verts.len() {
            let a = verts[i];
            let b = verts[(i + 1) % verts.len()];
            faces.push(Face { geom: FaceGeom::SectorWall { c, r, a, b }, bc: Bc::Interface });
        }
        faces.push(Face { geom: FaceGeom::SpherePatch { c, r, verts: verts.clone() }, bc: Bc::Interface });
        subs.push(Subdomain { faces });
    }
    Ok(subs)
}

//! Finite element part of the hybrid FE–WB method for unbounded problems (Bergen 2010,
//! chapter 7).
//!
//! A geometrically complex obstacle (e.g. an engine block) is surrounded by a finite
//! element mesh that extends up to the spherical truncation surface `Γ_t`; outside `Γ_t`
//! the pressure is described by the outgoing spherical wave functions of an unbounded WB
//! subdomain. The FE mesh is generated automatically and consists of
//!
//! * a *core*: an axis-aligned box filled with cubic voxels, from which the voxels whose
//!   centre lies inside the solid are removed (the obstacle surface is thus represented by
//!   voxel faces), and
//! * a *shell*: the region between the core box and the truncation sphere, meshed with
//!   hexahedra obtained by radially extruding the core surface grid onto the sphere.
//!
//! The solid can be built from primitives (boxes, cylinders, spheres; union with optional
//! subtraction) and/or imported closed triangle surface meshes (OBJ with object/group
//! names as patches, or STL). Every boundary face of the FE mesh receives the boundary
//! condition of the closest geometric patch.

use crate::geom::{Aabb, V3};
use crate::model::Bc;
use num_complex::Complex64 as C64;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

pub const CANCELLED: &str = "stopped by user";

const J: C64 = C64 { re: 0.0, im: 1.0 };

// ------------------------------------------------------------------ geometry description

/// Solid primitive.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum Primitive {
    Box {
        min: [f64; 3],
        max: [f64; 3],
    },
    /// Circular cylinder with axis from `a` to `b`.
    Cylinder {
        a: [f64; 3],
        b: [f64; 3],
        r: f64,
    },
    Sphere {
        c: [f64; 3],
        r: f64,
    },
}

impl Primitive {
    pub fn contains(&self, p: V3) -> bool {
        match self {
            Primitive::Box { min, max } => (0..3).all(|i| p.get(i) >= min[i] && p.get(i) <= max[i]),
            Primitive::Cylinder { a, b, r } => {
                let (a, b) = (V3::from_arr(*a), V3::from_arr(*b));
                let ax = b - a;
                let l2 = ax.dot(ax);
                let t = (p - a).dot(ax) / l2;
                if !(0.0..=1.0).contains(&t) {
                    return false;
                }
                (p - (a + ax * t)).norm() <= *r
            }
            Primitive::Sphere { c, r } => p.dist(V3::from_arr(*c)) <= *r,
        }
    }

    /// Approximate distance from `p` to the primitive surface.
    pub fn surface_distance(&self, p: V3) -> f64 {
        match self {
            Primitive::Box { min, max } => {
                let mut out = 0.0f64;
                let mut inside = f64::MAX;
                for i in 0..3 {
                    let v = p.get(i);
                    let d = (min[i] - v).max(v - max[i]);
                    if d > 0.0 {
                        out += d * d;
                    }
                    inside = inside.min((v - min[i]).min(max[i] - v));
                }
                if out > 0.0 { out.sqrt() } else { inside.abs() }
            }
            Primitive::Cylinder { a, b, r } => {
                let (a, b) = (V3::from_arr(*a), V3::from_arr(*b));
                let ax = b - a;
                let l = ax.norm();
                let u = ax / l;
                let t = (p - a).dot(u);
                let radial = (p - (a + u * t)).norm();
                let dr = radial - r;
                let dt = (-t).max(t - l);
                if dr > 0.0 && dt > 0.0 {
                    (dr * dr + dt * dt).sqrt()
                } else if dr > 0.0 || dt > 0.0 {
                    dr.max(dt)
                } else {
                    dr.abs().min(dt.abs())
                }
            }
            Primitive::Sphere { c, r } => (p.dist(V3::from_arr(*c)) - r).abs(),
        }
    }

    pub fn bbox(&self) -> Aabb {
        let mut bb = Aabb::empty();
        match self {
            Primitive::Box { min, max } => {
                bb.add(V3::from_arr(*min));
                bb.add(V3::from_arr(*max));
            }
            Primitive::Cylinder { a, b, r } => {
                // exact box of a capped cylinder: the end disks reach r·sqrt(1 − d_k²) along axis k (d: unit axis)
                let (pa, pb) = (V3::from_arr(*a), V3::from_arr(*b));
                let len = (pb - pa).norm();
                let ext = if len > 0.0 {
                    let d = (pb - pa) * (1.0 / len);
                    let e = |k: usize| r * (1.0 - d.get(k) * d.get(k)).max(0.0).sqrt();
                    V3::new(e(0), e(1), e(2))
                } else {
                    V3::new(*r, *r, *r)
                };
                for p in [pa, pb] {
                    bb.add(p - ext);
                    bb.add(p + ext);
                }
            }
            Primitive::Sphere { c, r } => {
                let p = V3::from_arr(*c);
                bb.add(p - V3::new(*r, *r, *r));
                bb.add(p + V3::new(*r, *r, *r));
            }
        }
        bb
    }
}

/// A primitive belonging to a named boundary patch.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Part {
    pub shape: Primitive,
    #[serde(default = "default_patch")]
    pub patch: String,
}

fn default_patch() -> String {
    "wall".into()
}

/// Where a triangle surface mesh comes from.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum MeshSource {
    /// OBJ or STL file on disk.
    File { path: String },
    /// Mesh generated by the application (see [`crate::meshgen::builtin`]).
    Builtin { name: String },
    /// OBJ text embedded in the model.
    Inline { obj: String },
}

/// Boundary condition of a named patch.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PatchBc {
    pub name: String,
    pub bc: Bc,
    /// Velocity vector of a vibrating patch (complex amplitude). With a `Velocity` condition each
    /// staircase face of the patch then takes the projection of this vector on its own normal,
    /// instead of the patch's normal velocity: the voxel staircase has more area than the true
    /// surface, so a uniform normal velocity on it overestimates the volume flux.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vel: Option<[C64; 3]>,
}

/// Hybrid FE region description.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FeSpec {
    #[serde(default)]
    pub parts: Vec<Part>,
    /// Primitives removed from the solid (e.g. the missing octant of a cat's eye).
    #[serde(default)]
    pub cuts: Vec<Primitive>,
    #[serde(default)]
    pub mesh: Option<MeshSource>,
    /// Uniform scale and translation applied to the imported mesh.
    #[serde(default = "one")]
    pub mesh_scale: f64,
    #[serde(default)]
    pub mesh_offset: [f64; 3],
    /// Boundary conditions per patch (patches not listed are rigid).
    #[serde(default)]
    pub patches: Vec<PatchBc>,
    /// Half extents of the voxel core box (centred at the truncation sphere centre).
    pub core_half: [f64; 3],
    /// Target element size [m].
    pub h: f64,
    /// Number of element layers between the core box and the truncation sphere.
    #[serde(default = "default_layers")]
    pub layers: usize,
}

fn one() -> f64 {
    1.0
}
fn default_layers() -> usize {
    5
}

// ------------------------------------------------------------------ triangle surface meshes

#[derive(Clone, Debug, Default)]
pub struct SurfaceMesh {
    pub verts: Vec<V3>,
    pub tris: Vec<[usize; 3]>,
    pub tri_patch: Vec<usize>,
    pub patch_names: Vec<String>,
    /// Triangles of each closed shell (OBJ object / STL solid).
    pub shells: Vec<Vec<usize>>,
}

impl SurfaceMesh {
    fn patch_id(&mut self, name: &str) -> usize {
        if let Some(i) = self.patch_names.iter().position(|n| n == name) {
            return i;
        }
        self.patch_names.push(name.to_string());
        self.patch_names.len() - 1
    }

    /// Parse Wavefront OBJ: `o` starts a new closed shell, `g`/`usemtl` set the patch name.
    pub fn parse_obj(text: &str) -> Result<SurfaceMesh, String> {
        let mut m = SurfaceMesh::default();
        let mut patch = String::from("wall");
        let mut obj_name: Option<String> = None;
        let mut shell: Vec<usize> = Vec::new();
        for (ln, line) in text.lines().enumerate() {
            let line = line.trim();
            let mut it = line.split_whitespace();
            match it.next() {
                Some("v") => {
                    let c: Vec<f64> = it
                        .take(3)
                        .map(|s| s.parse::<f64>())
                        .collect::<Result<_, _>>()
                        .map_err(|e| format!("OBJ line {}: {e}", ln + 1))?;
                    if c.len() < 3 {
                        return Err(format!("OBJ line {}: vertex needs 3 coordinates", ln + 1));
                    }
                    m.verts.push(V3::new(c[0], c[1], c[2]));
                }
                Some("o") => {
                    if !shell.is_empty() {
                        m.shells.push(std::mem::take(&mut shell));
                    }
                    let name = it.collect::<Vec<_>>().join(" ");
                    obj_name = Some(name.clone());
                    patch = name;
                }
                Some("g") | Some("usemtl") => {
                    let name = it.collect::<Vec<_>>().join(" ");
                    if !name.is_empty() {
                        patch = name;
                    } else if let Some(o) = &obj_name {
                        patch = o.clone();
                    }
                }
                Some("f") => {
                    let mut idx = Vec::new();
                    for tok in it {
                        let first = tok.split('/').next().unwrap_or("");
                        let i: i64 =
                            first.parse().map_err(|_| format!("OBJ line {}: bad face index '{tok}'", ln + 1))?;
                        let i = if i < 0 { m.verts.len() as i64 + i } else { i - 1 };
                        if i < 0 || i as usize >= m.verts.len() {
                            return Err(format!("OBJ line {}: face index out of range", ln + 1));
                        }
                        idx.push(i as usize);
                    }
                    let pid = m.patch_id(&patch.clone());
                    for t in 1..idx.len().saturating_sub(1) {
                        m.tris.push([idx[0], idx[t], idx[t + 1]]);
                        m.tri_patch.push(pid);
                        shell.push(m.tris.len() - 1);
                    }
                }
                _ => {}
            }
        }
        if !shell.is_empty() {
            m.shells.push(shell);
        }
        if m.tris.is_empty() {
            return Err("OBJ file contains no faces".into());
        }
        Ok(m)
    }

    /// Parse ASCII or binary STL; each `solid` becomes a shell and a patch.
    pub fn parse_stl(bytes: &[u8]) -> Result<SurfaceMesh, String> {
        let mut m = SurfaceMesh::default();
        let is_ascii =
            bytes.starts_with(b"solid") && std::str::from_utf8(bytes).map(|s| s.contains("facet")).unwrap_or(false);
        if is_ascii {
            let text = std::str::from_utf8(bytes).unwrap();
            let mut shell = Vec::new();
            let mut pid = 0;
            let mut tri = Vec::new();
            for line in text.lines() {
                let mut it = line.split_whitespace();
                match it.next() {
                    Some("solid") => {
                        let name = it.collect::<Vec<_>>().join(" ");
                        pid = m.patch_id(if name.is_empty() { "wall" } else { &name });
                    }
                    Some("vertex") => {
                        let c: Vec<f64> = it.take(3).filter_map(|s| s.parse().ok()).collect();
                        if c.len() == 3 {
                            m.verts.push(V3::new(c[0], c[1], c[2]));
                            tri.push(m.verts.len() - 1);
                        }
                    }
                    Some("endfacet") => {
                        if tri.len() == 3 {
                            m.tris.push([tri[0], tri[1], tri[2]]);
                            m.tri_patch.push(pid);
                            shell.push(m.tris.len() - 1);
                        }
                        tri.clear();
                    }
                    Some("endsolid") if !shell.is_empty() => {
                        m.shells.push(std::mem::take(&mut shell));
                    }
                    _ => {}
                }
            }
            if !shell.is_empty() {
                m.shells.push(shell);
            }
        } else {
            if bytes.len() < 84 {
                return Err("STL file too short".into());
            }
            let n = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
            if bytes.len() < 84 + 50 * n {
                return Err("truncated binary STL".into());
            }
            let pid = m.patch_id("wall");
            let f = |o: usize| f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]) as f64;
            let mut shell = Vec::new();
            for t in 0..n {
                let o = 84 + 50 * t + 12;
                let mut ids = [0usize; 3];
                for (v, id) in ids.iter_mut().enumerate() {
                    let b = o + 12 * v;
                    m.verts.push(V3::new(f(b), f(b + 4), f(b + 8)));
                    *id = m.verts.len() - 1;
                }
                m.tris.push(ids);
                m.tri_patch.push(pid);
                shell.push(t);
            }
            m.shells.push(shell);
        }
        if m.tris.is_empty() {
            return Err("STL file contains no facets".into());
        }
        Ok(m)
    }

    pub fn transformed(mut self, scale: f64, offset: [f64; 3]) -> Self {
        let o = V3::from_arr(offset);
        for v in self.verts.iter_mut() {
            *v = *v * scale + o;
        }
        self
    }

    pub fn bbox(&self) -> Aabb {
        let mut bb = Aabb::empty();
        for v in &self.verts {
            bb.add(*v);
        }
        bb
    }

    fn shell_contains(&self, shell: &[usize], p: V3) -> bool {
        // ray parity test along a fixed, "generic" direction
        let d =
            V3::new(0.5773502691896257, 0.5773502691896258, 0.577_350_269_189_626) + V3::new(1.3e-4, -2.1e-4, 0.7e-4);
        let mut cnt = 0;
        for &t in shell {
            let [a, b, c] = self.tris[t];
            if ray_tri(p, d, self.verts[a], self.verts[b], self.verts[c]) {
                cnt += 1;
            }
        }
        cnt % 2 == 1
    }

    pub fn contains(&self, p: V3) -> bool {
        self.shells.iter().any(|s| self.shell_contains(s, p))
    }

    /// Patch of the triangle closest to `p`.
    pub fn nearest_patch(&self, p: V3) -> (usize, f64) {
        let mut best = (0, f64::MAX);
        for (t, tri) in self.tris.iter().enumerate() {
            let d = point_tri_dist(p, self.verts[tri[0]], self.verts[tri[1]], self.verts[tri[2]]);
            if d < best.1 {
                best = (self.tri_patch[t], d);
            }
        }
        best
    }

    /// Write as OBJ with one object per shell.
    pub fn to_obj(&self) -> String {
        let mut s = String::from("# generated by wbm\n");
        for v in &self.verts {
            s += &format!("v {:.6} {:.6} {:.6}\n", v.x, v.y, v.z);
        }
        for (si, shell) in self.shells.iter().enumerate() {
            let pname = shell.first().map(|&t| self.patch_names[self.tri_patch[t]].clone()).unwrap_or_default();
            s += &format!("o {}_{}\n", pname, si);
            let mut cur = usize::MAX;
            for &t in shell {
                if self.tri_patch[t] != cur {
                    cur = self.tri_patch[t];
                    s += &format!("g {}\n", self.patch_names[cur]);
                }
                let [a, b, c] = self.tris[t];
                s += &format!("f {} {} {}\n", a + 1, b + 1, c + 1);
            }
        }
        s
    }
}

fn ray_tri(o: V3, d: V3, a: V3, b: V3, c: V3) -> bool {
    let e1 = b - a;
    let e2 = c - a;
    let p = d.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-14 {
        return false;
    }
    let inv = 1.0 / det;
    let t = o - a;
    let u = t.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return false;
    }
    let q = t.cross(e1);
    let v = d.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return false;
    }
    e2.dot(q) * inv > 0.0
}

fn point_tri_dist(p: V3, a: V3, b: V3, c: V3) -> f64 {
    // closest point on triangle (Ericson, Real-Time Collision Detection)
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return p.dist(a);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return p.dist(b);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return p.dist(a + ab * v);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return p.dist(c);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return p.dist(a + ac * w);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return p.dist(b + (c - b) * w);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    p.dist(a + ab * v + ac * w)
}

pub fn load_mesh(src: &MeshSource) -> Result<SurfaceMesh, String> {
    match src {
        MeshSource::Inline { obj } => SurfaceMesh::parse_obj(obj),
        MeshSource::Builtin { name } => crate::meshgen::builtin(name).ok_or(format!("unknown built-in mesh '{name}'")),
        MeshSource::File { path } => {
            let bytes = std::fs::read(path).map_err(|e| format!("cannot read mesh {path}: {e}"))?;
            if path.to_lowercase().ends_with(".stl") {
                SurfaceMesh::parse_stl(&bytes)
            } else {
                SurfaceMesh::parse_obj(&String::from_utf8_lossy(&bytes))
            }
        }
    }
}

/// The solid obstacle: union of primitives and imported shells minus cut primitives.
pub struct Solid {
    pub parts: Vec<Part>,
    pub cuts: Vec<Primitive>,
    pub mesh: Option<SurfaceMesh>,
}

impl Solid {
    pub fn from_spec(spec: &FeSpec) -> Result<Solid, String> {
        let mesh = match &spec.mesh {
            Some(src) => Some(load_mesh(src)?.transformed(spec.mesh_scale, spec.mesh_offset)),
            None => None,
        };
        Ok(Solid { parts: spec.parts.clone(), cuts: spec.cuts.clone(), mesh })
    }

    pub fn contains(&self, p: V3) -> bool {
        if self.cuts.iter().any(|c| c.contains(p)) {
            return false;
        }
        self.parts.iter().any(|q| q.shape.contains(p)) || self.mesh.as_ref().is_some_and(|m| m.contains(p))
    }

    pub fn bbox(&self) -> Aabb {
        let mut bb = Aabb::empty();
        for p in &self.parts {
            let b = p.shape.bbox();
            bb.add(b.min);
            bb.add(b.max);
        }
        if let Some(m) = &self.mesh {
            let b = m.bbox();
            bb.add(b.min);
            bb.add(b.max);
        }
        bb
    }

    /// Name of the boundary patch closest to the surface point `p`.
    pub fn patch_at(&self, p: V3) -> String {
        let mut best = (String::from("wall"), f64::MAX);
        for part in &self.parts {
            let d = part.shape.surface_distance(p);
            if d < best.1 {
                best = (part.patch.clone(), d);
            }
        }
        for c in &self.cuts {
            let d = c.surface_distance(p);
            if d < best.1 {
                // a cut surface belongs to the part it was cut from
                let owner = self.parts.iter().find(|q| q.shape.contains(p)).map(|q| q.patch.clone());
                best = (owner.unwrap_or_else(|| "cut".into()), d);
            }
        }
        if let Some(m) = &self.mesh {
            let (pid, d) = m.nearest_patch(p);
            if d < best.1 {
                best = (m.patch_names[pid].clone(), d);
            }
        }
        best.0
    }
}

// ------------------------------------------------------------------ hexahedral mesh

/// A quadrilateral boundary face of the FE mesh.
#[derive(Clone, Debug)]
pub struct BFace {
    pub nodes: [usize; 4],
    pub patch: usize,
    pub elem: usize,
}

pub struct FeMesh {
    pub center: V3,
    pub half: [f64; 3],
    pub radius: f64,
    pub n: [usize; 3],
    pub cell: [f64; 3],
    pub layers: usize,
    pub nodes: Vec<V3>,
    pub elems: Vec<[usize; 8]>,
    /// Element id of each core voxel (None: solid).
    core_elem: Vec<Option<usize>>,
    /// Shell element ids: [face][iu][iv][layer].
    shell_elem: Vec<Vec<usize>>,
    /// Obstacle surface faces.
    pub bfaces: Vec<BFace>,
    /// Faces on the truncation sphere (coupling with the unbounded WB subdomain).
    pub outer: Vec<BFace>,
    pub patch_names: Vec<String>,
    pub n_solid_voxels: usize,
    /// Vibrating patches of the spec that received no face (thinner or smaller than h): they radiate nothing.
    pub lost_patches: Vec<String>,
}

/// Face description of the core box: (normal axis, sign).
const FACES: [(usize, f64); 6] = [(0, -1.0), (0, 1.0), (1, -1.0), (1, 1.0), (2, -1.0), (2, 1.0)];

fn face_axes(axis: usize) -> (usize, usize) {
    ((axis + 1) % 3, (axis + 2) % 3)
}

impl FeMesh {
    pub fn build(spec: &FeSpec, center: V3, radius: f64) -> Result<FeMesh, String> {
        if !spec.h.is_finite() || spec.h <= 0.0 {
            return Err("FE element size h must be positive and finite".into());
        }
        if !radius.is_finite() || radius <= 0.0 {
            return Err("FE truncation radius must be positive and finite".into());
        }
        let half = spec.core_half;
        if half.iter().any(|x| !x.is_finite() || *x <= 0.0) {
            return Err("FE core half extents must be positive and finite".into());
        }
        let solid = Solid::from_spec(spec)?;
        let corner = V3::from_arr(half).norm();
        if corner >= radius * 0.999 {
            return Err(format!(
                "the FE core box (corner distance {corner:.3} m) must lie inside the truncation sphere (R = {radius:.3} m)"
            ));
        }
        let n: [usize; 3] = std::array::from_fn(|a| {
            let v = (2.0 * half[a] / spec.h).round();
            if !v.is_finite() || v > 4096.0 { 4096 } else { (v as usize).max(2) }
        });
        let cell: [f64; 3] = std::array::from_fn(|a| 2.0 * half[a] / n[a] as f64);
        let bb = solid.bbox();
        for a in 0..3 {
            if bb.min.get(a) > bb.max.get(a) {
                break; // no solid at all
            }
            if bb.min.get(a) < center.get(a) - half[a] + cell[a] * 0.99
                || bb.max.get(a) > center.get(a) + half[a] - cell[a] * 0.99
            {
                return Err("the solid must fit inside the FE core box with at least one element of clearance".into());
            }
        }
        let origin = center - V3::from_arr(half);
        let vox = |i: usize, j: usize, k: usize| i + n[0] * (j + n[1] * k);
        let nvox = n[0]
            .checked_mul(n[1])
            .and_then(|v| v.checked_mul(n[2]))
            .ok_or_else(|| "FE core voxel grid overflows addressable size (increase h)".to_string())?;
        let ngrid = (n[0] + 1)
            .checked_mul(n[1] + 1)
            .and_then(|v| v.checked_mul(n[2] + 1))
            .ok_or_else(|| "FE core node grid overflows addressable size (increase h)".to_string())?;
        const MAX_FE_CORE_NODES: usize = 2_000_000;
        if ngrid > MAX_FE_CORE_NODES {
            return Err(format!(
                "FE core grid ({}x{}x{}, {ngrid} grid nodes) exceeds safety limit ({MAX_FE_CORE_NODES}); increase FE element size h",
                n[0], n[1], n[2]
            ));
        }
        let solid_flags: Vec<bool> = if crate::sparse::active_parallel_solves() <= 1 && nvox >= 512 {
            (0..nvox)
                .into_par_iter()
                .map(|id| {
                    let i = id % n[0];
                    let j = (id / n[0]) % n[1];
                    let k = id / (n[0] * n[1]);
                    let c = origin
                        + V3::new((i as f64 + 0.5) * cell[0], (j as f64 + 0.5) * cell[1], (k as f64 + 0.5) * cell[2]);
                    solid.contains(c)
                })
                .collect()
        } else {
            (0..nvox)
                .map(|id| {
                    let i = id % n[0];
                    let j = (id / n[0]) % n[1];
                    let k = id / (n[0] * n[1]);
                    let c = origin
                        + V3::new((i as f64 + 0.5) * cell[0], (j as f64 + 0.5) * cell[1], (k as f64 + 0.5) * cell[2]);
                    solid.contains(c)
                })
                .collect()
        };
        let n_solid = solid_flags.iter().filter(|s| **s).count();

        // node numbering
        let gid = |i: usize, j: usize, k: usize| i + (n[0] + 1) * (j + (n[1] + 1) * k);
        let mut node_of_grid: Vec<usize> = vec![usize::MAX; ngrid];
        let mut nodes: Vec<V3> = Vec::new();
        let mut get_node = |i: usize, j: usize, k: usize, nodes: &mut Vec<V3>| -> usize {
            let g = gid(i, j, k);
            if node_of_grid[g] == usize::MAX {
                node_of_grid[g] = nodes.len();
                nodes.push(origin + V3::new(i as f64 * cell[0], j as f64 * cell[1], k as f64 * cell[2]));
            }
            node_of_grid[g]
        };
        let mut elems: Vec<[usize; 8]> = Vec::new();
        let mut core_elem = vec![None; nvox];
        for k in 0..n[2] {
            for j in 0..n[1] {
                for i in 0..n[0] {
                    if solid_flags[vox(i, j, k)] {
                        continue;
                    }
                    let e = [
                        get_node(i, j, k, &mut nodes),
                        get_node(i + 1, j, k, &mut nodes),
                        get_node(i + 1, j + 1, k, &mut nodes),
                        get_node(i, j + 1, k, &mut nodes),
                        get_node(i, j, k + 1, &mut nodes),
                        get_node(i + 1, j, k + 1, &mut nodes),
                        get_node(i + 1, j + 1, k + 1, &mut nodes),
                        get_node(i, j + 1, k + 1, &mut nodes),
                    ];
                    core_elem[vox(i, j, k)] = Some(elems.len());
                    elems.push(e);
                }
            }
        }
        // shell
        let mut shell_nodes: HashMap<(usize, usize), usize> = HashMap::new();
        let layers = spec.layers.max(1);
        let mut shell_elem = Vec::new();
        for &(axis, sign) in &FACES {
            let (ua, va) = face_axes(axis);
            let fixed = if sign < 0.0 { 0 } else { n[axis] };
            let grid = |iu: usize, iv: usize| -> [usize; 3] {
                let mut g = [0usize; 3];
                g[axis] = fixed;
                g[ua] = iu;
                g[va] = iv;
                g
            };
            let mut ids = Vec::new();
            for iu in 0..n[ua] {
                for iv in 0..n[va] {
                    let corners = [grid(iu, iv), grid(iu + 1, iv), grid(iu + 1, iv + 1), grid(iu, iv + 1)];
                    let mut layer_nodes: Vec<[usize; 4]> = Vec::new();
                    for l in 0..=layers {
                        let mut q = [0usize; 4];
                        for (c, g) in corners.iter().enumerate() {
                            let base = get_node(g[0], g[1], g[2], &mut nodes);
                            q[c] = if l == 0 {
                                base
                            } else {
                                *shell_nodes.entry((base, l)).or_insert_with(|| {
                                    let p0 = nodes[base] - center;
                                    let t = l as f64 / layers as f64;
                                    let r0 = p0.norm();
                                    nodes.push(center + p0 * ((1.0 - t) + t * radius / r0));
                                    nodes.len() - 1
                                })
                            };
                        }
                        layer_nodes.push(q);
                    }
                    for l in 0..layers {
                        let (b, t) = (layer_nodes[l], layer_nodes[l + 1]);
                        let mut e = [b[0], b[1], b[2], b[3], t[0], t[1], t[2], t[3]];
                        if hex_det_center(&nodes, &e) < 0.0 {
                            e = [b[0], b[3], b[2], b[1], t[0], t[3], t[2], t[1]];
                        }
                        ids.push(elems.len());
                        elems.push(e);
                    }
                }
            }
            shell_elem.push(ids);
        }
        // obstacle surface faces
        let mut patch_names: Vec<String> = Vec::new();
        let mut bfaces = Vec::new();
        let mut patch_cache: HashMap<String, usize> = HashMap::new();
        for k in 0..n[2] {
            for j in 0..n[1] {
                for i in 0..n[0] {
                    let Some(e) = core_elem[vox(i, j, k)] else { continue };
                    let ijk = [i, j, k];
                    for &(axis, sign) in &FACES {
                        let mut nb = ijk;
                        if sign < 0.0 {
                            if nb[axis] == 0 {
                                continue;
                            }
                            nb[axis] -= 1;
                        } else {
                            nb[axis] += 1;
                            if nb[axis] >= n[axis] {
                                continue;
                            }
                        }
                        if !solid_flags[vox(nb[0], nb[1], nb[2])] {
                            continue;
                        }
                        let (ua, va) = face_axes(axis);
                        let fixed = if sign < 0.0 { ijk[axis] } else { ijk[axis] + 1 };
                        let g = |du: usize, dv: usize| {
                            let mut gg = ijk;
                            gg[axis] = fixed;
                            gg[ua] += du;
                            gg[va] += dv;
                            node_of_grid[gid(gg[0], gg[1], gg[2])]
                        };
                        let quad = [g(0, 0), g(1, 0), g(1, 1), g(0, 1)];
                        let fc = (nodes[quad[0]] + nodes[quad[1]] + nodes[quad[2]] + nodes[quad[3]]) * 0.25;
                        let name = solid.patch_at(fc);
                        let pid = *patch_cache.entry(name.clone()).or_insert_with(|| {
                            patch_names.push(name.clone());
                            patch_names.len() - 1
                        });
                        bfaces.push(BFace { nodes: quad, patch: pid, elem: e });
                    }
                }
            }
        }
        // A vibrating patch that received no voxel face radiates nothing: a feature thinner than the
        // element size keeps no voxel centre inside the solid, and a small patch next to a larger one
        // loses its faces to the closest-patch assignment. If no vibrating patch is left the result
        // would be silence, so that is an error; otherwise the lost patches are reported.
        let vibrating: Vec<&str> =
            spec.patches.iter().filter(|pb| matches!(pb.bc, Bc::Velocity { .. })).map(|pb| pb.name.as_str()).collect();
        let lost_patches: Vec<String> =
            vibrating.iter().filter(|n| !patch_names.iter().any(|p| p == *n)).map(|n| n.to_string()).collect();
        if !vibrating.is_empty() && lost_patches.len() == vibrating.len() {
            return Err(format!(
                "the vibrating surface{} '{}' {} no faces in the FE near field: thinner or smaller than the \
                 FE element size h = {:.4} m (voxels are kept as solid only when their centre lies inside it). \
                 Model it as a solid at least 2·h thick, for example the equivalent piston of a thin cone or \
                 panel, or reduce h",
                if lost_patches.len() > 1 { "s" } else { "" },
                lost_patches.join("', '"),
                if lost_patches.len() > 1 { "have" } else { "has" },
                spec.h
            ));
        }
        // outer faces: top face of the last shell layer
        let mut outer = Vec::new();
        for ids in &shell_elem {
            for (c, &e) in ids.iter().enumerate() {
                if c % layers == layers - 1 {
                    let el = elems[e];
                    outer.push(BFace { nodes: [el[4], el[5], el[6], el[7]], patch: usize::MAX, elem: e });
                }
            }
        }
        Ok(FeMesh {
            center,
            half,
            radius,
            n,
            cell,
            layers,
            nodes,
            elems,
            core_elem,
            shell_elem,
            bfaces,
            outer,
            patch_names,
            n_solid_voxels: n_solid,
            lost_patches,
        })
    }

    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Find the element containing `x` and its natural coordinates.
    pub fn locate(&self, x: V3) -> Option<(usize, [f64; 3])> {
        let d = x - self.center;
        let r = d.norm();
        if r > self.radius * (1.0 + 1e-9) {
            return None;
        }
        let rel: [f64; 3] = std::array::from_fn(|a| d.get(a) / self.half[a]);
        let (axis, m) = (0..3).map(|a| (a, rel[a].abs())).fold((0, 0.0), |b, c| if c.1 > b.1 { c } else { b });
        if m <= 1.0 {
            let idx: [usize; 3] = std::array::from_fn(|a| {
                (((d.get(a) + self.half[a]) / self.cell[a]).floor() as isize).clamp(0, self.n[a] as isize - 1) as usize
            });
            let e = self.core_elem[idx[0] + self.n[0] * (idx[1] + self.n[1] * idx[2])]?;
            let xi: [f64; 3] =
                std::array::from_fn(|a| 2.0 * ((d.get(a) + self.half[a]) / self.cell[a] - idx[a] as f64) - 1.0);
            return Some((e, xi));
        }
        // shell: radial projection onto the core box face
        let q = d / m;
        let rq = q.norm();
        let t = ((r - rq) / (self.radius - rq)).clamp(0.0, 1.0);
        let sign = if rel[axis] < 0.0 { 0 } else { 1 };
        let face = 2 * axis + sign;
        let (ua, va) = face_axes(axis);
        let iu =
            (((q.get(ua) + self.half[ua]) / self.cell[ua]).floor() as isize).clamp(0, self.n[ua] as isize - 1) as usize;
        let iv =
            (((q.get(va) + self.half[va]) / self.cell[va]).floor() as isize).clamp(0, self.n[va] as isize - 1) as usize;
        let l = ((t * self.layers as f64).floor() as usize).min(self.layers - 1);
        let e = self.shell_elem[face][(iu * self.n[va] + iv) * self.layers + l];
        let xi = self.natural(e, x)?;
        Some((e, xi))
    }

    /// Natural coordinates of `x` in element `e` (Newton iteration on the trilinear map).
    fn natural(&self, e: usize, x: V3) -> Option<[f64; 3]> {
        let xs: [V3; 8] = std::array::from_fn(|i| self.nodes[self.elems[e][i]]);
        let mut xi = [0.0f64; 3];
        for _ in 0..20 {
            let (n, dn) = shape(xi);
            let mut p = V3::ZERO;
            let mut jm = [[0.0f64; 3]; 3]; // jm[a][b] = dx_a / dxi_b
            for i in 0..8 {
                p = p + xs[i] * n[i];
                for a in 0..3 {
                    for b in 0..3 {
                        jm[a][b] += xs[i].get(a) * dn[i][b];
                    }
                }
            }
            let r = x - p;
            let inv = inv3(jm)?;
            let mut dx = [0.0; 3];
            for b in 0..3 {
                dx[b] = inv[b][0] * r.x + inv[b][1] * r.y + inv[b][2] * r.z;
            }
            for b in 0..3 {
                xi[b] += dx[b];
            }
            if dx.iter().map(|v| v.abs()).fold(0.0, f64::max) < 1e-12 {
                break;
            }
        }
        Some(xi.map(|v| v.clamp(-1.0, 1.0)))
    }

    /// Pressure and gradient at a physical point `x` known to lie in (or on) element `e`.
    pub fn interpolate_at(&self, values: &[C64], e: usize, x: V3) -> (C64, [C64; 3]) {
        let xi = self.natural(e, x).unwrap_or([0.0; 3]);
        self.interpolate(values, e, xi)
    }

    /// Pressure and gradient from nodal values in element `e` at natural coordinates `xi`.
    pub fn interpolate(&self, values: &[C64], e: usize, xi: [f64; 3]) -> (C64, [C64; 3]) {
        let (n, dn) = shape(xi);
        let mut jm = [[0.0f64; 3]; 3];
        for i in 0..8 {
            let x = self.nodes[self.elems[e][i]];
            for a in 0..3 {
                for b in 0..3 {
                    jm[a][b] += x.get(a) * dn[i][b];
                }
            }
        }
        let inv = inv3(jm).unwrap_or([[0.0; 3]; 3]);
        let mut p = C64::new(0.0, 0.0);
        let mut dxi = [C64::new(0.0, 0.0); 3];
        for i in 0..8 {
            let v = values[self.elems[e][i]];
            p += v * n[i];
            for b in 0..3 {
                dxi[b] += v * dn[i][b];
            }
        }
        // ∇p = J^{-T} ∂p/∂ξ
        let mut g = [C64::new(0.0, 0.0); 3];
        for a in 0..3 {
            for b in 0..3 {
                g[a] += dxi[b] * inv[b][a];
            }
        }
        (p, g)
    }
}

fn inv3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if det.abs() < 1e-300 {
        return None;
    }
    let id = 1.0 / det;
    Some([
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * id,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * id,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * id,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * id,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * id,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * id,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * id,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * id,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * id,
        ],
    ])
}

const CORNERS: [[f64; 3]; 8] = [
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
];

/// Trilinear shape functions and their natural derivatives.
pub fn shape(xi: [f64; 3]) -> ([f64; 8], [[f64; 3]; 8]) {
    let mut n = [0.0; 8];
    let mut dn = [[0.0; 3]; 8];
    for i in 0..8 {
        let c = CORNERS[i];
        let f = [1.0 + c[0] * xi[0], 1.0 + c[1] * xi[1], 1.0 + c[2] * xi[2]];
        n[i] = 0.125 * f[0] * f[1] * f[2];
        dn[i] = [0.125 * c[0] * f[1] * f[2], 0.125 * c[1] * f[0] * f[2], 0.125 * c[2] * f[0] * f[1]];
    }
    (n, dn)
}

fn hex_det_center(nodes: &[V3], e: &[usize; 8]) -> f64 {
    let (_, dn) = shape([0.0; 3]);
    let mut jm = [[0.0f64; 3]; 3];
    for i in 0..8 {
        for a in 0..3 {
            for b in 0..3 {
                jm[a][b] += nodes[e[i]].get(a) * dn[i][b];
            }
        }
    }
    jm[0][0] * (jm[1][1] * jm[2][2] - jm[1][2] * jm[2][1]) - jm[0][1] * (jm[1][0] * jm[2][2] - jm[1][2] * jm[2][0])
        + jm[0][2] * (jm[1][0] * jm[2][1] - jm[1][1] * jm[2][0])
}

/// Element stiffness and mass matrices (2×2×2 Gauss).
fn element_km(nodes: &[V3], e: &[usize; 8]) -> ([[f64; 8]; 8], [[f64; 8]; 8]) {
    let g = 1.0 / 3f64.sqrt();
    let mut k = [[0.0; 8]; 8];
    let mut m = [[0.0; 8]; 8];
    for gp in CORNERS {
        let xi = [gp[0] * g, gp[1] * g, gp[2] * g];
        let (n, dn) = shape(xi);
        let mut jm = [[0.0f64; 3]; 3];
        for i in 0..8 {
            for a in 0..3 {
                for b in 0..3 {
                    jm[a][b] += nodes[e[i]].get(a) * dn[i][b];
                }
            }
        }
        let det = hex_det(jm);
        let Some(inv) = inv3(jm) else {
            continue;
        };
        let mut gx = [[0.0f64; 3]; 8];
        for i in 0..8 {
            for a in 0..3 {
                gx[i][a] = (0..3).map(|b| dn[i][b] * inv[b][a]).sum();
            }
        }
        let w = det.abs();
        for i in 0..8 {
            for j in 0..8 {
                k[i][j] += w * (gx[i][0] * gx[j][0] + gx[i][1] * gx[j][1] + gx[i][2] * gx[j][2]);
                m[i][j] += w * n[i] * n[j];
            }
        }
    }
    (k, m)
}

fn hex_det(jm: [[f64; 3]; 3]) -> f64 {
    jm[0][0] * (jm[1][1] * jm[2][2] - jm[1][2] * jm[2][1]) - jm[0][1] * (jm[1][0] * jm[2][2] - jm[1][2] * jm[2][0])
        + jm[0][2] * (jm[1][0] * jm[2][1] - jm[1][1] * jm[2][0])
}

/// Gauss points on a bilinear quadrilateral: (position, unit normal (unoriented), weight, shape values).
pub fn quad_points(nodes: &[V3], q: &[usize; 4], order: usize) -> Vec<(V3, V3, f64, [f64; 4])> {
    let rule = crate::special::gauss_legendre(order);
    let x: [V3; 4] = std::array::from_fn(|i| nodes[q[i]]);
    let mut out = Vec::new();
    for (a, wa) in rule.0.iter().zip(&rule.1) {
        for (b, wb) in rule.0.iter().zip(&rule.1) {
            let n = [
                0.25 * (1.0 - a) * (1.0 - b),
                0.25 * (1.0 + a) * (1.0 - b),
                0.25 * (1.0 + a) * (1.0 + b),
                0.25 * (1.0 - a) * (1.0 + b),
            ];
            let dna = [-0.25 * (1.0 - b), 0.25 * (1.0 - b), 0.25 * (1.0 + b), -0.25 * (1.0 + b)];
            let dnb = [-0.25 * (1.0 - a), -0.25 * (1.0 + a), 0.25 * (1.0 + a), 0.25 * (1.0 - a)];
            let mut p = V3::ZERO;
            let mut ta = V3::ZERO;
            let mut tb = V3::ZERO;
            for i in 0..4 {
                p = p + x[i] * n[i];
                ta = ta + x[i] * dna[i];
                tb = tb + x[i] * dnb[i];
            }
            let c = ta.cross(tb);
            let dj = c.norm();
            out.push((p, c / dj, wa * wb * dj, n));
        }
    }
    out
}

/// Assembled FE system `A_FE d = f_FE` (before coupling with the unbounded WB model).
pub struct FeSystem {
    pub triplets: Vec<(usize, usize, C64)>,
    pub rhs: Vec<C64>,
}

/// Element stiffness and mass matrices for a uniform axis-aligned core brick of dimensions `cell`.
fn core_brick_km(cell: [f64; 3]) -> ([[f64; 8]; 8], [[f64; 8]; 8]) {
    let nodes = [
        V3::new(0.0, 0.0, 0.0),
        V3::new(cell[0], 0.0, 0.0),
        V3::new(cell[0], cell[1], 0.0),
        V3::new(0.0, cell[1], 0.0),
        V3::new(0.0, 0.0, cell[2]),
        V3::new(cell[0], 0.0, cell[2]),
        V3::new(cell[0], cell[1], cell[2]),
        V3::new(0.0, cell[1], cell[2]),
    ];
    element_km(&nodes, &[0, 1, 2, 3, 4, 5, 6, 7])
}

/// Assemble `K − k²M` plus obstacle boundary conditions (weak form, Bergen 2010, eq. 7.4/7.14–7.15).
///
/// Sign conventions follow the WB part: `Velocity::vn` is the wall velocity into the fluid
/// (`∂p/∂n = jρω v_n` with `n` the outward normal of the fluid), `Impedance::z = p / v_n`
/// with `v_n` into the wall (`∂p/∂n = −jρω p/Z`).
pub fn assemble(
    mesh: &FeMesh,
    patch_bc: &[Bc],
    patch_vel: &[Option<[C64; 3]>],
    k: C64,
    rho: f64,
    omega: f64,
    zc: C64,
) -> FeSystem {
    assemble_cancellable(mesh, patch_bc, patch_vel, k, rho, omega, zc, None)
        .expect("FE assembly without cancellation flag")
}

/// Cancellable variant of [`assemble`] that avoids storing intermediate element blocks and avoids
/// nested Rayon parallelism when called inside a parallel frequency sweep.
pub fn assemble_cancellable(
    mesh: &FeMesh,
    patch_bc: &[Bc],
    patch_vel: &[Option<[C64; 3]>],
    k: C64,
    rho: f64,
    omega: f64,
    zc: C64,
    cancel: Option<&AtomicBool>,
) -> Result<FeSystem, String> {
    let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
    if is_cancelled() {
        return Err(CANCELLED.into());
    }
    let k2 = k * k;
    let n_shell: usize = mesh.shell_elem.iter().map(|v| v.len()).sum();
    let n_core = mesh.elems.len().saturating_sub(n_shell);
    let elem_trips = mesh.elems.len() * 64;
    let mut triplets = Vec::with_capacity(elem_trips + mesh.bfaces.len() * 16);

    // Core voxels share identical axis-aligned brick geometry, so K and M are evaluated once.
    if n_core > 0 {
        let (kk_core, mm_core) = core_brick_km(mesh.cell);
        let mut ke_core = [[C64::new(0.0, 0.0); 8]; 8];
        for i in 0..8 {
            for j in 0..8 {
                ke_core[i][j] = C64::new(kk_core[i][j], 0.0) - k2 * mm_core[i][j];
            }
        }
        for (idx, e) in mesh.elems[..n_core].iter().enumerate() {
            if idx & 511 == 0 && is_cancelled() {
                return Err(CANCELLED.into());
            }
            for i in 0..8 {
                for j in 0..8 {
                    triplets.push((e[i], e[j], ke_core[i][j]));
                }
            }
        }
    }

    // Shell elements (and any remaining elements) write directly into triplets without an intermediate Vec.
    let shell_elems = &mesh.elems[n_core..];
    if !shell_elems.is_empty() {
        let use_par = crate::sparse::active_parallel_solves() <= 1 && shell_elems.len() >= 128;
        if use_par {
            let shell_off = triplets.len();
            triplets.resize(elem_trips, (0, 0, C64::new(0.0, 0.0)));
            let aborted = AtomicBool::new(false);
            shell_elems.par_chunks(128).zip(triplets[shell_off..elem_trips].par_chunks_mut(128 * 64)).for_each(
                |(es, out)| {
                    if aborted.load(Ordering::Relaxed) || is_cancelled() {
                        aborted.store(true, Ordering::Relaxed);
                        return;
                    }
                    let mut w = 0;
                    for e in es {
                        let (kk, mm) = element_km(&mesh.nodes, e);
                        for i in 0..8 {
                            for j in 0..8 {
                                out[w] = (e[i], e[j], C64::new(kk[i][j], 0.0) - k2 * mm[i][j]);
                                w += 1;
                            }
                        }
                    }
                },
            );
            if aborted.load(Ordering::Relaxed) {
                return Err(CANCELLED.into());
            }
        } else {
            for (idx, e) in shell_elems.iter().enumerate() {
                if idx & 255 == 0 && is_cancelled() {
                    return Err(CANCELLED.into());
                }
                let (kk, mm) = element_km(&mesh.nodes, e);
                for i in 0..8 {
                    for j in 0..8 {
                        triplets.push((e[i], e[j], C64::new(kk[i][j], 0.0) - k2 * mm[i][j]));
                    }
                }
            }
        }
    }

    let mut rhs = vec![C64::new(0.0, 0.0); mesh.n_nodes()];
    let jro = J * rho * omega;
    for (bi, bf) in mesh.bfaces.iter().enumerate() {
        if bi & 511 == 0 && is_cancelled() {
            return Err(CANCELLED.into());
        }
        let bc = patch_bc.get(bf.patch).cloned().unwrap_or(Bc::Rigid);
        match bc {
            Bc::Rigid | Bc::Interface => {}
            Bc::Velocity { vn } => {
                // a velocity vector: its component along this face's normal into the fluid
                // (from the face center towards the center of the fluid element)
                let vn = match patch_vel.get(bf.patch).copied().flatten() {
                    Some(v) => {
                        let fc = bf.nodes.iter().fold(V3::default(), |a, i| a + mesh.nodes[*i]) * 0.25;
                        let ec = mesh.elems[bf.elem].iter().fold(V3::default(), |a, i| a + mesh.nodes[*i]) * 0.125;
                        let d = ec - fc;
                        let l = d.norm().max(1e-300);
                        v[0] * (d.x / l) + v[1] * (d.y / l) + v[2] * (d.z / l)
                    }
                    None => vn,
                };
                for (_, _, w, n) in quad_points(&mesh.nodes, &bf.nodes, 2) {
                    for i in 0..4 {
                        rhs[bf.nodes[i]] += jro * vn * (w * n[i]);
                    }
                }
            }
            Bc::Impedance { .. } | Bc::Absorbing => {
                let z = if let Bc::Impedance { z } = bc { z } else { zc };
                let fac = jro / z;
                for (_, _, w, n) in quad_points(&mesh.nodes, &bf.nodes, 2) {
                    for i in 0..4 {
                        for j in 0..4 {
                            triplets.push((bf.nodes[i], bf.nodes[j], fac * (w * n[i] * n[j])));
                        }
                    }
                }
            }
            Bc::Pressure { p } => {
                // penalty enforcement
                let beta = 1e8 / mesh.cell[0];
                for (_, _, w, n) in quad_points(&mesh.nodes, &bf.nodes, 2) {
                    for i in 0..4 {
                        rhs[bf.nodes[i]] += p * (beta * w * n[i]);
                        for j in 0..4 {
                            triplets.push((bf.nodes[i], bf.nodes[j], C64::new(beta * w * n[i] * n[j], 0.0)));
                        }
                    }
                }
            }
        }
    }
    Ok(FeSystem { triplets, rhs })
}

/// Map patch names to velocity vectors (see `PatchBc::vel`).
pub fn patch_vels(mesh: &FeMesh, spec: &FeSpec) -> Vec<Option<[C64; 3]>> {
    mesh.patch_names.iter().map(|name| spec.patches.iter().find(|p| &p.name == name).and_then(|p| p.vel)).collect()
}

/// Map patch names to boundary conditions.
pub fn patch_bcs(mesh: &FeMesh, spec: &FeSpec) -> Vec<Bc> {
    mesh.patch_names
        .iter()
        .map(|name| spec.patches.iter().find(|p| &p.name == name).map(|p| p.bc.clone()).unwrap_or(Bc::Rigid))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec_sphere(r: f64) -> FeSpec {
        FeSpec {
            parts: vec![Part { shape: Primitive::Sphere { c: [0.0; 3], r }, patch: "sphere".into() }],
            cuts: vec![],
            mesh: None,
            mesh_scale: 1.0,
            mesh_offset: [0.0; 3],
            patches: vec![],
            core_half: [0.3; 3],
            h: 0.06,
            layers: 3,
        }
    }

    #[test]
    fn cylinder_bbox_is_exact() {
        // a piston along x: no padding by the radius along its own axis
        let c = Primitive::Cylinder { a: [-0.03, 0.0, 0.0], b: [0.01, 0.0, 0.0], r: 0.0648 };
        let bb = c.bbox();
        assert!((bb.min.get(0) + 0.03).abs() < 1e-12 && (bb.max.get(0) - 0.01).abs() < 1e-12);
        assert!((bb.max.get(1) - 0.0648).abs() < 1e-12 && (bb.min.get(2) + 0.0648).abs() < 1e-12);
    }

    #[test]
    fn mesh_volume_and_locate() {
        let mesh = FeMesh::build(&spec_sphere(0.15), V3::ZERO, 0.6).unwrap();
        // total volume = ball volume − solid voxels volume
        let mut vol = 0.0;
        for e in &mesh.elems {
            let (_, m) = element_km(&mesh.nodes, e);
            vol += m.iter().flatten().sum::<f64>();
        }
        let solid = mesh.n_solid_voxels as f64 * mesh.cell[0].powi(3);
        let ball = 4.0 / 3.0 * std::f64::consts::PI * 0.6f64.powi(3);
        // shell facets approximate the sphere from inside
        assert!((vol + solid - ball).abs() / ball < 0.03, "vol {vol} solid {solid} ball {ball}");
        for p in [V3::new(0.5, 0.1, -0.2), V3::new(0.25, 0.28, 0.1), V3::new(-0.1, -0.55, 0.05)] {
            let (e, xi) = mesh.locate(p).unwrap();
            let (n, _) = shape(xi);
            let mut q = V3::ZERO;
            for i in 0..8 {
                q = q + mesh.nodes[mesh.elems[e][i]] * n[i];
            }
            assert!(q.dist(p) < 1e-9, "{p:?} -> {q:?}");
        }
        assert!(mesh.locate(V3::ZERO).is_none());
    }

    #[test]
    fn vibrating_patch_thinner_than_voxels_is_an_error() {
        let plate = |t: f64| FeSpec {
            parts: vec![Part {
                shape: Primitive::Box { min: [-0.5 * t, -0.2, -0.2], max: [0.5 * t, 0.2, 0.2] },
                patch: "panel".into(),
            }],
            patches: vec![PatchBc { name: "panel".into(), bc: Bc::Velocity { vn: C64::new(1e-3, 0.0) }, vel: None }],
            ..spec_sphere(0.1)
        };
        // 4 mm panel on 60 mm voxels (centres at ±30 mm): no voxel is solid, the source would vanish
        let err = FeMesh::build(&plate(0.004), V3::ZERO, 0.6).err().expect("thin vibrating panel must be rejected");
        assert!(err.contains("'panel'") && err.contains("FE element size"), "{err}");
        // 200 mm panel: resolved, and the patch gets faces
        let mesh = FeMesh::build(&plate(0.2), V3::ZERO, 0.6).unwrap();
        let pid = mesh.patch_names.iter().position(|n| n == "panel").unwrap();
        assert!(mesh.bfaces.iter().any(|f| f.patch == pid));
    }

    #[test]
    fn obj_roundtrip_and_inside() {
        let obj = "o box\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\ng side\nf 1 2 3 4\nf 5 8 7 6\nf 1 5 6 2\nf 2 6 7 3\nf 3 7 8 4\nf 4 8 5 1\n";
        let m = SurfaceMesh::parse_obj(obj).unwrap();
        assert_eq!(m.tris.len(), 12);
        assert!(m.contains(V3::new(0.5, 0.5, 0.5)));
        assert!(!m.contains(V3::new(1.5, 0.5, 0.5)));
        let m2 = SurfaceMesh::parse_obj(&m.to_obj()).unwrap();
        assert!(m2.contains(V3::new(0.2, 0.7, 0.4)));
    }
}

//! World-space triangles of the model path (`Visual` + `Snapshot`) for the geometry benchmark ([`super::geom::bench`]).
//! [`SpikeScene`] is the stand-in of `render::scene::RenderScene` that the geometry spike was written against, and the
//! tessellators below are copies of the ones in `gltf_export.rs`. The path tracer spike that lived here is replaced by
//! [`super::pt`].

use super::accel::RenderSpace;
use omp_core::assemble::{NodeSrc, Visual};
use omp_core::run::Snapshot;
use serde::Serialize;

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-20);
    [v[0] / l, v[1] / l, v[2] / l]
}

// ------------------------------------------------------------------------------------------------ scene

/// One named part of the spike scene.
#[derive(Clone, Debug, Serialize)]
pub struct PartInfo {
    pub name: String,
    pub kind: &'static str,
    pub vertices: usize,
    pub triangles: usize,
}

/// World-space triangle scene with per-vertex normal, scalar and color. Floors are appended last
/// (`floor_from`): they are lit and shadowed but do not count for the scene bounds.
#[derive(Clone, Debug, Default)]
pub struct SpikeScene {
    pub name: String,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub scalar: Vec<f32>,
    pub has_scalar: Vec<bool>,
    pub colors: Vec<[u8; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub floor_from: usize,
    pub scalar_label: String,
    pub scalar_range: (f32, f32),
    /// Where the scalar comes from ("von Mises stress", ..., or "synthetic height z" when the example has no field).
    pub scalar_source: String,
    pub parts: Vec<PartInfo>,
    pub skipped: Vec<String>,
}

fn rotate(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let (qw, qx, qy, qz) = (q[0], q[1], q[2], q[3]);
    let tx = 2.0 * (qy * v[2] - qz * v[1]);
    let ty = 2.0 * (qz * v[0] - qx * v[2]);
    let tz = 2.0 * (qx * v[1] - qy * v[0]);
    [v[0] + qw * tx + (qy * tz - qz * ty), v[1] + qw * ty + (qz * tx - qx * tz), v[2] + qw * tz + (qx * ty - qy * tx)]
}

/// A part in its own frame: positions, normals, triangles.
struct Local {
    pos: Vec<[f32; 3]>,
    nrm: Vec<[f32; 3]>,
    tris: Vec<[u32; 3]>,
}

fn tessellate_box(size: [f64; 3]) -> Local {
    let h = [(0.5 * size[0]) as f32, (0.5 * size[1]) as f32, (0.5 * size[2]) as f32];
    let mut l = Local { pos: vec![], nrm: vec![], tris: vec![] };
    for axis in 0..3usize {
        for sign in [-1.0f32, 1.0] {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let base = l.pos.len() as u32;
            for (su, sv) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let mut p = [0.0f32; 3];
                p[axis] = sign * h[axis];
                p[u] = su * h[u];
                p[v] = sv * h[v];
                let mut n = [0.0f32; 3];
                n[axis] = sign;
                l.pos.push(p);
                l.nrm.push(n);
            }
            if sign > 0.0 {
                l.tris.push([base, base + 1, base + 2]);
                l.tris.push([base, base + 2, base + 3]);
            } else {
                l.tris.push([base, base + 2, base + 1]);
                l.tris.push([base, base + 3, base + 2]);
            }
        }
    }
    l
}

fn tessellate_ellipsoid(semi: [f64; 3], rings: usize, segs: usize) -> Local {
    let mut l = Local { pos: vec![], nrm: vec![], tris: vec![] };
    for i in 0..=rings {
        let th = std::f64::consts::PI * i as f64 / rings as f64;
        for j in 0..=segs {
            let ph = 2.0 * std::f64::consts::PI * j as f64 / segs as f64;
            let u = [th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()];
            l.pos.push([(semi[0] * u[0]) as f32, (semi[1] * u[1]) as f32, (semi[2] * u[2]) as f32]);
            let n = [u[0] / semi[0].max(1e-12), u[1] / semi[1].max(1e-12), u[2] / semi[2].max(1e-12)];
            let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
            l.nrm.push([(n[0] / nl) as f32, (n[1] / nl) as f32, (n[2] / nl) as f32]);
        }
    }
    let w = (segs + 1) as u32;
    for i in 0..rings as u32 {
        for j in 0..segs as u32 {
            let a = i * w + j;
            l.tris.push([a, a + 1, a + w]);
            l.tris.push([a + 1, a + w + 1, a + w]);
        }
    }
    l
}

fn tessellate_cylinder(r: f64, len: f64, axis: usize, segs: usize) -> Local {
    let axis = axis.min(2);
    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
    let (r, h) = (r as f32, (0.5 * len) as f32);
    let mut l = Local { pos: vec![], nrm: vec![], tris: vec![] };
    let at = |a: f32, ph: f32| {
        let mut p = [0.0f32; 3];
        p[axis] = a;
        p[u] = r * ph.cos();
        p[v] = r * ph.sin();
        p
    };
    for j in 0..=segs {
        let ph = 2.0 * std::f32::consts::PI * j as f32 / segs as f32;
        for a in [-h, h] {
            l.pos.push(at(a, ph));
            let mut n = [0.0f32; 3];
            n[u] = ph.cos();
            n[v] = ph.sin();
            l.nrm.push(n);
        }
    }
    for j in 0..segs as u32 {
        let a = 2 * j;
        l.tris.push([a, a + 2, a + 1]);
        l.tris.push([a + 1, a + 2, a + 3]);
    }
    for (a, sgn) in [(-h, -1.0f32), (h, 1.0)] {
        let c = l.pos.len() as u32;
        let mut p = [0.0f32; 3];
        p[axis] = a;
        let mut n = [0.0f32; 3];
        n[axis] = sgn;
        l.pos.push(p);
        l.nrm.push(n);
        for j in 0..=segs {
            let ph = 2.0 * std::f32::consts::PI * j as f32 / segs as f32;
            l.pos.push(at(a, ph));
            l.nrm.push(n);
        }
        for j in 0..segs as u32 {
            if sgn > 0.0 {
                l.tris.push([c, c + 1 + j, c + 2 + j]);
            } else {
                l.tris.push([c, c + 2 + j, c + 1 + j]);
            }
        }
    }
    l
}

fn fe_node_pos(snap: &Snapshot, src: NodeSrc, nodes: &[i32], local: usize) -> [f32; 3] {
    let id = nodes.get(local).copied().unwrap_or(0).max(0) as usize;
    match src {
        NodeSrc::Global => snap.nodes.get(id).copied().unwrap_or([0.0; 3]),
        NodeSrc::Mp(m) => snap.mp.get(m).and_then(|v| v.get(id)).map(|p| [p[0], p[1], p[2]]).unwrap_or([0.0; 3]),
    }
}

/// Per-vertex average of a per-element value over the triangles of a surface mesh.
fn average_to_vertices(nv: usize, tris: &[[u32; 3]], tri_elem: &[u32], per_elem: &[f32]) -> Vec<f32> {
    let mut sum = vec![0.0f32; nv];
    let mut cnt = vec![0u32; nv];
    for (ti, tri) in tris.iter().enumerate() {
        let elem = tri_elem.get(ti).copied().unwrap_or(ti as u32) as usize;
        if let Some(&v) = per_elem.get(elem)
            && v.is_finite()
        {
            for &k in tri {
                if (k as usize) < nv {
                    sum[k as usize] += v;
                    cnt[k as usize] += 1;
                }
            }
        }
    }
    sum.into_iter().zip(cnt).map(|(s, c)| if c > 0 { s / c as f32 } else { 0.0 }).collect()
}

impl SpikeScene {
    fn add_part(
        &mut self,
        name: &str,
        kind: &'static str,
        pos: Vec<[f32; 3]>,
        nrm: Vec<[f32; 3]>,
        tris: &[[u32; 3]],
        color: [u8; 3],
        scalar: Option<Vec<f32>>,
    ) {
        if pos.is_empty() || tris.is_empty() {
            return;
        }
        let base = self.positions.len() as u32;
        let nv = pos.len();
        self.parts.push(PartInfo { name: name.to_string(), kind, vertices: nv, triangles: tris.len() });
        self.positions.extend(pos);
        self.normals.extend(nrm);
        self.colors.extend(std::iter::repeat_n(color, nv));
        match scalar {
            Some(s) => {
                self.scalar.extend(s);
                self.has_scalar.extend(std::iter::repeat_n(true, nv));
            }
            None => {
                self.scalar.extend(std::iter::repeat_n(0.0, nv));
                self.has_scalar.extend(std::iter::repeat_n(false, nv));
            }
        }
        self.triangles.extend(tris.iter().map(|t| [t[0] + base, t[1] + base, t[2] + base]));
    }

    /// Builds the scene of `visuals` at the state `snap` (the last frame of a result, or the preview at t = 0).
    /// Visuals that are not triangle surfaces (links, joints, glyphs, markers, terrain, particles, valvetrains, beam
    /// lines) are skipped and listed in `skipped`.
    pub fn from_visuals(name: &str, visuals: &[Visual], snap: &Snapshot, field_name: &str) -> Self {
        let mut s = SpikeScene { name: name.to_string(), ..Default::default() };
        let mut floors: Vec<(f64, f64)> = Vec::new();
        let mut skipped: std::collections::BTreeMap<&'static str, usize> = Default::default();
        let mut label: Option<String> = None;
        for vis in visuals {
            match vis {
                Visual::Mesh { src, nodes, tris, tri_elem, stress, scalar, efield, color, name, .. } => {
                    if nodes.is_empty() || tris.is_empty() {
                        *skipped.entry("Mesh (no triangles)").or_default() += 1;
                        continue;
                    }
                    let nv = nodes.len();
                    let mut field: Option<(&str, Vec<f32>)> = None;
                    // same priority as gltf_export.rs
                    if let Some(si) = *stress
                        && let Some(el) = snap.stress.get(si)
                        && !el.is_empty()
                    {
                        field = Some(("von Mises stress [Pa]", average_to_vertices(nv, tris, tri_elem, el)));
                    } else if let NodeSrc::Mp(m) = *src
                        && let Some(mp) = snap.mp.get(m)
                        && !mp.is_empty()
                    {
                        let v =
                            (0..nv).map(|l| mp.get(nodes[l].max(0) as usize).map(|p| p[3]).unwrap_or(0.0)).collect();
                        field = Some(("temperature [K]", v));
                    } else if let Some(ei) = *efield
                        && let Some(ef) = snap.efield.get(ei)
                        && !ef.is_empty()
                    {
                        field = Some(("electric field |E| [V/m]", average_to_vertices(nv, tris, tri_elem, ef)));
                    } else if *scalar && matches!(*src, NodeSrc::Global) && !snap.field.is_empty() {
                        let v =
                            (0..nv).map(|l| snap.field.get(nodes[l].max(0) as usize).copied().unwrap_or(0.0)).collect();
                        field = Some((if field_name.is_empty() { "scalar field" } else { field_name }, v));
                    }
                    let pos: Vec<[f32; 3]> = (0..nv).map(|l| fe_node_pos(snap, *src, nodes, l)).collect();
                    let flat: Vec<u32> = tris.iter().flat_map(|t| *t).collect();
                    let nrm = omp_core::gltf_export::compute_vertex_normals(&pos, &flat);
                    if let Some((l, _)) = &field {
                        label.get_or_insert_with(|| l.to_string());
                    }
                    s.add_part(name, "fe mesh", pos, nrm, tris, *color, field.map(|f| f.1));
                }
                Visual::Body { id, shape, dims, offset, color, name, surf, .. } => {
                    let Some(pose) = usize::try_from(*id).ok().and_then(|b| snap.bodies.get(b)).copied() else {
                        *skipped.entry("Body (no pose)").or_default() += 1;
                        continue;
                    };
                    let local = match *shape {
                        0 => tessellate_box(*dims),
                        1 => tessellate_ellipsoid([dims[0]; 3], 16, 32),
                        2 => tessellate_cylinder(dims[0], dims[1], dims[2].round() as usize, 32),
                        3 => tessellate_ellipsoid(*dims, 16, 32),
                        4 => {
                            let Some(ts) = surf else { continue };
                            let flat: Vec<u32> = ts.tris.iter().flat_map(|t| *t).collect();
                            let n = omp_core::gltf_export::compute_vertex_normals(&ts.verts, &flat);
                            Local { pos: ts.verts.clone(), nrm: n, tris: ts.tris.clone() }
                        }
                        5 => tessellate_ellipsoid([0.02; 3], 8, 16),
                        _ => continue,
                    };
                    let q = [pose[3], pose[4], pose[5], pose[6]];
                    let pos: Vec<[f32; 3]> = local
                        .pos
                        .iter()
                        .map(|p| {
                            let r =
                                rotate(q, [p[0] as f64 + offset[0], p[1] as f64 + offset[1], p[2] as f64 + offset[2]]);
                            [(pose[0] + r[0]) as f32, (pose[1] + r[1]) as f32, (pose[2] + r[2]) as f32]
                        })
                        .collect();
                    let nrm: Vec<[f32; 3]> = local
                        .nrm
                        .iter()
                        .map(|n| {
                            let r = rotate(q, [n[0] as f64, n[1] as f64, n[2] as f64]);
                            [r[0] as f32, r[1] as f32, r[2] as f32]
                        })
                        .collect();
                    s.add_part(name, "body", pos, nrm, &local.tris, *color, None);
                }
                Visual::Floor { height, size } => floors.push((*height, *size)),
                Visual::Link { .. } => *skipped.entry("Link").or_default() += 1,
                Visual::Joint { .. } => *skipped.entry("Joint").or_default() += 1,
                Visual::Glyph { .. } => *skipped.entry("Glyph").or_default() += 1,
                Visual::Marker { .. } => *skipped.entry("Marker").or_default() += 1,
                Visual::Terrain { .. } => *skipped.entry("Terrain").or_default() += 1,
                Visual::Particles { .. } => *skipped.entry("Particles").or_default() += 1,
                Visual::Valvetrain { .. } => *skipped.entry("Valvetrain").or_default() += 1,
            }
        }
        s.skipped = skipped.into_iter().map(|(k, v)| format!("{v} x {k}")).collect();

        // scalar: the example's own field, or a synthetic one so that the colormap path is exercised
        if s.has_scalar.iter().any(|&b| b) {
            s.scalar_label = label.unwrap_or_default();
            s.scalar_source = s.scalar_label.clone();
        } else {
            for i in 0..s.positions.len() {
                s.scalar[i] = s.positions[i][2];
                s.has_scalar[i] = true;
            }
            s.scalar_label = "height z [m]".into();
            s.scalar_source = "synthetic height z (the example has no result field in this state)".into();
        }
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for (v, h) in s.scalar.iter().zip(&s.has_scalar) {
            if *h && v.is_finite() {
                lo = lo.min(*v);
                hi = hi.max(*v);
            }
        }
        s.scalar_range = if lo <= hi { (lo, if hi > lo { hi } else { lo + 1.0 }) } else { (0.0, 1.0) };

        // floors last, sized from the geometry so that they do not dominate the view
        s.floor_from = s.positions.len();
        if !floors.is_empty() && !s.positions.is_empty() {
            let rs = RenderSpace::from_points(s.positions.iter());
            for (h, size) in floors {
                let half = (0.5 * size).min(4.0 * rs.radius).max(1e-6) as f32;
                let (cx, cy) = (rs.center[0] as f32, rs.center[1] as f32);
                let z = h as f32;
                let quad = vec![
                    [cx - half, cy - half, z],
                    [cx + half, cy - half, z],
                    [cx + half, cy + half, z],
                    [cx - half, cy + half, z],
                ];
                s.add_part(
                    "floor",
                    "floor",
                    quad,
                    vec![[0.0, 0.0, 1.0]; 4],
                    &[[0, 1, 2], [0, 2, 3]],
                    [150, 150, 150],
                    None,
                );
            }
        }
        s
    }
}

impl SpikeScene {
    /// A copy with every triangle split into four, `levels` times (edge midpoints; attributes interpolated). The
    /// surface does not change: it only scales the triangle count, to measure BVH build and traversal on large
    /// meshes. Floors are kept as they are.
    pub fn subdivided(&self, levels: u32) -> SpikeScene {
        use std::collections::HashMap;
        if levels == 0 {
            return self.clone();
        }
        let nf = self.floor_from.min(self.positions.len());
        let mut pos = self.positions[..nf].to_vec();
        let mut nrm = self.normals[..nf].to_vec();
        let mut sca = self.scalar[..nf].to_vec();
        let mut has = self.has_scalar[..nf].to_vec();
        let mut col = self.colors[..nf].to_vec();
        let (mut tris, floor_tris): (Vec<[u32; 3]>, Vec<[u32; 3]>) =
            self.triangles.iter().partition(|t| t.iter().all(|&i| (i as usize) < nf));
        for _ in 0..levels {
            let mut mid: HashMap<(u32, u32), u32> = HashMap::with_capacity(tris.len() * 2);
            let mut next = Vec::with_capacity(tris.len() * 4);
            for t in &tris {
                let mut m = [0u32; 3];
                for e in 0..3 {
                    let (a, b) = (t[e], t[(e + 1) % 3]);
                    let key = (a.min(b), a.max(b));
                    m[e] = *mid.entry(key).or_insert_with(|| {
                        let (pa, pb) = (a as usize, b as usize);
                        pos.push([0, 1, 2].map(|k| 0.5 * (pos[pa][k] + pos[pb][k])));
                        nrm.push(normalize([0, 1, 2].map(|k| nrm[pa][k] + nrm[pb][k])));
                        sca.push(0.5 * (sca[pa] + sca[pb]));
                        has.push(has[pa] && has[pb]);
                        col.push(col[pa]);
                        (pos.len() - 1) as u32
                    });
                }
                next.push([t[0], m[0], m[2]]);
                next.push([m[0], t[1], m[1]]);
                next.push([m[2], m[1], t[2]]);
                next.push([m[0], m[1], m[2]]);
            }
            tris = next;
        }
        let floor_from = pos.len();
        pos.extend_from_slice(&self.positions[nf..]);
        nrm.extend_from_slice(&self.normals[nf..]);
        sca.extend_from_slice(&self.scalar[nf..]);
        has.extend_from_slice(&self.has_scalar[nf..]);
        col.extend_from_slice(&self.colors[nf..]);
        tris.extend(floor_tris.iter().map(|t| t.map(|i| i - nf as u32 + floor_from as u32)));
        SpikeScene {
            positions: pos,
            normals: nrm,
            scalar: sca,
            has_scalar: has,
            colors: col,
            triangles: tris,
            floor_from,
            skipped: self
                .skipped
                .iter()
                .cloned()
                .chain([format!("synthetic: {levels} midpoint subdivision level(s)")])
                .collect(),
            ..self.clone()
        }
    }
}

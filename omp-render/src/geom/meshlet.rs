//! Meshlet builder: own greedy builder in Rust, behind one function so that another builder (for example the `meshopt` crate)
//! can replace it.
//!
//! Triangles are put in a locality order (Morton code of the centroid), then taken one after the other into the
//! current meshlet until adding the next triangle would exceed the vertex or the triangle cap. The caps come from the
//! device limits (`MeshletParams::for_limits`). Every meshlet has a bounding sphere and a normal cone for culling.
//!
//! The vertex data stays where it is: a meshlet lists the indices of its vertices (`vertices`) and its triangles as
//! three 8-bit local indices packed in one `u32` (`triangles`), so the meshlets work for the mesh-shader path, for
//! the compute path (CX) and for tests alike. FE meshes keep their topology over a run, so the meshlets are built
//! once per topology and only displacements and field values change per frame.

use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;

/// Caps of one meshlet.
#[derive(Clone, Copy, Debug)]
pub struct MeshletParams {
    pub max_vertices: u32,
    pub max_triangles: u32,
}

impl Default for MeshletParams {
    fn default() -> Self {
        Self { max_vertices: 64, max_triangles: 124 }
    }
}

impl MeshletParams {
    /// Caps that fit the mesh stage output limits of a device (vertices and primitives per workgroup), at most the
    /// default 64 / 124 (a smaller meshlet culls better, a larger one amortizes the dispatch better).
    pub fn for_limits(max_output_vertices: u32, max_output_primitives: u32) -> Self {
        Self { max_vertices: max_output_vertices.clamp(3, 64), max_triangles: max_output_primitives.clamp(1, 124) }
    }
}

/// One meshlet as the shaders read it (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuMeshlet {
    /// First entry of this meshlet in [`Meshlets::vertices`].
    pub vertex_offset: u32,
    pub vertex_count: u32,
    /// First entry of this meshlet in [`Meshlets::triangles`].
    pub triangle_offset: u32,
    pub triangle_count: u32,
    /// Bounding sphere.
    pub center: [f32; 3],
    pub radius: f32,
    /// Normal cone: axis and cutoff. The meshlet faces away from a viewer at `p` when
    /// `dot(center - p, axis) >= cone_cutoff * |center - p| + radius`. A cutoff of 1 never culls.
    pub cone_axis: [f32; 3],
    pub cone_cutoff: f32,
}

const _: () = assert!(std::mem::size_of::<GpuMeshlet>() == 48);

/// The meshlets of one triangle mesh.
#[derive(Clone, Debug, Default)]
pub struct Meshlets {
    pub meshlets: Vec<GpuMeshlet>,
    /// Mesh vertex indices of every meshlet, concatenated.
    pub vertices: Vec<u32>,
    /// One entry per triangle: local vertex indices `a | b << 8 | c << 16` into the meshlet's vertex list.
    pub triangles: Vec<u32>,
}

impl Meshlets {
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }
}

fn part1by2(mut x: u32) -> u32 {
    x &= 0x3ff;
    x = (x | (x << 16)) & 0x0300_00ff;
    x = (x | (x << 8)) & 0x0300_f00f;
    x = (x | (x << 4)) & 0x030c_30c3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn len(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}

/// Morton code of `p` on a 10-bit grid of the box `lo` + `ext`.
fn morton(p: [f32; 3], lo: [f32; 3], ext: [f32; 3]) -> u32 {
    let q = |k: usize| (((p[k] - lo[k]) / ext[k]) * 1023.0).clamp(0.0, 1023.0) as u32;
    part1by2(q(0)) | part1by2(q(1)) << 1 | part1by2(q(2)) << 2
}

/// Bounding sphere (box center, radius to the farthest vertex) and normal cone of one meshlet: `verts` are the mesh
/// vertex indices, `tri_ids` the triangles (indices into `valid`).
fn bounds_of(
    positions: &[[f32; 3]],
    valid: &[&[u32; 3]],
    verts: &[u32],
    tri_ids: &[u32],
) -> ([f32; 3], f32, [f32; 3], f32) {
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for &v in verts {
        for k in 0..3 {
            lo[k] = lo[k].min(positions[v as usize][k]);
            hi[k] = hi[k].max(positions[v as usize][k]);
        }
    }
    let center = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
    let radius = verts.iter().map(|&v| len(sub(positions[v as usize], center))).fold(0.0, f32::max);
    // normal cone from the unit normals of the triangles (degenerate triangles have none)
    let normals: Vec<[f32; 3]> = tri_ids
        .iter()
        .filter_map(|&i| {
            let t = valid[i as usize];
            let n = cross(
                sub(positions[t[1] as usize], positions[t[0] as usize]),
                sub(positions[t[2] as usize], positions[t[0] as usize]),
            );
            let l = len(n);
            (l > 0.0).then(|| [n[0] / l, n[1] / l, n[2] / l])
        })
        .collect();
    let mut axis = [0.0f32; 3];
    for n in &normals {
        for k in 0..3 {
            axis[k] += n[k];
        }
    }
    let al = len(axis);
    const NEVER: ([f32; 3], f32) = ([0.0, 0.0, 1.0], 1.0);
    let (cone_axis, cone_cutoff) = if al > 1e-12 {
        let axis = [axis[0] / al, axis[1] / al, axis[2] / al];
        let mindp = normals.iter().map(|n| dot(*n, axis)).fold(1.0, f32::min);
        // normal-cone culling (Shirman & Abi-Ezzi 1993; Kumar et al. 1996): with every normal within the half angle theta
        // (cos theta = mindp) of the axis, a viewer looking along the unit vector v toward the meshlet sees only back faces when
        // dot(v, axis) >= sin theta, which is the stored cutoff; a cone wider than about 84 degrees (mindp <= 0.1) can never
        // cull, so it is stored as one that never does
        if mindp > 0.1 { (axis, (1.0 - mindp * mindp).max(0.0).sqrt()) } else { NEVER }
    } else {
        NEVER
    };
    (center, radius, cone_axis, cone_cutoff)
}

/// Builds the meshlets of `triangles` over `positions`. Triangles with an index out of range are dropped.
///
/// Triangles are visited in the Morton order of their centroids and added to the current meshlet until the next one would
/// exceed a cap. The order is deterministic (ties are broken by the triangle index), the result does not depend on the
/// number of threads.
pub fn build_meshlets(positions: &[[f32; 3]], triangles: &[[u32; 3]], params: MeshletParams) -> Meshlets {
    let nv = positions.len() as u32;
    let params = MeshletParams {
        max_vertices: params.max_vertices.clamp(3, 255),
        max_triangles: params.max_triangles.clamp(1, 512),
    };
    let valid: Vec<&[u32; 3]> = triangles.iter().filter(|t| t.iter().all(|&i| i < nv)).collect();
    if valid.is_empty() {
        return Meshlets::default();
    }

    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for p in positions {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let ext = [(hi[0] - lo[0]).max(1e-20), (hi[1] - lo[1]).max(1e-20), (hi[2] - lo[2]).max(1e-20)];
    let mut order: Vec<(u32, u32)> = valid
        .par_iter()
        .enumerate()
        .map(|(i, t)| {
            let [a, b, c] = t.map(|v| positions[v as usize]);
            let centroid = [0, 1, 2].map(|k| (a[k] + b[k] + c[k]) / 3.0);
            (morton(centroid, lo, ext), i as u32)
        })
        .collect();
    order.par_sort_unstable();

    let mut out = Meshlets::default();
    // vertex -> local index in the current meshlet; `stamp` holds the meshlet that wrote the entry, so the table is
    // never cleared
    let mut local = vec![0u8; positions.len()];
    let mut stamp = vec![u32::MAX; positions.len()];
    let mut cur_verts: Vec<u32> = Vec::new();
    let mut cur_tris: Vec<[u8; 3]> = Vec::new();
    let mut cur_ids: Vec<u32> = Vec::new();
    let mut meshlet_id = 0u32;

    let flush = |out: &mut Meshlets, verts: &mut Vec<u32>, tris: &mut Vec<[u8; 3]>, ids: &mut Vec<u32>| {
        if tris.is_empty() {
            return;
        }
        let (center, radius, cone_axis, cone_cutoff) = bounds_of(positions, &valid, verts, ids);
        out.meshlets.push(GpuMeshlet {
            vertex_offset: out.vertices.len() as u32,
            vertex_count: verts.len() as u32,
            triangle_offset: out.triangles.len() as u32,
            triangle_count: tris.len() as u32,
            center,
            radius,
            cone_axis,
            cone_cutoff,
        });
        out.vertices.extend_from_slice(verts);
        out.triangles.extend(tris.iter().map(|t| t[0] as u32 | (t[1] as u32) << 8 | (t[2] as u32) << 16));
        verts.clear();
        tris.clear();
        ids.clear();
    };

    for &(_, ti) in &order {
        let t = valid[ti as usize];
        // vertices of this triangle that the current meshlet does not hold yet (a degenerate triangle can repeat one)
        let mut fresh = [u32::MAX; 3];
        let mut n_fresh = 0;
        for &v in t.iter() {
            if stamp[v as usize] != meshlet_id && !fresh[..n_fresh].contains(&v) {
                fresh[n_fresh] = v;
                n_fresh += 1;
            }
        }
        if cur_verts.len() + n_fresh > params.max_vertices as usize || cur_tris.len() >= params.max_triangles as usize {
            flush(&mut out, &mut cur_verts, &mut cur_tris, &mut cur_ids);
            meshlet_id += 1;
        }
        let mut idx = [0u8; 3];
        for (k, &v) in t.iter().enumerate() {
            if stamp[v as usize] != meshlet_id {
                stamp[v as usize] = meshlet_id;
                local[v as usize] = cur_verts.len() as u8;
                cur_verts.push(v);
            }
            idx[k] = local[v as usize];
        }
        cur_tris.push(idx);
        cur_ids.push(ti);
    }
    flush(&mut out, &mut cur_verts, &mut cur_tris, &mut cur_ids);
    out
}

// ------------------------------------------------------------------------------------------------ per-topology cache

/// 64-bit FNV-1a hash of a mesh topology (vertex count and triangle list) and the meshlet caps: the key of the cache.
pub fn topology_key(n_vertices: usize, triangles: &[[u32; 3]], params: MeshletParams) -> u64 {
    const BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut h = BASIS;
    let mut eat = |w: u32| {
        for b in w.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(PRIME);
        }
    };
    eat(n_vertices as u32);
    eat(params.max_vertices);
    eat(params.max_triangles);
    for t in triangles {
        t.iter().for_each(|&i| eat(i));
    }
    h
}

/// Meshlets by mesh topology. FE meshes keep their connectivity over a run, so the meshlets are built once from the
/// reference configuration and only the per-vertex displacements and node values change from frame to frame (the
/// bounding spheres of the meshlets are grown by the largest displacement in the culling test, see `GeoParams`).
///
/// The positions must be the reference configuration: a meshlet's sphere and cone are computed from them once. A mesh
/// whose vertices move as a whole (rigid motion) needs a new key, i.e. a new cache entry or a transform on the draw.
#[derive(Default)]
pub struct MeshletCache {
    entries: std::collections::HashMap<u64, std::sync::Arc<Meshlets>>,
    /// keys in the order of use, least recently used first
    lru: Vec<u64>,
    /// entries kept (0: the default of 8)
    pub capacity: usize,
    pub hits: u64,
    pub misses: u64,
}

impl MeshletCache {
    pub fn new(capacity: usize) -> Self {
        Self { capacity: capacity.max(1), ..Default::default() }
    }

    /// The meshlets of the mesh, built on a miss. The second value tells whether they came from the cache.
    pub fn get_or_build(
        &mut self,
        positions: &[[f32; 3]],
        triangles: &[[u32; 3]],
        params: MeshletParams,
    ) -> (std::sync::Arc<Meshlets>, bool) {
        let key = topology_key(positions.len(), triangles, params);
        if let Some(m) = self.entries.get(&key) {
            self.hits += 1;
            let m = m.clone();
            self.lru.retain(|k| *k != key);
            self.lru.push(key);
            return (m, true);
        }
        self.misses += 1;
        let m = std::sync::Arc::new(build_meshlets(positions, triangles, params));
        let cap = if self.capacity == 0 { 8 } else { self.capacity };
        while self.entries.len() >= cap && !self.lru.is_empty() {
            let old = self.lru.remove(0);
            self.entries.remove(&old);
        }
        self.entries.insert(key, m.clone());
        self.lru.push(key);
        (m, false)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Checks the invariants: every valid triangle in exactly one meshlet, caps respected, the
/// sphere contains every vertex and the cone contains every triangle normal. Returns the first violation.
pub fn validate(
    positions: &[[f32; 3]],
    triangles: &[[u32; 3]],
    m: &Meshlets,
    params: MeshletParams,
) -> Result<(), String> {
    let nv = positions.len() as u32;
    let expected = triangles.iter().filter(|t| t.iter().all(|&i| i < nv)).count();
    if m.triangles.len() != expected {
        return Err(format!(
            "{} triangles in the meshlets, {} valid triangles in the mesh",
            m.triangles.len(),
            expected
        ));
    }
    for (k, ml) in m.meshlets.iter().enumerate() {
        if ml.vertex_count > params.max_vertices || ml.triangle_count > params.max_triangles {
            return Err(format!(
                "meshlet {k} exceeds the caps ({} vertices, {} triangles)",
                ml.vertex_count, ml.triangle_count
            ));
        }
        let verts = &m.vertices[ml.vertex_offset as usize..(ml.vertex_offset + ml.vertex_count) as usize];
        for &v in verts {
            if len(sub(positions[v as usize], ml.center)) > ml.radius * (1.0 + 1e-5) + 1e-6 {
                return Err(format!("meshlet {k}: a vertex is outside the bounding sphere"));
            }
        }
        for &packed in &m.triangles[ml.triangle_offset as usize..(ml.triangle_offset + ml.triangle_count) as usize] {
            let l = [packed & 255, (packed >> 8) & 255, (packed >> 16) & 255];
            if l.iter().any(|&i| i >= ml.vertex_count) {
                return Err(format!("meshlet {k}: a local index is out of range"));
            }
            if ml.cone_cutoff < 1.0 {
                let p: Vec<[f32; 3]> = l.iter().map(|&i| positions[verts[i as usize] as usize]).collect();
                let n = cross(sub(p[1], p[0]), sub(p[2], p[0]));
                let nl = len(n);
                if nl > 0.0
                    && dot(n, ml.cone_axis) / nl < (1.0 - ml.cone_cutoff * ml.cone_cutoff).max(0.0).sqrt() - 1e-4
                {
                    return Err(format!("meshlet {k}: a triangle normal is outside the cone"));
                }
            }
        }
    }
    Ok(())
}

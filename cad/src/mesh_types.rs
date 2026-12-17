//! Shared CAD Mesh, Topology, Mass-Properties, and Analytic Tessellation Types (`omp-cad`).
//!
//! Governing formulations:
//! - **Polyhedral Mass Properties** (Tonon 2004 / Eberly 2002 exact signed-tetrahedron integrals):
//!   Shifting vertices by the mean position $\bar{\mathbf{p}}$ to eliminate far-from-origin
//!   cancellation, each outward-oriented triangle $(\mathbf{q}_0, \mathbf{q}_1, \mathbf{q}_2)$
//!   contributes signed tetrahedron volume $V_i = \frac{1}{6} \mathbf{q}_0 \cdot (\mathbf{q}_1 \times \mathbf{q}_2)$,
//!   centroid moment $\frac{V_i}{4}(\mathbf{q}_0 + \mathbf{q}_1 + \mathbf{q}_2)$, and exact quadratic
//!   moments
//!   $$\int_{T_i} x^2\,dV = \frac{V_i}{10}(x_0^2+x_1^2+x_2^2+x_0x_1+x_1x_2+x_2x_0),$$
//!   $$\int_{T_i} xy\,dV = \frac{V_i}{20}(2x_0y_0+2x_1y_1+2x_2y_2+x_0y_1+x_1y_0+x_1y_2+x_2y_1+x_2y_0+x_0y_2),$$
//!   followed by the parallel-axis shift to the exact center of mass $\mathbf{c}$ yielding the
//!   symmetric inertia tensor $[I_{xx}, I_{yy}, I_{zz}, I_{xy}, I_{xz}, I_{yz}]$.
//! - **Units:** SI throughout — lengths in meters (`m`), angles in radians (`rad`), density in
//!   `kg/m^3`, volume in `m^3`, area in `m^2`, mass in `kg`, and inertia tensor in `kg·m^2`.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::{PI, TAU};
use std::sync::Arc;

/// Topological entity kind for persistent CAD selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CadEntityKind {
    Face,
    Edge,
    Vertex,
}

/// Deterministic persistent topological ID surviving parametric rebuilds.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CadEntityId {
    pub feature_id: u32,
    pub kind: CadEntityKind,
    pub tag: String,
}

impl CadEntityId {
    pub fn face(feature_id: u32, tag: impl Into<String>) -> Self {
        Self { feature_id, kind: CadEntityKind::Face, tag: tag.into() }
    }

    pub fn edge(feature_id: u32, tag: impl Into<String>) -> Self {
        Self { feature_id, kind: CadEntityKind::Edge, tag: tag.into() }
    }

    pub fn vertex(feature_id: u32, tag: impl Into<String>) -> Self {
        Self { feature_id, kind: CadEntityKind::Vertex, tag: tag.into() }
    }
}

/// Persistent face entry on an [`EvaluatedSolid`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CadFace {
    pub id: CadEntityId,
    pub tris: Vec<usize>,
    pub normal: [f64; 3],
    pub area: f64,
    pub centroid: [f64; 3],
}

/// Persistent feature edge entry on an [`EvaluatedSolid`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CadEdge {
    pub id: CadEntityId,
    pub verts: Vec<usize>,
    pub length: f64,
    pub start: [f64; 3],
    pub end: [f64; 3],
    pub faces: [Option<usize>; 2],
}

/// Persistent topological corner vertex on an [`EvaluatedSolid`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CadVertex {
    pub id: CadEntityId,
    pub pos: [f64; 3],
}

/// Evaluated 3D solid triangle mesh with persistent topological face, edge, and vertex tables.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvaluatedSolid {
    pub verts: Vec<[f64; 3]>,
    pub tris: Vec<[u32; 3]>,
    pub faces: Vec<CadFace>,
    pub edges: Vec<CadEdge>,
    pub vertices: Vec<CadVertex>,
    pub bbox: ([f64; 3], [f64; 3]),
}

impl Default for EvaluatedSolid {
    fn default() -> Self {
        Self::empty()
    }
}

impl EvaluatedSolid {
    pub fn empty() -> Self {
        Self {
            verts: Vec::new(),
            tris: Vec::new(),
            faces: Vec::new(),
            edges: Vec::new(),
            vertices: Vec::new(),
            bbox: ([0.0; 3], [0.0; 3]),
        }
    }

    /// Look up a persistent face by its [`CadEntityId`].
    pub fn find_face(&self, id: &CadEntityId) -> Option<&CadFace> {
        self.faces.iter().find(|f| &f.id == id)
    }

    /// Look up a persistent face by `(feature_id, tag)`.
    pub fn find_face_tag(&self, feature_id: u32, tag: &str) -> Option<&CadFace> {
        self.faces.iter().find(|f| f.id.feature_id == feature_id && f.id.tag == tag)
    }

    /// Return the face ID associated with each triangle index.
    pub fn tri_face_ids(&self) -> Vec<CadEntityId> {
        let mut out = vec![CadEntityId::face(0, "surface"); self.tris.len()];
        for f in &self.faces {
            for &ti in &f.tris {
                if ti < out.len() {
                    out[ti] = f.id.clone();
                }
            }
        }
        out
    }
}

/// Exact polyhedral mass properties (SI units: `m^3`, `m^2`, `kg`, `m`, `kg·m^2`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MassProps {
    pub volume: f64,
    pub surface_area: f64,
    pub mass: f64,
    pub com: [f64; 3],
    /// Symmetric inertia tensor about `com` ordered as `[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]` (`kg·m^2`).
    pub inertia_com: [f64; 6],
    pub is_watertight: bool,
}

/// Named CAD parameter exposable to OMP `CaseSetup`, optimization, and real-time runs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CadParam {
    pub name: String,
    pub value: f64,
    pub unit: String,
    #[serde(default)]
    pub min: Option<f64>,
    #[serde(default)]
    pub max: Option<f64>,
    #[serde(default)]
    pub description: String,
}

impl CadParam {
    pub fn new(name: impl Into<String>, value: f64, unit: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            value,
            unit: unit.into(),
            min: None,
            max: None,
            description: String::new(),
        }
    }
}

/// 3D CAD part carrying parameters, material binding, and evaluated triangle-mesh payload.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CadPart {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub material_id: Option<String>,
    #[serde(default)]
    pub parameters: BTreeMap<String, CadParam>,
    #[serde(default)]
    pub mesh_verts: Vec<[f64; 3]>,
    #[serde(default)]
    pub mesh_tris: Vec<[u32; 3]>,
    #[serde(default)]
    pub mesh_face_ids: Vec<u32>,
    #[serde(default)]
    pub mesh_tag: String,
}

impl CadPart {
    pub fn new(id: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            material_id: None,
            parameters: BTreeMap::new(),
            mesh_verts: Vec::new(),
            mesh_tris: Vec::new(),
            mesh_face_ids: Vec::new(),
            mesh_tag: String::new(),
        }
    }

    pub fn add_param(&mut self, p: CadParam) {
        self.parameters.insert(p.name.clone(), p);
    }

    pub fn set_mesh(
        &mut self,
        verts: Vec<[f64; 3]>,
        tris: Vec<[u32; 3]>,
        face_ids: Vec<u32>,
        tag: impl Into<String>,
    ) {
        self.mesh_verts = verts;
        self.mesh_tris = tris;
        self.mesh_face_ids = face_ids;
        self.mesh_tag = tag.into();
    }

    pub fn from_solid(
        id: impl Into<String>,
        name: impl Into<String>,
        solid: &EvaluatedSolid,
        tag: impl Into<String>,
    ) -> Self {
        let mut part = Self::new(id, name);
        let face_ids = solid_face_ids(solid);
        part.set_mesh(solid.verts.clone(), solid.tris.clone(), face_ids, tag);
        part
    }

    pub fn has_mesh(&self) -> bool {
        !self.mesh_verts.is_empty() && !self.mesh_tris.is_empty()
    }
}

/// Extract per-triangle face index vector for storing back into [`CadPart::set_mesh`].
pub fn solid_face_ids(solid: &EvaluatedSolid) -> Vec<u32> {
    let mut out = vec![0u32; solid.tris.len()];
    for (fi, face) in solid.faces.iter().enumerate() {
        for &ti in &face.tris {
            if ti < out.len() {
                out[ti] = fi as u32;
            }
        }
    }
    out
}

/// Build an [`EvaluatedSolid`] from raw vertices, triangles, optional per-triangle face indices,
/// feature ID, and base face tag.
pub fn build_evaluated_solid(
    verts: Vec<[f64; 3]>,
    tris: Vec<[u32; 3]>,
    face_ids: &[u32],
    feature_id: u32,
    tag: &str,
) -> EvaluatedSolid {
    if verts.is_empty() || tris.is_empty() {
        return EvaluatedSolid::empty();
    }
    let has_per_tri = face_ids.len() == tris.len() && !face_ids.is_empty();
    let base_tag = if tag.is_empty() { "surface" } else { tag };
    let mut tri_tags = Vec::with_capacity(tris.len());
    if has_per_tri {
        let prefix = if tag.is_empty() { "face" } else { tag };
        for &fid in face_ids {
            tri_tags.push(CadEntityId::face(feature_id, format!("{prefix}_f{fid:04}")));
        }
    } else {
        let single = CadEntityId::face(feature_id, base_tag);
        tri_tags.resize(tris.len(), single);
    }
    build_evaluated_solid_with_tags(verts, tris, tri_tags)
}

/// Build an [`EvaluatedSolid`] with explicit per-triangle [`CadEntityId`] face tags.
pub(crate) fn build_evaluated_solid_with_tags(
    verts: Vec<[f64; 3]>,
    tris: Vec<[u32; 3]>,
    tri_tags: Vec<CadEntityId>,
) -> EvaluatedSolid {
    if verts.is_empty() || tris.is_empty() {
        return EvaluatedSolid::empty();
    }

    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    for v in &verts {
        for k in 0..3 {
            bmin[k] = bmin[k].min(v[k]);
            bmax[k] = bmax[k].max(v[k]);
        }
    }

    let mut face_map: BTreeMap<CadEntityId, Vec<usize>> = BTreeMap::new();
    for (ti, _) in tris.iter().enumerate() {
        let tag = tri_tags.get(ti).cloned().unwrap_or_else(|| CadEntityId::face(0, "surface"));
        face_map.entry(tag).or_default().push(ti);
    }

    let mut faces = Vec::with_capacity(face_map.len());
    let mut face_id_to_idx: HashMap<CadEntityId, usize> = HashMap::with_capacity(face_map.len());

    for (fid, tri_indices) in &face_map {
        let mut f_area = 0.0;
        let mut f_cent = [0.0_f64; 3];
        let mut f_norm = [0.0_f64; 3];
        for &ti in tri_indices {
            let [i0, i1, i2] = tris[ti];
            let p0 = verts[i0 as usize];
            let p1 = verts[i1 as usize];
            let p2 = verts[i2 as usize];
            let cr = cross3(sub3(p1, p0), sub3(p2, p0));
            let a = 0.5 * len3(cr);
            f_area += a;
            let tc = [(p0[0] + p1[0] + p2[0]) / 3.0, (p0[1] + p1[1] + p2[1]) / 3.0, (p0[2] + p1[2] + p2[2]) / 3.0];
            f_cent = add3(f_cent, scale3(tc, a));
            f_norm = add3(f_norm, cr);
        }
        if f_area > 1e-18 {
            f_cent = scale3(f_cent, 1.0 / f_area);
        }
        let idx = faces.len();
        face_id_to_idx.insert(fid.clone(), idx);
        faces.push(CadFace {
            id: fid.clone(),
            tris: tri_indices.clone(),
            normal: norm3(f_norm),
            area: f_area,
            centroid: f_cent,
        });
    }

    // Extract persistent feature edges between distinct face tags (using quantized vertex keys).
    let qkey = |p: [f64; 3]| -> [i64; 3] {
        [(p[0] * 1e6).round() as i64, (p[1] * 1e6).round() as i64, (p[2] * 1e6).round() as i64]
    };

    let mut edge_faces: HashMap<([i64; 3], [i64; 3]), ((usize, usize), Vec<usize>)> = HashMap::new();
    for (ti, &[i0, i1, i2]) in tris.iter().enumerate() {
        let fid = tri_tags.get(ti).cloned().unwrap_or_else(|| CadEntityId::face(0, "surface"));
        let Some(&f_idx) = face_id_to_idx.get(&fid) else {
            continue;
        };
        for (u, v) in [(i0 as usize, i1 as usize), (i1 as usize, i2 as usize), (i2 as usize, i0 as usize)] {
            let ku = qkey(verts[u]);
            let kv = qkey(verts[v]);
            if ku == kv {
                continue;
            }
            let (key, pair_idx) = if ku <= kv { ((ku, kv), (u, v)) } else { ((kv, ku), (v, u)) };
            let entry = edge_faces.entry(key).or_insert_with(|| (pair_idx, Vec::new()));
            if !entry.1.contains(&f_idx) {
                entry.1.push(f_idx);
            }
        }
    }

    // Group boundary segments by sorted pair of adjacent face indices to create stable CadEdges.
    let mut grouped_edges: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
    let mut corner_counts: HashMap<[i64; 3], ([f64; 3], Vec<usize>)> = HashMap::new();

    for ((u, v), mut f_indices) in edge_faces.into_values() {
        if f_indices.len() >= 2 {
            f_indices.sort_unstable();
            let pair = (f_indices[0], f_indices[1]);
            grouped_edges.entry(pair).or_default().push((u, v));
            for vi in [u, v] {
                let p = verts[vi];
                let k = qkey(p);
                let ce = corner_counts.entry(k).or_insert_with(|| (p, Vec::new()));
                for &fi in &f_indices {
                    if !ce.1.contains(&fi) {
                        ce.1.push(fi);
                    }
                }
            }
        }
    }

    let mut edges = Vec::with_capacity(grouped_edges.len());
    for ((fa_idx, fb_idx), segs) in grouped_edges {
        let mut total_len = 0.0;
        for &(a, b) in &segs {
            total_len += len3(sub3(verts[b], verts[a]));
        }
        let ordered_verts = chain_edge_segments(&segs, &verts, &qkey);
        let start = ordered_verts.first().map(|&i| verts[i]).unwrap_or([0.0; 3]);
        let end = ordered_verts.last().map(|&i| verts[i]).unwrap_or([0.0; 3]);
        let fa = &faces[fa_idx].id;
        let fb = &faces[fb_idx].id;
        let feature_id = fa.feature_id.max(fb.feature_id);
        let tag = format!("edge_{}__{}", fa.tag, fb.tag);
        edges.push(CadEdge {
            id: CadEntityId::edge(feature_id, tag),
            verts: ordered_verts,
            length: total_len,
            start,
            end,
            faces: [Some(fa_idx), Some(fb_idx)],
        });
    }

    // Topological vertices where >= 3 distinct faces meet.
    let mut vertex_entries: Vec<(u32, String, [f64; 3])> = Vec::new();
    for (pos, mut f_indices) in corner_counts.into_values() {
        if f_indices.len() >= 3 {
            f_indices.sort_unstable();
            let fid_max = f_indices.iter().map(|&fi| faces[fi].id.feature_id).max().unwrap_or(0);
            let tag = format!(
                "vtx_{}",
                f_indices.iter().take(3).map(|&fi| faces[fi].id.tag.as_str()).collect::<Vec<_>>().join("_")
            );
            vertex_entries.push((fid_max, tag, pos));
        }
    }
    vertex_entries.sort_by(|a, b| a.1.cmp(&b.1));
    let vertices: Vec<CadVertex> = vertex_entries
        .into_iter()
        .enumerate()
        .map(|(i, (fid, tag, pos))| CadVertex { id: CadEntityId::vertex(fid, format!("{tag}_{i}")), pos })
        .collect();

    EvaluatedSolid { verts, tris, faces, edges, vertices, bbox: (bmin, bmax) }
}

/// Order unordered edge segments into a contiguous vertex-index chain where possible.
fn chain_edge_segments<F: Fn([f64; 3]) -> [i64; 3]>(
    segs: &[(usize, usize)],
    verts: &[[f64; 3]],
    qkey: &F,
) -> Vec<usize> {
    if segs.is_empty() {
        return Vec::new();
    }
    let mut adj: HashMap<[i64; 3], Vec<(usize, usize, [i64; 3])>> = HashMap::new();
    let mut rep_idx: HashMap<[i64; 3], usize> = HashMap::new();
    for (si, &(a, b)) in segs.iter().enumerate() {
        let ka = qkey(verts[a]);
        let kb = qkey(verts[b]);
        rep_idx.entry(ka).or_insert(a);
        rep_idx.entry(kb).or_insert(b);
        adj.entry(ka).or_default().push((si, b, kb));
        adj.entry(kb).or_default().push((si, a, ka));
    }

    // Prefer an open-chain endpoint (degree 1) as the starting vertex.
    let mut start_key = qkey(verts[segs[0].0]);
    for (&k, nbrs) in &adj {
        if nbrs.len() == 1 {
            start_key = k;
            break;
        }
    }

    let mut used = vec![false; segs.len()];
    let mut chain = vec![rep_idx[&start_key]];
    let mut cur = start_key;
    loop {
        let next = adj.get(&cur).and_then(|nbrs| nbrs.iter().find(|&&(si, _, _)| !used[si]).copied());
        if let Some((si, next_vi, next_k)) = next {
            used[si] = true;
            chain.push(next_vi);
            cur = next_k;
        } else {
            break;
        }
    }

    // Append any remaining disconnected segments so no edge geometry is dropped.
    for (si, &(a, b)) in segs.iter().enumerate() {
        if !used[si] {
            chain.push(a);
            chain.push(b);
        }
    }
    chain
}

/// Evaluate a [`CadPart`]'s stored triangle mesh into an [`EvaluatedSolid`].
pub fn evaluate_part_solid(part: &CadPart) -> Result<EvaluatedSolid, String> {
    if part.mesh_tris.is_empty() || part.mesh_verts.is_empty() {
        return Err(format!("part '{}' has no stored mesh", part.id));
    }
    let tag = if part.mesh_tag.is_empty() { part.id.as_str() } else { part.mesh_tag.as_str() };
    Ok(build_evaluated_solid(
        part.mesh_verts.clone(),
        part.mesh_tris.clone(),
        &part.mesh_face_ids,
        1,
        tag,
    ))
}

/// Check whether a triangle mesh forms a closed, consistently oriented 2-manifold surface.
fn check_watertight(verts: &[[f64; 3]], tris: &[[u32; 3]]) -> bool {
    if verts.is_empty() || tris.is_empty() {
        return false;
    }
    let qkey = |p: [f64; 3]| -> [i64; 3] {
        [(p[0] * 1e6).round() as i64, (p[1] * 1e6).round() as i64, (p[2] * 1e6).round() as i64]
    };
    let mut dir_edges: HashMap<([i64; 3], [i64; 3]), usize> = HashMap::with_capacity(tris.len() * 3);
    let mut undir_edges: HashMap<([i64; 3], [i64; 3]), usize> = HashMap::with_capacity(tris.len() * 2);
    for &[a, b, c] in tris {
        let (Some(&pa), Some(&pb), Some(&pc)) =
            (verts.get(a as usize), verts.get(b as usize), verts.get(c as usize))
        else {
            return false;
        };
        let ka = qkey(pa);
        let kb = qkey(pb);
        let kc = qkey(pc);
        if ka == kb || kb == kc || kc == ka {
            continue;
        }
        for (u, v) in [(ka, kb), (kb, kc), (kc, ka)] {
            *dir_edges.entry((u, v)).or_insert(0) += 1;
            let k = if u < v { (u, v) } else { (v, u) };
            *undir_edges.entry(k).or_insert(0) += 1;
        }
    }
    if dir_edges.is_empty() {
        return false;
    }
    if undir_edges.values().any(|&cnt| cnt != 2) {
        return false;
    }
    dir_edges.iter().all(|(&(u, v), &cnt)| cnt == 1 && dir_edges.get(&(v, u)).copied() == Some(1))
}

/// Compute exact signed-tetrahedron mass properties for a closed [`EvaluatedSolid`].
///
/// Uses Tonon (2004) / Eberly (2002) exact tetrahedron integrals shifted to the mean vertex
/// origin for conditioning, returning inertia ordered as `[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]`.
pub fn compute_mass_props(solid: &EvaluatedSolid, density: f64) -> MassProps {
    if solid.verts.is_empty() || solid.tris.is_empty() {
        return MassProps {
            volume: 0.0,
            surface_area: 0.0,
            mass: 0.0,
            com: [0.0; 3],
            inertia_com: [0.0; 6],
            is_watertight: false,
        };
    }

    let is_watertight = check_watertight(&solid.verts, &solid.tris);

    // Shift coordinates by mean vertex position for far-from-origin conditioning.
    let inv_n = 1.0 / (solid.verts.len() as f64);
    let mut origin = [0.0_f64; 3];
    for v in &solid.verts {
        origin[0] += v[0] * inv_n;
        origin[1] += v[1] * inv_n;
        origin[2] += v[2] * inv_n;
    }

    let mut vol = 0.0_f64;
    let mut area = 0.0_f64;
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    let mut cz = 0.0_f64;
    let mut m_xx = 0.0_f64;
    let mut m_yy = 0.0_f64;
    let mut m_zz = 0.0_f64;
    let mut m_xy = 0.0_f64;
    let mut m_xz = 0.0_f64;
    let mut m_yz = 0.0_f64;

    for &[i0, i1, i2] in &solid.tris {
        let p0 = sub3(solid.verts[i0 as usize], origin);
        let p1 = sub3(solid.verts[i1 as usize], origin);
        let p2 = sub3(solid.verts[i2 as usize], origin);

        let e1 = sub3(p1, p0);
        let e2 = sub3(p2, p0);
        area += 0.5 * len3(cross3(e1, e2));

        let v_i = dot3(p0, cross3(p1, p2)) / 6.0;
        vol += v_i;

        cx += v_i * 0.25 * (p0[0] + p1[0] + p2[0]);
        cy += v_i * 0.25 * (p0[1] + p1[1] + p2[1]);
        cz += v_i * 0.25 * (p0[2] + p1[2] + p2[2]);

        let (x0, y0, z0) = (p0[0], p0[1], p0[2]);
        let (x1, y1, z1) = (p1[0], p1[1], p1[2]);
        let (x2, y2, z2) = (p2[0], p2[1], p2[2]);

        let c10 = v_i / 10.0;
        m_xx += c10 * (x0 * x0 + x1 * x1 + x2 * x2 + x0 * x1 + x1 * x2 + x2 * x0);
        m_yy += c10 * (y0 * y0 + y1 * y1 + y2 * y2 + y0 * y1 + y1 * y2 + y2 * y0);
        m_zz += c10 * (z0 * z0 + z1 * z1 + z2 * z2 + z0 * z1 + z1 * z2 + z2 * z0);

        let c20 = v_i / 20.0;
        m_xy += c20 * (2.0 * (x0 * y0 + x1 * y1 + x2 * y2) + x0 * y1 + x1 * y0 + x1 * y2 + x2 * y1 + x2 * y0 + x0 * y2);
        m_xz += c20 * (2.0 * (x0 * z0 + x1 * z1 + x2 * z2) + x0 * z1 + x1 * z0 + x1 * z2 + x2 * z1 + x2 * z0 + x0 * z2);
        m_yz += c20 * (2.0 * (y0 * z0 + y1 * z1 + y2 * z2) + y0 * z1 + y1 * z0 + y1 * z2 + y2 * z1 + y2 * z0 + y0 * z2);
    }

    if vol.abs() < 1e-30 {
        return MassProps {
            volume: 0.0,
            surface_area: area,
            mass: 0.0,
            com: origin,
            inertia_com: [0.0; 6],
            is_watertight,
        };
    }

    let sign = if vol < 0.0 { -1.0 } else { 1.0 };
    let volume = vol.abs();
    let mass = volume * density;
    let c_rel = [cx / vol, cy / vol, cz / vol];
    let com = add3(origin, c_rel);

    let rho = density * sign;
    let i_xx0 = rho * (m_yy + m_zz);
    let i_yy0 = rho * (m_xx + m_zz);
    let i_zz0 = rho * (m_xx + m_yy);
    let i_xy0 = -rho * m_xy;
    let i_xz0 = -rho * m_xz;
    let i_yz0 = -rho * m_yz;

    let (dx, dy, dz) = (c_rel[0], c_rel[1], c_rel[2]);
    let i_xx = i_xx0 - mass * (dy * dy + dz * dz);
    let i_yy = i_yy0 - mass * (dx * dx + dz * dz);
    let i_zz = i_zz0 - mass * (dx * dx + dy * dy);
    let i_xy = i_xy0 + mass * dx * dy;
    let i_xz = i_xz0 + mass * dx * dz;
    let i_yz = i_yz0 + mass * dy * dz;

    MassProps {
        volume,
        surface_area: area,
        mass,
        com,
        inertia_com: [i_xx, i_yy, i_zz, i_xy, i_xz, i_yz],
        is_watertight,
    }
}

/// Deterministic 64-bit FNV-1a hash of a [`CadPart`] and active parameter overrides.
pub fn param_hash(part: &CadPart, overrides: &BTreeMap<String, f64>) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    mix(part.id.as_bytes());
    mix(&[0xff]);
    mix(part.name.as_bytes());
    mix(&[0xff]);
    if let Some(mat) = &part.material_id {
        mix(mat.as_bytes());
    }
    mix(&[0xff]);
    mix(part.mesh_tag.as_bytes());
    mix(&[0xff]);
    for (k, p) in &part.parameters {
        mix(k.as_bytes());
        mix(&p.value.to_bits().to_le_bytes());
        mix(p.unit.as_bytes());
    }
    mix(&(part.mesh_verts.len() as u64).to_le_bytes());
    for v in &part.mesh_verts {
        mix(&v[0].to_bits().to_le_bytes());
        mix(&v[1].to_bits().to_le_bytes());
        mix(&v[2].to_bits().to_le_bytes());
    }
    mix(&(part.mesh_tris.len() as u64).to_le_bytes());
    for t in &part.mesh_tris {
        mix(&t[0].to_le_bytes());
        mix(&t[1].to_le_bytes());
        mix(&t[2].to_le_bytes());
    }
    mix(&(part.mesh_face_ids.len() as u64).to_le_bytes());
    for &fid in &part.mesh_face_ids {
        mix(&fid.to_le_bytes());
    }
    for (k, v) in overrides {
        mix(k.as_bytes());
        mix(&v.to_bits().to_le_bytes());
    }
    h
}

/// Parameter-hash cache avoiding redundant solid reconstructions during sweeps and live queries.
#[derive(Clone, Debug, Default)]
pub struct PartEvalCache {
    entries: HashMap<(String, u64), Arc<EvaluatedSolid>>,
}

impl PartEvalCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn eval_cached(
        &mut self,
        part: &CadPart,
        overrides: &BTreeMap<String, f64>,
    ) -> Result<Arc<EvaluatedSolid>, String> {
        let hash = param_hash(part, overrides);
        let key = (part.id.clone(), hash);
        if let Some(hit) = self.entries.get(&key) {
            return Ok(Arc::clone(hit));
        }
        let solid = Arc::new(evaluate_part_solid(part)?);
        self.entries.insert(key, Arc::clone(&solid));
        Ok(solid)
    }

    pub fn invalidate(&mut self, part_id: &str) {
        self.entries.retain(|(pid, _), _| pid.as_str() != part_id);
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

// =========================================================================
// Internal Mesh Builder
// =========================================================================

/// Internal mesh builder carrying a persistent [`CadEntityId`] tag per triangle.
#[derive(Clone, Debug)]
pub(crate) struct MeshBuilder {
    pub verts: Vec<[f64; 3]>,
    pub tris: Vec<[u32; 3]>,
    pub tri_tags: Vec<CadEntityId>,
}

impl MeshBuilder {
    pub fn new() -> Self {
        Self { verts: Vec::new(), tris: Vec::new(), tri_tags: Vec::new() }
    }

    pub fn push_vert(&mut self, p: [f64; 3]) -> u32 {
        let idx = self.verts.len() as u32;
        self.verts.push(p);
        idx
    }

    pub fn push_tri(&mut self, a: u32, b: u32, c: u32, tag: CadEntityId) {
        if a == b || b == c || c == a {
            return;
        }
        let pa = self.verts[a as usize];
        let pb = self.verts[b as usize];
        let pc = self.verts[c as usize];
        if len3(cross3(sub3(pb, pa), sub3(pc, pa))) <= 1e-18 {
            return;
        }
        self.tris.push([a, b, c]);
        self.tri_tags.push(tag);
    }

    pub fn push_quad(&mut self, a: u32, b: u32, c: u32, d: u32, tag: CadEntityId) {
        self.push_tri(a, b, c, tag.clone());
        self.push_tri(a, c, d, tag);
    }

    /// Flip winding if total signed volume is negative so outward normals are always positive.
    pub fn ensure_outward_winding(&mut self) {
        let mut vol6 = 0.0_f64;
        for &[i0, i1, i2] in &self.tris {
            let p0 = self.verts[i0 as usize];
            let p1 = self.verts[i1 as usize];
            let p2 = self.verts[i2 as usize];
            vol6 += dot3(p0, cross3(p1, p2));
        }
        if vol6 < 0.0 {
            for t in &mut self.tris {
                t.swap(1, 2);
            }
        }
    }

    /// Finalize into an [`EvaluatedSolid`] with persistent face, edge, and vertex tables.
    pub fn finalize(self) -> EvaluatedSolid {
        build_evaluated_solid_with_tags(self.verts, self.tris, self.tri_tags)
    }
}

// =========================================================================
// Lightweight Analytic Triangle-Mesh Tessellators
// =========================================================================

/// Tessellate an axis-aligned box with dimensions `size = [sx, sy, sz]` (`m`) centered at `center`.
pub fn mesh_box(size: [f64; 3], center: [f64; 3]) -> EvaluatedSolid {
    if size[0] <= 0.0 || size[1] <= 0.0 || size[2] <= 0.0 {
        return EvaluatedSolid::empty();
    }
    let hx = 0.5 * size[0];
    let hy = 0.5 * size[1];
    let hz = 0.5 * size[2];
    let x0 = center[0] - hx;
    let x1 = center[0] + hx;
    let y0 = center[1] - hy;
    let y1 = center[1] + hy;
    let z0 = center[2] - hz;
    let z1 = center[2] + hz;

    let mut mb = MeshBuilder::new();
    let v = [
        mb.push_vert([x0, y0, z0]), // 0
        mb.push_vert([x1, y0, z0]), // 1
        mb.push_vert([x1, y1, z0]), // 2
        mb.push_vert([x0, y1, z0]), // 3
        mb.push_vert([x0, y0, z1]), // 4
        mb.push_vert([x1, y0, z1]), // 5
        mb.push_vert([x1, y1, z1]), // 6
        mb.push_vert([x0, y1, z1]), // 7
    ];

    mb.push_quad(v[0], v[3], v[2], v[1], CadEntityId::face(1, "box_z0"));
    mb.push_quad(v[4], v[5], v[6], v[7], CadEntityId::face(1, "box_z1"));
    mb.push_quad(v[0], v[1], v[5], v[4], CadEntityId::face(1, "box_y0"));
    mb.push_quad(v[3], v[7], v[6], v[2], CadEntityId::face(1, "box_y1"));
    mb.push_quad(v[0], v[4], v[7], v[3], CadEntityId::face(1, "box_x0"));
    mb.push_quad(v[1], v[2], v[6], v[5], CadEntityId::face(1, "box_x1"));
    mb.finalize()
}

/// Tessellate a right circular cylinder aligned with `+Z`, centered at `center`.
pub fn mesh_cylinder(radius: f64, height: f64, center: [f64; 3], segments: usize) -> EvaluatedSolid {
    if radius <= 0.0 || height <= 0.0 {
        return EvaluatedSolid::empty();
    }
    mesh_cone(radius, radius, height, center, segments)
}

/// Tessellate a right circular frustum or cone aligned with `+Z`, centered at `center`.
pub fn mesh_cone(r_bot: f64, r_top: f64, height: f64, center: [f64; 3], segments: usize) -> EvaluatedSolid {
    if r_bot < 0.0 || r_top < 0.0 || (r_bot <= 0.0 && r_top <= 0.0) || height <= 0.0 {
        return EvaluatedSolid::empty();
    }
    let segs = segments.max(3);
    let c_bot = [center[0], center[1], center[2] - 0.5 * height];
    let c_top = [center[0], center[1], center[2] + 0.5 * height];

    let mut mb = MeshBuilder::new();
    let is_cyl = (r_bot - r_top).abs() < 1e-12;
    let prefix = if is_cyl { "cyl" } else { "cone" };
    let tag_bot = CadEntityId::face(1, format!("{prefix}_bottom"));
    let tag_top = CadEntityId::face(1, format!("{prefix}_top"));
    let tag_side = CadEntityId::face(1, format!("{prefix}_side"));

    let bot_center = mb.push_vert(c_bot);
    let top_center = mb.push_vert(c_top);

    let mut bot_ring = Vec::with_capacity(segs);
    let mut top_ring = Vec::with_capacity(segs);
    for i in 0..segs {
        let th = TAU * (i as f64) / (segs as f64);
        let (s, c) = th.sin_cos();
        if r_bot > 1e-12 {
            bot_ring.push(mb.push_vert([c_bot[0] + r_bot * c, c_bot[1] + r_bot * s, c_bot[2]]));
        }
        if r_top > 1e-12 {
            top_ring.push(mb.push_vert([c_top[0] + r_top * c, c_top[1] + r_top * s, c_top[2]]));
        }
    }

    for i in 0..segs {
        let j = (i + 1) % segs;
        if r_bot > 1e-12 {
            mb.push_tri(bot_center, bot_ring[j], bot_ring[i], tag_bot.clone());
        }
        if r_top > 1e-12 {
            mb.push_tri(top_center, top_ring[i], top_ring[j], tag_top.clone());
        }
        if r_bot > 1e-12 && r_top > 1e-12 {
            mb.push_quad(bot_ring[i], bot_ring[j], top_ring[j], top_ring[i], tag_side.clone());
        } else if r_bot > 1e-12 {
            mb.push_tri(bot_ring[i], bot_ring[j], top_center, tag_side.clone());
        } else {
            mb.push_tri(bot_center, top_ring[j], top_ring[i], tag_side.clone());
        }
    }

    mb.ensure_outward_winding();
    mb.finalize()
}

/// Tessellate a UV sphere centered at `center` with `radius` (`m`).
pub fn mesh_sphere(radius: f64, center: [f64; 3], segs: usize) -> EvaluatedSolid {
    if radius <= 0.0 {
        return EvaluatedSolid::empty();
    }
    let slices = segs.max(8);
    let stacks = (slices / 2).max(4);
    let mut mb = MeshBuilder::new();
    let tag = CadEntityId::face(1, "sphere_surface");

    let north = mb.push_vert([center[0], center[1], center[2] + radius]);
    let south = mb.push_vert([center[0], center[1], center[2] - radius]);

    let mut rings = Vec::with_capacity(stacks - 1);
    for st in 1..stacks {
        let phi = PI * (st as f64) / (stacks as f64);
        let z = center[2] + radius * phi.cos();
        let r_ring = radius * phi.sin();
        let mut ring = Vec::with_capacity(slices);
        for sl in 0..slices {
            let th = TAU * (sl as f64) / (slices as f64);
            ring.push(mb.push_vert([center[0] + r_ring * th.cos(), center[1] + r_ring * th.sin(), z]));
        }
        rings.push(ring);
    }

    for sl in 0..slices {
        let next = (sl + 1) % slices;
        mb.push_tri(north, rings[0][sl], rings[0][next], tag.clone());
        let last = rings.len() - 1;
        mb.push_tri(south, rings[last][next], rings[last][sl], tag.clone());
    }
    for st in 0..(rings.len() - 1) {
        for sl in 0..slices {
            let next = (sl + 1) % slices;
            mb.push_quad(rings[st][sl], rings[st + 1][sl], rings[st + 1][next], rings[st][next], tag.clone());
        }
    }

    mb.ensure_outward_winding();
    mb.finalize()
}

/// Tessellate a capsule (cylinder of half-length `half_len` along `+Z` capped by two hemispheres
/// of radius `radius`) centered at `center`.
pub fn mesh_capsule(radius: f64, half_len: f64, center: [f64; 3], segs: usize) -> EvaluatedSolid {
    if radius <= 0.0 || half_len < 0.0 {
        return EvaluatedSolid::empty();
    }
    if half_len <= 1e-12 {
        return mesh_sphere(radius, center, segs);
    }

    let slices = segs.max(8);
    let hemi_stacks = (slices / 4).max(3);
    let mut mb = MeshBuilder::new();
    let tag_top = CadEntityId::face(1, "capsule_top");
    let tag_side = CadEntityId::face(1, "capsule_side");
    let tag_bot = CadEntityId::face(1, "capsule_bottom");

    let north = mb.push_vert([center[0], center[1], center[2] + half_len + radius]);
    let south = mb.push_vert([center[0], center[1], center[2] - half_len - radius]);

    // Upper hemisphere rings from polar angle 0 (excl.) to pi/2 (incl., top cylinder equator).
    let mut upper_rings = Vec::with_capacity(hemi_stacks);
    for st in 1..=hemi_stacks {
        let phi = (0.5 * PI) * (st as f64) / (hemi_stacks as f64);
        let z = center[2] + half_len + radius * phi.cos();
        let r_ring = radius * phi.sin();
        let mut ring = Vec::with_capacity(slices);
        for sl in 0..slices {
            let th = TAU * (sl as f64) / (slices as f64);
            ring.push(mb.push_vert([center[0] + r_ring * th.cos(), center[1] + r_ring * th.sin(), z]));
        }
        upper_rings.push(ring);
    }

    // Lower hemisphere rings from polar angle 0 (incl., bottom cylinder equator) to pi/2 (excl.).
    let mut lower_rings = Vec::with_capacity(hemi_stacks);
    for st in 0..hemi_stacks {
        let phi = (0.5 * PI) * (st as f64) / (hemi_stacks as f64);
        let z = center[2] - half_len - radius * phi.sin();
        let r_ring = radius * phi.cos();
        let mut ring = Vec::with_capacity(slices);
        for sl in 0..slices {
            let th = TAU * (sl as f64) / (slices as f64);
            ring.push(mb.push_vert([center[0] + r_ring * th.cos(), center[1] + r_ring * th.sin(), z]));
        }
        lower_rings.push(ring);
    }

    // North cap & upper hemisphere strips.
    for sl in 0..slices {
        let next = (sl + 1) % slices;
        mb.push_tri(north, upper_rings[0][sl], upper_rings[0][next], tag_top.clone());
    }
    for st in 0..(upper_rings.len() - 1) {
        for sl in 0..slices {
            let next = (sl + 1) % slices;
            mb.push_quad(
                upper_rings[st][sl],
                upper_rings[st + 1][sl],
                upper_rings[st + 1][next],
                upper_rings[st][next],
                tag_top.clone(),
            );
        }
    }

    // Cylindrical barrel connecting upper equator to lower equator.
    let top_eq = upper_rings.last().unwrap();
    let bot_eq = &lower_rings[0];
    for sl in 0..slices {
        let next = (sl + 1) % slices;
        mb.push_quad(top_eq[sl], bot_eq[sl], bot_eq[next], top_eq[next], tag_side.clone());
    }

    // Lower hemisphere strips & south cap.
    for st in 0..(lower_rings.len() - 1) {
        for sl in 0..slices {
            let next = (sl + 1) % slices;
            mb.push_quad(
                lower_rings[st][sl],
                lower_rings[st + 1][sl],
                lower_rings[st + 1][next],
                lower_rings[st][next],
                tag_bot.clone(),
            );
        }
    }
    let last_low = lower_rings.last().unwrap();
    for sl in 0..slices {
        let next = (sl + 1) % slices;
        mb.push_tri(south, last_low[next], last_low[sl], tag_bot.clone());
    }

    mb.ensure_outward_winding();
    mb.finalize()
}

/// Extrude a 2D closed polygon `pts_2d` by `depth` (`m`) along `norm3(cross3(u_axis, v_axis))`
/// from `origin`.
pub fn mesh_extrude_polygon(
    pts_2d: &[[f64; 2]],
    depth: f64,
    origin: [f64; 3],
    u_axis: [f64; 3],
    v_axis: [f64; 3],
) -> EvaluatedSolid {
    if pts_2d.len() < 3 || depth.abs() < 1e-12 {
        return EvaluatedSolid::empty();
    }
    let u = norm3(u_axis);
    let n = norm3(cross3(u, v_axis));
    let v = norm3(cross3(n, u));

    let mut poly = pts_2d.to_vec();
    if polygon_signed_area(&poly) < 0.0 {
        poly.reverse();
    }
    let (z0, z1) = if depth > 0.0 { (0.0, depth) } else { (depth, 0.0) };

    let cap_tris = ear_clip_2d(&poly);
    let k_pts = poly.len();
    let mut mb = MeshBuilder::new();

    let bot_base = mb.verts.len() as u32;
    for &[px, py] in &poly {
        let p3 = add3(origin, add3(scale3(u, px), add3(scale3(v, py), scale3(n, z0))));
        mb.push_vert(p3);
    }
    let top_base = mb.verts.len() as u32;
    for &[px, py] in &poly {
        let p3 = add3(origin, add3(scale3(u, px), add3(scale3(v, py), scale3(n, z1))));
        mb.push_vert(p3);
    }

    let tag_bot = CadEntityId::face(1, "extrude_bottom");
    let tag_top = CadEntityId::face(1, "extrude_top");
    for &[a, b, c] in &cap_tris {
        mb.push_tri(bot_base + a, bot_base + c, bot_base + b, tag_bot.clone());
        mb.push_tri(top_base + a, top_base + b, top_base + c, tag_top.clone());
    }

    for i in 0..k_pts {
        let j = (i + 1) % k_pts;
        let side_tag = CadEntityId::face(1, format!("extrude_side_{i}"));
        mb.push_quad(
            bot_base + i as u32,
            bot_base + j as u32,
            top_base + j as u32,
            top_base + i as u32,
            side_tag,
        );
    }

    mb.ensure_outward_winding();
    mb.finalize()
}

/// Revolve a 2D closed profile `pts_rz` (`[radius, z]`, `m`) about the `+Z` axis by `angle_rad`
/// (`rad`) across `segments` angular steps.
pub fn mesh_revolve_polygon(pts_rz: &[[f64; 2]], angle_rad: f64, segments: usize) -> EvaluatedSolid {
    if pts_rz.len() < 3 || angle_rad.abs() < 1e-9 {
        return EvaluatedSolid::empty();
    }
    let segs = segments.max(3);
    let full = (angle_rad.abs() - TAU).abs() < 1e-4;
    let total_rad = if full { TAU * angle_rad.signum() } else { angle_rad };
    let n_rings = if full { segs } else { segs + 1 };

    let mut poly = pts_rz.to_vec();
    if polygon_signed_area(&poly) < 0.0 {
        poly.reverse();
    }
    let n_pts = poly.len();

    let mut mb = MeshBuilder::new();
    let mut ring_idx: Vec<Vec<u32>> = vec![vec![0u32; n_pts]; n_rings];

    for i in 0..n_pts {
        let [r, z] = poly[i];
        if r.abs() <= 1e-12 {
            let vi = mb.push_vert([0.0, 0.0, z]);
            for ring in &mut ring_idx {
                ring[i] = vi;
            }
        } else {
            for (s, ring) in ring_idx.iter_mut().enumerate() {
                let th = total_rad * (s as f64) / (segs as f64);
                let (sn, cs) = th.sin_cos();
                ring[i] = mb.push_vert([r * cs, r * sn, z]);
            }
        }
    }

    for i in 0..n_pts {
        let j = (i + 1) % n_pts;
        let side_tag = CadEntityId::face(1, format!("revolve_side_{i}"));
        for s in 0..segs {
            let s_next = if full { (s + 1) % segs } else { s + 1 };
            let v00 = ring_idx[s][i];
            let v01 = ring_idx[s][j];
            let v10 = ring_idx[s_next][i];
            let v11 = ring_idx[s_next][j];
            if v00 == v10 && v01 == v11 {
                continue;
            }
            if v00 == v10 {
                mb.push_tri(v00, v11, v01, side_tag.clone());
            } else if v01 == v11 {
                mb.push_tri(v00, v10, v01, side_tag.clone());
            } else {
                mb.push_quad(v00, v10, v11, v01, side_tag.clone());
            }
        }
    }

    if !full {
        let cap_tris = ear_clip_2d(&poly);
        let tag_c0 = CadEntityId::face(1, "revolve_cap_0");
        let tag_c1 = CadEntityId::face(1, "revolve_cap_1");
        let last = n_rings - 1;
        for &[a, b, c] in &cap_tris {
            mb.push_tri(ring_idx[0][a as usize], ring_idx[0][b as usize], ring_idx[0][c as usize], tag_c0.clone());
            mb.push_tri(
                ring_idx[last][a as usize],
                ring_idx[last][c as usize],
                ring_idx[last][b as usize],
                tag_c1.clone(),
            );
        }
    }

    mb.ensure_outward_winding();
    mb.finalize()
}

/// Loft a closed solid through an ordered sequence of 3D closed polygon sections.
pub fn mesh_loft_polygons(sections: &[Vec<[f64; 3]>]) -> EvaluatedSolid {
    if sections.len() < 2 || sections.iter().any(|s| s.len() < 3) {
        return EvaluatedSolid::empty();
    }
    let all_same = sections.iter().all(|s| s.len() == sections[0].len());
    let n_ring = if all_same { sections[0].len() } else { sections.iter().map(Vec::len).max().unwrap_or(3).max(3) };

    let rings: Vec<Vec<[f64; 3]>> = if all_same {
        sections.to_vec()
    } else {
        sections.iter().map(|s| resample_loop_3d(s, n_ring)).collect()
    };

    let mut mb = MeshBuilder::new();
    let mut ring_starts = Vec::with_capacity(rings.len());
    for ring in &rings {
        let base = mb.verts.len() as u32;
        for &p in ring {
            mb.push_vert(p);
        }
        ring_starts.push(base);
    }

    for i in 0..n_ring {
        let j = (i + 1) % n_ring;
        let tag = CadEntityId::face(1, format!("loft_side_{i}"));
        for s in 0..(rings.len() - 1) {
            let r0 = ring_starts[s];
            let r1 = ring_starts[s + 1];
            mb.push_quad(r0 + i as u32, r0 + j as u32, r1 + j as u32, r1 + i as u32, tag.clone());
        }
    }

    // Start cap on ring 0 (reversed winding relative to ring vertex order to match side quad).
    let start_tris = triangulate_ring_3d(&rings[0]);
    let r_first = ring_starts[0];
    let tag_start = CadEntityId::face(1, "loft_start");
    for [a, b, c] in start_tris {
        mb.push_tri(r_first + a, r_first + c, r_first + b, tag_start.clone());
    }

    // End cap on last ring (forward winding relative to ring vertex order to match side quad).
    let last_idx = rings.len() - 1;
    let end_tris = triangulate_ring_3d(&rings[last_idx]);
    let r_last = ring_starts[last_idx];
    let tag_end = CadEntityId::face(1, "loft_end");
    for [a, b, c] in end_tris {
        mb.push_tri(r_last + a, r_last + b, r_last + c, tag_end.clone());
    }

    mb.ensure_outward_winding();
    mb.finalize()
}

/// Merge multiple [`EvaluatedSolid`] meshes into a single combined [`EvaluatedSolid`].
pub fn merge_solids(solids: &[EvaluatedSolid], tag: &str) -> EvaluatedSolid {
    if solids.is_empty() {
        return EvaluatedSolid::empty();
    }
    if solids.len() == 1 && tag.is_empty() {
        return solids[0].clone();
    }
    let total_v: usize = solids.iter().map(|s| s.verts.len()).sum();
    let total_t: usize = solids.iter().map(|s| s.tris.len()).sum();
    if total_v == 0 || total_t == 0 {
        return EvaluatedSolid::empty();
    }

    let mut verts = Vec::with_capacity(total_v);
    let mut tris = Vec::with_capacity(total_t);
    let mut tri_tags = Vec::with_capacity(total_t);

    for (si, solid) in solids.iter().enumerate() {
        if solid.verts.is_empty() || solid.tris.is_empty() {
            continue;
        }
        let v_off = verts.len() as u32;
        verts.extend_from_slice(&solid.verts);
        let s_tags = solid.tri_face_ids();
        for (ti, &[a, b, c]) in solid.tris.iter().enumerate() {
            tris.push([a + v_off, b + v_off, c + v_off]);
            let orig = &s_tags[ti];
            let face_tag = if tag.is_empty() {
                format!("s{si}_{}", orig.tag)
            } else {
                format!("{tag}_s{si}_{}", orig.tag)
            };
            tri_tags.push(CadEntityId::face(orig.feature_id.max(1), face_tag));
        }
    }

    build_evaluated_solid_with_tags(verts, tris, tri_tags)
}

// =========================================================================
// 2D / 3D Geometry & Triangulation Helpers
// =========================================================================

fn resample_loop_3d(pts: &[[f64; 3]], n_out: usize) -> Vec<[f64; 3]> {
    let n = pts.len();
    if n == 0 || n_out == 0 {
        return Vec::new();
    }
    let mut cum = vec![0.0_f64; n + 1];
    for i in 0..n {
        cum[i + 1] = cum[i] + len3(sub3(pts[(i + 1) % n], pts[i]));
    }
    let perim = cum[n];
    if perim < 1e-12 {
        return vec![pts[0]; n_out];
    }
    let mut out = Vec::with_capacity(n_out);
    for k in 0..n_out {
        let target = perim * (k as f64) / (n_out as f64);
        let mut seg = 0usize;
        while seg + 1 < n && cum[seg + 1] < target {
            seg += 1;
        }
        let seg_len = (cum[seg + 1] - cum[seg]).max(1e-15);
        let t = ((target - cum[seg]) / seg_len).clamp(0.0, 1.0);
        let a = pts[seg];
        let b = pts[(seg + 1) % n];
        out.push(add3(a, scale3(sub3(b, a), t)));
    }
    out
}

fn newell_normal(pts: &[[f64; 3]]) -> [f64; 3] {
    let mut n = [0.0_f64; 3];
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        n[0] += (a[1] - b[1]) * (a[2] + b[2]);
        n[1] += (a[2] - b[2]) * (a[0] + b[0]);
        n[2] += (a[0] - b[0]) * (a[1] + b[1]);
    }
    norm3(n)
}

/// Project a closed 3D polygon ring onto its Newell plane and ear-clip it while preserving
/// original vertex index ordering `0..ring.len()`.
fn triangulate_ring_3d(ring: &[[f64; 3]]) -> Vec<[u32; 3]> {
    if ring.len() < 3 {
        return Vec::new();
    }
    let n = newell_normal(ring);
    let (u, v) = ortho_basis(n);
    let o = ring[0];
    let mut pts_2d: Vec<[f64; 2]> = ring
        .iter()
        .map(|&p| {
            let d = sub3(p, o);
            [dot3(d, u), dot3(d, v)]
        })
        .collect();
    if polygon_signed_area(&pts_2d) < 0.0 {
        // Swap projection axes so the projected 2D polygon is CCW without reordering indices.
        for p in &mut pts_2d {
            p.swap(0, 1);
        }
    }
    ear_clip_2d(&pts_2d)
}

fn ear_clip_2d(pts: &[[f64; 2]]) -> Vec<[u32; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    let mut indices: Vec<u32> = (0..n as u32).collect();
    let mut tris = Vec::with_capacity(n.saturating_sub(2));
    let mut guard = n * n + 16;

    while indices.len() > 3 && guard > 0 {
        guard -= 1;
        let m = indices.len();
        let mut clipped = false;
        for i in 0..m {
            let i_prev = indices[(i + m - 1) % m];
            let i_curr = indices[i];
            let i_next = indices[(i + 1) % m];
            let a = pts[i_prev as usize];
            let b = pts[i_curr as usize];
            let c = pts[i_next as usize];
            let cross = cross2(a, b, c);
            if cross <= 1e-12 {
                continue;
            }
            let mut any_inside = false;
            for &idx in &indices {
                if idx == i_prev || idx == i_curr || idx == i_next {
                    continue;
                }
                let p = pts[idx as usize];
                if (p[0] - a[0]).abs() <= 1e-12 && (p[1] - a[1]).abs() <= 1e-12
                    || (p[0] - b[0]).abs() <= 1e-12 && (p[1] - b[1]).abs() <= 1e-12
                    || (p[0] - c[0]).abs() <= 1e-12 && (p[1] - c[1]).abs() <= 1e-12
                {
                    continue;
                }
                if point_in_tri_2d(p, a, b, c) {
                    any_inside = true;
                    break;
                }
            }
            if !any_inside {
                tris.push([i_prev, i_curr, i_next]);
                indices.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            let mut best = 0usize;
            let mut best_c = f64::NEG_INFINITY;
            for i in 0..m {
                let c = cross2(
                    pts[indices[(i + m - 1) % m] as usize],
                    pts[indices[i] as usize],
                    pts[indices[(i + 1) % m] as usize],
                );
                if c > best_c {
                    best_c = c;
                    best = i;
                }
            }
            tris.push([indices[(best + m - 1) % m], indices[best], indices[(best + 1) % m]]);
            indices.remove(best);
        }
    }
    if indices.len() == 3 {
        tris.push([indices[0], indices[1], indices[2]]);
    }
    tris
}

fn cross2(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn point_in_tri_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let eps = -1e-12;
    cross2(a, b, p) >= eps && cross2(b, c, p) >= eps && cross2(c, a, p) >= eps
}

/// Signed area of a 2D polygon (positive for CCW, negative for CW).
pub fn polygon_signed_area(pts: &[[f64; 2]]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let mut s = 0.0;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        s += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * s
}

// =========================================================================
// 3D Vector Utilities
// =========================================================================

pub fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

pub fn norm3(a: [f64; 3]) -> [f64; 3] {
    let l = len3(a);
    if l > 1e-15 { scale3(a, 1.0 / l) } else { [0.0, 0.0, 1.0] }
}

pub fn ortho_basis(n: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let ref_v = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let u = norm3(cross3(n, ref_v));
    let v = norm3(cross3(n, u));
    (u, v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_mass_props_and_topology() {
        let solid = mesh_box([0.2, 0.3, 0.4], [1.0, -2.0, 3.0]);
        assert_eq!(solid.faces.len(), 6);
        assert_eq!(solid.edges.len(), 12);
        assert_eq!(solid.vertices.len(), 8);

        let rho = 7850.0;
        let mp = compute_mass_props(&solid, rho);
        let v_exact = 0.2 * 0.3 * 0.4;
        let m_exact = rho * v_exact;
        let ixx_exact = m_exact * (0.3_f64.powi(2) + 0.4_f64.powi(2)) / 12.0;
        let iyy_exact = m_exact * (0.2_f64.powi(2) + 0.4_f64.powi(2)) / 12.0;
        let izz_exact = m_exact * (0.2_f64.powi(2) + 0.3_f64.powi(2)) / 12.0;

        assert!(mp.is_watertight);
        assert!((mp.volume - v_exact).abs() < 1e-12);
        assert!((mp.mass - m_exact).abs() < 1e-9);
        assert!((mp.com[0] - 1.0).abs() < 1e-12);
        assert!((mp.com[1] + 2.0).abs() < 1e-12);
        assert!((mp.com[2] - 3.0).abs() < 1e-12);
        assert!((mp.inertia_com[0] - ixx_exact).abs() / ixx_exact < 1e-10);
        assert!((mp.inertia_com[1] - iyy_exact).abs() / iyy_exact < 1e-10);
        assert!((mp.inertia_com[2] - izz_exact).abs() / izz_exact < 1e-10);
        assert!(mp.inertia_com[3].abs() < 1e-12);
        assert!(mp.inertia_com[4].abs() < 1e-12);
        assert!(mp.inertia_com[5].abs() < 1e-12);
    }

    #[test]
    fn cylinder_capsule_sphere_revolve_extrude_loft_analytic() {
        let r = 0.05;
        let h = 0.20;
        let cyl = mesh_cylinder(r, h, [0.0, 0.0, 0.5 * h], 64);
        let mp_cyl = compute_mass_props(&cyl, 2700.0);
        let v_cyl = PI * r * r * h;
        assert!(mp_cyl.is_watertight);
        assert!((mp_cyl.volume - v_cyl).abs() / v_cyl < 0.005);

        let cap = mesh_capsule(0.03, 0.10, [0.0; 3], 32);
        let mp_cap = compute_mass_props(&cap, 1000.0);
        let v_cap = 2.0 * PI * 0.03_f64.powi(2) * 0.10 + (4.0 / 3.0) * PI * 0.03_f64.powi(3);
        assert!(mp_cap.is_watertight);
        assert!((mp_cap.volume - v_cap).abs() / v_cap < 0.02);

        let sph = mesh_sphere(0.08, [0.0; 3], 32);
        let mp_sph = compute_mass_props(&sph, 1000.0);
        let v_sph = (4.0 / 3.0) * PI * 0.08_f64.powi(3);
        assert!(mp_sph.is_watertight);
        assert!((mp_sph.volume - v_sph).abs() / v_sph < 0.02);

        let rev = mesh_revolve_polygon(&[[0.0, 0.0], [r, 0.0], [r, h], [0.0, h]], TAU, 64);
        let mp_rev = compute_mass_props(&rev, 2700.0);
        assert!(mp_rev.is_watertight);
        assert!((mp_rev.volume - v_cyl).abs() / v_cyl < 0.005);

        let ext = mesh_extrude_polygon(
            &[[0.0, 0.0], [0.1, 0.0], [0.1, 0.2], [0.0, 0.2]],
            0.05,
            [0.0; 3],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        );
        let mp_ext = compute_mass_props(&ext, 1000.0);
        assert!(mp_ext.is_watertight);
        assert!((mp_ext.volume - 0.1 * 0.2 * 0.05).abs() < 1e-12);

        let loft = mesh_loft_polygons(&[
            vec![[-0.05, -0.05, 0.0], [0.05, -0.05, 0.0], [0.05, 0.05, 0.0], [-0.05, 0.05, 0.0]],
            vec![[-0.05, -0.05, 0.2], [0.05, -0.05, 0.2], [0.05, 0.05, 0.2], [-0.05, 0.05, 0.2]],
        ]);
        let mp_loft = compute_mass_props(&loft, 1000.0);
        assert!(mp_loft.is_watertight);
        assert!((mp_loft.volume - 0.1 * 0.1 * 0.2).abs() < 1e-12);
    }

    #[test]
    fn part_eval_cache_and_legacy_json_compat() {
        let solid = mesh_box([0.1, 0.1, 0.1], [0.0; 3]);
        let mut part = CadPart::from_solid("p1", "Box", &solid, "box");
        part.add_param(CadParam::new("L", 0.1, "m"));
        assert!(part.has_mesh());

        let mut cache = PartEvalCache::new();
        let s1 = cache.eval_cached(&part, &BTreeMap::new()).expect("eval_cached failed");
        let s2 = cache.eval_cached(&part, &BTreeMap::new()).expect("cache hit failed");
        assert!(Arc::ptr_eq(&s1, &s2));
        assert_eq!(cache.len(), 1);
        cache.invalidate("p1");
        assert!(cache.is_empty());

        // Legacy JSON containing removed `sketches` / `features` and `exposed_to_omp` fields must deserialize cleanly.
        let legacy = r#"{
            "id": "old_part",
            "name": "Legacy",
            "material_id": null,
            "parameters": {
                "L": { "name": "L", "value": 0.2, "unit": "m", "min": null, "max": null, "exposed_to_omp": true }
            },
            "sketches": [],
            "features": []
        }"#;
        let parsed: CadPart = serde_json::from_str(legacy).expect("legacy CadPart JSON should deserialize");
        assert_eq!(parsed.id, "old_part");
        assert!(!parsed.has_mesh());
        assert_eq!(parsed.parameters["L"].value, 0.2);
    }
}

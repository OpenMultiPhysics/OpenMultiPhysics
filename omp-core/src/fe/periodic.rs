//! Periodic matching: pairing of the nodes and boundary facets of two faces of a mesh that map onto
//! each other under a translation or a rotation (periodic boundary conditions of a unit cell or a
//! sector of a machine).
//!
//! A node `x` of the source face is paired with the node of the target face nearest to `T(x)`,
//! `T` the transformation, provided it is within the tolerance; the pairing must be one to one. A
//! source facet is paired with the target facet whose corner nodes are the images of its corner
//! nodes. The mesh itself is not changed: structured meshes, swept meshes and meshes of
//! symmetric domains match, others report the first unmatched node and facet (a periodic
//! condition between non-matching faces needs a mortar coupling instead).

use super::geom::{V3, add, dist, scale, sub, unit};
use super::{Area, Mesh, PartDim, Selector};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Mapping of the source face onto the target face.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum PeriodicTransform {
    /// `x + d` [m]
    Translation { d: V3 },
    /// rotation by `angle_deg` about the axis through `point` along `axis`
    Rotation { point: V3, axis: V3, angle_deg: f64 },
}

impl PeriodicTransform {
    pub fn apply(&self, x: V3) -> V3 {
        match self {
            PeriodicTransform::Translation { d } => add(x, *d),
            PeriodicTransform::Rotation { point, axis, angle_deg } => {
                let k = unit(*axis);
                let v = sub(x, *point);
                let (s, c) = angle_deg.to_radians().sin_cos();
                let kv = [k[1] * v[2] - k[2] * v[1], k[2] * v[0] - k[0] * v[2], k[0] * v[1] - k[1] * v[0]];
                let kd = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
                add(*point, add(add(scale(v, c), scale(kv, s)), scale(k, kd * (1.0 - c))))
            }
        }
    }

    /// The opposite mapping (target onto source).
    pub fn inverse(&self) -> PeriodicTransform {
        match self {
            PeriodicTransform::Translation { d } => PeriodicTransform::Translation { d: scale(*d, -1.0) },
            PeriodicTransform::Rotation { point, axis, angle_deg } => {
                PeriodicTransform::Rotation { point: *point, axis: *axis, angle_deg: -angle_deg }
            }
        }
    }
}

/// Periodic condition between two faces of a mesh (stored in the mesh settings).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PeriodicSpec {
    pub name: String,
    /// selectors of the source face
    pub src: Vec<Selector>,
    /// selectors of the target face
    pub dst: Vec<Selector>,
    pub transform: PeriodicTransform,
    /// matching tolerance [m]; 0: `1e-6` of the mesh diagonal
    #[serde(default)]
    pub tol: f64,
}

/// The pairs found.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PeriodicPairs {
    /// (source node, target node)
    pub nodes: Vec<(u32, u32)>,
    /// (source boundary facet, target boundary facet) as indices into `Mesh::bfaces`
    pub facets: Vec<(usize, usize)>,
    /// largest distance between a mapped source node and its partner [m]
    pub max_error: f64,
}

/// Pairs the nodes `src` with the nodes `dst` under `tf` within `tol`.
pub fn pair_nodes(
    mesh: &Mesh,
    src: &[u32],
    dst: &[u32],
    tf: &PeriodicTransform,
    tol: f64,
) -> Result<Vec<(u32, u32)>, String> {
    if src.len() != dst.len() {
        return Err(format!("periodic faces have {} and {} nodes", src.len(), dst.len()));
    }
    let cell = tol.max(1e-12) * 2.0;
    let key = |x: V3| x.map(|c| (c / cell).floor() as i64);
    let mut grid: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
    for d in dst {
        grid.entry(key(mesh.nodes[*d as usize])).or_default().push(*d);
    }
    let mut out = Vec::with_capacity(src.len());
    let mut used: HashMap<u32, u32> = HashMap::new();
    for s in src {
        let x = tf.apply(mesh.nodes[*s as usize]);
        let c = key(x);
        let mut best: Option<(f64, u32)> = None;
        for i in -1..=1 {
            for j in -1..=1 {
                for k in -1..=1 {
                    for d in grid.get(&[c[0] + i, c[1] + j, c[2] + k]).into_iter().flatten() {
                        let e = dist(x, mesh.nodes[*d as usize]);
                        if e <= tol && best.is_none_or(|b| e < b.0) {
                            best = Some((e, *d));
                        }
                    }
                }
            }
        }
        let Some((_, d)) = best else {
            let p = mesh.nodes[*s as usize];
            return Err(format!(
                "no periodic partner for node {s} at ({:.6}, {:.6}, {:.6}): the faces do not match within {tol:.1e} m",
                p[0], p[1], p[2]
            ));
        };
        if let Some(prev) = used.insert(d, *s) {
            return Err(format!("nodes {prev} and {s} both pair with node {d}: the faces do not match one to one"));
        }
        out.push((*s, d));
    }
    Ok(out)
}

/// Pairs the boundary facets `src_f` with `dst_f` (indices into `bfaces`) through node pairs.
pub fn pair_facets(
    mesh: &Mesh,
    src_f: &[usize],
    dst_f: &[usize],
    node_pairs: &[(u32, u32)],
) -> Result<Vec<(usize, usize)>, String> {
    let map: HashMap<u32, u32> = node_pairs.iter().copied().collect();
    let nc = mesh.facet_corners();
    let key = |nodes: &[u32]| {
        let mut k = nodes.to_vec();
        k.sort_unstable();
        k
    };
    let mut dst: HashMap<Vec<u32>, usize> = HashMap::new();
    for d in dst_f {
        dst.insert(key(&mesh.bfaces[*d].nodes[..nc]), *d);
    }
    let mut out = Vec::with_capacity(src_f.len());
    for s in src_f {
        let mapped: Option<Vec<u32>> = mesh.bfaces[*s].nodes[..nc].iter().map(|n| map.get(n).copied()).collect();
        let Some(m) = mapped else {
            return Err(format!("source facet {s} has a node that is not on the periodic face"));
        };
        match dst.get(&key(&m)) {
            Some(d) => out.push((*s, *d)),
            None => return Err(format!("no periodic partner facet for facet {s}: the face meshes differ")),
        }
    }
    Ok(out)
}

/// Pairs the nodes and facets of two faces of `mesh` chosen by selectors.
pub fn match_periodic(mesh: &Mesh, spec: &PeriodicSpec) -> Result<PeriodicPairs, String> {
    let dim = if mesh.shape.dim() == 2 { PartDim::Shell } else { PartDim::Solid };
    let tol = if spec.tol > 0.0 { spec.tol } else { 1e-6 * mesh.bbox().diag().max(1e-12) };
    let (sn, sf) = mesh
        .select_area(&Area { name: format!("{} (source)", spec.name), sel: spec.src.clone(), surface_only: true }, dim);
    let (dn, df) = mesh
        .select_area(&Area { name: format!("{} (target)", spec.name), sel: spec.dst.clone(), surface_only: true }, dim);
    if sn.is_empty() || dn.is_empty() {
        return Err(format!("periodic '{}': a face selects no nodes", spec.name));
    }
    let nodes = pair_nodes(mesh, &sn, &dn, &spec.transform, tol)?;
    let facets = pair_facets(mesh, &sf, &df, &nodes)?;
    let max_error = nodes
        .iter()
        .map(|(s, d)| dist(spec.transform.apply(mesh.nodes[*s as usize]), mesh.nodes[*d as usize]))
        .fold(0.0, f64::max);
    Ok(PeriodicPairs { nodes, facets, max_error })
}

//! Virtual topology: merging of small surface patches (faces of a solid, outline pieces of a
//! shell) into their neighbours, or of patches chosen by geometry selectors, so that they behave
//! as one face for connection areas, boundary conditions and feature edges, and stop being
//! features that the sizing has to resolve.
//!
//! A patch is the unit of [`Mesh::face_patch`] (the CSG patch of the part, see `fe::geom`). Merging
//! relabels the patches of the boundary facets; the mesh itself is not changed. The size of a patch is
//! its area (solids) or its outline length (shells). A small patch is absorbed by the neighbour
//! with which it shares the longest border (solids: shared edges; shells: the neighbour of the
//! larger size); absorbed patches may cascade into larger ones.

use super::geom::{V3, cross, dist, norm, sub};
use super::{Area, Mesh, PartDim, Selector};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Settings of the virtual topology (stored in the mesh settings).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VtopoSpec {
    /// merge patches smaller than this: area [m²] of faces of a solid, length [m] of outline pieces
    /// of a shell; 0 switches it off
    #[serde(default)]
    pub min_size: f64,
    /// groups of selectors: the patches that each group hits are merged into one
    #[serde(default)]
    pub groups: Vec<Vec<Selector>>,
}

/// Size (area or length) and adjacency of the patches of a mesh.
#[derive(Clone, Debug, Default)]
pub struct PatchGraph {
    /// size of every patch
    pub size: BTreeMap<u32, f64>,
    /// length of the border shared by two patches (shells: 1 per shared node), keys ordered `(a < b)`
    pub border: BTreeMap<(u32, u32), f64>,
}

fn has_patches(mesh: &Mesh) -> bool {
    !mesh.bfaces.is_empty() && mesh.face_patch.len() == mesh.bfaces.len()
}

/// Patch graph of a mesh (`None` if the boundary facets carry no patches).
pub fn patch_graph(mesh: &Mesh) -> Option<PatchGraph> {
    if !has_patches(mesh) {
        return None;
    }
    let two_d = mesh.shape.dim() == 2;
    let nc = mesh.facet_corners();
    let p = |n: u32| -> V3 { mesh.nodes[n as usize] };
    let mut g = PatchGraph::default();
    // facet size per patch
    for (i, f) in mesh.bfaces.iter().enumerate() {
        let k = mesh.face_patch[i];
        if k == u32::MAX {
            continue;
        }
        let s = if two_d {
            dist(p(f.nodes[0]), p(f.nodes[1]))
        } else if nc == 3 {
            0.5 * norm(cross(sub(p(f.nodes[1]), p(f.nodes[0])), sub(p(f.nodes[2]), p(f.nodes[0]))))
        } else {
            0.5 * norm(cross(sub(p(f.nodes[2]), p(f.nodes[0])), sub(p(f.nodes[3]), p(f.nodes[1]))))
        };
        *g.size.entry(k).or_insert(0.0) += s;
    }
    // borders: shells share nodes, solids share edges
    if two_d {
        let mut at: HashMap<u32, BTreeSet<u32>> = HashMap::new();
        for (i, f) in mesh.bfaces.iter().enumerate() {
            let k = mesh.face_patch[i];
            if k == u32::MAX {
                continue;
            }
            for n in &f.nodes[..2] {
                at.entry(*n).or_default().insert(k);
            }
        }
        for ks in at.values() {
            let v: Vec<u32> = ks.iter().copied().collect();
            for a in 0..v.len() {
                for b in a + 1..v.len() {
                    *g.border.entry((v[a], v[b])).or_insert(0.0) += 1.0;
                }
            }
        }
    } else {
        let mut at: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for (i, f) in mesh.bfaces.iter().enumerate() {
            let k = mesh.face_patch[i];
            if k == u32::MAX {
                continue;
            }
            for j in 0..nc {
                let (a, b) = (f.nodes[j], f.nodes[(j + 1) % nc]);
                at.entry((a.min(b), a.max(b))).or_default().push(k);
            }
        }
        for ((a, b), ks) in &at {
            if ks.len() == 2 && ks[0] != ks[1] {
                let key = (ks[0].min(ks[1]), ks[0].max(ks[1]));
                *g.border.entry(key).or_insert(0.0) += dist(p(*a), p(*b));
            }
        }
    }
    Some(g)
}

/// Relabels the patches of every group to the smallest patch number of the group; returns the number of
/// boundary facets whose patch changed.
pub fn merge_patches(mesh: &mut Mesh, groups: &[Vec<u32>]) -> usize {
    if !has_patches(mesh) {
        return 0;
    }
    let mut to: HashMap<u32, u32> = HashMap::new();
    for g in groups {
        if let Some(m) = g.iter().min() {
            for k in g {
                to.insert(*k, *m);
            }
        }
    }
    let mut n = 0;
    for p in mesh.face_patch.iter_mut() {
        if let Some(t) = to.get(p)
            && *t != *p
        {
            *p = *t;
            n += 1;
        }
    }
    n
}

/// Merges every patch smaller than `min_size` into the neighbour it shares the longest border with,
/// repeatedly until none is left (a patch without neighbours stays). Returns `(absorbed, into)`.
pub fn merge_small_patches(mesh: &mut Mesh, min_size: f64) -> Vec<(u32, u32)> {
    let mut log = vec![];
    for _ in 0..1000 {
        let Some(g) = patch_graph(mesh) else { break };
        let Some((small, _)) = g
            .size
            .iter()
            .filter(|(_, s)| **s < min_size)
            .map(|(k, s)| (*k, *s))
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)))
        else {
            break;
        };
        // neighbour with the longest border (shells: ties go to the larger patch)
        let mut best: Option<(f64, f64, u32)> = None;
        for ((a, b), len) in &g.border {
            let other = if *a == small {
                *b
            } else if *b == small {
                *a
            } else {
                continue;
            };
            let osz = g.size.get(&other).copied().unwrap_or(0.0);
            let cand = (*len, osz, other);
            if best.is_none_or(|b| cand.0 > b.0 || (cand.0 == b.0 && cand.1 > b.1)) {
                best = Some(cand);
            }
        }
        let Some((_, _, into)) = best else {
            // isolated: mark as handled by merging it with itself is a no-op; stop to avoid looping
            break;
        };
        merge_patches(mesh, &[vec![small, into]]);
        // `merge_patches` keeps the smaller number; make the absorbing patch's number win
        if into > small {
            for p in mesh.face_patch.iter_mut() {
                if *p == small {
                    *p = into;
                }
            }
        }
        log.push((small, into));
    }
    log
}

/// Merges the patches that each selector group hits (the patches of the facets selected) into one.
/// Returns the number of patches that were merged away.
pub fn merge_by_selectors(mesh: &mut Mesh, groups: &[Vec<Selector>]) -> usize {
    if !has_patches(mesh) {
        return 0;
    }
    let dim = if mesh.shape.dim() == 2 { PartDim::Shell } else { PartDim::Solid };
    let mut sets: Vec<Vec<u32>> = vec![];
    let mut merged_away = 0;
    for g in groups {
        let area = Area { name: "virtual face".into(), sel: g.clone(), surface_only: true };
        let (_, facets) = mesh.select_area(&area, dim);
        let ks: BTreeSet<u32> = facets.iter().map(|i| mesh.face_patch[*i]).filter(|k| *k != u32::MAX).collect();
        if ks.len() > 1 {
            merged_away += ks.len() - 1;
            sets.push(ks.into_iter().collect());
        }
    }
    merge_patches(mesh, &sets);
    merged_away
}

/// Applies the virtual topology of a spec; returns a line for the log.
pub fn apply(mesh: &mut Mesh, spec: &VtopoSpec) -> Option<String> {
    if !has_patches(mesh) {
        return None;
    }
    let before = mesh.face_patch.iter().collect::<BTreeSet<_>>().len();
    let mut absorbed = 0;
    if !spec.groups.is_empty() {
        absorbed += merge_by_selectors(mesh, &spec.groups);
    }
    if spec.min_size > 0.0 {
        absorbed += merge_small_patches(mesh, spec.min_size).len();
    }
    let after = mesh.face_patch.iter().collect::<BTreeSet<_>>().len();
    (absorbed > 0).then(|| format!("virtual topology: {absorbed} patch(es) merged, {before} -> {after} faces"))
}

/// Boundary edges (node pairs) between facets of different patches (the feature edges of the
/// virtual topology: edges inside a merged face do not appear).
pub fn feature_edges(mesh: &Mesh) -> Vec<(u32, u32)> {
    if !has_patches(mesh) {
        return vec![];
    }
    let nc = mesh.facet_corners();
    if mesh.shape.dim() == 2 {
        // shells: nodes where the outline changes patch
        let mut at: HashMap<u32, BTreeSet<u32>> = HashMap::new();
        for (i, f) in mesh.bfaces.iter().enumerate() {
            for n in &f.nodes[..2] {
                at.entry(*n).or_default().insert(mesh.face_patch[i]);
            }
        }
        let mut v: Vec<(u32, u32)> = at.into_iter().filter(|(_, ks)| ks.len() > 1).map(|(n, _)| (n, n)).collect();
        v.sort();
        return v;
    }
    let mut at: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    for (i, f) in mesh.bfaces.iter().enumerate() {
        for j in 0..nc {
            let (a, b) = (f.nodes[j], f.nodes[(j + 1) % nc]);
            at.entry((a.min(b), a.max(b))).or_default().push(mesh.face_patch[i]);
        }
    }
    let mut v: Vec<(u32, u32)> =
        at.into_iter().filter(|(_, ks)| ks.len() == 2 && ks[0] != ks[1]).map(|(e, _)| e).collect();
    v.sort();
    v
}

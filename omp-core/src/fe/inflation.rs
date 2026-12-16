//! Boundary-layer inflation: layers of quadrilaterals (2D) or prisms (3D) grown from wall
//! facets of a mesh, with a prescribed first-layer height, growth rate, number of layers or total
//! thickness, and a collision / proximity stop.
//!
//! **Layer heights.** Layer `i` (0 = at the wall) has the height `h_i = h_1 g^i`, so the thickness of the
//! first `n` layers is `h_1 (g^n − 1) / (g − 1)` (`n h_1` for `g = 1`). Given the total thickness `T`
//! instead of `h_1`: `h_1 = T (g − 1) / (g^N − 1)`.
//!
//! **Directions.** At a wall node the layers grow along the mean of the inward facet normals,
//! stretched by the miter factor `1 / cos(½ turn)` (at most 2) so that the thickness measured
//! normal to every incident wall facet is kept; at a junction with a non-wall boundary the
//! direction is projected onto that boundary (slides along an inlet / symmetry plane).
//!
//! **Proximity stop.** The free distance `d` of a wall node across the domain (to the nearest
//! boundary facet that faces it) limits the total thickness to `collision_fraction · d` by scaling all
//! layer heights of that node with `s ≤ 1` (the number of layers stays). Neighbouring nodes
//! keep `s_i ≤ 1.5 ·` the mean of their neighbours' `s`, so the layers taper smoothly.
//!
//! **Inflating an existing mesh.** The wall nodes of the original mesh keep their position and
//! ids (they become the outer side of the layers); a copy of them, displaced by the full
//! thickness, replaces them in the original elements, and the interior nodes follow by a harmonic
//! (inverse-square-length spring) extension applied in several increments. The layer cells are
//! quadrilaterals (Quad4 meshes), pairs of triangles (Tri3), hexahedra (Hex8) or three tetrahedra
//! per prism (Tet4; the split is by the global node numbers of the columns, so neighbouring
//! prisms agree on their side faces). If an element would be inverted the thickness is reduced
//! (by 0.7 per try) and a warning is recorded.

use super::geom::{V3, add, cross, dist, dot, norm, scale, sub, unit};
use super::quality::{self, CellKind};
use super::sizing::BoundaryGeom;
use super::{Area, CadFaceId, ElemShape, Mesh, PartDim, Selector, tet_volume};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};

/// Settings of a boundary-layer inflation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InflationSpec {
    /// first-layer height `h_1` [m]; 0: derived from `total_thickness`
    #[serde(default)]
    pub first_height: f64,
    /// total thickness [m]: gives `h_1` if that is 0, otherwise caps the sum of the heights
    #[serde(default)]
    pub total_thickness: f64,
    /// growth rate `g ≥ 1`
    #[serde(default = "default_growth")]
    pub growth: f64,
    /// number of layers
    #[serde(default = "default_layers")]
    pub layers: u32,
    /// proximity stop: share of the free distance across the domain the layers may use
    #[serde(default = "default_fraction")]
    pub collision_fraction: f64,
    /// wall facets (selectors on the boundary of the mesh); empty: the whole boundary
    #[serde(default)]
    pub wall: Vec<Selector>,
}

fn default_growth() -> f64 {
    1.2
}
fn default_layers() -> u32 {
    5
}
fn default_fraction() -> f64 {
    0.4
}

impl Default for InflationSpec {
    fn default() -> Self {
        InflationSpec {
            first_height: 0.0,
            total_thickness: 0.0,
            growth: default_growth(),
            layers: default_layers(),
            collision_fraction: default_fraction(),
            wall: vec![],
        }
    }
}

impl InflationSpec {
    /// Heights of the layers from the wall outwards.
    pub fn layer_heights(&self) -> Result<Vec<f64>, String> {
        if self.layers == 0 {
            return Err("inflation needs at least one layer".into());
        }
        if !(self.growth >= 1.0) || !self.growth.is_finite() {
            return Err("inflation growth rate must be at least 1".into());
        }
        let n = self.layers as usize;
        let g = self.growth;
        let h1 = if self.first_height > 0.0 {
            self.first_height
        } else if self.total_thickness > 0.0 {
            if g > 1.0 + 1e-12 {
                self.total_thickness * (g - 1.0) / (g.powi(n as i32) - 1.0)
            } else {
                self.total_thickness / n as f64
            }
        } else {
            return Err("inflation needs a first-layer height or a total thickness".into());
        };
        let mut h: Vec<f64> = (0..n).map(|i| h1 * g.powi(i as i32)).collect();
        if self.first_height > 0.0 && self.total_thickness > 0.0 {
            let s: f64 = h.iter().sum();
            if s > self.total_thickness {
                for x in h.iter_mut() {
                    *x *= self.total_thickness / s;
                }
            }
        }
        Ok(h)
    }
}

/// What an inflation did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InflationReport {
    pub layers: usize,
    pub wall_facets: usize,
    pub wall_nodes: usize,
    pub first_height: f64,
    pub growth: f64,
    /// largest total thickness over the wall nodes [m]
    pub total_thickness: f64,
    /// smallest total thickness over the wall nodes [m] (below the largest where the proximity stop acted)
    pub min_thickness: f64,
    /// wall nodes whose layers were thinned by the proximity stop
    pub n_limited: usize,
    /// factor applied to all heights to keep the elements valid (1: none)
    pub shrink: f64,
    pub cells_added: usize,
    pub min_scaled_jacobian: f64,
}

impl InflationReport {
    pub fn summary(&self) -> String {
        format!(
            "inflation: {} layer(s) on {} wall facet(s), first height {:.4e} m, growth {:.3}, thickness {:.4e}..{:.4e} m, {} node(s) limited by proximity, {} cell(s) added, min scaled Jacobian {:.3}",
            self.layers,
            self.wall_facets,
            self.first_height * self.shrink,
            self.growth,
            self.min_thickness,
            self.total_thickness,
            self.n_limited,
            self.cells_added,
            self.min_scaled_jacobian
        )
    }
}

// ------------------------------------------------------------------ wall directions

struct Wall {
    nodes: Vec<u32>,
    idx: HashMap<u32, usize>,
    /// displacement per unit thickness (growth direction with the miter factor)
    dir: Vec<V3>,
    /// proximity scale of the heights, in (0, 1]
    scale: Vec<f64>,
    n_limited: usize,
}

/// Growth directions and proximity scales of the nodes of `facets` (outward unit `normals`;
/// layers grow along `grow · normal`). `constraints` are the outward normals of other boundary
/// facets at a node (the direction slides along them), `gap(node)` the free distance across the
/// domain, `t_total` the full thickness of the layers.
fn wall_data(
    facets: &[Vec<u32>],
    normals: &[V3],
    constraints: &HashMap<u32, Vec<V3>>,
    grow: f64,
    gap: &dyn Fn(u32) -> f64,
    t_total: f64,
    frac: f64,
) -> Wall {
    let mut at: HashMap<u32, Vec<V3>> = HashMap::new();
    for (f, n) in facets.iter().zip(normals) {
        for k in f {
            at.entry(*k).or_default().push(*n);
        }
    }
    let nodes: Vec<u32> = at.keys().copied().collect::<BTreeSet<u32>>().into_iter().collect();
    let idx: HashMap<u32, usize> = nodes.iter().enumerate().map(|(i, n)| (*n, i)).collect();
    let mut dir = Vec::with_capacity(nodes.len());
    let mut s = Vec::with_capacity(nodes.len());
    for n in &nodes {
        let ns = &at[n];
        let sum = ns.iter().fold([0.0; 3], |a, x| add(a, *x));
        let g = if norm(sum) > 1e-12 * ns.len() as f64 { scale(unit(sum), grow) } else { scale(ns[0], grow) };
        let cmin = ns.iter().map(|x| dot(g, scale(*x, grow))).fold(f64::INFINITY, f64::min);
        let miter = if cmin > 0.5 { (1.0 / cmin).min(2.0) } else { 2.0 };
        let mut d = scale(g, miter);
        // slide along the other boundary facets at this node
        if let Some(cs) = constraints.get(n) {
            let mut uniq: Vec<V3> = vec![];
            for c in cs {
                if !uniq.iter().any(|u| dot(*u, *c).abs() > 0.999) {
                    uniq.push(*c);
                }
            }
            match uniq.len() {
                0 => {}
                1 => {
                    let c = uniq[0];
                    let p = sub(d, scale(c, dot(d, c)));
                    if norm(p) > 0.3 * norm(d) {
                        d = p;
                    }
                }
                2 => {
                    let l = cross(uniq[0], uniq[1]);
                    if norm(l) > 1e-6 {
                        let lu = unit(l);
                        let p = scale(lu, dot(d, lu));
                        if norm(p) > 0.3 * norm(d) {
                            d = p;
                        }
                    }
                }
                _ => {}
            }
        }
        dir.push(d);
        let gp = gap(*n);
        let sc = if gp.is_finite() && t_total > 0.0 { (frac * gp / t_total).min(1.0) } else { 1.0 };
        s.push(sc.max(0.02));
    }
    // taper: neighbouring nodes keep s_i <= 1.5 mean(s_neighbours)
    let mut neigh: Vec<Vec<usize>> = vec![vec![]; nodes.len()];
    for f in facets {
        let m = f.len();
        for k in 0..m {
            let (a, b) = (idx[&f[k]], idx[&f[(k + 1) % m]]);
            if a != b {
                neigh[a].push(b);
                neigh[b].push(a);
            }
        }
    }
    for _ in 0..12 {
        let old = s.clone();
        for i in 0..nodes.len() {
            if neigh[i].is_empty() {
                continue;
            }
            let mean = neigh[i].iter().map(|j| old[*j]).sum::<f64>() / neigh[i].len() as f64;
            s[i] = old[i].min(1.5 * mean);
        }
    }
    let n_limited = s.iter().filter(|x| **x < 1.0 - 1e-12).count();
    Wall { nodes, idx, dir, scale: s, n_limited }
}

/// Reference normal of a 2D mesh (sum of the element normals).
fn shell_ref_normal(mesh: &Mesh) -> V3 {
    let nc = mesh.shape.n_corners();
    let mut s = [0.0; 3];
    for e in &mesh.elems {
        if e.len() < nc {
            continue;
        }
        let p = |k: usize| mesh.nodes[e[k] as usize];
        let a = if nc == 3 { cross(sub(p(1), p(0)), sub(p(2), p(0))) } else { cross(sub(p(2), p(0)), sub(p(3), p(1))) };
        s = add(s, a);
    }
    unit(s)
}

fn bface_normal(mesh: &Mesh, nodes: &[u32], ref_n: V3) -> V3 {
    let p = |k: usize| mesh.nodes[nodes[k] as usize];
    if mesh.shape.dim() == 2 {
        unit(cross(sub(p(1), p(0)), ref_n))
    } else if mesh.facet_corners() == 3 {
        unit(cross(sub(p(1), p(0)), sub(p(2), p(0))))
    } else {
        unit(cross(sub(p(2), p(0)), sub(p(3), p(1))))
    }
}

// ------------------------------------------------------------------ interior push (harmonic extension)

/// Conjugate gradients for `A δ = r` on the free nodes of the weighted graph Laplacian.
fn cg_laplace(adj: &[Vec<(u32, f64)>], free: &[bool], r: &mut [f64], delta: &mut [f64]) {
    let n = adj.len();
    let diag: Vec<f64> = adj.iter().map(|l| l.iter().map(|(_, w)| *w).sum::<f64>()).collect();
    let apply = |x: &[f64], y: &mut [f64]| {
        for i in 0..n {
            if !free[i] {
                y[i] = 0.0;
                continue;
            }
            let mut s = diag[i] * x[i];
            for (j, w) in &adj[i] {
                if free[*j as usize] {
                    s -= w * x[*j as usize];
                }
            }
            y[i] = s;
        }
    };
    let prec = |i: usize| if free[i] && diag[i] > 0.0 { 1.0 / diag[i] } else { 0.0 };
    let mut z: Vec<f64> = (0..n).map(|i| r[i] * prec(i)).collect();
    let mut p = z.clone();
    let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
    let r0 = r.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
    let mut ap = vec![0.0; n];
    for _ in 0..(10 * n).clamp(100, 4000) {
        apply(&p, &mut ap);
        let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
        if pap.abs() <= 1e-300 {
            break;
        }
        let alpha = rz / pap;
        for i in 0..n {
            delta[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        if r.iter().map(|x| x * x).sum::<f64>().sqrt() <= 1e-10 * r0 {
            break;
        }
        for i in 0..n {
            z[i] = r[i] * prec(i);
        }
        let rz_new: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        let beta = rz_new / rz;
        rz = rz_new;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
    }
}

/// Positions of the nodes after the wall nodes move by `wall_disp`: the interior follows a harmonic
/// extension with weights `1 / |edge|²` in `steps` increments. The other boundary nodes slide along their
/// boundary: `held[node][k]` says that coordinate `k` of such a node is kept (the components of the
/// facet normals there; nodes of boundary facets that are not wall are free in the other components,
/// so the elements between the wall and a side boundary are not squeezed by the moving wall nodes).
fn push_interior(mesh: &Mesh, wall_disp: &HashMap<u32, V3>, held: &HashMap<u32, [bool; 3]>, steps: usize) -> Vec<V3> {
    let n = mesh.nodes.len();
    let kind = CellKind::of(mesh.shape);
    let mut edges: BTreeSet<(u32, u32)> = BTreeSet::new();
    if let Some(k) = kind {
        for e in &mesh.elems {
            for (a, b) in k.edges() {
                let (x, y) = (e[*a], e[*b]);
                edges.insert((x.min(y), x.max(y)));
            }
        }
    }
    // free[k][i]: coordinate k of node i is solved for (interior nodes; sliding boundary nodes in the free components)
    let free: [Vec<bool>; 3] = std::array::from_fn(|k| {
        (0..n)
            .map(|i| {
                if wall_disp.contains_key(&(i as u32)) {
                    return false;
                }
                if !mesh.boundary.get(i).copied().unwrap_or(true) {
                    return true;
                }
                held.get(&(i as u32)).is_some_and(|h| !h[k])
            })
            .collect()
    });
    let mut pos = mesh.nodes.clone();
    for s in 1..=steps {
        let frac = s as f64 / steps as f64;
        let prev = pos.clone();
        for (w, u) in wall_disp {
            pos[*w as usize] = add(mesh.nodes[*w as usize], scale(*u, frac));
        }
        let mut adj: Vec<Vec<(u32, f64)>> = vec![vec![]; n];
        for (a, b) in &edges {
            let l = dist(pos[*a as usize], pos[*b as usize]).max(1e-300);
            let w = 1.0 / (l * l);
            adj[*a as usize].push((*b, w));
            adj[*b as usize].push((*a, w));
        }
        for comp in 0..3 {
            // displacement increment of this step: the wall nodes moved, nothing else yet (a mesh that is not
            // in spring equilibrium must not relax, or boundary nodes that slide would drift)
            let x: Vec<f64> = (0..n).map(|i| pos[i][comp] - prev[i][comp]).collect();
            // residual of the Laplacian of the increment on the free nodes
            let free = &free[comp];
            let mut r: Vec<f64> = (0..n)
                .map(|i| {
                    if !free[i] {
                        return 0.0;
                    }
                    adj[i].iter().map(|(j, w)| w * (x[*j as usize] - x[i])).sum::<f64>()
                })
                .collect();
            let mut delta = vec![0.0; n];
            cg_laplace(&adj, free, &mut r, &mut delta);
            for i in 0..n {
                if free[i] {
                    pos[i][comp] += delta[i];
                }
            }
        }
    }
    pos
}

// ------------------------------------------------------------------ inflating a mesh

type Fail = (bool, String);

fn tags_of(mesh: &Mesh) -> (bool, bool, bool) {
    let had_patch = !mesh.bfaces.is_empty() && mesh.face_patch.len() == mesh.bfaces.len();
    let dim = mesh.shape.dim();
    let cad_solid = dim == 3 && !mesh.bfaces.is_empty() && mesh.cad_face.len() == mesh.bfaces.len();
    let cad_shell = dim == 2 && !mesh.elems.is_empty() && mesh.cad_face.len() == mesh.elems.len();
    (had_patch, cad_solid, cad_shell)
}

fn inflate_once(
    mesh: &Mesh,
    spec: &InflationSpec,
    heights: &[f64],
    shrink: f64,
) -> Result<(Mesh, InflationReport), Fail> {
    let lin = mesh.shape;
    let dim = lin.dim();
    let kc = mesh.facet_corners();
    let ref_n = if dim == 2 { shell_ref_normal(mesh) } else { [0.0, 0.0, 1.0] };
    // wall facets
    let wall_idx: Vec<usize> = if spec.wall.is_empty() {
        (0..mesh.bfaces.len()).collect()
    } else {
        let area = Area { name: "inflation wall".into(), sel: spec.wall.clone(), surface_only: true };
        mesh.select_area(&area, if dim == 2 { PartDim::Shell } else { PartDim::Solid }).1
    };
    if wall_idx.is_empty() {
        return Err((false, "inflation: no wall facets selected".into()));
    }
    let is_wall: Vec<bool> = {
        let mut v = vec![false; mesh.bfaces.len()];
        for i in &wall_idx {
            v[*i] = true;
        }
        v
    };
    let normals: Vec<V3> = mesh.bfaces.iter().map(|f| bface_normal(mesh, &f.nodes, ref_n)).collect();
    let facets: Vec<Vec<u32>> = wall_idx.iter().map(|i| mesh.bfaces[*i].nodes[..kc].to_vec()).collect();
    let wall_normals: Vec<V3> = wall_idx.iter().map(|i| normals[*i]).collect();
    let wall_nodes_set: BTreeSet<u32> = facets.iter().flatten().copied().collect();
    let mut constraints: HashMap<u32, Vec<V3>> = HashMap::new();
    for (i, f) in mesh.bfaces.iter().enumerate() {
        if is_wall[i] {
            continue;
        }
        for k in &f.nodes[..kc] {
            if wall_nodes_set.contains(k) {
                constraints.entry(*k).or_default().push(normals[i]);
            }
        }
    }
    let n_layers = heights.len();
    let mut cum = vec![0.0; n_layers + 1];
    for l in 0..n_layers {
        cum[l + 1] = cum[l] + heights[l] * shrink;
    }
    let t_total = cum[n_layers];
    // proximity: free distance across the domain per node
    let frac = spec.collision_fraction.clamp(0.05, 0.95);
    let gaps: Vec<f64> = match BoundaryGeom::from_mesh(mesh) {
        Some(bg) => bg.gaps(t_total / frac * 1.001),
        None => vec![f64::INFINITY; mesh.nodes.len()],
    };
    let wall = wall_data(&facets, &wall_normals, &constraints, -1.0, &|n| gaps[n as usize], t_total, frac);
    let nw = wall.nodes.len();
    // push the interior
    let mut disp: HashMap<u32, V3> = HashMap::new();
    for (i, n) in wall.nodes.iter().enumerate() {
        disp.insert(*n, scale(wall.dir[i], wall.scale[i] * t_total));
    }
    // other boundary nodes slide along their facets: hold the coordinates of the facet normals
    let mut held: HashMap<u32, [bool; 3]> = HashMap::new();
    for (i, f) in mesh.bfaces.iter().enumerate() {
        if is_wall[i] {
            continue;
        }
        for k in &f.nodes[..kc] {
            let h = held.entry(*k).or_insert([false; 3]);
            for d in 0..3 {
                if normals[i][d].abs() > 1e-6 {
                    h[d] = true;
                }
            }
        }
    }
    let pos = push_interior(mesh, &disp, &held, 8);
    // nodes: level 0 = original wall nodes (original positions), levels 1..N appended
    let base = mesh.nodes.len() as u32;
    let lvl = |n: u32, l: usize| -> u32 { if l == 0 { n } else { base + ((l - 1) * nw + wall.idx[&n]) as u32 } };
    let mut nodes = pos;
    for n in &wall.nodes {
        nodes[*n as usize] = mesh.nodes[*n as usize];
    }
    nodes.resize(mesh.nodes.len() + n_layers * nw, [0.0; 3]);
    for l in 1..=n_layers {
        for (i, n) in wall.nodes.iter().enumerate() {
            nodes[(base as usize) + (l - 1) * nw + i] =
                add(mesh.nodes[*n as usize], scale(wall.dir[i], wall.scale[i] * cum[l]));
        }
    }
    // old elements: wall nodes replaced by the level-N copy
    let mut elems: Vec<Vec<u32>> = mesh
        .elems
        .iter()
        .map(|e| e.iter().map(|n| if wall.idx.contains_key(n) { lvl(*n, n_layers) } else { *n }).collect())
        .collect();
    let n_old = elems.len();
    let mut region: Vec<u32> = if mesh.elem_region.len() == n_old { mesh.elem_region.clone() } else { vec![0; n_old] };
    // layer cells
    for (fi, f) in facets.iter().enumerate() {
        let owner_region = region[mesh.bfaces[wall_idx[fi]].elem as usize];
        for l in 1..=n_layers {
            let b: Vec<u32> = f.iter().map(|n| lvl(*n, l - 1)).collect();
            let t: Vec<u32> = f.iter().map(|n| lvl(*n, l)).collect();
            let mut cells: Vec<Vec<u32>> = vec![];
            match lin {
                ElemShape::Quad4 => cells.push(vec![b[0], b[1], t[1], t[0]]),
                ElemShape::Tri3 => {
                    let d1 = dist(nodes[b[0] as usize], nodes[t[1] as usize]);
                    let d2 = dist(nodes[b[1] as usize], nodes[t[0] as usize]);
                    if d1 <= d2 {
                        cells.push(vec![b[0], b[1], t[1]]);
                        cells.push(vec![b[0], t[1], t[0]]);
                    } else {
                        cells.push(vec![b[0], b[1], t[0]]);
                        cells.push(vec![b[1], t[1], t[0]]);
                    }
                }
                ElemShape::Tet4 => {
                    let mut order = [0usize, 1, 2];
                    order.sort_by_key(|k| f[*k]);
                    let (p, q, r) = (order[0], order[1], order[2]);
                    for mut c in
                        [vec![b[p], b[q], b[r], t[r]], vec![b[p], b[q], t[q], t[r]], vec![b[p], t[p], t[q], t[r]]]
                    {
                        let v = tet_volume(
                            nodes[c[0] as usize],
                            nodes[c[1] as usize],
                            nodes[c[2] as usize],
                            nodes[c[3] as usize],
                        );
                        if v < 0.0 {
                            c.swap(1, 2);
                        }
                        cells.push(c);
                    }
                }
                ElemShape::Hex8 => {
                    let mut c = vec![b[0], b[3], b[2], b[1], t[0], t[3], t[2], t[1]];
                    let q = |k: usize| nodes[c[k] as usize];
                    let det = dot(sub(q(1), q(0)), cross(sub(q(3), q(0)), sub(q(4), q(0))));
                    if det < 0.0 {
                        c = vec![c[0], c[3], c[2], c[1], c[4], c[7], c[6], c[5]];
                    }
                    cells.push(c);
                }
                _ => return Err((false, "inflation needs linear Tri3, Quad4, Tet4 or Hex8 elements".into())),
            }
            for c in cells {
                elems.push(c);
                region.push(owner_region);
            }
        }
    }
    let cells_added = elems.len() - n_old;
    let (had_patch, cad_solid, cad_shell) = tags_of(mesh);
    let mut out = Mesh {
        nodes,
        elems,
        shape: lin,
        elem_region: region,
        warnings: mesh.warnings.clone(),
        jagged: mesh.jagged,
        ..Default::default()
    };
    out.finalize();
    // surface tags: found by node set, else inherited from the old non-wall facet sharing most columns
    if had_patch || cad_solid {
        let key_of = |nodes: &[u32]| -> Vec<u32> {
            let mut k = nodes.to_vec();
            k.sort_unstable();
            k
        };
        let mut old: HashMap<Vec<u32>, (u32, Option<CadFaceId>)> = HashMap::new();
        let mut by_node: HashMap<u32, Vec<usize>> = HashMap::new();
        for (i, f) in mesh.bfaces.iter().enumerate() {
            let tag = (
                if had_patch { mesh.face_patch[i] } else { u32::MAX },
                if cad_solid { mesh.cad_face[i] } else { None },
            );
            old.insert(key_of(&f.nodes[..kc]), tag);
            if !is_wall[i] {
                for n in &f.nodes[..kc] {
                    by_node.entry(*n).or_default().push(i);
                }
            }
        }
        let column = |n: u32| -> u32 { if n >= base { wall.nodes[((n - base) as usize) % nw] } else { n } };
        let need = if dim == 2 { 1 } else { 2 };
        let mut patches = Vec::with_capacity(out.bfaces.len());
        let mut cads = Vec::with_capacity(out.bfaces.len());
        for f in &out.bfaces {
            let nn = &f.nodes[..kc];
            let tag = if let Some(t) = old.get(&key_of(nn)) {
                *t
            } else {
                let cols: BTreeSet<u32> = nn.iter().map(|n| column(*n)).collect();
                let mut cand: BTreeSet<usize> = BTreeSet::new();
                for c in &cols {
                    if let Some(l) = by_node.get(c) {
                        cand.extend(l.iter().copied());
                    }
                }
                let mut best = (0usize, usize::MAX);
                for ci in cand {
                    let score = mesh.bfaces[ci].nodes[..kc].iter().filter(|n| cols.contains(n)).count();
                    if score > best.0 {
                        best = (score, ci);
                    }
                }
                if best.0 >= need {
                    (
                        if had_patch { mesh.face_patch[best.1] } else { u32::MAX },
                        if cad_solid { mesh.cad_face[best.1] } else { None },
                    )
                } else {
                    (u32::MAX, None)
                }
            };
            patches.push(tag.0);
            cads.push(tag.1);
        }
        if had_patch {
            out.face_patch = patches;
        }
        if cad_solid {
            out.cad_face = cads;
        }
    }
    if cad_shell {
        let mut c = mesh.cad_face.clone();
        c.resize(out.elems.len(), None);
        out.cad_face = c;
    }
    // validity
    let Some((_, qs)) = quality::mesh_elem_qualities(&out) else {
        return Err((false, "inflation: no quality metrics for this element type".into()));
    };
    let n_bad = qs.iter().filter(|q| q.scaled_jacobian <= 1e-9 || q.measure <= 0.0).count();
    let min_sj = qs.iter().map(|q| q.scaled_jacobian).fold(f64::INFINITY, f64::min);
    if n_bad > 0 {
        return Err((
            true,
            format!(
                "{n_bad} inverted or degenerate element(s) with {n_layers} layer(s) of total thickness {t_total:.3e} m"
            ),
        ));
    }
    let thick: Vec<f64> = wall.scale.iter().map(|s| s * t_total).collect();
    let rep = InflationReport {
        layers: n_layers,
        wall_facets: facets.len(),
        wall_nodes: nw,
        first_height: heights[0],
        growth: spec.growth,
        total_thickness: thick.iter().cloned().fold(0.0, f64::max),
        min_thickness: thick.iter().cloned().fold(f64::INFINITY, f64::min),
        n_limited: wall.n_limited,
        shrink,
        cells_added,
        min_scaled_jacobian: min_sj,
    };
    Ok((out, rep))
}

/// Inflates layers on the wall facets of a linear mesh (Tri3, Quad4, Tet4, Hex8) in place. The
/// layers lie inside the domain: the wall keeps its place and the interior is displaced. If the
/// elements next to the wall are too small for the thickness, all heights are reduced (0.7 per
/// try, at most 10 tries) and a warning is appended to the mesh.
pub fn inflate(mesh: &mut Mesh, spec: &InflationSpec) -> Result<InflationReport, String> {
    let heights = spec.layer_heights()?;
    if mesh.shape != mesh.shape.linear()
        || !matches!(mesh.shape, ElemShape::Tri3 | ElemShape::Quad4 | ElemShape::Tet4 | ElemShape::Hex8)
    {
        return Err(format!("inflation needs linear Tri3, Quad4, Tet4 or Hex8 elements, not {:?}", mesh.shape));
    }
    if mesh.bfaces.is_empty() {
        mesh.finalize();
    }
    let mut shrink = 1.0;
    let mut last = String::new();
    for _ in 0..10 {
        match inflate_once(mesh, spec, &heights, shrink) {
            Ok((m, rep)) => {
                *mesh = m;
                if shrink < 1.0 {
                    mesh.warnings.push(format!(
                        "inflation: layer heights reduced to {:.0} % to keep the elements next to the wall valid",
                        shrink * 100.0
                    ));
                }
                if rep.n_limited > 0 {
                    mesh.warnings.push(format!("inflation: {} wall node(s) have thinner layers (proximity of opposite walls); thickness {:.3e}..{:.3e} m", rep.n_limited, rep.min_thickness, rep.total_thickness));
                }
                return Ok(rep);
            }
            Err((true, msg)) => {
                last = msg;
                shrink *= 0.7;
            }
            Err((false, msg)) => return Err(msg),
        }
    }
    Err(format!("inflation failed: {last}; use fewer or thinner layers, or a finer mesh near the wall"))
}

// ------------------------------------------------------------------ prism layers from a surface

/// Prism layers grown from a triangulated surface.
#[derive(Clone, Debug, Default)]
pub struct PrismLayers {
    pub nodes: Vec<V3>,
    /// bottom triangle 0 1 2 (outer side of the layer), top triangle 3 4 5, positively oriented
    pub prisms: Vec<[u32; 6]>,
    /// the surface triangles, and the triangles on the last layer (to mesh the interior from)
    pub base_tris: Vec<[u32; 3]>,
    pub top_tris: Vec<[u32; 3]>,
    /// the layer heights used (cumulative thickness per layer boundary, per node: `levels[k]`)
    pub heights: Vec<f64>,
    pub n_limited: usize,
    /// node ids per level: `level_nodes[l][i]` for surface node `surf_nodes[i]`
    pub surf_nodes: Vec<u32>,
    pub level_nodes: Vec<Vec<u32>>,
    /// id of the first node of level 1 (= number of surface nodes)
    pub base: u32,
}

/// Grows prism layers from the triangles `tris` (counter-clockwise about the outward normal) of a
/// surface. `grow_out`: along the normals (into the fluid outside a body); otherwise against them
/// (into the material / domain inside the surface). Proximity to other parts of the surface limits
/// the thickness as described in the module documentation.
pub fn extrude_surface_prisms(
    pts: &[V3],
    tris: &[[u32; 3]],
    grow_out: bool,
    spec: &InflationSpec,
) -> Result<PrismLayers, String> {
    let heights = spec.layer_heights()?;
    let nl = heights.len();
    let mut cum = vec![0.0; nl + 1];
    for l in 0..nl {
        cum[l + 1] = cum[l] + heights[l];
    }
    let t_total = cum[nl];
    let normals: Vec<V3> = tris
        .iter()
        .map(|t| unit(cross(sub(pts[t[1] as usize], pts[t[0] as usize]), sub(pts[t[2] as usize], pts[t[0] as usize]))))
        .collect();
    let grow = if grow_out { 1.0 } else { -1.0 };
    // gaps look against the normals of the boundary geometry: reverse them for outward growth
    let bg_normals: Vec<V3> = normals.iter().map(|n| scale(*n, -grow)).collect();
    let bg = BoundaryGeom {
        pts: pts.to_vec(),
        facets: tris.iter().map(|t| t.to_vec()).collect(),
        normals: bg_normals,
        dim: 3,
        ref_n: [0.0, 0.0, 1.0],
    };
    let frac = spec.collision_fraction.clamp(0.05, 0.95);
    let gaps = bg.gaps(t_total / frac * 1.001);
    let facets: Vec<Vec<u32>> = tris.iter().map(|t| t.to_vec()).collect();
    let wall = wall_data(&facets, &normals, &HashMap::new(), grow, &|n| gaps[n as usize], t_total, frac);
    let nw = wall.nodes.len();
    let base = pts.len() as u32;
    let mut out = PrismLayers {
        nodes: pts.to_vec(),
        heights: heights.clone(),
        n_limited: wall.n_limited,
        surf_nodes: wall.nodes.clone(),
        base,
        ..Default::default()
    };
    out.nodes.resize(pts.len() + nl * nw, [0.0; 3]);
    out.level_nodes = vec![wall.nodes.clone()];
    for l in 1..=nl {
        let mut ids = Vec::with_capacity(nw);
        for (i, n) in wall.nodes.iter().enumerate() {
            let id = base + ((l - 1) * nw + i) as u32;
            out.nodes[id as usize] = add(pts[*n as usize], scale(wall.dir[i], wall.scale[i] * cum[l]));
            ids.push(id);
        }
        out.level_nodes.push(ids);
    }
    let lvl = |n: u32, l: usize| -> u32 { if l == 0 { n } else { out_level(base, nw, wall.idx[&n], l) } };
    for t in tris {
        out.base_tris.push(*t);
        out.top_tris.push([lvl(t[0], nl), lvl(t[1], nl), lvl(t[2], nl)]);
        for l in 1..=nl {
            let b = [lvl(t[0], l - 1), lvl(t[1], l - 1), lvl(t[2], l - 1)];
            let u = [lvl(t[0], l), lvl(t[1], l), lvl(t[2], l)];
            let pr = [b[0], b[1], b[2], u[0], u[1], u[2]];
            let vol = tet_volume(
                out.nodes[pr[0] as usize],
                out.nodes[pr[1] as usize],
                out.nodes[pr[2] as usize],
                out.nodes[pr[3] as usize],
            );
            // positive orientation: reverse the triangle order if the layer grows against the normals
            out.prisms.push(if vol >= 0.0 { pr } else { [pr[0], pr[2], pr[1], pr[3], pr[5], pr[4]] });
        }
    }
    Ok(out)
}

fn out_level(base: u32, nw: usize, i: usize, l: usize) -> u32 {
    base + ((l - 1) * nw + i) as u32
}

impl PrismLayers {
    /// Total thickness of the first `n` layers at a node without proximity limit.
    pub fn thickness(&self) -> f64 {
        self.heights.iter().sum()
    }

    /// Quality of every prism (see [`quality`]).
    pub fn qualities(&self) -> Vec<quality::ElemQuality> {
        quality::prism_qualities(&self.nodes, &self.prisms)
    }

    /// Volume of every prism (the polyhedron with bilinear side faces).
    pub fn volumes(&self) -> Vec<f64> {
        self.qualities().iter().map(|q| q.measure).collect()
    }

    /// Splits every prism into three tetrahedra (conforming: the split follows the node numbers of the
    /// columns) and returns them as a Tet4 mesh.
    pub fn to_tets(&self) -> Mesh {
        let mut elems: Vec<Vec<u32>> = vec![];
        for pr in &self.prisms {
            // columns: bottom node i and its top node i + 3; rank by the lower node id of the column
            // (the surface node ids are shared by neighbouring prisms of a layer: rank by surface id)
            let mut order = [0usize, 1, 2];
            order.sort_by_key(|k| self.surface_id(pr[*k], pr[*k + 3]));
            let (p, q, r) = (order[0], order[1], order[2]);
            let a = |k: usize| pr[k];
            let b = |k: usize| pr[k + 3];
            for mut c in [vec![a(p), a(q), a(r), b(r)], vec![a(p), a(q), b(q), b(r)], vec![a(p), b(p), b(q), b(r)]] {
                let v = tet_volume(
                    self.nodes[c[0] as usize],
                    self.nodes[c[1] as usize],
                    self.nodes[c[2] as usize],
                    self.nodes[c[3] as usize],
                );
                if v < 0.0 {
                    c.swap(1, 2);
                }
                elems.push(c);
            }
        }
        let mut m = Mesh { nodes: self.nodes.clone(), elems, shape: ElemShape::Tet4, ..Default::default() };
        m.compact();
        m.finalize();
        m.elem_region = vec![0; m.elems.len()];
        m
    }

    /// Surface node id of the column through the nodes `lo` and `hi` (level 0 nodes are surface ids).
    fn surface_id(&self, lo: u32, hi: u32) -> u32 {
        let nw = self.surf_nodes.len().max(1);
        let col = |n: u32| -> u32 { if n >= self.base { self.surf_nodes[((n - self.base) as usize) % nw] } else { n } };
        col(lo).min(col(hi))
    }
}

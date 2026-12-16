//! Unstructured polyhedral finite-volume mesh (2D and 3D) with the face-based addressing of
//! cell-centred schemes: cells, faces with owner / neighbour, boundary patches, and the geometric
//! coefficients of the discretisation (interpolation weights, over-relaxed non-orthogonal
//! decomposition of the face area vectors, least-squares gradient weights, wall distance).
//!
//! Conventions (Jasak 1996, PhD thesis, Imperial College, ch. 3; Moukalled, Mangani & Darwish 2016,
//! *The Finite Volume Method in Computational Fluid Dynamics*, ch. 6 and 8):
//!
//! * Internal faces come first (`0..n_internal`), sorted by owner and then neighbour, with
//!   `owner < neighbour`. Boundary faces follow, grouped by patch.
//! * The face area vector `sf` [m²] points out of the owner cell. In 2D a face is an edge of length
//!   `l` and `|sf| = l · depth`; cell volumes are `area · depth` [m³].
//! * Periodic (cyclic) patch pairs are merged into internal faces whose neighbour cell centre is
//!   shifted by a translation (`nb_shift`). Every scheme uses the stored vectors `d`, `r_own` and
//!   `r_nei`, never the raw difference of cell centres, so periodic faces need no special case.
//! * Over-relaxed decomposition `S = E + T` with `E = (S·S)/(d·S) d` (Jasak 1996, eq. 3.36): the
//!   implicit diffusion coefficient is `|E|/|d| = (S·S)/(d·S)` and the explicit correction uses `T`.
//!   On boundary faces `E = |S|/(d·n̂) d`.
//!
//! All coordinates are metres. 2D meshes lie in the plane z = 0.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_MESH_TOPO_ID: AtomicU64 = AtomicU64::new(1);

fn next_mesh_topo_id() -> u64 {
    NEXT_MESH_TOPO_ID.fetch_add(1, Ordering::Relaxed)
}

pub type V3 = [f64; 3];

#[inline]
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
pub fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

/// Cell shapes accepted by [`MeshBuilder`]. Polygons are 2D cells (any vertex count ≥ 3, either
/// orientation); the 3D shapes use the usual VTK / Gmsh node orderings; `Poly` is a general
/// polyhedron given by its faces.
#[derive(Clone, Debug)]
pub enum CellShape {
    Polygon(Vec<usize>),
    Tet([usize; 4]),
    Pyramid([usize; 5]),
    Prism([usize; 6]),
    Hex([usize; 8]),
    Poly(Vec<Vec<usize>>),
}

impl CellShape {
    fn faces(&self) -> Vec<Vec<usize>> {
        match self {
            CellShape::Polygon(p) => (0..p.len()).map(|i| vec![p[i], p[(i + 1) % p.len()]]).collect(),
            CellShape::Tet(n) => {
                vec![vec![n[0], n[2], n[1]], vec![n[0], n[1], n[3]], vec![n[1], n[2], n[3]], vec![n[0], n[3], n[2]]]
            }
            CellShape::Pyramid(n) => vec![
                vec![n[0], n[3], n[2], n[1]],
                vec![n[0], n[1], n[4]],
                vec![n[1], n[2], n[4]],
                vec![n[2], n[3], n[4]],
                vec![n[3], n[0], n[4]],
            ],
            CellShape::Prism(n) => vec![
                vec![n[0], n[2], n[1]],
                vec![n[3], n[4], n[5]],
                vec![n[0], n[1], n[4], n[3]],
                vec![n[1], n[2], n[5], n[4]],
                vec![n[2], n[0], n[3], n[5]],
            ],
            CellShape::Hex(n) => vec![
                vec![n[0], n[3], n[2], n[1]],
                vec![n[4], n[5], n[6], n[7]],
                vec![n[0], n[1], n[5], n[4]],
                vec![n[1], n[2], n[6], n[5]],
                vec![n[2], n[3], n[7], n[6]],
                vec![n[3], n[0], n[4], n[7]],
            ],
            CellShape::Poly(f) => f.clone(),
        }
    }
    fn nodes(&self) -> Vec<usize> {
        match self {
            CellShape::Polygon(p) => p.clone(),
            CellShape::Tet(n) => n.to_vec(),
            CellShape::Pyramid(n) => n.to_vec(),
            CellShape::Prism(n) => n.to_vec(),
            CellShape::Hex(n) => n.to_vec(),
            CellShape::Poly(f) => {
                let mut v: Vec<usize> = f.iter().flatten().copied().collect();
                v.sort_unstable();
                v.dedup();
                v
            }
        }
    }
}

/// A named group of boundary faces `start..start + size`.
#[derive(Clone, Debug)]
pub struct Patch {
    pub name: String,
    pub start: usize,
    pub size: usize,
}

impl Patch {
    pub fn faces(&self) -> std::ops::Range<usize> {
        self.start..self.start + self.size
    }
}

/// Finite-volume mesh with all geometric coefficients.
#[derive(Clone, Debug)]
pub struct Mesh {
    /// 2 (planar, z = 0, unit `depth`) or 3
    pub dim: usize,
    /// out-of-plane thickness of a 2D mesh [m] (1 for 3D)
    pub depth: f64,
    pub points: Vec<V3>,
    /// vertices of each cell (polygon order in 2D), for output
    pub cell_nodes: Vec<Vec<usize>>,
    pub cell_center: Vec<V3>,
    pub cell_volume: Vec<f64>,
    pub n_internal: usize,
    pub owner: Vec<usize>,
    /// neighbour cell of the internal faces (length `n_internal`)
    pub neighbour: Vec<usize>,
    pub face_nodes: Vec<Vec<usize>>,
    pub face_center: Vec<V3>,
    /// area vector, out of the owner [m²]
    pub sf: Vec<V3>,
    /// |sf| [m²]
    pub mag_sf: Vec<f64>,
    /// translation added to the neighbour centre (periodic faces; zero otherwise), internal faces
    pub nb_shift: Vec<V3>,
    /// owner centre → neighbour centre (internal) or owner centre → face centre (boundary)
    pub d: Vec<V3>,
    /// face centre − owner centre
    pub r_own: Vec<V3>,
    /// face centre − (shifted) neighbour centre, internal faces
    pub r_nei: Vec<V3>,
    /// linear interpolation weight of the owner value: φ_f = w φ_P + (1 − w) φ_N
    pub weight: Vec<f64>,
    /// implicit diffusion coefficient |E|/|d| [m] (over-relaxed)
    pub dcoef: Vec<f64>,
    /// non-orthogonal part T = S − E [m²]
    pub tvec: Vec<V3>,
    pub patches: Vec<Patch>,
    /// least-squares gradient: grad φ_P = Σ lsq_own[f] (φ_N − φ_P) over the faces P owns (boundary
    /// faces with the face value) and grad φ_N = Σ lsq_nei[f] (φ_N − φ_P) over the faces N neighbours
    pub lsq_own: Vec<V3>,
    pub lsq_nei: Vec<V3>,
    /// maximum non-orthogonality angle [deg]
    pub max_nonorth_deg: f64,
    /// some boundary cell centre lies off the normal through its face centre
    pub skewed_boundary: bool,
    /// skewness vector of internal faces: face centre − interpolation point x_P + (1 − w) d
    pub skew: Vec<V3>,
    /// some internal face has a skewness vector larger than 1e-8 |d|
    pub skewed: bool,
    /// monotonic topology identifier for O(1) cache validation across `ops` / `linalg`
    pub(crate) topo_id: u64,
}

/// Collects points and cells, finds the faces, and builds a [`Mesh`].
#[derive(Clone, Debug, Default)]
pub struct MeshBuilder {
    pub dim: usize,
    pub depth: f64,
    pub points: Vec<V3>,
    pub cells: Vec<CellShape>,
}

fn polygon_area_center(pts: &[V3]) -> (V3, V3) {
    // area vector and centroid of a planar or slightly warped polygon (triangle fan about the vertex mean)
    let n = pts.len();
    let mut c0 = [0.0; 3];
    for p in pts {
        c0 = add(c0, *p);
    }
    c0 = scale(c0, 1.0 / n as f64);
    let mut s = [0.0; 3];
    let mut cw = [0.0; 3];
    let mut aw = 0.0;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let st = scale(cross(sub(a, c0), sub(b, c0)), 0.5);
        let ct = scale(add(add(a, b), c0), 1.0 / 3.0);
        s = add(s, st);
        let w = norm(st);
        cw = add(cw, scale(ct, w));
        aw += w;
    }
    let c = if aw > 0.0 { scale(cw, 1.0 / aw) } else { c0 };
    (s, c)
}

/// Shortest distance from `p` to triangle (a, b, c) (Ericson 2005, *Real-Time Collision Detection*, §5.1.5).
fn dist_point_triangle(p: V3, a: V3, b: V3, c: V3) -> f64 {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return norm(ap);
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return norm(bp);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return norm(sub(p, add(a, scale(ab, v))));
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return norm(cp);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return norm(sub(p, add(a, scale(ac, w))));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return norm(sub(p, add(b, scale(sub(c, b), w))));
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    norm(sub(p, add(a, add(scale(ab, v), scale(ac, w)))))
}

fn dist_point_segment(p: V3, a: V3, b: V3) -> f64 {
    let ab = sub(b, a);
    let l2 = dot(ab, ab);
    let t = if l2 > 0.0 { (dot(sub(p, a), ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
    norm(sub(p, add(a, scale(ab, t))))
}

fn inv3(m: [[f64; 3]; 3], dim: usize) -> [[f64; 3]; 3] {
    if dim == 2 {
        let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        if det.abs() < 1e-300 {
            return [[0.0; 3]; 3];
        }
        return [[m[1][1] / det, -m[0][1] / det, 0.0], [-m[1][0] / det, m[0][0] / det, 0.0], [0.0, 0.0, 0.0]];
    }
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if det.abs() < 1e-300 {
        return [[0.0; 3]; 3];
    }
    let id = 1.0 / det;
    [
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
    ]
}

#[inline]
fn mat_vec(m: &[[f64; 3]; 3], v: V3) -> V3 {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

struct RawFace {
    nodes: Vec<usize>,
    owner: usize,
    neighbour: Option<usize>,
}

impl MeshBuilder {
    pub fn new(dim: usize, depth: f64) -> Self {
        MeshBuilder { dim, depth: if dim == 2 { depth } else { 1.0 }, points: Vec::new(), cells: Vec::new() }
    }

    /// Builds the mesh. `classify(face_centre, outward_unit_normal)` names the patch of every
    /// boundary face. `periodic` lists patch pairs (a, b, translation) with `x_b = x_a + translation`;
    /// their faces are merged into internal faces.
    pub fn build(
        &self,
        classify: &dyn Fn(V3, V3) -> String,
        periodic: &[(String, String, V3)],
    ) -> Result<Mesh, String> {
        let dim = self.dim;
        if dim != 2 && dim != 3 {
            return Err("mesh dimension must be 2 or 3".into());
        }
        let nc = self.cells.len();
        if nc == 0 {
            return Err("the mesh has no cells".into());
        }
        // compact the points: keep only those used by cells
        let mut used = vec![usize::MAX; self.points.len()];
        let mut points: Vec<V3> = Vec::new();
        let mut cells: Vec<CellShape> = Vec::with_capacity(nc);
        let mut remap = |i: usize, points: &mut Vec<V3>| -> usize {
            if used[i] == usize::MAX {
                used[i] = points.len();
                points.push(self.points[i]);
            }
            used[i]
        };
        for c in &self.cells {
            let cc = match c {
                CellShape::Polygon(p) => CellShape::Polygon(p.iter().map(|&i| remap(i, &mut points)).collect()),
                CellShape::Tet(n) => CellShape::Tet(n.map(|i| remap(i, &mut points))),
                CellShape::Pyramid(n) => CellShape::Pyramid(n.map(|i| remap(i, &mut points))),
                CellShape::Prism(n) => CellShape::Prism(n.map(|i| remap(i, &mut points))),
                CellShape::Hex(n) => CellShape::Hex(n.map(|i| remap(i, &mut points))),
                CellShape::Poly(f) => {
                    CellShape::Poly(f.iter().map(|ff| ff.iter().map(|&i| remap(i, &mut points)).collect()).collect())
                }
            };
            if dim == 2 && !matches!(cc, CellShape::Polygon(_)) {
                return Err("a 2D mesh accepts polygon cells only".into());
            }
            if dim == 3 && matches!(cc, CellShape::Polygon(_)) {
                return Err("a 3D mesh does not accept polygon cells".into());
            }
            cells.push(cc);
        }
        // faces by sorted node key
        let mut map: HashMap<Vec<usize>, usize> = HashMap::new();
        let mut raw: Vec<RawFace> = Vec::new();
        for (ci, c) in cells.iter().enumerate() {
            for f in c.faces() {
                let mut key = f.clone();
                key.sort_unstable();
                match map.get(&key) {
                    Some(&fi) => {
                        let rf = &mut raw[fi];
                        if rf.neighbour.is_some() {
                            return Err(format!("non-manifold face shared by more than two cells (cell {ci})"));
                        }
                        if rf.owner == ci {
                            return Err(format!("cell {ci} uses one face twice"));
                        }
                        rf.neighbour = Some(ci);
                    }
                    None => {
                        map.insert(key, raw.len());
                        raw.push(RawFace { nodes: f, owner: ci, neighbour: None });
                    }
                }
            }
        }
        let depth = if dim == 2 { self.depth } else { 1.0 };
        // face geometry (orientation fixed below)
        let fgeo = |nodes: &[usize]| -> (V3, V3) {
            if dim == 2 {
                let a = points[nodes[0]];
                let b = points[nodes[1]];
                let c = scale(add(a, b), 0.5);
                let t = sub(b, a);
                (scale([t[1], -t[0], 0.0], depth), c)
            } else {
                let p: Vec<V3> = nodes.iter().map(|&i| points[i]).collect();
                polygon_area_center(&p)
            }
        };
        // cell geometry
        let mut cell_center = vec![[0.0; 3]; nc];
        let mut cell_volume = vec![0.0; nc];
        let cell_nodes: Vec<Vec<usize>> = cells.iter().map(|c| c.nodes()).collect();
        if dim == 2 {
            for (ci, c) in cells.iter().enumerate() {
                let CellShape::Polygon(p) = c else { unreachable!() };
                let n = p.len();
                let (mut a2, mut cx, mut cy) = (0.0, 0.0, 0.0);
                let o = points[p[0]];
                for i in 0..n {
                    let a = sub(points[p[i]], o);
                    let b = sub(points[p[(i + 1) % n]], o);
                    let cr = a[0] * b[1] - a[1] * b[0];
                    a2 += cr;
                    cx += (a[0] + b[0]) * cr;
                    cy += (a[1] + b[1]) * cr;
                }
                if a2.abs() < 1e-300 {
                    return Err(format!("cell {ci} has zero area"));
                }
                cell_center[ci] = [o[0] + cx / (3.0 * a2), o[1] + cy / (3.0 * a2), 0.0];
                cell_volume[ci] = 0.5 * a2.abs() * depth;
            }
        } else {
            // pyramid decomposition about the vertex mean
            for (ci, c) in cells.iter().enumerate() {
                let nn = &cell_nodes[ci];
                let mut c0 = [0.0; 3];
                for &i in nn {
                    c0 = add(c0, points[i]);
                }
                c0 = scale(c0, 1.0 / nn.len() as f64);
                let mut vol = 0.0;
                let mut cw = [0.0; 3];
                for f in c.faces() {
                    let (mut s, fc) = fgeo(&f);
                    if dot(s, sub(fc, c0)) < 0.0 {
                        s = scale(s, -1.0);
                    }
                    let pv = dot(s, sub(fc, c0)) / 3.0;
                    let pc = add(c0, scale(sub(fc, c0), 0.75));
                    vol += pv;
                    cw = add(cw, scale(pc, pv));
                }
                if vol <= 1e-300 {
                    return Err(format!("cell {ci} has zero volume"));
                }
                cell_center[ci] = scale(cw, 1.0 / vol);
                cell_volume[ci] = vol;
            }
        }
        // internal faces and boundary faces (classified)
        struct F {
            nodes: Vec<usize>,
            owner: usize,
            neigh: usize,
            sf: V3,
            c: V3,
            shift: V3,
        }
        let mut internal: Vec<F> = Vec::new();
        let mut bnd: HashMap<String, Vec<F>> = HashMap::new();
        let mut patch_order: Vec<String> = Vec::new();
        for rf in raw {
            let (mut s, c) = fgeo(&rf.nodes);
            if dot(s, sub(c, cell_center[rf.owner])) < 0.0 {
                s = scale(s, -1.0);
            }
            match rf.neighbour {
                Some(nb) => internal.push(F { nodes: rf.nodes, owner: rf.owner, neigh: nb, sf: s, c, shift: [0.0; 3] }),
                None => {
                    let n = scale(s, 1.0 / norm(s).max(1e-300));
                    let name = classify(c, n);
                    if !bnd.contains_key(&name) {
                        patch_order.push(name.clone());
                    }
                    bnd.entry(name).or_default().push(F {
                        nodes: rf.nodes,
                        owner: rf.owner,
                        neigh: usize::MAX,
                        sf: s,
                        c,
                        shift: [0.0; 3],
                    });
                }
            }
        }
        // periodic pairs
        for (pa, pb, tr) in periodic {
            let fa = bnd.remove(pa).ok_or_else(|| format!("periodic patch '{pa}' has no faces"))?;
            let mut fb = bnd.remove(pb).ok_or_else(|| format!("periodic patch '{pb}' has no faces"))?;
            patch_order.retain(|n| n != pa && n != pb);
            if fa.len() != fb.len() {
                return Err(format!(
                    "periodic patches '{pa}' ({}) and '{pb}' ({}) have different face counts",
                    fa.len(),
                    fb.len()
                ));
            }
            let mut scale_len = 0.0f64;
            for f in &fa {
                scale_len = scale_len.max(norm(f.sf).sqrt());
            }
            let tol = 1e-6 * scale_len.max(1e-12) + 1e-9 * norm(*tr);
            let mut taken = vec![false; fb.len()];
            for f in fa {
                let target = add(f.c, *tr);
                let mut best = usize::MAX;
                let mut bd = f64::INFINITY;
                for (j, g) in fb.iter().enumerate() {
                    if taken[j] {
                        continue;
                    }
                    let dd = norm(sub(g.c, target));
                    if dd < bd {
                        bd = dd;
                        best = j;
                    }
                    if dd < tol {
                        break;
                    }
                }
                if best == usize::MAX || bd > 1e-3 * scale_len.max(1e-12) + tol {
                    return Err(format!(
                        "periodic patches '{pa}' / '{pb}': no matching face for the face at {:?}",
                        f.c
                    ));
                }
                taken[best] = true;
                let g = &fb[best];
                // neighbour image next to the owner: x_N − translation
                internal.push(F {
                    nodes: f.nodes,
                    owner: f.owner,
                    neigh: g.owner,
                    sf: f.sf,
                    c: f.c,
                    shift: scale(*tr, -1.0),
                });
            }
            fb.clear();
        }
        // owner < neighbour, sorted
        for f in internal.iter_mut() {
            if f.owner > f.neigh {
                std::mem::swap(&mut f.owner, &mut f.neigh);
                f.sf = scale(f.sf, -1.0);
                f.c = sub(f.c, f.shift);
                f.shift = scale(f.shift, -1.0);
            }
            if f.owner == f.neigh {
                return Err(
                    "a periodic face connects a cell to itself: use at least two cells across the periodic direction"
                        .into(),
                );
            }
        }
        internal.sort_by(|a, b| (a.owner, a.neigh).cmp(&(b.owner, b.neigh)));
        let n_internal = internal.len();
        let mut owner = Vec::new();
        let mut neighbour = Vec::new();
        let mut face_nodes = Vec::new();
        let mut face_center = Vec::new();
        let mut sf = Vec::new();
        let mut nb_shift = Vec::new();
        for f in internal {
            owner.push(f.owner);
            neighbour.push(f.neigh);
            face_nodes.push(f.nodes);
            face_center.push(f.c);
            sf.push(f.sf);
            nb_shift.push(f.shift);
        }
        let mut patches = Vec::new();
        for name in patch_order {
            let fs = bnd.remove(&name).unwrap_or_default();
            let start = owner.len();
            let size = fs.len();
            for f in fs {
                owner.push(f.owner);
                face_nodes.push(f.nodes);
                face_center.push(f.c);
                sf.push(f.sf);
            }
            patches.push(Patch { name, start, size });
        }
        let mut m = Mesh {
            dim,
            depth,
            points,
            cell_nodes,
            cell_center,
            cell_volume,
            n_internal,
            owner,
            neighbour,
            face_nodes,
            face_center,
            mag_sf: Vec::new(),
            sf,
            nb_shift,
            d: Vec::new(),
            r_own: Vec::new(),
            r_nei: Vec::new(),
            weight: Vec::new(),
            dcoef: Vec::new(),
            tvec: Vec::new(),
            patches,
            lsq_own: Vec::new(),
            lsq_nei: Vec::new(),
            max_nonorth_deg: 0.0,
            skewed_boundary: false,
            skew: Vec::new(),
            skewed: false,
            topo_id: next_mesh_topo_id(),
        };
        m.compute_coefficients()?;
        Ok(m)
    }
}

impl Mesh {
    pub fn n_cells(&self) -> usize {
        self.cell_center.len()
    }
    pub fn n_faces(&self) -> usize {
        self.owner.len()
    }
    pub fn n_boundary(&self) -> usize {
        self.owner.len() - self.n_internal
    }
    pub fn patch(&self, name: &str) -> Option<usize> {
        self.patches.iter().position(|p| p.name == name)
    }
    /// unit normal of face `f` (out of the owner)
    pub fn normal(&self, f: usize) -> V3 {
        scale(self.sf[f], 1.0 / self.mag_sf[f].max(1e-300))
    }
    /// total volume [m³]
    pub fn volume(&self) -> f64 {
        self.cell_volume.iter().sum()
    }

    fn compute_coefficients(&mut self) -> Result<(), String> {
        let nf = self.n_faces();
        let ni = self.n_internal;
        let nc = self.n_cells();
        self.mag_sf = self.sf.iter().map(|s| norm(*s)).collect();
        self.d = vec![[0.0; 3]; nf];
        self.r_own = vec![[0.0; 3]; nf];
        self.r_nei = vec![[0.0; 3]; ni];
        self.weight = vec![1.0; nf];
        self.dcoef = vec![0.0; nf];
        self.tvec = vec![[0.0; 3]; nf];
        self.skew = vec![[0.0; 3]; ni];
        let mut max_no = 0.0f64;
        for f in 0..nf {
            let p = self.owner[f];
            let xp = self.cell_center[p];
            let xf = self.face_center[f];
            let s = self.sf[f];
            self.r_own[f] = sub(xf, xp);
            if f < ni {
                let xn = add(self.cell_center[self.neighbour[f]], self.nb_shift[f]);
                let d = sub(xn, xp);
                self.d[f] = d;
                self.r_nei[f] = sub(xf, xn);
                let ds = dot(d, s);
                if ds <= 0.0 {
                    return Err(format!(
                        "face {f}: the owner–neighbour vector does not cross the face (inverted or badly skewed cells)"
                    ));
                }
                self.weight[f] = (dot(s, sub(xn, xf)) / ds).clamp(0.0, 1.0);
                let k = sub(xf, add(xp, scale(d, 1.0 - self.weight[f])));
                if norm(k) > 1e-8 * norm(d) {
                    self.skewed = true;
                }
                self.skew[f] = k;
                let c = dot(s, s) / ds;
                self.dcoef[f] = c;
                self.tvec[f] = sub(s, scale(d, c));
                let cosang = ds / (norm(d) * self.mag_sf[f]).max(1e-300);
                max_no = max_no.max(cosang.clamp(-1.0, 1.0).acos().to_degrees());
            } else {
                let d = self.r_own[f];
                self.d[f] = d;
                let n = scale(s, 1.0 / self.mag_sf[f].max(1e-300));
                let dn = dot(d, n);
                if dn <= 0.0 {
                    return Err(format!("boundary face {f}: the cell centre lies outside the face plane"));
                }
                let c = self.mag_sf[f] / dn;
                self.dcoef[f] = c;
                self.tvec[f] = sub(s, scale(d, c));
                if norm(sub(d, scale(n, dn))) > 1e-8 * norm(d) {
                    self.skewed_boundary = true;
                }
            }
        }
        self.max_nonorth_deg = max_no;
        // least-squares gradient weights (inverse-distance-squared weighting; Moukalled et al. 2016, §9.3)
        let mut mm = vec![[[0.0f64; 3]; 3]; nc];
        let acc = |m: &mut [[f64; 3]; 3], d: V3| {
            let w = 1.0 / dot(d, d).max(1e-300);
            for i in 0..3 {
                for j in 0..3 {
                    m[i][j] += w * d[i] * d[j];
                }
            }
        };
        for f in 0..nf {
            let d = self.d[f];
            acc(&mut mm[self.owner[f]], d);
            if f < ni {
                acc(&mut mm[self.neighbour[f]], d);
            }
        }
        let inv: Vec<[[f64; 3]; 3]> = mm.iter().map(|m| inv3(*m, self.dim)).collect();
        self.lsq_own = vec![[0.0; 3]; nf];
        self.lsq_nei = vec![[0.0; 3]; ni];
        for f in 0..nf {
            let d = self.d[f];
            let w = 1.0 / dot(d, d).max(1e-300);
            self.lsq_own[f] = scale(mat_vec(&inv[self.owner[f]], d), w);
            if f < ni {
                self.lsq_nei[f] = scale(mat_vec(&inv[self.neighbour[f]], d), w);
            }
        }
        Ok(())
    }

    /// Shortest distance of every cell centre to the faces of the given patches [m]
    /// (exact point–segment / point–triangle distances, brute force over the wall faces).
    pub fn wall_distance(&self, wall_patches: &[usize]) -> Vec<f64> {
        let nc = self.n_cells();
        let faces: Vec<usize> =
            wall_patches.iter().filter_map(|&p| self.patches.get(p)).flat_map(|p| p.faces()).collect();
        if faces.is_empty() {
            return vec![f64::INFINITY; nc];
        }
        let mut out = vec![f64::INFINITY; nc];
        for (c, o) in out.iter_mut().enumerate() {
            let x = self.cell_center[c];
            let mut best = f64::INFINITY;
            for &f in &faces {
                // cheap lower bound: distance to the face centre minus the face radius
                let fn_ = &self.face_nodes[f];
                let d = if self.dim == 2 {
                    dist_point_segment(x, self.points[fn_[0]], self.points[fn_[1]])
                } else {
                    let c0 = self.face_center[f];
                    let mut m = f64::INFINITY;
                    for i in 0..fn_.len() {
                        m = m.min(dist_point_triangle(
                            x,
                            c0,
                            self.points[fn_[i]],
                            self.points[fn_[(i + 1) % fn_.len()]],
                        ));
                    }
                    m
                };
                if d < best {
                    best = d;
                }
            }
            *o = best;
        }
        out
    }

    /// Normal distance of the owner centre of boundary face `f` from the face plane [m].
    pub fn wall_normal_distance(&self, f: usize) -> f64 {
        dot(self.r_own[f], self.normal(f)).abs()
    }

    /// Index of the cell whose centre is nearest to `x` (brute force).
    pub fn nearest_cell(&self, x: V3) -> usize {
        let mut best = 0;
        let mut bd = f64::INFINITY;
        for (i, c) in self.cell_center.iter().enumerate() {
            let d = dot(sub(*c, x), sub(*c, x));
            if d < bd {
                bd = d;
                best = i;
            }
        }
        best
    }
}

// ------------------------------------------------------------------------------------------------
// Generators
// ------------------------------------------------------------------------------------------------

/// `n` cells over `[0, len]` with a geometric progression; `ratio` = last / first cell size.
pub fn graded(n: usize, len: f64, ratio: f64) -> Vec<f64> {
    let n = n.max(1);
    let mut x = vec![0.0; n + 1];
    if (ratio - 1.0).abs() < 1e-12 || n == 1 {
        for (i, v) in x.iter_mut().enumerate() {
            *v = len * i as f64 / n as f64;
        }
        return x;
    }
    let q = ratio.powf(1.0 / (n as f64 - 1.0));
    let h0 = len * (1.0 - q) / (1.0 - q.powi(n as i32));
    let mut h = h0;
    for i in 1..=n {
        x[i] = x[i - 1] + h;
        h *= q;
    }
    x[n] = len;
    x
}

/// `n` cells over `[0, len]` clustered symmetrically at both ends; `ratio` = centre / end cell size.
pub fn graded_two_sided(n: usize, len: f64, ratio: f64) -> Vec<f64> {
    let n = n.max(2);
    let n1 = n / 2;
    let n2 = n - n1;
    let l1 = len * n1 as f64 / n as f64;
    let a = graded(n1, l1, ratio);
    let b = graded(n2, len - l1, 1.0 / ratio);
    let mut x = a.clone();
    for v in b.iter().skip(1) {
        x.push(l1 + v);
    }
    x
}

/// Coordinates from `x0` with the first cell of size `h1` and growth `q` until `len` is covered with `n` cells:
/// returns the growth ratio q that makes the n cells sum to len (bisection).
pub fn growth_for_first_cell(n: usize, len: f64, h1: f64) -> f64 {
    let f = |q: f64| {
        if (q - 1.0).abs() < 1e-12 { h1 * n as f64 - len } else { h1 * (q.powi(n as i32) - 1.0) / (q - 1.0) - len }
    };
    let (mut lo, mut hi) = (1e-3, 10.0);
    for _ in 0..200 {
        let m = 0.5 * (lo + hi);
        if f(m) > 0.0 {
            hi = m;
        } else {
            lo = m;
        }
    }
    0.5 * (lo + hi)
}

/// 2D structured block of quadrilaterals on the tensor grid `xs × ys`; `keep(i, j)` masks cells.
pub fn structured_2d(xs: &[f64], ys: &[f64], depth: f64, keep: &dyn Fn(usize, usize) -> bool) -> MeshBuilder {
    let nx = xs.len() - 1;
    let ny = ys.len() - 1;
    let mut b = MeshBuilder::new(2, depth);
    for &y in ys {
        for &x in xs {
            b.points.push([x, y, 0.0]);
        }
    }
    let id = |i: usize, j: usize| j * (nx + 1) + i;
    for j in 0..ny {
        for i in 0..nx {
            if keep(i, j) {
                b.cells.push(CellShape::Polygon(vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]));
            }
        }
    }
    b
}

/// 2D mesh of triangles (e.g. `Geom2D::triangulate`).
pub fn triangles_2d(pts: &[[f64; 2]], tris: &[[usize; 3]], depth: f64) -> MeshBuilder {
    let mut b = MeshBuilder::new(2, depth);
    b.points = pts.iter().map(|p| [p[0], p[1], 0.0]).collect();
    b.cells = tris.iter().map(|t| CellShape::Polygon(t.to_vec())).collect();
    b
}

/// 3D structured block of hexahedra on `xs × ys × zs`; with `tets` every hexahedron is split into six
/// tetrahedra about its main diagonal (conforming between neighbours).
pub fn structured_3d(xs: &[f64], ys: &[f64], zs: &[f64], tets: bool) -> MeshBuilder {
    let (nx, ny, nz) = (xs.len() - 1, ys.len() - 1, zs.len() - 1);
    let mut b = MeshBuilder::new(3, 1.0);
    for &z in zs {
        for &y in ys {
            for &x in xs {
                b.points.push([x, y, z]);
            }
        }
    }
    let id = |i: usize, j: usize, k: usize| (k * (ny + 1) + j) * (nx + 1) + i;
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let h = [
                    id(i, j, k),
                    id(i + 1, j, k),
                    id(i + 1, j + 1, k),
                    id(i, j + 1, k),
                    id(i, j, k + 1),
                    id(i + 1, j, k + 1),
                    id(i + 1, j + 1, k + 1),
                    id(i, j + 1, k + 1),
                ];
                if tets {
                    // Kuhn subdivision along the diagonal h0 → h6
                    let paths = [[1, 2], [1, 5], [3, 2], [3, 7], [4, 5], [4, 7]];
                    for pth in paths {
                        b.cells.push(CellShape::Tet([h[0], h[pth[0]], h[pth[1]], h[6]]));
                    }
                } else {
                    b.cells.push(CellShape::Hex(h));
                }
            }
        }
    }
    b
}

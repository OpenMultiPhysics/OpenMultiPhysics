//! Mesh quality metrics and histograms for triangles, quadrilaterals, tetrahedra, hexahedra and
//! prisms (the corner nodes of quadratic elements are used).
//!
//! Metrics per element (ideal value in brackets; the equilateral / regular / cubic element is ideal):
//!
//! * `aspect_ratio` [1]: triangle `l_max (l0 + l1 + l2) / (4 √3 A)`; tetrahedron
//!   `l_max Σ A_face / (6 √6 V)`; quadrilateral longest / shortest of the two bi-medians
//!   (Verdict); hexahedron longest / shortest of the mean edge lengths of the three edge
//!   families; prism ratio of the mean triangle-edge length to the mean lateral edge length (the
//!   larger over the smaller).
//! * `skewness` (equiangle) [0]: `max((θmax − θe) / (180° − θe), (θe − θmin) / θe)` over all face
//!   angles, `θe` = 60° for triangular faces and 90° for quadrilateral faces (0 = ideal, 1 =
//!   degenerate).
//! * `skewness_equivolume` [0] (triangles and tetrahedra): `(V_opt − V) / V_opt`, `V_opt` the
//!   volume of the regular element with the same circumradius (`3√3/4 R²` for triangles,
//!   `8√3/27 R³` for tetrahedra).
//! * `orthogonal_quality` [1]: for every face of a cell, the cosine of the angle between the outward
//!   face area vector `A_i` and the segment joining the cell centroid with the face centroid `f_i`; mesh
//!   reports add, for faces shared by two cells, the cosine against the segment joining the two cell
//!   centroids `c_i`. The metric is the least of these cosines (1 = ideal, 0 = worst), the usual
//!   face-orthogonality measure of cell-centred finite-volume discretisations: the non-orthogonal part of the
//!   face flux grows as the cosine falls.
//! * `jacobian_ratio` [1]: least over largest Jacobian determinant at the corner nodes
//!   (≤ 0: inverted corner).
//! * `scaled_jacobian` [1]: least corner determinant of the unit edge vectors (≤ 0: inverted).
//! * `warping_deg` [0] (quadrilateral faces): the larger angle between the normals of the two
//!   triangles of a split along either diagonal.
//! * `min_angle_deg`, `max_angle_deg`: extreme face angles; `min_dihedral_deg`,
//!   `max_dihedral_deg`: extreme dihedral angles at the edges of 3D cells.
//!
//! Shells (triangles / quadrilaterals in space) use a common reference normal (the sum of the
//! element normals) so that elements folded back against their neighbours count as inverted.

use super::geom::{V3, add, cross, dist, dot, norm, scale, sub};
use super::{ElemShape, Mesh, tet_volume};
use serde_json::{Value as Json, json};
use std::collections::HashMap;

/// Corner-node cell kinds with a quality definition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CellKind {
    Tri,
    Quad,
    Tet,
    Hex,
    /// triangular prism (wedge): bottom triangle 0 1 2 (counter-clockwise seen from the top), top
    /// triangle 3 4 5 above it
    Prism,
}

const TRI_EDGES: [(usize, usize); 3] = [(0, 1), (1, 2), (2, 0)];
const QUAD_EDGES: [(usize, usize); 4] = [(0, 1), (1, 2), (2, 3), (3, 0)];
const TET_EDGES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
const HEX_EDGES: [(usize, usize); 12] =
    [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)];
const PRISM_EDGES: [(usize, usize); 9] = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)];

const TRI_FACE: [&[usize]; 1] = [&[0, 1, 2]];
const QUAD_FACE: [&[usize]; 1] = [&[0, 1, 2, 3]];
const TET_FACES: [&[usize]; 4] = [&[1, 2, 3], &[0, 3, 2], &[0, 1, 3], &[0, 2, 1]];
const HEX_FACES: [&[usize]; 6] =
    [&[0, 3, 2, 1], &[4, 5, 6, 7], &[0, 1, 5, 4], &[1, 2, 6, 5], &[2, 3, 7, 6], &[3, 0, 4, 7]];
const PRISM_FACES: [&[usize]; 5] = [&[0, 2, 1], &[3, 4, 5], &[0, 1, 4, 3], &[1, 2, 5, 4], &[2, 0, 3, 5]];

/// Corner and its three neighbours (right-handed) of a hexahedron.
const HEX_CORNERS: [[usize; 4]; 8] =
    [[0, 1, 3, 4], [1, 2, 0, 5], [2, 3, 1, 6], [3, 0, 2, 7], [4, 7, 5, 0], [5, 4, 6, 1], [6, 5, 7, 2], [7, 6, 4, 3]];

impl CellKind {
    /// Cell kind of a mesh element shape (`None` for line elements).
    pub fn of(shape: ElemShape) -> Option<CellKind> {
        match shape.linear() {
            ElemShape::Tri3 => Some(CellKind::Tri),
            ElemShape::Quad4 => Some(CellKind::Quad),
            ElemShape::Tet4 => Some(CellKind::Tet),
            ElemShape::Hex8 => Some(CellKind::Hex),
            _ => None,
        }
    }
    pub fn n_corners(self) -> usize {
        match self {
            CellKind::Tri => 3,
            CellKind::Quad | CellKind::Tet => 4,
            CellKind::Prism => 6,
            CellKind::Hex => 8,
        }
    }
    pub fn dim(self) -> usize {
        match self {
            CellKind::Tri | CellKind::Quad => 2,
            _ => 3,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            CellKind::Tri => "triangle",
            CellKind::Quad => "quadrilateral",
            CellKind::Tet => "tetrahedron",
            CellKind::Hex => "hexahedron",
            CellKind::Prism => "prism",
        }
    }
    pub(crate) fn edges(self) -> &'static [(usize, usize)] {
        match self {
            CellKind::Tri => &TRI_EDGES,
            CellKind::Quad => &QUAD_EDGES,
            CellKind::Tet => &TET_EDGES,
            CellKind::Hex => &HEX_EDGES,
            CellKind::Prism => &PRISM_EDGES,
        }
    }
    /// Faces (corner indices, outward for a positive element); 2D cells have their polygon as the only "face".
    pub(crate) fn faces(self) -> &'static [&'static [usize]] {
        match self {
            CellKind::Tri => &TRI_FACE,
            CellKind::Quad => &QUAD_FACE,
            CellKind::Tet => &TET_FACES,
            CellKind::Hex => &HEX_FACES,
            CellKind::Prism => &PRISM_FACES,
        }
    }
}

/// Quality metrics of one element (`NaN` where a metric is not defined for the cell kind).
#[derive(Clone, Copy, Debug)]
pub struct ElemQuality {
    pub aspect_ratio: f64,
    pub skew_equiangle: f64,
    pub skew_equivolume: f64,
    pub orthogonal_quality: f64,
    pub jacobian_ratio: f64,
    pub scaled_jacobian: f64,
    pub warping_deg: f64,
    pub min_angle_deg: f64,
    pub max_angle_deg: f64,
    pub min_dihedral_deg: f64,
    pub max_dihedral_deg: f64,
    /// signed area (2D cells, against the reference normal) or volume [m² or m³]
    pub measure: f64,
}

fn cosang(a: V3, b: V3) -> f64 {
    let l = norm(a) * norm(b);
    if l <= 1e-300 { 0.0 } else { (dot(a, b) / l).clamp(-1.0, 1.0) }
}

fn angle_deg(a: V3, b: V3) -> f64 {
    cosang(a, b).acos().to_degrees()
}

fn centroid(p: &[V3]) -> V3 {
    let mut c = [0.0; 3];
    for x in p {
        c = add(c, *x);
    }
    scale(c, 1.0 / p.len() as f64)
}

/// Vector area of the (possibly warped) polygon `idx` of `p`: the sum of the cross products of
/// consecutive vertices over two (Newell).
fn vec_area(p: &[V3], idx: &[usize]) -> V3 {
    let mut a = [0.0; 3];
    let m = idx.len();
    for i in 0..m {
        a = add(a, cross(p[idx[i]], p[idx[(i + 1) % m]]));
    }
    scale(a, 0.5)
}

fn unit_or(a: V3, fallback: V3) -> V3 {
    let l = norm(a);
    if l <= 1e-300 { fallback } else { scale(a, 1.0 / l) }
}

/// Unit normal of a 2D cell (counter-clockwise order).
fn cell_normal(kind: CellKind, p: &[V3]) -> V3 {
    let a = if kind == CellKind::Tri {
        cross(sub(p[1], p[0]), sub(p[2], p[0]))
    } else {
        cross(sub(p[2], p[0]), sub(p[3], p[1]))
    };
    unit_or(a, [0.0, 0.0, 1.0])
}

fn quad_warp_deg(a: V3, b: V3, c: V3, d: V3) -> f64 {
    let n1 = cross(sub(b, a), sub(c, a));
    let n2 = cross(sub(c, a), sub(d, a));
    let m1 = cross(sub(c, b), sub(d, b));
    let m2 = cross(sub(d, b), sub(a, b));
    let w1 = if norm(n1) > 1e-300 && norm(n2) > 1e-300 { angle_deg(n1, n2) } else { 0.0 };
    let w2 = if norm(m1) > 1e-300 && norm(m2) > 1e-300 { angle_deg(m1, m2) } else { 0.0 };
    w1.max(w2)
}

/// Circumradius of the triangle (a, b, c); infinite for a degenerate one.
fn tri_circumradius(a: V3, b: V3, c: V3) -> f64 {
    let ar = 0.5 * norm(cross(sub(b, a), sub(c, a)));
    if ar <= 1e-300 { f64::INFINITY } else { dist(a, b) * dist(b, c) * dist(c, a) / (4.0 * ar) }
}

/// Circumradius of the tetrahedron; infinite for a degenerate one.
fn tet_circumradius(p: &[V3]) -> f64 {
    let ba = sub(p[1], p[0]);
    let ca = sub(p[2], p[0]);
    let da = sub(p[3], p[0]);
    let det = dot(ba, cross(ca, da));
    if det.abs() <= 1e-300 {
        return f64::INFINITY;
    }
    let num = add(
        add(scale(cross(ca, da), dot(ba, ba)), scale(cross(da, ba), dot(ca, ca))),
        scale(cross(ba, ca), dot(da, da)),
    );
    norm(num) / (2.0 * det.abs())
}

type DihedralTable = Vec<(usize, usize, usize, usize)>;

/// Per edge of a 3D cell: the edge nodes (lo < hi) and, in each of the two faces sharing the edge,
/// the neighbour of `lo` along the face (found once per cell kind).
fn dihedral_table(kind: CellKind) -> &'static DihedralTable {
    static TABLES: [std::sync::OnceLock<DihedralTable>; 5] = [const { std::sync::OnceLock::new() }; 5];
    let slot = match kind {
        CellKind::Tri => 0,
        CellKind::Quad => 1,
        CellKind::Tet => 2,
        CellKind::Hex => 3,
        CellKind::Prism => 4,
    };
    TABLES[slot].get_or_init(|| {
        let mut by_edge: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
        if kind.dim() == 3 {
            for f in kind.faces() {
                let m = f.len();
                for i in 0..m {
                    let (a, b) = (f[i], f[(i + 1) % m]);
                    // neighbour of the lower edge node in this face, other than the edge's other node
                    let nb = if a < b { f[(i + m - 1) % m] } else { f[(i + 2) % m] };
                    by_edge.entry((a.min(b), a.max(b))).or_default().push(nb);
                }
            }
        }
        let mut keys: Vec<(usize, usize)> = by_edge.keys().copied().collect();
        keys.sort();
        keys.into_iter().filter(|k| by_edge[k].len() == 2).map(|k| (k.0, k.1, by_edge[&k][0], by_edge[&k][1])).collect()
    })
}

/// Smallest and largest interior dihedral angle [deg] of a 3D cell (angle between the two faces
/// sharing an edge, measured in the plane normal to the edge).
fn dihedral_range(kind: CellKind, p: &[V3]) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = 0.0f64;
    for (a, b, c1, c2) in dihedral_table(kind) {
        let e = sub(p[*b], p[*a]);
        let el = norm(e);
        let ang = if el <= 1e-300 {
            0.0
        } else {
            let eu = scale(e, 1.0 / el);
            let perp = |c: usize| {
                let v = sub(p[c], p[*a]);
                sub(v, scale(eu, dot(v, eu)))
            };
            angle_deg(perp(*c1), perp(*c2))
        };
        lo = lo.min(ang);
        hi = hi.max(ang);
    }
    (lo, hi)
}

/// Corner Jacobian determinants of a cell (positive for a valid orientation) and the matching
/// determinants of the unit edge vectors.
fn corner_jacobians(kind: CellKind, p: &[V3], n_ref: V3) -> (Vec<f64>, Vec<f64>) {
    let mut raw = vec![];
    let mut scaled = vec![];
    match kind {
        CellKind::Tri | CellKind::Quad => {
            let n = kind.n_corners();
            for k in 0..n {
                let e1 = sub(p[(k + 1) % n], p[k]);
                let e2 = sub(p[(k + n - 1) % n], p[k]);
                let j = dot(n_ref, cross(e1, e2));
                raw.push(j);
                let l = norm(e1) * norm(e2);
                scaled.push(if l <= 1e-300 { -1.0 } else { j / l });
            }
        }
        CellKind::Tet => {
            // corner k with the face opposite to it (outward order) gives a positive determinant
            for (k, f) in TET_FACES.iter().enumerate() {
                let (a, b, c) = (sub(p[f[0]], p[k]), sub(p[f[1]], p[k]), sub(p[f[2]], p[k]));
                let j = dot(a, cross(b, c));
                raw.push(j);
                let l = norm(a) * norm(b) * norm(c);
                scaled.push(if l <= 1e-300 { -1.0 } else { j / l });
            }
        }
        CellKind::Hex => {
            for c in HEX_CORNERS.iter() {
                let (e1, e2, e3) = (sub(p[c[1]], p[c[0]]), sub(p[c[2]], p[c[0]]), sub(p[c[3]], p[c[0]]));
                let j = dot(e1, cross(e2, e3));
                raw.push(j);
                let l = norm(e1) * norm(e2) * norm(e3);
                scaled.push(if l <= 1e-300 { -1.0 } else { j / l });
            }
        }
        CellKind::Prism => {
            for k in 0..6 {
                let (b, top) = if k < 3 { (k, false) } else { (k - 3, true) };
                let off = if top { 3 } else { 0 };
                let e_next = sub(p[off + (b + 1) % 3], p[k]);
                let e_prev = sub(p[off + (b + 2) % 3], p[k]);
                let e_lat = if top { sub(p[k], p[b]) } else { sub(p[k + 3], p[k]) };
                let j = dot(cross(e_next, e_prev), e_lat);
                raw.push(j);
                let l = norm(e_next) * norm(e_prev) * norm(e_lat);
                scaled.push(if l <= 1e-300 { -1.0 } else { j / l });
            }
        }
    }
    (raw, scaled)
}

/// Orthogonal quality of one cell. `nb[i]` is the centroid of the neighbour across face (3D) or
/// edge (2D) `i` where there is one.
fn orthogonal(kind: CellKind, p: &[V3], n_ref: V3, nb: &[Option<V3>]) -> f64 {
    let c = centroid(&p[..kind.n_corners()]);
    let mut q = 1.0f64;
    if kind.dim() == 3 {
        for (j, f) in kind.faces().iter().enumerate() {
            let a = vec_area(p, f);
            let fc = sub(centroid(&f.iter().map(|k| p[*k]).collect::<Vec<V3>>()), c);
            q = q.min(cosang(a, fc));
            if let Some(Some(nc)) = nb.get(j) {
                q = q.min(cosang(a, sub(*nc, c)));
            }
        }
    } else {
        for (j, (a, b)) in kind.edges().iter().enumerate() {
            let t = sub(p[*b], p[*a]);
            let out = cross(t, n_ref);
            let fc = sub(scale(add(p[*a], p[*b]), 0.5), c);
            q = q.min(cosang(out, fc));
            if let Some(Some(nc)) = nb.get(j) {
                q = q.min(cosang(out, sub(*nc, c)));
            }
        }
    }
    q
}

fn elem_quality_nb(kind: CellKind, p: &[V3], ref_n: Option<V3>, nb: &[Option<V3>]) -> ElemQuality {
    let nan = f64::NAN;
    let n = kind.n_corners();
    let p = &p[..n];
    let n_ref = match (kind.dim(), ref_n) {
        (2, Some(r)) => r,
        (2, None) => cell_normal(kind, p),
        _ => [0.0, 0.0, 1.0],
    };
    let lens: Vec<f64> = kind.edges().iter().map(|(a, b)| dist(p[*a], p[*b])).collect();
    let lmax = lens.iter().cloned().fold(0.0, f64::max);

    // face angles and skewness (equiangle)
    let mut min_a = f64::INFINITY;
    let mut max_a = 0.0f64;
    let mut skew = 0.0f64;
    for f in kind.faces() {
        let m = f.len();
        let ideal = if m == 3 { 60.0 } else { 90.0 };
        for i in 0..m {
            let v = p[f[i]];
            let a = angle_deg(sub(p[f[(i + m - 1) % m]], v), sub(p[f[(i + 1) % m]], v));
            min_a = min_a.min(a);
            max_a = max_a.max(a);
            skew = skew.max(((a - ideal) / (180.0 - ideal)).max((ideal - a) / ideal));
        }
    }

    // measure, aspect ratio, equivolume skew, warping
    let (measure, aspect, skew_vol, warp) = match kind {
        CellKind::Tri => {
            let a = 0.5 * dot(n_ref, cross(sub(p[1], p[0]), sub(p[2], p[0])));
            let ar = if a.abs() <= 1e-300 {
                f64::INFINITY
            } else {
                lmax * lens.iter().sum::<f64>() / (4.0 * 3f64.sqrt() * a.abs())
            };
            let r = tri_circumradius(p[0], p[1], p[2]);
            let sv = if r.is_finite() {
                let aopt = 3.0 * 3f64.sqrt() / 4.0 * r * r;
                (aopt - a.abs()) / aopt
            } else {
                1.0
            };
            (a, ar, sv, 0.0)
        }
        CellKind::Quad => {
            let x1 = add(sub(p[1], p[0]), sub(p[2], p[3]));
            let x2 = add(sub(p[3], p[0]), sub(p[2], p[1]));
            let (l1, l2) = (norm(x1), norm(x2));
            let ar = if l1.min(l2) <= 1e-300 { f64::INFINITY } else { l1.max(l2) / l1.min(l2) };
            let a = 0.5 * dot(n_ref, cross(sub(p[2], p[0]), sub(p[3], p[1])));
            (a, ar, nan, quad_warp_deg(p[0], p[1], p[2], p[3]))
        }
        CellKind::Tet => {
            let v = tet_volume(p[0], p[1], p[2], p[3]);
            let asum: f64 = TET_FACES.iter().map(|f| norm(vec_area(p, f))).sum();
            let ar = if v.abs() <= 1e-300 { f64::INFINITY } else { lmax * asum / (6.0 * 6f64.sqrt() * v.abs()) };
            let r = tet_circumradius(p);
            let sv = if r.is_finite() {
                let vopt = 8.0 * 3f64.sqrt() / 27.0 * r * r * r;
                (vopt - v.abs()) / vopt
            } else {
                1.0
            };
            (v, ar, sv, 0.0)
        }
        CellKind::Hex | CellKind::Prism => {
            let mut v = 0.0;
            let mut w = 0.0f64;
            for f in kind.faces() {
                let a = vec_area(p, f);
                let fc = centroid(&f.iter().map(|k| p[*k]).collect::<Vec<V3>>());
                v += dot(a, fc) / 3.0;
                if f.len() == 4 {
                    w = w.max(quad_warp_deg(p[f[0]], p[f[1]], p[f[2]], p[f[3]]));
                }
            }
            let ar = if kind == CellKind::Hex {
                let fam = |ids: [(usize, usize); 4]| ids.iter().map(|(a, b)| dist(p[*a], p[*b])).sum::<f64>() / 4.0;
                let da = fam([(0, 1), (3, 2), (4, 5), (7, 6)]);
                let db = fam([(0, 3), (1, 2), (4, 7), (5, 6)]);
                let dc = fam([(0, 4), (1, 5), (2, 6), (3, 7)]);
                let (hi, lo) = (da.max(db).max(dc), da.min(db).min(dc));
                if lo <= 1e-300 { f64::INFINITY } else { hi / lo }
            } else {
                let lt = lens[..6].iter().sum::<f64>() / 6.0;
                let lh = lens[6..].iter().sum::<f64>() / 3.0;
                let (hi, lo) = (lt.max(lh), lt.min(lh));
                if lo <= 1e-300 { f64::INFINITY } else { hi / lo }
            };
            (v, ar, nan, w)
        }
    };

    let (raw, scaled) = corner_jacobians(kind, p, n_ref);
    let (jmin, jmax) =
        (raw.iter().cloned().fold(f64::INFINITY, f64::min), raw.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
    let jac_ratio = if kind == CellKind::Tet {
        if raw[0] > 0.0 { 1.0 } else { -1.0 }
    } else if jmax <= 0.0 {
        -1.0
    } else {
        jmin / jmax
    };
    let sj = scaled.iter().cloned().fold(f64::INFINITY, f64::min);

    let (dmin, dmax) = if kind.dim() == 3 { dihedral_range(kind, p) } else { (nan, nan) };

    ElemQuality {
        aspect_ratio: aspect,
        skew_equiangle: skew,
        skew_equivolume: skew_vol,
        orthogonal_quality: orthogonal(kind, p, n_ref, nb),
        jacobian_ratio: jac_ratio,
        scaled_jacobian: sj,
        warping_deg: warp,
        min_angle_deg: min_a,
        max_angle_deg: max_a,
        min_dihedral_deg: dmin,
        max_dihedral_deg: dmax,
        measure,
    }
}

/// Quality of one element given by its corner coordinates. 2D cells are measured against `ref_n`
/// (their own normal when `None`, so they cannot be inverted).
pub fn elem_quality(kind: CellKind, p: &[V3], ref_n: Option<V3>) -> ElemQuality {
    elem_quality_nb(kind, p, ref_n, &[])
}

// ------------------------------------------------------------------ statistics, histograms, report

/// Number of histogram bins.
pub const BINS: usize = 10;

struct MetricDef {
    key: &'static str,
    label: &'static str,
    lo: f64,
    hi: f64,
    get: fn(&ElemQuality) -> f64,
}

const METRICS: [MetricDef; 11] = [
    MetricDef { key: "aspect_ratio", label: "aspect ratio", lo: 1.0, hi: 11.0, get: |q| q.aspect_ratio },
    MetricDef { key: "skewness", label: "skewness (equiangle)", lo: 0.0, hi: 1.0, get: |q| q.skew_equiangle },
    MetricDef {
        key: "skewness_equivolume",
        label: "skewness (equivolume)",
        lo: 0.0,
        hi: 1.0,
        get: |q| q.skew_equivolume,
    },
    MetricDef {
        key: "orthogonal_quality",
        label: "orthogonal quality",
        lo: 0.0,
        hi: 1.0,
        get: |q| q.orthogonal_quality,
    },
    MetricDef { key: "jacobian_ratio", label: "jacobian ratio", lo: 0.0, hi: 1.0, get: |q| q.jacobian_ratio },
    MetricDef { key: "scaled_jacobian", label: "scaled jacobian", lo: 0.0, hi: 1.0, get: |q| q.scaled_jacobian },
    MetricDef { key: "warping_deg", label: "warping [deg]", lo: 0.0, hi: 45.0, get: |q| q.warping_deg },
    MetricDef { key: "min_angle_deg", label: "min angle [deg]", lo: 0.0, hi: 90.0, get: |q| q.min_angle_deg },
    MetricDef { key: "max_angle_deg", label: "max angle [deg]", lo: 60.0, hi: 180.0, get: |q| q.max_angle_deg },
    MetricDef { key: "min_dihedral_deg", label: "min dihedral [deg]", lo: 0.0, hi: 90.0, get: |q| q.min_dihedral_deg },
    MetricDef {
        key: "max_dihedral_deg",
        label: "max dihedral [deg]",
        lo: 60.0,
        hi: 180.0,
        get: |q| q.max_dihedral_deg,
    },
];

/// Minimum, maximum, mean and histogram of one metric over the elements of a mesh.
#[derive(Clone, Debug)]
pub struct MetricStat {
    pub key: &'static str,
    pub label: &'static str,
    /// histogram range (values outside fall into the first / last bin)
    pub lo: f64,
    pub hi: f64,
    /// number of elements for which the metric is defined
    pub n: usize,
    pub min: f64,
    pub max: f64,
    /// mean over the finite values
    pub mean: f64,
    pub counts: [usize; BINS],
    nfin: usize,
}

impl MetricStat {
    fn new(d: &MetricDef) -> MetricStat {
        MetricStat {
            key: d.key,
            label: d.label,
            lo: d.lo,
            hi: d.hi,
            n: 0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            mean: 0.0,
            counts: [0; BINS],
            nfin: 0,
        }
    }
    /// Adds a value (NaN is skipped).
    fn push(&mut self, v: f64) {
        if v.is_nan() {
            return;
        }
        self.n += 1;
        self.min = self.min.min(v);
        self.max = self.max.max(v);
        if v.is_finite() {
            self.mean += v;
            self.nfin += 1;
        }
        let t = ((v - self.lo) / (self.hi - self.lo) * BINS as f64).floor();
        let k = if t.is_nan() || t < 0.0 { 0 } else { (t as usize).min(BINS - 1) };
        self.counts[if v.is_infinite() && v > 0.0 { BINS - 1 } else { k }] += 1;
    }
    fn finish(&mut self) {
        self.mean = if self.nfin > 0 { self.mean / self.nfin as f64 } else { f64::NAN };
    }
    fn spark(&self) -> String {
        const BARS: [char; 9] = [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
        let top = self.counts.iter().cloned().max().unwrap_or(0).max(1);
        self.counts.iter().map(|c| BARS[((*c as f64 / top as f64) * 8.0).ceil() as usize]).collect()
    }
}

/// Quality report of a mesh: statistics and histograms of every metric defined for its cell kind.
#[derive(Clone, Debug)]
pub struct QualityReport {
    pub kind: Option<CellKind>,
    pub n_nodes: usize,
    pub n_elems: usize,
    pub stats: Vec<MetricStat>,
    /// elements with a corner Jacobian ≤ 0 (inverted or degenerate)
    pub n_inverted: usize,
    /// elements with skewness (equiangle or equivolume) above 0.9
    pub n_skewed: usize,
    /// elements with orthogonal quality below 0.05
    pub n_poor_orthogonal: usize,
    pub warnings: Vec<String>,
}

impl QualityReport {
    fn empty(mesh: &Mesh) -> QualityReport {
        QualityReport {
            kind: None,
            n_nodes: mesh.nodes.len(),
            n_elems: mesh.elems.len(),
            stats: vec![],
            n_inverted: 0,
            n_skewed: 0,
            n_poor_orthogonal: 0,
            warnings: vec![],
        }
    }

    pub fn stat(&self, key: &str) -> Option<&MetricStat> {
        self.stats.iter().find(|s| s.key == key)
    }

    /// One line for the run log: element count and the headline metrics.
    pub fn summary_line(&self) -> String {
        let Some(kind) = self.kind else {
            return format!("{} elements (no quality metrics for line elements)", self.n_elems);
        };
        let get = |k: &str| self.stat(k);
        let mut s = format!("quality ({}): ", kind.name());
        let mut parts: Vec<String> = vec![];
        if let Some(a) = get("aspect_ratio") {
            parts.push(format!("max aspect {:.3}", a.max));
        }
        if let Some(a) = get("skewness") {
            parts.push(format!("max skew {:.3}", a.max));
        }
        if let Some(a) = get("orthogonal_quality") {
            parts.push(format!("min orthogonal {:.3}", a.min));
        }
        if let Some(a) = get("scaled_jacobian") {
            parts.push(format!("min scaled Jacobian {:.3}", a.min));
        }
        if let Some(a) = get("min_dihedral_deg")
            && a.min.is_finite()
        {
            parts.push(format!("min dihedral {:.1} deg", a.min));
        }
        if let Some(a) = get("min_angle_deg") {
            parts.push(format!("min angle {:.1} deg", a.min));
        }
        s += &parts.join(", ");
        if self.n_inverted > 0 {
            s += &format!(", {} INVERTED", self.n_inverted);
        }
        s
    }

    /// Lines for the run log: a header, one line per metric with a text histogram, and warnings.
    pub fn log_lines(&self) -> Vec<String> {
        let mut out = vec![];
        let Some(kind) = self.kind else {
            out.push(format!("mesh quality: {} line elements", self.n_elems));
            return out;
        };
        out.push(format!("mesh quality: {} {} element(s), {} node(s)", self.n_elems, kind.name(), self.n_nodes));
        out.push(format!("  {:<24}{:>10}{:>10}{:>10}  histogram over [lo, hi]", "metric", "min", "mean", "max"));
        for s in &self.stats {
            if s.n == 0 {
                continue;
            }
            out.push(format!(
                "  {:<24}{:>10.4}{:>10.4}{:>10.4}  [{}] {} .. {}",
                s.label,
                s.min,
                s.mean,
                s.max,
                s.spark(),
                fmt_g(s.lo),
                fmt_g(s.hi)
            ));
        }
        for w in &self.warnings {
            out.push(format!("  warning: {w}"));
        }
        out
    }

    /// Machine-readable form (for MCP results): counts, the metrics with histograms, warnings.
    pub fn to_json(&self) -> Json {
        let metrics: Vec<Json> = self
            .stats
            .iter()
            .filter(|s| s.n > 0)
            .map(|s| {
                json!({
                    "key": s.key,
                    "min": jnum(s.min),
                    "mean": jnum(s.mean),
                    "max": jnum(s.max),
                    "hist_lo": s.lo,
                    "hist_hi": s.hi,
                    "hist": s.counts.to_vec(),
                })
            })
            .collect();
        json!({
            "cell": self.kind.map(|k| k.name()),
            "n_nodes": self.n_nodes,
            "n_elems": self.n_elems,
            "n_inverted": self.n_inverted,
            "n_skewed": self.n_skewed,
            "n_poor_orthogonal": self.n_poor_orthogonal,
            "metrics": metrics,
            "warnings": self.warnings,
        })
    }
}

fn jnum(x: f64) -> Json {
    if x.is_finite() { json!(x) } else { Json::Null }
}

fn fmt_g(x: f64) -> String {
    if x == x.round() { format!("{x:.0}") } else { format!("{x}") }
}

/// Sum of the element normals of a 2D mesh: the reference side against which elements are tested.
fn reference_normal(mesh: &Mesh, kind: CellKind) -> V3 {
    let mut s = [0.0; 3];
    for e in &mesh.elems {
        if e.len() < kind.n_corners() {
            continue;
        }
        let p: Vec<V3> = e[..kind.n_corners()].iter().map(|k| mesh.nodes[*k as usize]).collect();
        let a = if kind == CellKind::Tri {
            cross(sub(p[1], p[0]), sub(p[2], p[0]))
        } else {
            cross(sub(p[2], p[0]), sub(p[3], p[1]))
        };
        s = add(s, a);
    }
    unit_or(s, [0.0, 0.0, 1.0])
}

/// Quality metrics of every element of a mesh (corner nodes), in element order. Orthogonal quality
/// includes the neighbour term.
pub fn mesh_elem_qualities(mesh: &Mesh) -> Option<(CellKind, Vec<ElemQuality>)> {
    let kind = CellKind::of(mesh.shape)?;
    let nc = kind.n_corners();
    let ref_n = if kind.dim() == 2 { Some(reference_normal(mesh, kind)) } else { None };
    // element centroids and the element on the other side of every face / edge
    let cents: Vec<V3> = mesh
        .elems
        .iter()
        .map(|e| {
            if e.len() >= nc {
                centroid(&e[..nc].iter().map(|k| mesh.nodes[*k as usize]).collect::<Vec<V3>>())
            } else {
                [0.0; 3]
            }
        })
        .collect();
    let facets: Vec<Vec<usize>> = if kind.dim() == 3 {
        kind.faces().iter().map(|f| f.to_vec()).collect()
    } else {
        kind.edges().iter().map(|(a, b)| vec![*a, *b]).collect()
    };
    let key_of = |e: &Vec<u32>, f: &Vec<usize>| -> [u32; 4] {
        let mut k = [u32::MAX; 4];
        for (i, v) in f.iter().enumerate() {
            k[i] = e[*v];
        }
        k[..f.len()].sort_unstable();
        k
    };
    let mut fmap: HashMap<[u32; 4], Vec<u32>> = HashMap::new();
    for (ei, e) in mesh.elems.iter().enumerate() {
        if e.len() < nc {
            continue;
        }
        for f in &facets {
            fmap.entry(key_of(e, f)).or_default().push(ei as u32);
        }
    }
    let mut out = Vec::with_capacity(mesh.elems.len());
    for (ei, e) in mesh.elems.iter().enumerate() {
        if e.len() < nc {
            out.push(ElemQuality {
                aspect_ratio: f64::NAN,
                skew_equiangle: f64::NAN,
                skew_equivolume: f64::NAN,
                orthogonal_quality: f64::NAN,
                jacobian_ratio: f64::NAN,
                scaled_jacobian: f64::NAN,
                warping_deg: f64::NAN,
                min_angle_deg: f64::NAN,
                max_angle_deg: f64::NAN,
                min_dihedral_deg: f64::NAN,
                max_dihedral_deg: f64::NAN,
                measure: f64::NAN,
            });
            continue;
        }
        let p: Vec<V3> = e[..nc].iter().map(|k| mesh.nodes[*k as usize]).collect();
        let nb: Vec<Option<V3>> = facets
            .iter()
            .map(|f| {
                let k = key_of(e, f);
                fmap.get(&k).and_then(|l| l.iter().find(|x| **x as usize != ei)).map(|x| cents[*x as usize])
            })
            .collect();
        out.push(elem_quality_nb(kind, &p, ref_n, &nb));
    }
    Some((kind, out))
}

/// Quality report of a mesh (histograms of all metrics, counts of bad elements, warnings).
pub fn mesh_report(mesh: &Mesh) -> QualityReport {
    let Some((kind, qs)) = mesh_elem_qualities(mesh) else { return QualityReport::empty(mesh) };
    report_of(kind, mesh.nodes.len(), &qs)
}

/// Report of already computed element qualities (for cells not representable as a [`Mesh`], e.g. prisms).
pub fn report_of(kind: CellKind, n_nodes: usize, qs: &[ElemQuality]) -> QualityReport {
    let mut stats: Vec<MetricStat> = METRICS.iter().map(MetricStat::new).collect();
    let (mut n_inv, mut n_skew, mut n_orth) = (0usize, 0usize, 0usize);
    for q in qs {
        for (s, d) in stats.iter_mut().zip(METRICS.iter()) {
            s.push((d.get)(q));
        }
        if q.scaled_jacobian <= 0.0 || q.jacobian_ratio <= 0.0 || q.measure <= 0.0 {
            n_inv += 1;
        }
        if q.skew_equiangle > 0.9 || q.skew_equivolume > 0.9 {
            n_skew += 1;
        }
        if q.orthogonal_quality < 0.05 {
            n_orth += 1;
        }
    }
    for s in stats.iter_mut() {
        s.finish();
    }
    let mut warnings = vec![];
    if n_inv > 0 {
        warnings.push(format!("{n_inv} inverted or degenerate element(s) (corner Jacobian <= 0)"));
    }
    if n_skew > 0 {
        warnings.push(format!("{n_skew} element(s) with skewness above 0.9"));
    }
    if n_orth > 0 {
        warnings.push(format!("{n_orth} element(s) with orthogonal quality below 0.05"));
    }
    QualityReport {
        kind: Some(kind),
        n_nodes,
        n_elems: qs.len(),
        stats,
        n_inverted: n_inv,
        n_skewed: n_skew,
        n_poor_orthogonal: n_orth,
        warnings,
    }
}

/// Quality of explicit prism cells (`[bottom 0 1 2, top 3 4 5]` node indices into `nodes`).
pub fn prism_qualities(nodes: &[V3], prisms: &[[u32; 6]]) -> Vec<ElemQuality> {
    prisms
        .iter()
        .map(|c| {
            let p: Vec<V3> = c.iter().map(|k| nodes[*k as usize]).collect();
            elem_quality(CellKind::Prism, &p, None)
        })
        .collect()
}

impl Mesh {
    /// Quality metrics and histograms of this mesh (see [`quality`](self)).
    pub fn quality_report(&self) -> QualityReport {
        mesh_report(self)
    }
}

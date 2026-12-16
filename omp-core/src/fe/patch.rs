//! Surface patches of imported solids: the faces a painted connection area, a load or a boundary
//! condition can refer to by number instead of by position.
//!
//! * STEP / IGES / BREP: one patch per B-rep face (the ids come from the import, see
//!   `io::cad_face_ids`).
//! * STL / OBJ with groups (`g` / `o` lines of an OBJ, several `solid` blocks of an ASCII STL): one
//!   patch per group, numbered in file order.
//! * STL / OBJ without groups: [`segment_triangles`] cuts the surface into smooth regions. Two
//!   triangles that share an edge belong together while the angle between their normals stays
//!   below the crease angle (flood fill: neighbouring triangles are compared, not the seed, so a
//!   tessellated cylinder or a fine fillet is one region and a sharp edge separates two). Regions
//!   below a fraction of the total area (slivers, single stray triangles) are merged into the
//!   neighbour with the longest shared boundary. The regions are numbered by decreasing area, ties
//!   by the position of their centroid, so the numbering does not depend on the order of the
//!   vertices or triangles in the file.
//!
//! Every patch gets a name (`face 3 (cylinder)`) and a surface type from the shape of its normals
//! ([`classify`]), which is only a label for the user.

use super::geom::{V3, add, cross, dot, norm, scale, sub};
use std::collections::{BTreeMap, BTreeSet};

/// Regions smaller than this fraction of the total area are merged into a neighbour.
pub const MIN_PATCH_AREA_FRACTION: f64 = 0.002;

/// Type of the surface a patch lies on (a label derived from the triangles).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfKind {
    Plane,
    Cylinder,
    Cone,
    Sphere,
    Other,
}

impl SurfKind {
    pub fn name(self) -> &'static str {
        match self {
            SurfKind::Plane => "plane",
            SurfKind::Cylinder => "cylinder",
            SurfKind::Cone => "cone",
            SurfKind::Sphere => "sphere",
            SurfKind::Other => "other",
        }
    }
}

/// One surface patch of an imported shape.
#[derive(Clone, Debug, PartialEq)]
pub struct PatchInfo {
    /// number of the patch, the `face` of `Selector::CadFace`
    pub id: u32,
    /// display name, e.g. `face 3 (cylinder)`
    pub name: String,
    pub kind: SurfKind,
    /// area of its triangles (m²)
    pub area: f64,
    /// area-weighted centroid
    pub centroid: V3,
    /// number of triangles of the import
    pub tris: usize,
}

/// Where the patch numbers of an import come from.
#[derive(Clone, Debug, PartialEq)]
pub enum PatchOrigin {
    /// B-rep faces of a CAD file
    Cad,
    /// groups of the file (OBJ `g` / `o`, STL `solid`), by name
    Groups(Vec<String>),
    /// smooth regions found by [`segment_triangles`]
    Segmented,
}

// ------------------------------------------------------------------ small helpers

fn tri_normal(verts: &[V3], t: &[u32; 3]) -> V3 {
    cross(sub(verts[t[1] as usize], verts[t[0] as usize]), sub(verts[t[2] as usize], verts[t[0] as usize]))
}

fn tri_centroid(verts: &[V3], t: &[u32; 3]) -> V3 {
    scale(add(add(verts[t[0] as usize], verts[t[1] as usize]), verts[t[2] as usize]), 1.0 / 3.0)
}

fn find(p: &mut [usize], mut x: usize) -> usize {
    while p[x] != x {
        p[x] = p[p[x]];
        x = p[x];
    }
    x
}

/// Triangle pairs per edge: (sorted vertex pair, triangle), sorted, so that the groups of one edge
/// are adjacent and the order does not depend on a hash map.
fn edge_table(tris: &[[u32; 3]]) -> Vec<([u32; 2], u32)> {
    let mut e = Vec::with_capacity(tris.len() * 3);
    for (i, t) in tris.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            e.push(([a.min(b), a.max(b)], i as u32));
        }
    }
    e.sort_unstable();
    e
}

/// Runs of the edge table with the same edge.
fn edge_groups(e: &[([u32; 2], u32)]) -> impl Iterator<Item = &[([u32; 2], u32)]> {
    e.chunk_by(|a, b| a.0 == b.0)
}

/// Largest edge group (triangles per edge) for which all pairs are considered; more triangles on
/// one edge is a defect of the file.
const MAX_EDGE_FAN: usize = 8;

/// Splits the triangles into smooth regions: see the module documentation. Returns the region
/// number of every triangle (0 … n − 1, largest region first).
pub fn segment_triangles(verts: &[V3], tris: &[[u32; 3]], crease_deg: f64, min_fraction: f64) -> Vec<u32> {
    let n = tris.len();
    if n == 0 {
        return vec![];
    }
    let cos_crease = crease_deg.clamp(0.0, 180.0).to_radians().cos() - 1e-12;
    let mut normal = Vec::with_capacity(n);
    let mut area = Vec::with_capacity(n);
    for t in tris {
        let c = tri_normal(verts, t);
        let l = norm(c);
        area.push(0.5 * l);
        normal.push(if l > 1e-300 { scale(c, 1.0 / l) } else { [0.0; 3] });
    }
    let total: f64 = area.iter().sum();
    let edges = edge_table(tris);
    // smooth flood fill: union triangles across edges that turn by less than the crease angle;
    // degenerate triangles join nothing here (a sliver must not bridge a crease)
    let mut parent: Vec<usize> = (0..n).collect();
    for g in edge_groups(&edges) {
        if g.len() < 2 || g.len() > MAX_EDGE_FAN {
            continue;
        }
        for i in 0..g.len() {
            for j in i + 1..g.len() {
                let (a, b) = (g[i].1 as usize, g[j].1 as usize);
                if area[a] <= 0.0 || area[b] <= 0.0 {
                    continue;
                }
                if dot(normal[a], normal[b]) >= cos_crease {
                    let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                    if ra != rb {
                        parent[rb.max(ra)] = rb.min(ra);
                    }
                }
            }
        }
    }
    // regions, numbered by first triangle
    let mut label = vec![usize::MAX; n];
    let mut nreg = 0;
    let mut tri_region = vec![0usize; n];
    for i in 0..n {
        let r = find(&mut parent, i);
        if label[r] == usize::MAX {
            label[r] = nreg;
            nreg += 1;
        }
        tri_region[i] = label[r];
    }
    // region statistics: area, area-weighted centroid sum, plain centroid sum and count (for
    // regions without area)
    let mut r_area = vec![0.0f64; nreg];
    let mut r_wc = vec![[0.0f64; 3]; nreg];
    let mut r_pc = vec![[0.0f64; 3]; nreg];
    let mut r_n = vec![0usize; nreg];
    for (i, t) in tris.iter().enumerate() {
        let r = tri_region[i];
        let c = tri_centroid(verts, t);
        r_area[r] += area[i];
        r_wc[r] = add(r_wc[r], scale(c, area[i]));
        r_pc[r] = add(r_pc[r], c);
        r_n[r] += 1;
    }
    // boundaries between regions (length of the shared edges)
    let mut adj: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); nreg];
    for g in edge_groups(&edges) {
        if g.len() < 2 || g.len() > MAX_EDGE_FAN {
            continue;
        }
        let k = g[0].0;
        let len = norm(sub(verts[k[0] as usize], verts[k[1] as usize]));
        for i in 0..g.len() {
            for j in i + 1..g.len() {
                let (ra, rb) = (tri_region[g[i].1 as usize], tri_region[g[j].1 as usize]);
                if ra != rb {
                    *adj[ra].entry(rb).or_insert(0.0) += len;
                    *adj[rb].entry(ra).or_insert(0.0) += len;
                }
            }
        }
    }
    // quantities for deterministic ordering
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for t in tris {
        for k in t {
            for a in 0..3 {
                lo[a] = lo[a].min(verts[*k as usize][a]);
                hi[a] = hi[a].max(verts[*k as usize][a]);
            }
        }
    }
    let diag = norm(sub(hi, lo)).max(1e-300);
    let total_q = total.max(1e-300);
    let cen = |wc: &[f64; 3], pc: &[f64; 3], a: f64, cnt: usize| -> V3 {
        if a > 0.0 { scale(*wc, 1.0 / a) } else { scale(*pc, 1.0 / cnt.max(1) as f64) }
    };
    let ckey = |c: V3| -> [i64; 3] { [0, 1, 2].map(|k| (((c[k] - lo[k]) / diag) * 1e5).round() as i64) };
    let akey = |a: f64| -> i64 { ((a / total_q) * 1e9).round() as i64 };
    // merge tiny regions, smallest first, into the neighbour with the longest shared boundary
    let thr = min_fraction.max(0.0) * total;
    let mut rp: Vec<usize> = (0..nreg).collect();
    let tkey = |r: usize, r_area: &[f64], r_wc: &[[f64; 3]], r_pc: &[[f64; 3]], r_n: &[usize]| {
        (r_area[r].to_bits(), ckey(cen(&r_wc[r], &r_pc[r], r_area[r], r_n[r])), r)
    };
    let mut tiny: BTreeSet<(u64, [i64; 3], usize)> =
        (0..nreg).filter(|r| r_area[*r] < thr).map(|r| tkey(r, &r_area, &r_wc, &r_pc, &r_n)).collect();
    while let Some(first) = tiny.pop_first() {
        let a = first.2;
        let best = adj[a]
            .iter()
            .map(|(b, l)| (*b, *l))
            .max_by(|x, y| {
                let kx = (
                    ((x.1 / diag) * 1e6).round() as i64,
                    akey(r_area[x.0]),
                    ckey(cen(&r_wc[x.0], &r_pc[x.0], r_area[x.0], r_n[x.0])),
                );
                let ky = (
                    ((y.1 / diag) * 1e6).round() as i64,
                    akey(r_area[y.0]),
                    ckey(cen(&r_wc[y.0], &r_pc[y.0], r_area[y.0], r_n[y.0])),
                );
                kx.cmp(&ky).then(y.0.cmp(&x.0))
            })
            .map(|(b, _)| b);
        let Some(b) = best else { continue };
        tiny.remove(&tkey(b, &r_area, &r_wc, &r_pc, &r_n));
        // a into b
        r_area[b] += r_area[a];
        r_wc[b] = add(r_wc[b], r_wc[a]);
        r_pc[b] = add(r_pc[b], r_pc[a]);
        r_n[b] += r_n[a];
        let moved = std::mem::take(&mut adj[a]);
        adj[b].remove(&a);
        for (c, l) in moved {
            if c == b {
                continue;
            }
            adj[c].remove(&a);
            *adj[c].entry(b).or_insert(0.0) += l;
            *adj[b].entry(c).or_insert(0.0) += l;
        }
        rp[a] = b;
        if r_area[b] < thr {
            tiny.insert(tkey(b, &r_area, &r_wc, &r_pc, &r_n));
        }
    }
    // final numbering of the surviving regions: by decreasing area, then position
    let mut alive: Vec<usize> = (0..nreg).filter(|r| rp[*r] == *r).collect();
    alive.sort_by(|a, b| {
        let ka = (std::cmp::Reverse(akey(r_area[*a])), ckey(cen(&r_wc[*a], &r_pc[*a], r_area[*a], r_n[*a])));
        let kb = (std::cmp::Reverse(akey(r_area[*b])), ckey(cen(&r_wc[*b], &r_pc[*b], r_area[*b], r_n[*b])));
        ka.cmp(&kb).then(a.cmp(b))
    });
    let mut number = vec![0u32; nreg];
    for (i, r) in alive.iter().enumerate() {
        number[*r] = i as u32;
    }
    // resolve the merge chains
    let root = |mut r: usize| {
        while rp[r] != r {
            r = rp[r];
        }
        r
    };
    (0..n).map(|i| number[root(tri_region[i])]).collect()
}

// ------------------------------------------------------------------ classification

/// Eigenvalues (ascending) and eigenvectors (columns) of a symmetric 3 × 3 matrix (Jacobi).
fn eigen3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..60 {
        let (mut p, mut q, mut big) = (0, 1, 0.0f64);
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            if a[i][j].abs() > big {
                big = a[i][j].abs();
                p = i;
                q = j;
            }
        }
        if big < 1e-15 {
            break;
        }
        let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
        let c = 1.0 / (t * t + 1.0).sqrt();
        let s = t * c;
        let tau = s / (1.0 + c);
        let apq = a[p][q];
        for k in 0..3 {
            if k != p && k != q {
                let (akp, akq) = (a[k][p], a[k][q]);
                a[k][p] = akp - s * (akq + tau * akp);
                a[k][q] = akq + s * (akp - tau * akq);
                a[p][k] = a[k][p];
                a[q][k] = a[k][q];
            }
        }
        a[p][p] -= t * apq;
        a[q][q] += t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for row in v.iter_mut() {
            let (vp, vq) = (row[p], row[q]);
            row[p] = vp - s * (vq + tau * vp);
            row[q] = vq + s * (vp - tau * vq);
        }
    }
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|i, j| a[*i][*i].partial_cmp(&a[*j][*j]).unwrap_or(std::cmp::Ordering::Equal));
    let vals = [a[idx[0]][idx[0]], a[idx[1]][idx[1]], a[idx[2]][idx[2]]];
    let mut vecs = [[0.0; 3]; 3];
    for (c, i) in idx.iter().enumerate() {
        for r in 0..3 {
            vecs[r][c] = v[r][*i];
        }
    }
    (vals, vecs)
}

/// Solves the 4 × 4 system `a x = b` (Gaussian elimination with pivoting); None if singular.
fn solve4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for c in 0..4 {
        let p =
            (c..4).max_by(|i, j| a[*i][c].abs().partial_cmp(&a[*j][c].abs()).unwrap_or(std::cmp::Ordering::Equal))?;
        if a[p][c].abs() < 1e-12 {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..4 {
            let f = a[r][c] / a[c][c];
            for k in c..4 {
                a[r][k] -= f * a[c][k];
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = [0.0; 4];
    for r in (0..4).rev() {
        let s: f64 = (r + 1..4).map(|k| a[r][k] * x[k]).sum();
        x[r] = (b[r] - s) / a[r][r];
    }
    Some(x)
}

/// Surface type of a patch from its triangles `idx`: a plane when the normals stay within 5° of
/// their mean; a cylinder when they lie in one plane through the origin (an arc of directions);
/// a sphere when `x = c + r n` holds for all triangle centres `x` and normals `n`; a cone when
/// they lie on a circle of directions (constant angle to an axis); otherwise other.
pub fn classify(verts: &[V3], tris: &[[u32; 3]], idx: &[usize]) -> SurfKind {
    // (area, unit normal, centroid) of the non-degenerate triangles
    let items: Vec<(f64, V3, V3)> = idx
        .iter()
        .filter_map(|i| {
            let c = tri_normal(verts, &tris[*i]);
            let l = norm(c);
            (l > 1e-300).then(|| (0.5 * l, scale(c, 1.0 / l), tri_centroid(verts, &tris[*i])))
        })
        .collect();
    let w: f64 = items.iter().map(|x| x.0).sum();
    if items.is_empty() || w <= 0.0 {
        return SurfKind::Other;
    }
    let mean = items.iter().fold([0.0; 3], |a, x| add(a, scale(x.1, x.0 / w)));
    let lm = norm(mean);
    if lm > 1e-12 {
        let mu = scale(mean, 1.0 / lm);
        if items.iter().all(|x| dot(x.1, mu) >= 5f64.to_radians().cos()) {
            return SurfKind::Plane;
        }
    }
    // second moments of the normals
    let mut m = [[0.0; 3]; 3];
    for (a, n, _) in &items {
        for r in 0..3 {
            for c in 0..3 {
                m[r][c] += a / w * n[r] * n[c];
            }
        }
    }
    let (l, _) = eigen3(m);
    if l[0] <= 0.002 && l[0] <= 0.1 * l[1] {
        return SurfKind::Cylinder;
    }
    // sphere: least squares for the centre c and radius r of x = c + r n
    let mut am = [[0.0; 4]; 4];
    let mut bv = [0.0; 4];
    for (a, n, x) in &items {
        let f = a / w;
        for k in 0..3 {
            am[k][k] += f;
            am[k][3] += f * n[k];
            am[3][k] += f * n[k];
            bv[k] += f * x[k];
        }
        am[3][3] += f;
        bv[3] += f * dot(*n, *x);
    }
    if let Some(u) = solve4(am, bv) {
        let (c, r) = ([u[0], u[1], u[2]], u[3]);
        if r.abs() > 1e-12 {
            let res: f64 = items.iter().map(|(a, n, x)| a / w * norm(sub(*x, add(c, scale(*n, r)))).powi(2)).sum();
            if res.sqrt() < 0.1 * r.abs() {
                return SurfKind::Sphere;
            }
        }
    }
    // cone: the normals, centred on their mean, lie in a plane (a circle of directions)
    let mut cm = [[0.0; 3]; 3];
    for (a, n, _) in &items {
        let d = sub(*n, mean);
        for r in 0..3 {
            for c in 0..3 {
                cm[r][c] += a / w * d[r] * d[c];
            }
        }
    }
    let (cl, _) = eigen3(cm);
    if cl[0].max(0.0).sqrt() < 0.02 && cl[1] > 0.002 {
        return SurfKind::Cone;
    }
    SurfKind::Other
}

/// Descriptions of the patches `0 ..= max(patch_of)` of a triangle surface (areas and centroids in
/// the coordinates of `verts`). Patch numbers without triangles give an empty entry.
pub fn describe(verts: &[V3], tris: &[[u32; 3]], patch_of: &[u32], origin: &PatchOrigin) -> Vec<PatchInfo> {
    let np = patch_of.iter().map(|p| *p as usize + 1).max().unwrap_or(0);
    let mut members: Vec<Vec<usize>> = vec![vec![]; np];
    for (i, p) in patch_of.iter().enumerate().take(tris.len()) {
        members[*p as usize].push(i);
    }
    members
        .iter()
        .enumerate()
        .map(|(k, idx)| {
            let (mut a, mut wc) = (0.0, [0.0; 3]);
            for i in idx {
                let t = 0.5 * norm(tri_normal(verts, &tris[*i]));
                a += t;
                wc = add(wc, scale(tri_centroid(verts, &tris[*i]), t));
            }
            let kind = classify(verts, tris, idx);
            let base = match origin {
                PatchOrigin::Cad => format!("face {k}"),
                PatchOrigin::Segmented => format!("patch {k}"),
                PatchOrigin::Groups(names) => match names.get(k) {
                    Some(n) if !n.is_empty() => n.clone(),
                    _ => format!("patch {k}"),
                },
            };
            let name =
                if kind == SurfKind::Other || idx.is_empty() { base } else { format!("{base} ({})", kind.name()) };
            PatchInfo {
                id: k as u32,
                name,
                kind,
                area: a,
                centroid: if a > 0.0 { scale(wc, 1.0 / a) } else { [0.0; 3] },
                tris: idx.len(),
            }
        })
        .collect()
}

/// Triangle surfaces for tests (here and in `io`).
#[cfg(test)]
pub(crate) mod fixtures {
    use super::*;

    /// Closed box [0,1]³ with 12 triangles.
    pub(crate) fn cube() -> (Vec<V3>, Vec<[u32; 3]>) {
        let v: Vec<V3> = (0..8).map(|i| [(i & 1) as f64, ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64]).collect();
        let quads = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        let mut t = vec![];
        for q in quads {
            t.push([q[0], q[1], q[2]]);
            t.push([q[0], q[2], q[3]]);
        }
        // orient outward
        let c = [0.5; 3];
        for tr in t.iter_mut() {
            let n = tri_normal(&v, tr);
            if dot(n, sub(tri_centroid(&v, tr), c)) < 0.0 {
                tr.swap(1, 2);
            }
        }
        (v, t)
    }

    /// Prism over a convex polygon (counter-clockwise points in the plane), height `h`: side quads
    /// and fan-triangulated caps.
    pub(crate) fn prism(poly: &[[f64; 2]], h: f64) -> (Vec<V3>, Vec<[u32; 3]>) {
        let n = poly.len() as u32;
        let mut v: Vec<V3> = poly.iter().map(|p| [p[0], p[1], 0.0]).collect();
        v.extend(poly.iter().map(|p| [p[0], p[1], h]));
        let mut t = vec![];
        for i in 0..n {
            let j = (i + 1) % n;
            t.push([i, j, n + j]);
            t.push([i, n + j, n + i]);
        }
        for i in 1..n - 1 {
            t.push([0, i + 1, i]);
            t.push([n, n + i, n + i + 1]);
        }
        (v, t)
    }

    pub(crate) fn circle(n: usize, r: f64) -> Vec<[f64; 2]> {
        (0..n)
            .map(|i| {
                [
                    r * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos(),
                    r * (2.0 * std::f64::consts::PI * i as f64 / n as f64).sin(),
                ]
            })
            .collect()
    }

    /// ASCII STL text of one solid.
    pub(crate) fn stl_solid(name: &str, v: &[V3], t: &[[u32; 3]]) -> String {
        let mut s = format!("solid {name}\n");
        for tr in t {
            s.push_str("facet normal 0 0 0\nouter loop\n");
            for k in tr {
                let p = v[*k as usize];
                s.push_str(&format!("vertex {} {} {}\n", p[0], p[1], p[2]));
            }
            s.push_str("endloop\nendfacet\n");
        }
        s.push_str(&format!("endsolid {name}\n"));
        s
    }

    /// Writes a scratch file in the temp directory (named by process and tag) and returns its path.
    pub(crate) fn tmp_file(tag: &str, ext: &str, bytes: &[u8]) -> String {
        let p = std::env::temp_dir().join(format!("omp_patches_{}_{tag}.{ext}", std::process::id()));
        std::fs::write(&p, bytes).unwrap();
        p.to_string_lossy().to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::fixtures::*;
    use super::*;
    use std::collections::BTreeMap;

    /// Rounded rectangle 2a × 2b with corner radius `r`, `k` chords per corner.
    fn rounded_rect(a: f64, b: f64, r: f64, k: usize) -> Vec<[f64; 2]> {
        let mut p = vec![];
        for (cx, cy, a0) in
            [(a - r, b - r, 0.0), (-(a - r), b - r, 90.0), (-(a - r), -(b - r), 180.0), (a - r, -(b - r), 270.0)]
        {
            for i in 0..=k {
                let t = (a0 + 90.0 * i as f64 / k as f64).to_radians();
                p.push([cx + r * t.cos(), cy + r * t.sin()]);
            }
        }
        p
    }

    fn count(p: &[u32]) -> usize {
        p.iter().copied().collect::<BTreeSet<_>>().len()
    }

    #[test]
    fn cube_has_six_patches_of_two_triangles() {
        let (v, t) = cube();
        let p = segment_triangles(&v, &t, 30.0, MIN_PATCH_AREA_FRACTION);
        assert_eq!(count(&p), 6);
        let mut per: BTreeMap<u32, usize> = BTreeMap::new();
        for k in &p {
            *per.entry(*k).or_default() += 1;
        }
        assert!(per.values().all(|n| *n == 2));
        // numbered 0 … 5
        assert_eq!(per.keys().copied().collect::<Vec<_>>(), (0..6).collect::<Vec<u32>>());
    }

    #[test]
    fn cylinder_has_two_caps_and_a_side() {
        let (v, t) = prism(&circle(24, 1.0), 2.0);
        let p = segment_triangles(&v, &t, 30.0, MIN_PATCH_AREA_FRACTION);
        assert_eq!(count(&p), 3);
        // the side (24 × 2 triangles) is the largest patch: 2π r h = 12.4 against 2 × 3.1
        let info = describe(&v, &t, &p, &PatchOrigin::Segmented);
        assert_eq!(info[0].tris, 48);
        assert_eq!(info[0].kind, SurfKind::Cylinder);
        assert!(info[1].kind == SurfKind::Plane && info[2].kind == SurfKind::Plane);
        assert!(info[0].area > 12.0 && info[0].area < 12.6);
    }

    #[test]
    fn crease_angle_decides_whether_fillets_stay_separate() {
        // rounded rectangle prism: 4 chords per 90 degree corner turn by 22.5 degrees each, and
        // 11.25 degrees where they meet the flat sides
        let (v, t) = prism(&rounded_rect(5.0, 3.0, 1.0, 4), 4.0);
        // above 22.5 degrees the side wall is one ring: 2 caps + 1 wall
        let wide = segment_triangles(&v, &t, 30.0, MIN_PATCH_AREA_FRACTION);
        assert_eq!(count(&wide), 3);
        // below 11.25 degrees every flat side and every fillet chord is a patch of its own:
        // 4 sides + 16 chords + 2 caps
        let fine = segment_triangles(&v, &t, 5.0, MIN_PATCH_AREA_FRACTION);
        assert_eq!(count(&fine), 22);
        // in between (15 degrees) the chords next to a flat side join it, the 8 inner ones stay
        let mid = segment_triangles(&v, &t, 15.0, MIN_PATCH_AREA_FRACTION);
        assert_eq!(count(&mid), 4 + 8 + 2);
    }

    #[test]
    fn tiny_regions_merge_into_the_neighbour_with_the_longest_boundary() {
        // a 10 x 10 plate (z = 0) with a 10 x 0.01 strip folded up along its edge y = 10: the strip
        // is 0.1 % of the area, below the 0.2 % threshold
        let id = |i: u32, j: u32| j * 11 + i;
        let mut v: Vec<V3> = (0..11).flat_map(|j| (0..11).map(move |i| [i as f64, j as f64, 0.0])).collect();
        let mut t = vec![];
        for j in 0..10 {
            for i in 0..10 {
                t.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
                t.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        let up = v.len() as u32;
        v.extend((0..11).map(|i| [i as f64, 10.0, 0.01]));
        for i in 0..10 {
            t.push([id(i + 1, 10), id(i, 10), up + i]);
            t.push([id(i + 1, 10), up + i, up + i + 1]);
        }
        let all = segment_triangles(&v, &t, 30.0, 0.0);
        assert_eq!(count(&all), 2);
        let merged = segment_triangles(&v, &t, 30.0, MIN_PATCH_AREA_FRACTION);
        assert_eq!(count(&merged), 1);
    }

    #[test]
    fn numbering_is_independent_of_triangle_and_vertex_order() {
        let (v, t) = prism(&rounded_rect(5.0, 3.0, 1.0, 4), 4.0);
        let base = segment_triangles(&v, &t, 15.0, MIN_PATCH_AREA_FRACTION);
        let info = describe(&v, &t, &base, &PatchOrigin::Segmented);
        // reverse the triangles and permute the vertices
        let nv = v.len() as u32;
        let perm: Vec<u32> = (0..nv).map(|i| (i * 7 + 3) % nv).collect();
        assert_eq!(perm.iter().copied().collect::<BTreeSet<_>>().len(), nv as usize);
        let mut v2 = vec![[0.0; 3]; v.len()];
        for (i, p) in v.iter().enumerate() {
            v2[perm[i] as usize] = *p;
        }
        let t2: Vec<[u32; 3]> =
            t.iter().rev().map(|tr| [perm[tr[0] as usize], perm[tr[1] as usize], perm[tr[2] as usize]]).collect();
        let p2 = segment_triangles(&v2, &t2, 15.0, MIN_PATCH_AREA_FRACTION);
        let info2 = describe(&v2, &t2, &p2, &PatchOrigin::Segmented);
        assert_eq!(info.len(), info2.len());
        for (a, b) in info.iter().zip(&info2) {
            assert_eq!(a.tris, b.tris);
            assert!((a.area - b.area).abs() < 1e-9);
            for k in 0..3 {
                assert!((a.centroid[k] - b.centroid[k]).abs() < 1e-9);
            }
        }
        // the cube: the order of equal areas follows the position of the faces
        let (cv, ct) = cube();
        let c1 = describe(&cv, &ct, &segment_triangles(&cv, &ct, 30.0, 0.0), &PatchOrigin::Segmented);
        let rev: Vec<[u32; 3]> = ct.iter().rev().copied().collect();
        let c2 = describe(&cv, &rev, &segment_triangles(&cv, &rev, 30.0, 0.0), &PatchOrigin::Segmented);
        for (a, b) in c1.iter().zip(&c2) {
            assert!(dot(sub(a.centroid, b.centroid), sub(a.centroid, b.centroid)) < 1e-18);
        }
    }

    #[test]
    fn surface_types_are_recognised() {
        let (v, t) = prism(&circle(48, 1.0), 2.0);
        let p = segment_triangles(&v, &t, 30.0, MIN_PATCH_AREA_FRACTION);
        let info = describe(&v, &t, &p, &PatchOrigin::Cad);
        assert_eq!(info[0].kind, SurfKind::Cylinder);
        assert_eq!(info[0].name, "face 0 (cylinder)");
        assert_eq!(info[1].kind, SurfKind::Plane);

        // sphere: latitude-longitude triangulation
        let (mut sv, mut st) = (vec![], vec![]);
        let (nlat, nlon) = (12usize, 24usize);
        for i in 1..nlat {
            for j in 0..nlon {
                let (th, ph) = (
                    std::f64::consts::PI * i as f64 / nlat as f64,
                    2.0 * std::f64::consts::PI * j as f64 / nlon as f64,
                );
                sv.push([th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()]);
            }
        }
        sv.push([0.0, 0.0, 1.0]);
        sv.push([0.0, 0.0, -1.0]);
        let (np, sp) = ((nlat - 1) * nlon, (nlat - 1) * nlon + 1);
        let id = |i: usize, j: usize| ((i - 1) * nlon + j % nlon) as u32;
        for j in 0..nlon {
            st.push([np as u32, id(1, j), id(1, j + 1)]);
            st.push([sp as u32, id(nlat - 1, j + 1), id(nlat - 1, j)]);
        }
        for i in 1..nlat - 1 {
            for j in 0..nlon {
                st.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
                st.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        let all: Vec<usize> = (0..st.len()).collect();
        assert_eq!(classify(&sv, &st, &all), SurfKind::Sphere);

        // cone: frustum side, 48 segments
        let ring = circle(48, 1.0);
        let n = ring.len() as u32;
        let mut cv: Vec<V3> = ring.iter().map(|p| [p[0], p[1], 0.0]).collect();
        cv.extend(ring.iter().map(|p| [0.5 * p[0], 0.5 * p[1], 1.0]));
        let mut ct = vec![];
        for i in 0..n {
            let j = (i + 1) % n;
            ct.push([i, j, n + j]);
            ct.push([i, n + j, n + i]);
        }
        let all: Vec<usize> = (0..ct.len()).collect();
        assert_eq!(classify(&cv, &ct, &all), SurfKind::Cone);
    }

    #[test]
    fn patch_names_use_group_names_when_given() {
        let (v, t) = cube();
        let of: Vec<u32> = (0..t.len() as u32).map(|i| i / 6).collect();
        let info = describe(&v, &t, &of, &PatchOrigin::Groups(vec!["lid".into(), String::new()]));
        assert_eq!(info.len(), 2);
        assert!(info[0].name.starts_with("lid"));
        assert!(info[1].name.starts_with("patch 1"));
    }

    #[test]
    fn eigen3_sorts_and_diagonalises() {
        let (l, v) = eigen3([[2.0, 0.0, 0.0], [0.0, 3.0, 1.0], [0.0, 1.0, 3.0]]);
        assert!((l[0] - 2.0).abs() < 1e-12 && (l[1] - 2.0).abs() < 1e-12 && (l[2] - 4.0).abs() < 1e-12);
        // columns are unit vectors
        for c in 0..3 {
            let n: f64 = (0..3).map(|r| v[r][c] * v[r][c]).sum();
            assert!((n - 1.0).abs() < 1e-12);
        }
    }
}

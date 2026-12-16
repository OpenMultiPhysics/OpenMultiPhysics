//! Mesh morphing with compactly supported radial basis functions (RBF): boundary displacements are
//! interpolated into the volume, so that a shape change (a design update of a shape optimisation,
//! a deforming wall) moves the interior nodes smoothly without re-meshing.
//!
//! Interpolant of every displacement component with Wendland's C² function and a linear polynomial
//! (de Boer, van der Schoot & Bijl 2007, Comput. Struct. 85:784–795; Rendall & Allen 2008, Int. J.
//! Numer. Meth. Eng. 74:1519–1559):
//!
//! ```text
//!   s(x) = Σ_j γ_j φ(|x − x_j| / R) + β₀ + β · x,    φ(ξ) = (1 − ξ)⁴₊ (4ξ + 1)   (Wendland 1995)
//!   s(x_i) = δ_i at every centre,   Σ_j γ_j = 0,   Σ_j γ_j x_j = 0
//! ```
//!
//! The polynomial side conditions make the interpolant reproduce any affine boundary motion
//! (translation, rotation by a small or finite angle given as an affine map, uniform stretching)
//! exactly in the whole volume. φ is positive definite in up to three dimensions, so the
//! saddle-point system has a unique solution whenever the centres are not all collinear (2D) or
//! coplanar (3D). The support radius R [m] bounds the reach of a local boundary perturbation.
//!
//! Greedy data reduction (Rendall & Allen 2009, J. Comput. Phys. 228:6231–6249): starting from a few
//! centres, the boundary point with the largest interpolation error is added until the error at
//! every boundary point is below a tolerance; the dense solve then scales with the number of
//! centres kept instead of the number of boundary nodes.
//!
//! [`quality`] checks the morphed mesh (inverted cells, smallest volume ratio, non-orthogonality)
//! and [`rebuild`] creates the finite-volume [`Mesh`] on the moved points with the same topology and
//! patches.

use std::collections::HashMap;

use super::mesh::{CellShape, Mesh, MeshBuilder, V3, add, cross, dot, norm, scale, sub};

/// Wendland's C² function φ(r/R) = (1 − r/R)⁴ (4 r/R + 1) for r < R, 0 beyond the support radius R.
#[inline]
pub fn wendland_c2(r: f64, radius: f64) -> f64 {
    let xi = r / radius;
    if xi >= 1.0 {
        0.0
    } else {
        let a = 1.0 - xi;
        a * a * a * a * (4.0 * xi + 1.0)
    }
}

/// Dense LU factorisation with partial pivoting (row-major n × n).
struct DenseLu {
    n: usize,
    a: Vec<f64>,
    piv: Vec<usize>,
}

impl DenseLu {
    fn factor(n: usize, mut a: Vec<f64>) -> Result<DenseLu, String> {
        let mut piv: Vec<usize> = (0..n).collect();
        let scale_max = a.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300);
        for k in 0..n {
            let mut p = k;
            let mut best = a[k * n + k].abs();
            for i in k + 1..n {
                let v = a[i * n + k].abs();
                if v > best {
                    best = v;
                    p = i;
                }
            }
            if best <= 1e-14 * scale_max {
                return Err("RBF system is singular (coincident centres, or all centres collinear / coplanar)".into());
            }
            if p != k {
                for j in 0..n {
                    a.swap(k * n + j, p * n + j);
                }
                piv.swap(k, p);
            }
            let d = a[k * n + k];
            for i in k + 1..n {
                let l = a[i * n + k] / d;
                if l != 0.0 {
                    a[i * n + k] = l;
                    for j in k + 1..n {
                        a[i * n + j] -= l * a[k * n + j];
                    }
                } else {
                    a[i * n + k] = 0.0;
                }
            }
        }
        Ok(DenseLu { n, a, piv })
    }

    fn solve(&self, b: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut x: Vec<f64> = self.piv.iter().map(|&p| b[p]).collect();
        for i in 0..n {
            let mut s = x[i];
            for j in 0..i {
                s -= self.a[i * n + j] * x[j];
            }
            x[i] = s;
        }
        for i in (0..n).rev() {
            let mut s = x[i];
            for j in i + 1..n {
                s -= self.a[i * n + j] * x[j];
            }
            x[i] = s / self.a[i * n + i];
        }
        x
    }
}

/// RBF interpolant of a displacement field.
#[derive(Clone, Debug)]
pub struct RbfMorph {
    /// 2 or 3 (in 2D the z displacement is zero and z is not used)
    pub dim: usize,
    /// support radius R [m]
    pub radius: f64,
    pub centres: Vec<V3>,
    /// RBF weights γ_j per centre (one per displacement component) [m]
    pub gamma: Vec<V3>,
    /// polynomial coefficients per component: [β₀, β_x, β_y, β_z]
    pub poly: [[f64; 4]; 3],
}

impl RbfMorph {
    /// Interpolant through the displacements `disp[i]` [m] at the centres `centres[i]` [m].
    pub fn fit(centres: &[V3], disp: &[V3], radius: f64, dim: usize) -> Result<RbfMorph, String> {
        if centres.len() != disp.len() {
            return Err("RBF: number of centres and displacements differ".into());
        }
        if !(radius > 0.0) {
            return Err("RBF: support radius must be positive".into());
        }
        if dim != 2 && dim != 3 {
            return Err("RBF: dimension must be 2 or 3".into());
        }
        let nc = centres.len();
        let np = dim + 1;
        if nc < np {
            return Err(format!("RBF: at least {np} centres are needed in {dim}D"));
        }
        let n = nc + np;
        let mut a = vec![0.0f64; n * n];
        for i in 0..nc {
            for j in 0..nc {
                a[i * n + j] = wendland_c2(norm(sub(centres[i], centres[j])), radius);
            }
            a[i * n + nc] = 1.0;
            a[nc * n + i] = 1.0;
            for d in 0..dim {
                a[i * n + nc + 1 + d] = centres[i][d];
                a[(nc + 1 + d) * n + i] = centres[i][d];
            }
        }
        let lu = DenseLu::factor(n, a)?;
        let mut gamma = vec![[0.0; 3]; nc];
        let mut poly = [[0.0; 4]; 3];
        for c in 0..dim {
            let mut rhs = vec![0.0; n];
            for i in 0..nc {
                rhs[i] = disp[i][c];
            }
            let x = lu.solve(&rhs);
            for i in 0..nc {
                gamma[i][c] = x[i];
            }
            for k in 0..np {
                poly[c][k] = x[nc + k];
            }
        }
        Ok(RbfMorph { dim, radius, centres: centres.to_vec(), gamma, poly })
    }

    /// Greedy centre selection (Rendall & Allen 2009): fits the displacements `disp` of the points
    /// `pts` with a subset of them as centres, adding the worst-interpolated point until the largest
    /// error is below `tol` [m] or `max_centres` centres are used. Returns the interpolant and the
    /// indices (into `pts`) of the selected centres.
    pub fn fit_greedy(
        pts: &[V3],
        disp: &[V3],
        radius: f64,
        dim: usize,
        tol: f64,
        max_centres: usize,
    ) -> Result<(RbfMorph, Vec<usize>), String> {
        let n = pts.len();
        if n != disp.len() {
            return Err("RBF: number of points and displacements differ".into());
        }
        if n <= dim + 1 {
            let m = RbfMorph::fit(pts, disp, radius, dim)?;
            return Ok((m, (0..n).collect()));
        }
        // seeds: the largest displacement and the extreme points along every axis (non-degenerate polynomial)
        let mut sel: Vec<usize> = Vec::new();
        let push = |i: usize, sel: &mut Vec<usize>| {
            if !sel.contains(&i) {
                sel.push(i);
            }
        };
        let imax = (0..n)
            .max_by(|&a, &b| norm(disp[a]).partial_cmp(&norm(disp[b])).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or(0);
        push(imax, &mut sel);
        for d in 0..dim {
            let lo = (0..n)
                .min_by(|&a, &b| pts[a][d].partial_cmp(&pts[b][d]).unwrap_or(std::cmp::Ordering::Equal))
                .unwrap_or(0);
            let hi = (0..n)
                .max_by(|&a, &b| pts[a][d].partial_cmp(&pts[b][d]).unwrap_or(std::cmp::Ordering::Equal))
                .unwrap_or(0);
            push(lo, &mut sel);
            push(hi, &mut sel);
        }
        // the linear polynomial needs an affinely independent seed set (non-collinear in 2D, non-coplanar
        // in 3D). The axis extremes can coincide (a rectangle's corners, a rigid motion whose largest
        // displacement sits at a corner), leaving fewer than dim + 1 distinct seeds, so build an
        // independent set explicitly: the first seed, the point farthest from it, the point farthest from
        // that line and, in 3D, the point farthest from that plane. Only the first `dim` coordinates count.
        let pd = |p: V3| -> V3 { if dim == 2 { [p[0], p[1], 0.0] } else { p } };
        let farthest = |dist: &dyn Fn(V3) -> f64| {
            (0..n)
                .max_by(|&i, &j| dist(pd(pts[i])).partial_cmp(&dist(pd(pts[j]))).unwrap_or(std::cmp::Ordering::Equal))
                .unwrap_or(0)
        };
        let a = pd(pts[sel[0]]);
        let ib = farthest(&|p| norm(sub(p, a)));
        push(ib, &mut sel);
        let b = pd(pts[ib]);
        let ab = sub(b, a);
        let ic = farthest(&|p| norm(cross(ab, sub(p, a))));
        push(ic, &mut sel);
        if dim == 3 {
            let nrm = cross(ab, sub(pd(pts[ic]), a));
            let id = farthest(&|p| dot(sub(p, a), nrm).abs());
            push(id, &mut sel);
        }
        let max_centres = max_centres.max(sel.len()).min(n);
        loop {
            let c: Vec<V3> = sel.iter().map(|&i| pts[i]).collect();
            let dd: Vec<V3> = sel.iter().map(|&i| disp[i]).collect();
            let m = RbfMorph::fit(&c, &dd, radius, dim)?;
            if sel.len() >= max_centres {
                return Ok((m, sel));
            }
            // errors at all points; add the worst ones (a batch on large sets)
            let mut err: Vec<(f64, usize)> = (0..n).map(|i| (norm(sub(m.eval(pts[i]), disp[i])), i)).collect();
            err.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            if err[0].0 <= tol {
                return Ok((m, sel));
            }
            let batch = (sel.len() / 20).max(1);
            let mut added = 0;
            for &(e, i) in &err {
                if added >= batch || sel.len() >= max_centres || e <= tol {
                    break;
                }
                if !sel.contains(&i) {
                    // keep a batch spread out: skip points within R/4 of a point added in this batch
                    let close = sel[sel.len() - added..].iter().any(|&j| norm(sub(pts[i], pts[j])) < 0.25 * radius);
                    if added > 0 && close {
                        continue;
                    }
                    sel.push(i);
                    added += 1;
                }
            }
            if added == 0 {
                return Ok((m, sel));
            }
        }
    }

    /// Displacement at x [m].
    pub fn eval(&self, x: V3) -> V3 {
        let mut s = [0.0; 3];
        for c in 0..self.dim {
            let p = &self.poly[c];
            s[c] = p[0] + p[1] * x[0] + p[2] * x[1] + if self.dim == 3 { p[3] * x[2] } else { 0.0 };
        }
        let r2 = self.radius * self.radius;
        for (cj, g) in self.centres.iter().zip(&self.gamma) {
            let d = sub(x, *cj);
            let dd = dot(d, d);
            if dd >= r2 {
                continue;
            }
            let ph = wendland_c2(dd.sqrt(), self.radius);
            for c in 0..self.dim {
                s[c] += g[c] * ph;
            }
        }
        s
    }

    /// Displacements of many points.
    pub fn apply(&self, pts: &[V3]) -> Vec<V3> {
        pts.iter().map(|&x| self.eval(x)).collect()
    }
}

/// Mesh nodes on the boundary faces, sorted.
pub fn boundary_nodes(mesh: &Mesh) -> Vec<usize> {
    let mut v: Vec<usize> =
        (mesh.n_internal..mesh.n_faces()).flat_map(|f| mesh.face_nodes[f].iter().copied()).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// Mesh nodes of the faces of the named patches, sorted.
pub fn patch_nodes(mesh: &Mesh, names: &[&str]) -> Vec<usize> {
    let mut v: Vec<usize> = Vec::new();
    for p in &mesh.patches {
        if names.iter().any(|n| *n == p.name) {
            for f in p.faces() {
                v.extend(mesh.face_nodes[f].iter().copied());
            }
        }
    }
    v.sort_unstable();
    v.dedup();
    v
}

/// Morphs all mesh points: the boundary nodes `nodes` move by `disp` [m] (every other boundary
/// node of the mesh is held fixed), the interior follows the RBF interpolant. With `greedy_tol`
/// the centres are reduced greedily to that error [m] (at most `max_centres`). Returns the moved
/// points and the interpolant.
pub fn morph_points(
    mesh: &Mesh,
    nodes: &[usize],
    disp: &[V3],
    radius: f64,
    greedy_tol: Option<f64>,
    max_centres: usize,
) -> Result<(Vec<V3>, RbfMorph), String> {
    if nodes.len() != disp.len() {
        return Err("morph: number of nodes and displacements differ".into());
    }
    let mut dmap: HashMap<usize, V3> = HashMap::new();
    for (&n, &d) in nodes.iter().zip(disp) {
        dmap.insert(n, d);
    }
    let bn = boundary_nodes(mesh);
    let mut all: Vec<usize> = bn.clone();
    all.extend_from_slice(nodes);
    all.sort_unstable();
    all.dedup();
    let pts: Vec<V3> = all.iter().map(|&i| mesh.points[i]).collect();
    let dd: Vec<V3> = all.iter().map(|&i| dmap.get(&i).copied().unwrap_or([0.0; 3])).collect();
    let m = match greedy_tol {
        Some(tol) => RbfMorph::fit_greedy(&pts, &dd, radius, mesh.dim, tol, max_centres)?.0,
        None => RbfMorph::fit(&pts, &dd, radius, mesh.dim)?,
    };
    let mut out: Vec<V3> = mesh.points.iter().map(|&x| add(x, m.eval(x))).collect();
    // boundary nodes take their prescribed displacement exactly
    for (k, &i) in all.iter().enumerate() {
        out[i] = add(mesh.points[i], dd[k]);
    }
    if mesh.dim == 2 {
        for p in out.iter_mut() {
            p[2] = 0.0;
        }
    }
    Ok((out, m))
}

/// Quality of a morphed mesh.
#[derive(Clone, Copy, Debug)]
pub struct MeshQuality {
    /// cells whose signed volume changed sign or vanished
    pub inverted: usize,
    /// smallest ratio new / old cell volume
    pub min_volume_ratio: f64,
    /// largest ratio new / old cell volume
    pub max_volume_ratio: f64,
    /// largest angle between the owner–neighbour vector and the face normal [deg]
    pub max_nonorth_deg: f64,
}

impl MeshQuality {
    /// No inverted cell, volume ratios within [1/r, r], non-orthogonality below `max_deg`.
    pub fn acceptable(&self, r: f64, max_deg: f64) -> bool {
        self.inverted == 0
            && self.min_volume_ratio > 1.0 / r
            && self.max_volume_ratio < r
            && self.max_nonorth_deg < max_deg
    }
}

fn face_area_center(mesh: &Mesh, pts: &[V3], f: usize) -> (V3, V3) {
    let nodes = &mesh.face_nodes[f];
    if mesh.dim == 2 {
        let a = pts[nodes[0]];
        let b = pts[nodes[1]];
        let t = sub(b, a);
        (scale([t[1], -t[0], 0.0], mesh.depth), scale(add(a, b), 0.5))
    } else {
        let p: Vec<V3> = nodes.iter().map(|&i| pts[i]).collect();
        polygon_area_center(&p)
    }
}

/// Area vector and centroid of a polygon (triangle fan about the vertex mean); the same arithmetic as
/// the mesh builder, so that face centres of a rebuilt mesh match bit for bit.
fn polygon_area_center(pts: &[V3]) -> (V3, V3) {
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

/// Signed cell volumes and centroids on the points `pts` (orientation from the mesh's own face
/// vectors, so that a valid cell has a positive volume).
fn signed_cells(mesh: &Mesh, pts: &[V3]) -> (Vec<f64>, Vec<V3>) {
    let nc = mesh.n_cells();
    // orientation of each face's node order relative to the stored (out-of-owner) area vector
    let sgn: Vec<f64> = (0..mesh.n_faces())
        .map(|f| {
            let (s, _) = face_area_center(mesh, &mesh.points, f);
            if dot(s, mesh.sf[f]) >= 0.0 { 1.0 } else { -1.0 }
        })
        .collect();
    let mut c0 = vec![[0.0; 3]; nc];
    for (c, nodes) in mesh.cell_nodes.iter().enumerate() {
        let mut s = [0.0; 3];
        for &i in nodes {
            s = add(s, pts[i]);
        }
        c0[c] = scale(s, 1.0 / nodes.len().max(1) as f64);
    }
    let mut vol = vec![0.0; nc];
    let mut cw = vec![[0.0; 3]; nc];
    for f in 0..mesh.n_faces() {
        let (s, fc) = face_area_center(mesh, pts, f);
        let s = scale(s, sgn[f]);
        let o = mesh.owner[f];
        let pv = dot(s, sub(fc, c0[o])) / if mesh.dim == 2 { 2.0 } else { 3.0 };
        let pc = add(c0[o], scale(sub(fc, c0[o]), if mesh.dim == 2 { 2.0 / 3.0 } else { 0.75 }));
        vol[o] += pv;
        cw[o] = add(cw[o], scale(pc, pv));
        if f < mesh.n_internal {
            let nb = mesh.neighbour[f];
            let pv = -dot(s, sub(fc, c0[nb])) / if mesh.dim == 2 { 2.0 } else { 3.0 };
            let pc = add(c0[nb], scale(sub(fc, c0[nb]), if mesh.dim == 2 { 2.0 / 3.0 } else { 0.75 }));
            vol[nb] += pv;
            cw[nb] = add(cw[nb], scale(pc, pv));
        }
    }
    let cen: Vec<V3> =
        (0..nc).map(|c| if vol[c].abs() > 1e-300 { scale(cw[c], 1.0 / vol[c]) } else { c0[c] }).collect();
    (vol, cen)
}

/// Quality of the mesh on the moved points `pts` relative to the original mesh.
pub fn quality(mesh: &Mesh, pts: &[V3]) -> MeshQuality {
    let (v0, _) = signed_cells(mesh, &mesh.points);
    let (v1, cen) = signed_cells(mesh, pts);
    let mut q =
        MeshQuality { inverted: 0, min_volume_ratio: f64::INFINITY, max_volume_ratio: 0.0, max_nonorth_deg: 0.0 };
    for c in 0..mesh.n_cells() {
        let r = v1[c] / v0[c].abs().max(1e-300) * v0[c].signum();
        if !(r > 1e-12) {
            q.inverted += 1;
        }
        q.min_volume_ratio = q.min_volume_ratio.min(r);
        q.max_volume_ratio = q.max_volume_ratio.max(r);
    }
    for f in 0..mesh.n_internal {
        // periodic faces: the shift is a rigid translation, unchanged by a morph that keeps the periodic patches
        let (s, _) = face_area_center(mesh, pts, f);
        let (s0, _) = face_area_center(mesh, &mesh.points, f);
        let s = if dot(s0, mesh.sf[f]) >= 0.0 { s } else { scale(s, -1.0) };
        let d = sub(add(cen[mesh.neighbour[f]], mesh.nb_shift[f]), cen[mesh.owner[f]]);
        let cosang = dot(d, s) / (norm(d) * norm(s)).max(1e-300);
        q.max_nonorth_deg = q.max_nonorth_deg.max(cosang.clamp(-1.0, 1.0).acos().to_degrees());
    }
    q
}

/// Finite-volume mesh with the same cells, faces and patches on the moved points `pts`. Internal
/// faces keep their order; boundary faces keep their patch. Returns the mesh and, for every face of
/// the new mesh, the index of the same face in `mesh` (identity in 2D and on most 3D meshes).
/// Meshes with periodic patches are not supported (their patches no longer exist in `mesh`).
pub fn rebuild(mesh: &Mesh, pts: &[V3]) -> Result<(Mesh, Vec<usize>), String> {
    if pts.len() != mesh.points.len() {
        return Err("rebuild: point count differs from the mesh".into());
    }
    if mesh.nb_shift.iter().any(|s| s[0] != 0.0 || s[1] != 0.0 || s[2] != 0.0) {
        return Err("rebuild: meshes with periodic patches are not supported".into());
    }
    let mut b = MeshBuilder::new(mesh.dim, mesh.depth);
    b.points = pts.to_vec();
    if mesh.dim == 2 {
        b.cells = mesh.cell_nodes.iter().map(|n| CellShape::Polygon(n.clone())).collect();
    } else {
        let mut faces: Vec<Vec<Vec<usize>>> = vec![Vec::new(); mesh.n_cells()];
        for f in 0..mesh.n_faces() {
            faces[mesh.owner[f]].push(mesh.face_nodes[f].clone());
            if f < mesh.n_internal {
                let mut r = mesh.face_nodes[f].clone();
                r.reverse();
                faces[mesh.neighbour[f]].push(r);
            }
        }
        b.cells = faces.into_iter().map(CellShape::Poly).collect();
    }
    // patch of every boundary face, keyed by the bit pattern of the new face centre
    let key = |c: V3| [c[0].to_bits(), c[1].to_bits(), c[2].to_bits()];
    let mut by_centre: HashMap<[u64; 3], String> = HashMap::new();
    let mut centres: Vec<(V3, String)> = Vec::new();
    for p in &mesh.patches {
        for f in p.faces() {
            let (_, c) = face_area_center(mesh, pts, f);
            by_centre.insert(key(c), p.name.clone());
            centres.push((c, p.name.clone()));
        }
    }
    let classify = move |c: V3, _n: V3| -> String {
        if let Some(n) = by_centre.get(&key(c)) {
            return n.clone();
        }
        let mut best = (f64::INFINITY, String::new());
        for (x, n) in &centres {
            let d = norm(sub(*x, c));
            if d < best.0 {
                best = (d, n.clone());
            }
        }
        best.1
    };
    let m = b.build(&classify, &[])?;
    // The builder numbers the points in the order the cells first use them, which differs from `pts`
    // for polyhedral cells: map every new point back to its index in `pts` through its (copied, bit
    // identical) coordinates.
    let by_point: HashMap<[u64; 3], usize> = pts.iter().enumerate().map(|(i, &p)| (key(p), i)).collect();
    let to_old = m
        .points
        .iter()
        .map(|&p| {
            by_point
                .get(&key(p))
                .copied()
                .ok_or_else(|| "rebuild: a point of the rebuilt mesh is not one of the moved points".to_string())
        })
        .collect::<Result<Vec<usize>, String>>()?;
    // face correspondence by node set
    let mut old: HashMap<Vec<usize>, usize> = HashMap::new();
    for f in 0..mesh.n_faces() {
        let mut k = mesh.face_nodes[f].clone();
        k.sort_unstable();
        old.insert(k, f);
    }
    let mut map = Vec::with_capacity(m.n_faces());
    for f in 0..m.n_faces() {
        let mut k: Vec<usize> = m.face_nodes[f].iter().map(|&i| to_old[i]).collect();
        k.sort_unstable();
        map.push(
            *old.get(&k)
                .ok_or_else(|| format!("rebuild: face {f} (nodes {k:?}) has no counterpart in the original mesh"))?,
        );
    }
    Ok((m, map))
}

/// Gradient of a function J of all mesh points with respect to the displacements of the boundary
/// nodes, through the full RBF morph of [`morph_points`] (every boundary node a centre, no greedy
/// reduction): dJ/dδ_b = ∂J/∂x_b + Σ_i ∂J/∂x_i ∂x_i/∂δ_b over the interior nodes i. Since the morph
/// is linear in δ, this is exact: with the symmetric RBF matrix A and the evaluation rows e_i,
/// Σ_i g_i ∂x_i/∂δ = A⁻¹ Σ_i g_i e_i. `dj_dx`: dJ/dx per mesh point. Returns (node, dJ/dδ) for every
/// boundary node; a shape-optimisation step moves the design nodes along −dJ/dδ (projected onto
/// the allowed motion) and morphs again.
pub fn morph_gradient(mesh: &Mesh, radius: f64, dj_dx: &[V3]) -> Result<Vec<(usize, V3)>, String> {
    let dim = mesh.dim;
    let bn = boundary_nodes(mesh);
    let nc = bn.len();
    let np = dim + 1;
    let n = nc + np;
    if nc < np {
        return Err("morph gradient: too few boundary nodes".into());
    }
    let c: Vec<V3> = bn.iter().map(|&i| mesh.points[i]).collect();
    let mut a = vec![0.0f64; n * n];
    for i in 0..nc {
        for j in 0..nc {
            a[i * n + j] = wendland_c2(norm(sub(c[i], c[j])), radius);
        }
        a[i * n + nc] = 1.0;
        a[nc * n + i] = 1.0;
        for d in 0..dim {
            a[i * n + nc + 1 + d] = c[i][d];
            a[(nc + 1 + d) * n + i] = c[i][d];
        }
    }
    let lu = DenseLu::factor(n, a)?;
    let mut is_b = vec![false; mesh.points.len()];
    for &i in &bn {
        is_b[i] = true;
    }
    let mut out: Vec<(usize, V3)> =
        bn.iter().map(|&i| (i, [dj_dx[i][0], dj_dx[i][1], if dim == 3 { dj_dx[i][2] } else { 0.0 }])).collect();
    let r2 = radius * radius;
    for comp in 0..dim {
        let mut r = vec![0.0; n];
        for (i, x) in mesh.points.iter().enumerate() {
            if is_b[i] {
                continue;
            }
            let g = dj_dx[i][comp];
            if g == 0.0 {
                continue;
            }
            for (j, cj) in c.iter().enumerate() {
                let d = sub(*x, *cj);
                let dd = dot(d, d);
                if dd < r2 {
                    r[j] += g * wendland_c2(dd.sqrt(), radius);
                }
            }
            r[nc] += g;
            for d in 0..dim {
                r[nc + 1 + d] += g * x[d];
            }
        }
        let z = lu.solve(&r);
        for (k, o) in out.iter_mut().enumerate() {
            o.1[comp] += z[k];
        }
    }
    Ok(out)
}

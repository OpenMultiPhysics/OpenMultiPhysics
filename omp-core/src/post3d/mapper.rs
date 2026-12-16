//! Field mapping between non-matching tetrahedral meshes and surface meshes.
//!
//! # Methods
//!
//! * **Nearest** — value of the nearest source node.
//! * **Consistent** — shape-function interpolation: the target point is located in a source tet
//!   (AABB tree + barycentric coordinates) and the P1 field is evaluated there. Reproduces linear
//!   fields exactly; not conservative. Points outside the source mesh use the nearest node.
//! * **Conservative (supermesh)** — the exact intersection of every source tet with every target
//!   tet is computed (`clip::intersect_tets`), the pieces fill the supermesh. For a source field
//!   $f_s$ (P1) the target load vector is
//!   $$b_a = \sum_{i,j} \int_{T_i\cap T_j} \phi^t_a\, f_s\, dV,\qquad \sum_a b_a = \int f_s\,dV$$
//!   (the integrals of products of two linear functions over a tet are exact:
//!   $\int g h = \frac{V}{20}(\sum g_k \sum h_k + \sum g_k h_k)$). The target field is either the
//!   lumped projection $u_a = b_a / \int\phi_a$ (positive, monotone) or the L2 projection
//!   $M u = b$ (CG on the consistent mass matrix, followed by a constant correction that makes
//!   $\int u_h = \int f_s$ hold to round-off). Both conserve the integral; the L2 projection also
//!   reproduces target-space fields (so linear fields) exactly.
//! * **Cell fields** (piecewise constant per tet) map with $q_j = \sum_i V_{ij} q_i / \sum_i V_{ij}$.
//! * **Surface fluxes** — triangle-triangle overlap polygons between two surface meshes (clip of
//!   the projected target triangle against the source triangle in the source plane), source
//!   normalised: $F_a = \sum_i \frac{A_i}{\sum_j A_{ij}} \sum_j \int_{A_{ij}} \phi^t_a q_s\, dA$.
//!   For a fully covered source the total flux / force $\int q\,dA$ is preserved to round-off.
//!
//! The supermesh construction and the local Galerkin (L2) projection follow P. E. Farrell, M. D. Piggott, C. C. Pain,
//! G. J. Gorman, C. R. Wilson, "Conservative interpolation between unstructured meshes via supermesh construction",
//! Comput. Methods Appl. Mech. Eng. 198 (2009) 2632-2642, and P. E. Farrell, J. R. Maddison, "Conservative
//! interpolation between volume meshes by local Galerkin projection", Comput. Methods Appl. Mech. Eng. 200 (2011)
//! 89-100.
//!
//! Units are those of the mapped field. Integrals are over the mesh volume [m³] or area [m²], so a
//! heat flux density [W/m²] gives nodal powers [W], a pressure [Pa] nodal forces [N].

use super::clip::intersect_tets;
use super::rbf::{Kernel, Poly, RbfInterpolator};
use super::{BaryMap, Bvh, TetMesh, V3, add, cross, dot, norm, scale, signed_volume, sub, tet_boxes};
use rayon::prelude::*;

// ----------------------------------------------------------------------------------- nearest / consistent

/// Index of the nearest node of `nodes` for every point of `pts`.
pub fn nearest_nodes(nodes: &[V3], pts: &[V3]) -> Vec<u32> {
    let boxes: Vec<(V3, V3)> = nodes.iter().map(|p| (*p, *p)).collect();
    let bvh = Bvh::build(&boxes);
    let dist = |i: u32, x: V3| norm(sub(nodes[i as usize], x));
    pts.par_iter().map(|p| bvh.nearest(*p, &dist).map(|r| r.0).unwrap_or(0)).collect()
}

/// Located target points: tet and barycentric coordinates, or the nearest source node.
#[derive(Clone, Debug)]
pub struct InterpMap {
    pub loc: Vec<Option<(u32, [f64; 4])>>,
    pub nearest: Vec<u32>,
}

impl InterpMap {
    /// Locates every point of `pts` in `src`.
    pub fn build(src: &TetMesh, pts: &[V3]) -> InterpMap {
        let locator = super::TetLocator::new(src);
        let loc: Vec<Option<(u32, [f64; 4])>> =
            pts.par_iter().map(|p| locator.locate(*p).map(|(e, l)| (e as u32, l))).collect();
        let outside: Vec<usize> = (0..pts.len()).filter(|&i| loc[i].is_none()).collect();
        let mut nearest = vec![0u32; pts.len()];
        if !outside.is_empty() {
            let q: Vec<V3> = outside.iter().map(|&i| pts[i]).collect();
            let nn = nearest_nodes(&src.nodes, &q);
            for (k, &i) in outside.iter().enumerate() {
                nearest[i] = nn[k];
            }
        }
        InterpMap { loc, nearest }
    }

    pub fn n_outside(&self) -> usize {
        self.loc.iter().filter(|l| l.is_none()).count()
    }

    /// Interpolates the nodal field `f` of the source mesh.
    pub fn apply(&self, src: &TetMesh, f: &[f64]) -> Vec<f64> {
        (0..self.loc.len())
            .map(|i| match &self.loc[i] {
                Some((e, l)) => {
                    let t = src.tets[*e as usize];
                    l[0] * f[t[0] as usize]
                        + l[1] * f[t[1] as usize]
                        + l[2] * f[t[2] as usize]
                        + l[3] * f[t[3] as usize]
                }
                None => f[self.nearest[i] as usize],
            })
            .collect()
    }
}

// ------------------------------------------------------------------------------------------- supermesh

/// Intersection of two tetrahedral meshes: every overlapping (source tet, target tet) pair with the
/// tetrahedra that fill the overlap.
#[derive(Clone, Debug)]
pub struct Supermesh {
    pub pairs: Vec<(u32, u32)>,
    pub vols: Vec<f64>,
    piece_off: Vec<usize>,
    pieces: Vec<[V3; 4]>,
    pub src_vol: Vec<f64>,
    pub dst_vol: Vec<f64>,
}

impl Supermesh {
    /// Builds the supermesh with an AABB tree over the target tets (parallel over source tets).
    pub fn build(src: &TetMesh, dst: &TetMesh) -> Supermesh {
        let dboxes = tet_boxes(dst, 0.0);
        let sboxes = tet_boxes(src, 0.0);
        let bvh = Bvh::build(&dboxes);
        let per: Vec<Vec<(u32, Vec<[V3; 4]>)>> = (0..src.n_tets())
            .into_par_iter()
            .map(|i| {
                let sp = src.tet_points(i);
                let mut cand: Vec<u32> = Vec::new();
                bvh.query_box(sboxes[i].0, sboxes[i].1, &dboxes, &mut cand);
                cand.sort_unstable();
                let mut res: Vec<(u32, Vec<[V3; 4]>)> = Vec::new();
                for j in cand {
                    let dp = dst.tet_points(j as usize);
                    let pc = intersect_tets(&sp, &dp);
                    if !pc.is_empty() {
                        res.push((j, pc));
                    }
                }
                res
            })
            .collect();
        let mut pairs = Vec::new();
        let mut vols = Vec::new();
        let mut piece_off = vec![0usize];
        let mut pieces: Vec<[V3; 4]> = Vec::new();
        for (i, v) in per.into_iter().enumerate() {
            for (j, pc) in v {
                let vol: f64 = pc.iter().map(|t| signed_volume(t[0], t[1], t[2], t[3]).abs()).sum();
                pairs.push((i as u32, j));
                vols.push(vol);
                pieces.extend(pc);
                piece_off.push(pieces.len());
            }
        }
        Supermesh { pairs, vols, piece_off, pieces, src_vol: src.volumes(), dst_vol: dst.volumes() }
    }

    pub fn n_pairs(&self) -> usize {
        self.pairs.len()
    }

    /// Volume of the supermesh (sum of all overlaps).
    pub fn volume(&self) -> f64 {
        self.vols.iter().sum()
    }

    /// Volume of every source tet covered by the target mesh.
    pub fn covered_src(&self) -> Vec<f64> {
        let mut c = vec![0.0; self.src_vol.len()];
        for (p, v) in self.pairs.iter().zip(&self.vols) {
            c[p.0 as usize] += v;
        }
        c
    }

    /// Volume of every target tet covered by the source mesh.
    pub fn covered_dst(&self) -> Vec<f64> {
        let mut c = vec![0.0; self.dst_vol.len()];
        for (p, v) in self.pairs.iter().zip(&self.vols) {
            c[p.1 as usize] += v;
        }
        c
    }

    /// Source volume not covered by the target mesh.
    pub fn uncovered_src_volume(&self) -> f64 {
        let c = self.covered_src();
        c.iter().zip(&self.src_vol).map(|(c, v)| (v - c).max(0.0)).sum()
    }

    /// Target volume not covered by the source mesh.
    pub fn uncovered_dst_volume(&self) -> f64 {
        let c = self.covered_dst();
        c.iter().zip(&self.dst_vol).map(|(c, v)| (v - c).max(0.0)).sum()
    }

    fn pieces_of(&self, p: usize) -> &[[V3; 4]] {
        &self.pieces[self.piece_off[p]..self.piece_off[p + 1]]
    }

    /// Conservative map of a cell field (constant per tet): `q_j = sum_i V_ij q_i / sum_i V_ij`.
    /// Target cells without overlap get `fill`.
    pub fn map_cell(&self, q_src: &[f64], fill: f64) -> Vec<f64> {
        let n = self.dst_vol.len();
        let mut num = vec![0.0; n];
        let mut den = vec![0.0; n];
        for (p, v) in self.pairs.iter().zip(&self.vols) {
            num[p.1 as usize] += v * q_src[p.0 as usize];
            den[p.1 as usize] += v;
        }
        (0..n).map(|j| if den[j] > 0.0 { num[j] / den[j] } else { fill }).collect()
    }

    /// Load vector `b_a = int phi_a f_s dV` of the P1 source field `f` over the target nodes, and the
    /// covered nodal weights `c_a = int_covered phi_a dV`.
    pub fn nodal_load(&self, src: &TetMesh, dst: &TetMesh, f: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut b = vec![0.0; dst.n_nodes()];
        let mut c = vec![0.0; dst.n_nodes()];
        for (pi, &(i, j)) in self.pairs.iter().enumerate() {
            let sm = BaryMap::new(&src.tet_points(i as usize));
            let dm = BaryMap::new(&dst.tet_points(j as usize));
            let st = src.tets[i as usize];
            let dt = dst.tets[j as usize];
            let fv = [f[st[0] as usize], f[st[1] as usize], f[st[2] as usize], f[st[3] as usize]];
            for piece in self.pieces_of(pi) {
                let vol = signed_volume(piece[0], piece[1], piece[2], piece[3]).abs();
                let mut fk = [0.0; 4];
                let mut ld = [[0.0; 4]; 4];
                for k in 0..4 {
                    let ls = sm.eval(piece[k]);
                    fk[k] = ls[0] * fv[0] + ls[1] * fv[1] + ls[2] * fv[2] + ls[3] * fv[3];
                    ld[k] = dm.eval(piece[k]);
                }
                let sumf: f64 = fk.iter().sum();
                for a in 0..4 {
                    let sg: f64 = (0..4).map(|k| ld[k][a]).sum();
                    let sgf: f64 = (0..4).map(|k| ld[k][a] * fk[k]).sum();
                    b[dt[a] as usize] += vol / 20.0 * (sg * sumf + sgf);
                    c[dt[a] as usize] += vol / 4.0 * sg;
                }
            }
        }
        (b, c)
    }

    /// Lumped conservative projection of a P1 field onto the target nodes: `u_a = b_a / c_a`.
    pub fn map_nodal_lumped(&self, src: &TetMesh, dst: &TetMesh, f: &[f64]) -> Vec<f64> {
        let (b, c) = self.nodal_load(src, dst, f);
        (0..b.len()).map(|a| if c[a] > 0.0 { b[a] / c[a] } else { 0.0 }).collect()
    }

    /// L2 (Galerkin) projection of a P1 field onto the target nodes, conservative to round-off.
    pub fn map_nodal_l2(&self, src: &TetMesh, dst: &TetMesh, f: &[f64]) -> Vec<f64> {
        let (b, c) = self.nodal_load(src, dst, f);
        let rows = mass_rows(dst);
        let mut u = cg_solve(&rows, &b, 1e-15, 4000);
        // constant correction over the covered nodes so that sum c_a u_a = sum b_a exactly
        let sb: f64 = b.iter().sum();
        let su: f64 = c.iter().zip(&u).map(|(c, u)| c * u).sum();
        let sc: f64 = c.iter().sum();
        if sc > 0.0 {
            let d = (sb - su) / sc;
            for a in 0..u.len() {
                if c[a] > 0.0 {
                    u[a] += d;
                }
            }
        }
        u
    }
}

/// Rows of the consistent P1 mass matrix `M_ab = int phi_a phi_b dV` as sorted `(col, value)` lists.
fn mass_rows(m: &TetMesh) -> Vec<Vec<(u32, f64)>> {
    let vol = m.volumes();
    let mut rows: Vec<Vec<(u32, f64)>> = vec![Vec::new(); m.n_nodes()];
    for (e, t) in m.tets.iter().enumerate() {
        for a in 0..4 {
            for b in 0..4 {
                let v = vol[e] / 20.0 * if a == b { 2.0 } else { 1.0 };
                rows[t[a] as usize].push((t[b], v));
            }
        }
    }
    for r in rows.iter_mut() {
        r.sort_by_key(|x| x.0);
        let mut merged: Vec<(u32, f64)> = Vec::with_capacity(r.len());
        for &(c, v) in r.iter() {
            match merged.last_mut() {
                Some(last) if last.0 == c => last.1 += v,
                _ => merged.push((c, v)),
            }
        }
        *r = merged;
    }
    rows
}

/// Jacobi preconditioned conjugate gradients for the SPD matrix given by its rows.
fn cg_solve(rows: &[Vec<(u32, f64)>], b: &[f64], tol: f64, max_it: usize) -> Vec<f64> {
    let n = b.len();
    let diag: Vec<f64> = rows
        .iter()
        .enumerate()
        .map(|(i, r)| r.iter().find(|x| x.0 as usize == i).map(|x| x.1).unwrap_or(1.0))
        .collect();
    let mut x = vec![0.0; n];
    let mut r = b.to_vec();
    let bnorm = b.iter().map(|v| v * v).sum::<f64>().sqrt();
    if bnorm == 0.0 {
        return x;
    }
    let mut z: Vec<f64> = (0..n).map(|i| r[i] / diag[i]).collect();
    let mut p = z.clone();
    let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
    for _ in 0..max_it {
        let ap: Vec<f64> = rows.iter().map(|row| row.iter().map(|&(c, v)| v * p[c as usize]).sum::<f64>()).collect();
        let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
        if !(pap > 0.0) {
            break;
        }
        let alpha = rz / pap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let rn = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        if rn <= tol * bnorm {
            break;
        }
        for i in 0..n {
            z[i] = r[i] / diag[i];
        }
        let rz_new: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        let beta = rz_new / rz;
        rz = rz_new;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
    }
    x
}

// ----------------------------------------------------------------------------------------- facade

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapMethod {
    Nearest,
    Consistent,
    ConservativeLumped,
    ConservativeL2,
    Rbf,
}

impl MapMethod {
    pub fn parse(s: &str) -> Option<MapMethod> {
        match s.to_ascii_lowercase().as_str() {
            "nearest" => Some(MapMethod::Nearest),
            "consistent" | "interpolate" | "shape" => Some(MapMethod::Consistent),
            "conservative" | "conservative_l2" | "l2" => Some(MapMethod::ConservativeL2),
            "conservative_lumped" | "lumped" => Some(MapMethod::ConservativeLumped),
            "rbf" => Some(MapMethod::Rbf),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            MapMethod::Nearest => "nearest",
            MapMethod::Consistent => "consistent",
            MapMethod::ConservativeLumped => "conservative_lumped",
            MapMethod::ConservativeL2 => "conservative_l2",
            MapMethod::Rbf => "rbf",
        }
    }
}

/// Result of [`map_nodal`].
#[derive(Clone, Debug)]
pub struct MapReport {
    pub values: Vec<f64>,
    pub method: MapMethod,
    /// target nodes outside the source mesh (consistent / nearest methods)
    pub n_outside: usize,
    /// `int f dV` of the source and of the mapped field
    pub integral_src: f64,
    pub integral_dst: f64,
    /// `|integral_dst - integral_src| / max(|integral_src|, tiny)`
    pub rel_conservation_error: f64,
    pub uncovered_src_volume: f64,
    pub uncovered_dst_volume: f64,
}

/// Maps the nodal field `f` of `src` onto the nodes of `dst`. `rbf_radius` is the Wendland C2
/// support radius of the RBF method (default: 6 times the mean node spacing of the source).
pub fn map_nodal(
    src: &TetMesh,
    f: &[f64],
    dst: &TetMesh,
    method: MapMethod,
    rbf_radius: Option<f64>,
) -> Result<MapReport, String> {
    if f.len() != src.n_nodes() {
        return Err(format!("field has {} values, source mesh {} nodes", f.len(), src.n_nodes()));
    }
    let mut n_outside = 0usize;
    let (mut unc_s, mut unc_d) = (0.0, 0.0);
    let values: Vec<f64> = match method {
        MapMethod::Nearest => {
            let nn = nearest_nodes(&src.nodes, &dst.nodes);
            nn.iter().map(|&i| f[i as usize]).collect()
        }
        MapMethod::Consistent => {
            let im = InterpMap::build(src, &dst.nodes);
            n_outside = im.n_outside();
            im.apply(src, f)
        }
        MapMethod::ConservativeLumped | MapMethod::ConservativeL2 => {
            let sm = Supermesh::build(src, dst);
            unc_s = sm.uncovered_src_volume();
            unc_d = sm.uncovered_dst_volume();
            if method == MapMethod::ConservativeLumped {
                sm.map_nodal_lumped(src, dst, f)
            } else {
                sm.map_nodal_l2(src, dst, f)
            }
        }
        MapMethod::Rbf => {
            let n = src.n_nodes();
            let h = (src.volume() / n.max(1) as f64).cbrt();
            let radius = rbf_radius.unwrap_or(6.0 * h);
            let rbf = RbfInterpolator::fit(&src.nodes, &[f.to_vec()], Kernel::WendlandC2, radius, Poly::Linear)?;
            dst.nodes.par_iter().map(|p| rbf.eval_scalar(*p)).collect()
        }
    };
    let integral_src = src.integrate_nodal(f);
    let integral_dst = dst.integrate_nodal(&values);
    let rel = (integral_dst - integral_src).abs() / integral_src.abs().max(1e-300);
    Ok(MapReport {
        values,
        method,
        n_outside,
        integral_src,
        integral_dst,
        rel_conservation_error: rel,
        uncovered_src_volume: unc_s,
        uncovered_dst_volume: unc_d,
    })
}

/// Maps a nodal vector field component by component.
pub fn map_nodal_vec(
    src: &TetMesh,
    f: &[V3],
    dst: &TetMesh,
    method: MapMethod,
    rbf_radius: Option<f64>,
) -> Result<Vec<V3>, String> {
    let mut out = vec![[0.0; 3]; dst.n_nodes()];
    for c in 0..3 {
        let col: Vec<f64> = f.iter().map(|v| v[c]).collect();
        let r = map_nodal(src, &col, dst, method, rbf_radius)?;
        for (o, v) in out.iter_mut().zip(&r.values) {
            o[c] = *v;
        }
    }
    Ok(out)
}

// --------------------------------------------------------------------------------------------- surface

/// A triangle surface that shares its node array with a volume mesh (indices refer to `nodes`).
#[derive(Clone, Debug, Default)]
pub struct SurfMesh {
    pub nodes: Vec<V3>,
    pub tris: Vec<[u32; 3]>,
}

impl SurfMesh {
    /// Boundary triangles of `mesh` whose centroid and outward unit normal satisfy `pred`.
    pub fn from_boundary(mesh: &TetMesh, pred: &dyn Fn(V3, V3) -> bool) -> SurfMesh {
        let mut tris = Vec::new();
        for t in mesh.boundary_tris() {
            let (a, b, c) = (mesh.nodes[t[0] as usize], mesh.nodes[t[1] as usize], mesh.nodes[t[2] as usize]);
            let n = cross(sub(b, a), sub(c, a));
            let l = norm(n);
            if l < 1e-300 {
                continue;
            }
            let cen = scale(add(add(a, b), c), 1.0 / 3.0);
            if pred(cen, scale(n, 1.0 / l)) {
                tris.push(t);
            }
        }
        SurfMesh { nodes: mesh.nodes.clone(), tris }
    }

    pub fn tri_points(&self, i: usize) -> [V3; 3] {
        let t = self.tris[i];
        [self.nodes[t[0] as usize], self.nodes[t[1] as usize], self.nodes[t[2] as usize]]
    }

    pub fn areas(&self) -> Vec<f64> {
        (0..self.tris.len())
            .map(|i| {
                let p = self.tri_points(i);
                0.5 * norm(cross(sub(p[1], p[0]), sub(p[2], p[0])))
            })
            .collect()
    }

    pub fn area(&self) -> f64 {
        self.areas().iter().sum()
    }

    /// Integral of a P1 nodal field over the surface.
    pub fn integrate_nodal(&self, q: &[f64]) -> f64 {
        let a = self.areas();
        (0..self.tris.len())
            .map(|i| {
                let t = self.tris[i];
                a[i] / 3.0 * (q[t[0] as usize] + q[t[1] as usize] + q[t[2] as usize])
            })
            .sum()
    }
}

/// Relative orientation of two surfaces that must overlap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Orient {
    Any,
    Same,
    Opposite,
}

/// Options of the surface overlap search.
#[derive(Clone, Copy, Debug)]
pub struct SurfOpts {
    /// largest distance of a target vertex from the plane of a source triangle [m]
    pub dist_tol: f64,
    /// smallest cosine between the triangle normals
    pub min_cos: f64,
    pub orient: Orient,
}

impl Default for SurfOpts {
    fn default() -> Self {
        SurfOpts { dist_tol: 1e-9, min_cos: 0.99, orient: Orient::Any }
    }
}

/// Overlap polygons of two triangle surfaces (target triangles projected on the source plane).
#[derive(Clone, Debug)]
pub struct SurfSupermesh {
    pub pairs: Vec<(u32, u32)>,
    pub areas: Vec<f64>,
    polys: Vec<Vec<V3>>,
    pub src_area: Vec<f64>,
    pub dst_area: Vec<f64>,
}

/// Barycentric coordinates of `x` (projected into the plane) in the triangle `(a, b, c)`.
pub fn bary_tri(a: V3, b: V3, c: V3, x: V3) -> [f64; 3] {
    let v0 = sub(b, a);
    let v1 = sub(c, a);
    let v2 = sub(x, a);
    let d00 = dot(v0, v0);
    let d01 = dot(v0, v1);
    let d11 = dot(v1, v1);
    let d20 = dot(v2, v0);
    let d21 = dot(v2, v1);
    let den = d00 * d11 - d01 * d01;
    if den.abs() < 1e-300 {
        return [1.0, 0.0, 0.0];
    }
    let v = (d11 * d20 - d01 * d21) / den;
    let w = (d00 * d21 - d01 * d20) / den;
    [1.0 - v - w, v, w]
}

fn clip_polygon(poly: &[V3], n: V3, p: V3) -> Vec<V3> {
    // keep dot(n, x - p) >= 0
    let mut out: Vec<V3> = Vec::with_capacity(poly.len() + 2);
    let m = poly.len();
    for i in 0..m {
        let a = poly[i];
        let b = poly[(i + 1) % m];
        let da = dot(n, sub(a, p));
        let db = dot(n, sub(b, p));
        if da >= 0.0 {
            out.push(a);
        }
        if (da >= 0.0) != (db >= 0.0) {
            let t = da / (da - db);
            out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]);
        }
    }
    out
}

fn polygon_area(poly: &[V3], n: V3) -> f64 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut s = 0.0;
    for k in 1..poly.len() - 1 {
        s += dot(cross(sub(poly[k], poly[0]), sub(poly[k + 1], poly[0])), n);
    }
    0.5 * s.abs()
}

impl SurfSupermesh {
    pub fn build(src: &SurfMesh, dst: &SurfMesh, opts: &SurfOpts) -> SurfSupermesh {
        let src_area = src.areas();
        let dst_area = dst.areas();
        let pad = opts.dist_tol;
        let tri_box = |s: &SurfMesh, i: usize| -> (V3, V3) {
            let p = s.tri_points(i);
            let mut lo = p[0];
            let mut hi = p[0];
            for q in &p[1..] {
                for k in 0..3 {
                    lo[k] = lo[k].min(q[k]);
                    hi[k] = hi[k].max(q[k]);
                }
            }
            ([lo[0] - pad, lo[1] - pad, lo[2] - pad], [hi[0] + pad, hi[1] + pad, hi[2] + pad])
        };
        let dboxes: Vec<(V3, V3)> = (0..dst.tris.len()).map(|j| tri_box(dst, j)).collect();
        let bvh = Bvh::build(&dboxes);
        let per: Vec<Vec<(u32, f64, Vec<V3>)>> = (0..src.tris.len())
            .into_par_iter()
            .map(|i| {
                let sp = src.tri_points(i);
                let ns = cross(sub(sp[1], sp[0]), sub(sp[2], sp[0]));
                let ln = norm(ns);
                let mut res: Vec<(u32, f64, Vec<V3>)> = Vec::new();
                if ln < 1e-300 {
                    return res;
                }
                let ns = scale(ns, 1.0 / ln);
                let (lo, hi) = tri_box(src, i);
                let mut cand: Vec<u32> = Vec::new();
                bvh.query_box(lo, hi, &dboxes, &mut cand);
                cand.sort_unstable();
                // inward edge normals of the source triangle (in its plane)
                let mut edges: Vec<(V3, V3)> = Vec::with_capacity(3);
                for e in 0..3 {
                    let p = sp[e];
                    let q = sp[(e + 1) % 3];
                    let r = sp[(e + 2) % 3];
                    let mut m = cross(ns, sub(q, p));
                    let lm = norm(m);
                    m = scale(m, 1.0 / lm.max(1e-300));
                    if dot(m, sub(r, p)) < 0.0 {
                        m = scale(m, -1.0);
                    }
                    edges.push((m, p));
                }
                for j in cand {
                    let dp = dst.tri_points(j as usize);
                    let nd = cross(sub(dp[1], dp[0]), sub(dp[2], dp[0]));
                    let ld = norm(nd);
                    if ld < 1e-300 {
                        continue;
                    }
                    let c = dot(ns, scale(nd, 1.0 / ld));
                    let ok = match opts.orient {
                        Orient::Any => c.abs() >= opts.min_cos,
                        Orient::Same => c >= opts.min_cos,
                        Orient::Opposite => -c >= opts.min_cos,
                    };
                    if !ok {
                        continue;
                    }
                    let mut poly: Vec<V3> = Vec::with_capacity(6);
                    let mut near = true;
                    for v in dp.iter() {
                        let d = dot(ns, sub(*v, sp[0]));
                        if d.abs() > opts.dist_tol {
                            near = false;
                            break;
                        }
                        poly.push([v[0] - d * ns[0], v[1] - d * ns[1], v[2] - d * ns[2]]);
                    }
                    if !near {
                        continue;
                    }
                    for (m, p) in edges.iter() {
                        poly = clip_polygon(&poly, *m, *p);
                        if poly.len() < 3 {
                            break;
                        }
                    }
                    if poly.len() < 3 {
                        continue;
                    }
                    let a = polygon_area(&poly, ns);
                    if a > 1e-14 * src_area[i] {
                        res.push((j, a, poly));
                    }
                }
                res
            })
            .collect();
        let mut pairs = Vec::new();
        let mut areas = Vec::new();
        let mut polys = Vec::new();
        for (i, v) in per.into_iter().enumerate() {
            for (j, a, p) in v {
                pairs.push((i as u32, j));
                areas.push(a);
                polys.push(p);
            }
        }
        SurfSupermesh { pairs, areas, polys, src_area, dst_area }
    }

    pub fn n_pairs(&self) -> usize {
        self.pairs.len()
    }

    /// Fraction of every source triangle covered by the target surface.
    pub fn coverage_src(&self) -> Vec<f64> {
        let mut c = vec![0.0; self.src_area.len()];
        for (p, a) in self.pairs.iter().zip(&self.areas) {
            c[p.0 as usize] += a;
        }
        for i in 0..c.len() {
            c[i] = if self.src_area[i] > 0.0 { c[i] / self.src_area[i] } else { 0.0 };
        }
        c
    }

    /// Source area not covered by the target surface.
    pub fn uncovered_src_area(&self) -> f64 {
        let c = self.coverage_src();
        (0..c.len()).map(|i| (1.0 - c[i]).max(0.0) * self.src_area[i]).sum()
    }

    fn src_scale(&self) -> Vec<f64> {
        let mut s = vec![0.0; self.src_area.len()];
        for (p, a) in self.pairs.iter().zip(&self.areas) {
            s[p.0 as usize] += a;
        }
        (0..s.len()).map(|i| if s[i] > 0.0 { self.src_area[i] / s[i] } else { 0.0 }).collect()
    }

    /// Conservative map of an extensive quantity per source triangle (force [N], power [W]):
    /// the sum over target triangles equals the sum over source triangles (for covered sources).
    pub fn map_extensive(&self, f_src: &[f64]) -> Vec<f64> {
        let sc = self.src_scale();
        let mut out = vec![0.0; self.dst_area.len()];
        for (p, a) in self.pairs.iter().zip(&self.areas) {
            let i = p.0 as usize;
            out[p.1 as usize] += f_src[i] * a * sc[i] / self.src_area[i];
        }
        out
    }

    /// Conservative map of a density per triangle (pressure [Pa], flux [W/m²]):
    /// `int q dA` is preserved.
    pub fn map_intensive(&self, q_src: &[f64]) -> Vec<f64> {
        let f: Vec<f64> = (0..q_src.len()).map(|i| q_src[i] * self.src_area[i]).collect();
        let g = self.map_extensive(&f);
        (0..g.len()).map(|j| if self.dst_area[j] > 0.0 { g[j] / self.dst_area[j] } else { 0.0 }).collect()
    }

    /// Nodal load vector `F_a = int phi_a q dA` on the target nodes for a P1 flux density `q`
    /// given at the nodes of the source surface; `sum_a F_a = int q dA`.
    pub fn nodal_load(&self, src: &SurfMesh, dst: &SurfMesh, q: &[f64]) -> Vec<f64> {
        let sc = self.src_scale();
        let mut out = vec![0.0; dst.nodes.len()];
        for (pi, &(i, j)) in self.pairs.iter().enumerate() {
            let sp = src.tri_points(i as usize);
            let dp = dst.tri_points(j as usize);
            let st = src.tris[i as usize];
            let dt = dst.tris[j as usize];
            let qv = [q[st[0] as usize], q[st[1] as usize], q[st[2] as usize]];
            let poly = &self.polys[pi];
            // normal of the source plane for the fan areas
            let ns = {
                let n = cross(sub(sp[1], sp[0]), sub(sp[2], sp[0]));
                scale(n, 1.0 / norm(n).max(1e-300))
            };
            for k in 1..poly.len() - 1 {
                let tri = [poly[0], poly[k], poly[k + 1]];
                let area = 0.5 * dot(cross(sub(tri[1], tri[0]), sub(tri[2], tri[0])), ns).abs();
                let mut qk = [0.0; 3];
                let mut ld = [[0.0; 3]; 3];
                for v in 0..3 {
                    let ls = bary_tri(sp[0], sp[1], sp[2], tri[v]);
                    qk[v] = ls[0] * qv[0] + ls[1] * qv[1] + ls[2] * qv[2];
                    ld[v] = bary_tri(dp[0], dp[1], dp[2], tri[v]);
                }
                let sumq: f64 = qk.iter().sum();
                for a in 0..3 {
                    let sg: f64 = (0..3).map(|v| ld[v][a]).sum();
                    let sgq: f64 = (0..3).map(|v| ld[v][a] * qk[v]).sum();
                    out[dt[a] as usize] += sc[i as usize] * area / 12.0 * (sg * sumq + sgq);
                }
            }
        }
        out
    }

    /// Nodal load vectors of a nodal vector field (pressure times normal, traction, ...).
    pub fn nodal_load_vec(&self, src: &SurfMesh, dst: &SurfMesh, q: &[V3]) -> Vec<V3> {
        let mut out = vec![[0.0; 3]; dst.nodes.len()];
        for c in 0..3 {
            let col: Vec<f64> = q.iter().map(|v| v[c]).collect();
            let l = self.nodal_load(src, dst, &col);
            for (o, v) in out.iter_mut().zip(&l) {
                o[c] = *v;
            }
        }
        out
    }
}

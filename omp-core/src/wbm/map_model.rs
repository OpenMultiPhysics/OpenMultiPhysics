//! The wave based model of an acoustic model built on the model map.
//!
//! The acoustic components wired to an Acoustics (WBM) component describe the problem:
//!
//! * an **Acoustic Fluid Domain** (fluid, region: unbounded, unbounded with a finite element
//!   near field, or a bounded cavity defined by a bound `GeometryAsset` or Acoustic Blocks),
//! * **obstacles** and **blocks** whose shapes come from their bound [`crate::geom::GeometryAsset`]s
//!   with **walls** wired to projected `Face`/`Line` interfaces on them (or to an Acoustic Baffle
//!   for 2D baffle strips),
//! * an **Acoustic Baffle** (semi-unbounded domain, optionally with a slit) and **Transparent Levels**
//!   (extra levels of a multi-level model),
//! * **sources**, an **incident plane wave** and **microphones**,
//! * **CFD rotors** wired to the domain's boundaries: at the end of a transient run each blade passing
//!   harmonic becomes a set of equivalent point sources ([`build_model_with_sources`]; the harmonics are
//!   solved by `wbm::link`, not swept).
//!
//! The model is assembled from the same builders as the example models of the WBM application
//! (`wbm::build2d`, `wbm::build3d`, `wbm::fe`): partitioning of the fluid into convex subdomains,
//! outgoing wave functions on the truncation circle / sphere, multi-level expansions for separate
//! obstacles, baffle (image) symmetry for semi-unbounded problems and the hybrid FE–WB model.
//! Units are SI; angles of attributes are in degrees.

use super::{
    AcBaffleParams, AcDomainParams, AcLevelParams, LEVELS_MULTI, PARTITION_SECTORS, REGION_CAVITY, REGION_FE,
    acoustic_comps, mic_points,
};
use crate::geom::eval::{EvaluatedPrimitive, case_env, eval_asset_cached, eval_preview};
use crate::geom::{BoolOpOrMod, GeomDim, GeomOp, GeomSelector, GeometryAsset, ParamEnv, PreviewMesh, eval_v2, eval_v3};
use crate::model::{Component, Project};
use crate::params::P;
use num_complex::Complex64 as C64;
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;
use wbm::build2d::{self, Poly2, Region2, rect, regular_polygon};
use wbm::build3d::{self, BoxSpec, ConvexObstacle};
use wbm::geom::FaceGeom;
use wbm::model::{
    Baffle, Bc, Defaults, Dim as WDim, Exterior, Face, Fluid, Model, PlaneWave, Source, SourceKind, Subdomain,
};

/// Complex amplitude of an excitation attribute (`vn`, `strength`, `amp`) of a component.
type Excite<'a> = &'a dyn Fn(&Component, &str) -> Result<C64, String>;

/// Builds the WBM model of the acoustic components wired to `comp`'s "model" interface (constant
/// excitation amplitudes); returns the model and the microphone positions.
pub fn build_model(project: &Project, case: usize, comp: &Component) -> Result<(Model, Vec<[f64; 3]>), String> {
    build_model_with(project, case, comp, &|c, key| P { comp: c, project, case }.num(key).map(|v| C64::new(v, 0.0)))
}

fn pq<'a>(c: &'a Component, project: &'a Project, case: usize) -> P<'a> {
    P { comp: c, project, case }
}

/// Whether two vertex loops describe the same planar face.
fn same_loop(a: &[[f64; 3]], b: &[[f64; 3]]) -> bool {
    a.len() == b.len() && a.iter().all(|p| b.iter().any(|q| (0..3).all(|k| (p[k] - q[k]).abs() < 1e-9)))
}

/// Faces of different subdomains with the same corners become coupling interfaces.
fn mark_interfaces(subs: &mut [Subdomain]) {
    for i in 0..subs.len() {
        for j in (i + 1)..subs.len() {
            let (left, right) = subs.split_at_mut(j);
            for fa in left[i].faces.iter_mut() {
                for fb in right[0].faces.iter_mut() {
                    let hit = match (&fa.geom, &fb.geom) {
                        (FaceGeom::Polygon { verts: va }, FaceGeom::Polygon { verts: vb }) => same_loop(va, vb),
                        _ => false,
                    };
                    if hit {
                        fa.bc = Bc::Interface;
                        fb.bc = Bc::Interface;
                    }
                }
            }
        }
    }
}

/// Marks matching edges of distinct 2D subdomains as `Bc::Interface`.
fn mark_2d_interfaces(subs: &mut [Subdomain]) {
    let same_pt = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9;
    let same_seg = |a0: [f64; 2], a1: [f64; 2], b0: [f64; 2], b1: [f64; 2]| {
        (same_pt(a0, b0) && same_pt(a1, b1)) || (same_pt(a0, b1) && same_pt(a1, b0))
    };
    for i in 0..subs.len() {
        for j in (i + 1)..subs.len() {
            let (left, right) = subs.split_at_mut(j);
            for fa in left[i].faces.iter_mut() {
                for fb in right[0].faces.iter_mut() {
                    if let (FaceGeom::Segment { a: a0, b: a1 }, FaceGeom::Segment { a: b0, b: b1 }) =
                        (&fa.geom, &fb.geom)
                        && same_seg(*a0, *a1, *b0, *b1)
                    {
                        fa.bc = Bc::Interface;
                        fb.bc = Bc::Interface;
                    }
                }
            }
        }
    }
}

/// The components of kind `kind` among `comps`.
fn of<'a>(comps: &[&'a Component], kind: &str) -> Vec<&'a Component> {
    comps.iter().filter(|c| c.kind == kind).copied().collect()
}

fn preview_aabb(preview: &PreviewMesh) -> Option<([f64; 3], [f64; 3])> {
    let pts = if !preview.verts.is_empty() { &preview.verts } else { &preview.edge_pts };
    if pts.is_empty() {
        return None;
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in pts {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    Some((lo, hi))
}

fn rotate_pt_deg(p: [f64; 3], rot_deg: [f64; 3]) -> [f64; 3] {
    let r = crate::fe::geom::rot_matrix(rot_deg);
    crate::fe::geom::mat_vec(r, p)
}

fn box_face_loops(center: [f64; 3], size: [f64; 3], rot_deg: [f64; 3]) -> [Vec<[f64; 3]>; 6] {
    let hx = 0.5 * size[0];
    let hy = 0.5 * size[1];
    let hz = 0.5 * size[2];
    let corners_local = [
        [-hx, -hy, -hz],
        [hx, -hy, -hz],
        [hx, hy, -hz],
        [-hx, hy, -hz],
        [-hx, -hy, hz],
        [hx, -hy, hz],
        [hx, hy, hz],
        [-hx, hy, hz],
    ];
    let has_rot = rot_deg.iter().any(|a| a.abs() > 1e-12);
    let corners: [[f64; 3]; 8] = corners_local.map(|p| {
        let q = if has_rot { rotate_pt_deg(p, rot_deg) } else { p };
        [center[0] + q[0], center[1] + q[1], center[2] + q[2]]
    });
    // Outward-oriented quads in order: x-, x+, y-, y+, z-, z+
    const FACES: [[usize; 4]; 6] = [[0, 4, 7, 3], [1, 2, 6, 5], [0, 1, 5, 4], [3, 7, 6, 2], [0, 3, 2, 1], [4, 5, 6, 7]];
    FACES.map(|f| f.iter().map(|&i| corners[i]).collect())
}

fn extract_face_loops_from_preview(preview: &PreviewMesh) -> Vec<Vec<[f64; 3]>> {
    let mut by_face: BTreeMap<u32, Vec<[u32; 3]>> = BTreeMap::new();
    for (ti, tri) in preview.tris.iter().enumerate() {
        let fid = preview.face_ids.get(ti).copied().unwrap_or(0);
        by_face.entry(fid).or_default().push(*tri);
    }
    let mut loops = Vec::new();
    for tris in by_face.values() {
        let mut edge_cnt: HashMap<(u32, u32), (usize, u32, u32)> = HashMap::new();
        for t in tris {
            for k in 0..3 {
                let (u, v) = (t[k], t[(k + 1) % 3]);
                let key = (u.min(v), u.max(v));
                let entry = edge_cnt.entry(key).or_insert((0, u, v));
                entry.0 += 1;
            }
        }
        let mut adj: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        let mut total_edges = 0usize;
        for &(cnt, u, v) in edge_cnt.values() {
            if cnt == 1 {
                adj.entry(u).or_default().push(v);
                total_edges += 1;
            }
        }
        for vs in adj.values_mut() {
            vs.sort_unstable();
        }
        let mut face_loops: Vec<Vec<[f64; 3]>> = Vec::new();
        while let Some(s) = adj.iter().find_map(|(&u, vs)| (!vs.is_empty()).then_some(u)) {
            let mut loop_pts = Vec::new();
            let mut cur = s;
            let max_steps = total_edges + 2;
            for _ in 0..max_steps {
                loop_pts.push(preview.verts[cur as usize]);
                let Some(next) = adj.get_mut(&cur).and_then(|v| if v.is_empty() { None } else { Some(v.remove(0)) })
                else {
                    break;
                };
                cur = next;
                if cur == s {
                    break;
                }
            }
            if loop_pts.len() >= 3 {
                face_loops.push(loop_pts);
            }
        }
        if face_loops.len() == 1 {
            loops.push(face_loops.pop().unwrap());
        } else {
            // Multiple boundary loops on the same face_id (e.g. planar face with interior holes) or
            // a closed face group: WBM's FaceGeom::Polygon integrates convex single-loop polygons, so
            // emit each non-degenerate triangle of the face instead of overlapping outer/hole loops.
            for t in tris {
                let a = preview.verts[t[0] as usize];
                let b = preview.verts[t[1] as usize];
                let c = preview.verts[t[2] as usize];
                let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                let cr = [ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]];
                if cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2] > 1e-24 {
                    loops.push(vec![a, b, c]);
                }
            }
        }
    }
    loops
}

fn dist_to_seg_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 1e-24 { ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2 } else { 0.0 };
    let t = t.clamp(0.0, 1.0);
    (p[0] - (a[0] + t * dx)).hypot(p[1] - (a[1] + t * dy))
}

fn parse_edge_range(name: &str, n: usize) -> Option<Vec<usize>> {
    let s = name.trim();
    if let Some(rest) = s.strip_prefix("edge ") {
        let k: usize = rest.trim().parse().ok()?;
        if k >= 1 && k <= n {
            return Some(vec![k - 1]);
        }
    } else if let Some(rest) = s.strip_prefix("edges ")
        && let Some((a, b)) = rest.split_once("..")
    {
        let a: usize = a.trim().parse().ok()?;
        let b: usize = b.trim().parse().ok()?;
        if a >= 1 && b >= a && b <= n {
            return Some(((a - 1)..b).collect());
        }
    }
    None
}

fn match_2d_edge_iface(iface_name: &str, asset: &GeometryAsset, pts: &[[f64; 2]]) -> Vec<usize> {
    let n = pts.len();
    if n < 2 {
        return Vec::new();
    }
    if let Some(idef) = asset.interfaces.iter().find(|i| i.name == iface_name) {
        let mut out = Vec::new();
        for sel in &idef.selectors {
            match sel {
                GeomSelector::All => {
                    if let Some(rng) = parse_edge_range(iface_name, n) {
                        out.extend(rng);
                    } else {
                        out.extend(0..n);
                    }
                }
                GeomSelector::Box { min, max } => {
                    for i in 0..n {
                        let a = pts[i];
                        let b = pts[(i + 1) % n];
                        let m = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
                        if m[0] >= min[0] && m[0] <= max[0] && m[1] >= min[1] && m[1] <= max[1] {
                            out.push(i);
                        }
                    }
                }
                GeomSelector::Sphere { center, radius } => {
                    for i in 0..n {
                        let a = pts[i];
                        let b = pts[(i + 1) % n];
                        let m = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
                        if (m[0] - center[0]).hypot(m[1] - center[1]) <= *radius {
                            out.push(i);
                        }
                    }
                }
                GeomSelector::Nearest { point } => {
                    let p2 = [point[0], point[1]];
                    let best = (0..n)
                        .map(|i| (i, dist_to_seg_2d(p2, pts[i], pts[(i + 1) % n])))
                        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
                    if let Some((idx, _)) = best {
                        out.push(idx);
                    }
                }
                GeomSelector::Plane { point, normal, tol } => {
                    let nl = (normal[0] * normal[0] + normal[1] * normal[1]).sqrt();
                    if nl < 1e-12 {
                        continue;
                    }
                    let nx = normal[0] / nl;
                    let ny = normal[1] / nl;
                    let mut cands = Vec::new();
                    for i in 0..n {
                        let a = pts[i];
                        let b = pts[(i + 1) % n];
                        let da = ((a[0] - point[0]) * nx + (a[1] - point[1]) * ny).abs();
                        let db = ((b[0] - point[0]) * nx + (b[1] - point[1]) * ny).abs();
                        if da <= *tol && db <= *tol {
                            cands.push(i);
                        }
                    }
                    if cands.len() > 1 {
                        let p2 = [point[0], point[1]];
                        let on_seg: Vec<usize> = cands
                            .iter()
                            .copied()
                            .filter(|&i| dist_to_seg_2d(p2, pts[i], pts[(i + 1) % n]) <= *tol + 1e-9)
                            .collect();
                        if !on_seg.is_empty() {
                            out.extend(on_seg);
                        } else {
                            out.extend(cands);
                        }
                    } else {
                        out.extend(cands);
                    }
                }
                _ => {}
            }
        }
        out.sort_unstable();
        out.dedup();
        return out;
    }
    if let Some(rng) = parse_edge_range(iface_name, n) {
        return rng;
    }
    if n == 4 {
        let mut lo = [f64::INFINITY; 2];
        let mut hi = [f64::NEG_INFINITY; 2];
        for p in pts {
            lo[0] = lo[0].min(p[0]);
            lo[1] = lo[1].min(p[1]);
            hi[0] = hi[0].max(p[0]);
            hi[1] = hi[1].max(p[1]);
        }
        let tol = 1e-6 * (1.0 + (hi[0] - lo[0]).max(hi[1] - lo[1]));
        let idx = match iface_name {
            "x min" => (0..4)
                .filter(|&i| (pts[i][0] - lo[0]).abs() < tol && (pts[(i + 1) % 4][0] - lo[0]).abs() < tol)
                .collect(),
            "x max" => (0..4)
                .filter(|&i| (pts[i][0] - hi[0]).abs() < tol && (pts[(i + 1) % 4][0] - hi[0]).abs() < tol)
                .collect(),
            "y min" => (0..4)
                .filter(|&i| (pts[i][1] - lo[1]).abs() < tol && (pts[(i + 1) % 4][1] - lo[1]).abs() < tol)
                .collect(),
            "y max" => (0..4)
                .filter(|&i| (pts[i][1] - hi[1]).abs() < tol && (pts[(i + 1) % 4][1] - hi[1]).abs() < tol)
                .collect(),
            _ => Vec::new(),
        };
        return idx;
    }
    Vec::new()
}

fn match_3d_face_iface(iface_name: &str, asset: &GeometryAsset, faces: &[Vec<[f64; 3]>]) -> Vec<usize> {
    let nf = faces.len();
    if nf == 0 {
        return Vec::new();
    }
    let centroid = |vs: &[[f64; 3]]| -> [f64; 3] {
        let inv = 1.0 / vs.len().max(1) as f64;
        let mut c = [0.0; 3];
        for p in vs {
            for k in 0..3 {
                c[k] += p[k] * inv;
            }
        }
        c
    };
    if let Some(idef) = asset.interfaces.iter().find(|i| i.name == iface_name) {
        let mut out = Vec::new();
        for sel in &idef.selectors {
            match sel {
                GeomSelector::All => out.extend(0..nf),
                GeomSelector::Box { min, max } => {
                    for (fi, vs) in faces.iter().enumerate() {
                        let c = centroid(vs);
                        if (0..3).all(|k| c[k] >= min[k] && c[k] <= max[k]) {
                            out.push(fi);
                        }
                    }
                }
                GeomSelector::Sphere { center, radius } => {
                    for (fi, vs) in faces.iter().enumerate() {
                        let c = centroid(vs);
                        let d = ((c[0] - center[0]).powi(2) + (c[1] - center[1]).powi(2) + (c[2] - center[2]).powi(2))
                            .sqrt();
                        if d <= *radius {
                            out.push(fi);
                        }
                    }
                }
                GeomSelector::Nearest { point } => {
                    let best = faces
                        .iter()
                        .enumerate()
                        .map(|(fi, vs)| {
                            let c = centroid(vs);
                            let d = (c[0] - point[0]).powi(2) + (c[1] - point[1]).powi(2) + (c[2] - point[2]).powi(2);
                            (fi, d)
                        })
                        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
                    if let Some((fi, _)) = best {
                        out.push(fi);
                    }
                }
                GeomSelector::Plane { point, normal, tol } => {
                    let nl = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
                    if nl < 1e-12 {
                        continue;
                    }
                    let nrm = [normal[0] / nl, normal[1] / nl, normal[2] / nl];
                    let mut cands = Vec::new();
                    for (fi, vs) in faces.iter().enumerate() {
                        let ok = vs.iter().all(|v| {
                            let d =
                                (v[0] - point[0]) * nrm[0] + (v[1] - point[1]) * nrm[1] + (v[2] - point[2]) * nrm[2];
                            d.abs() <= *tol
                        });
                        if ok {
                            cands.push(fi);
                        }
                    }
                    if cands.len() > 1 {
                        let in_bbox: Vec<usize> = cands
                            .iter()
                            .copied()
                            .filter(|&fi| {
                                let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                                for v in &faces[fi] {
                                    for k in 0..3 {
                                        lo[k] = lo[k].min(v[k]);
                                        hi[k] = hi[k].max(v[k]);
                                    }
                                }
                                (0..3).all(|k| point[k] >= lo[k] - *tol && point[k] <= hi[k] + *tol)
                            })
                            .collect();
                        if !in_bbox.is_empty() {
                            out.extend(in_bbox);
                        } else {
                            out.extend(cands);
                        }
                    } else {
                        out.extend(cands);
                    }
                }
                GeomSelector::CadFace { face, .. } => {
                    let idx = *face as usize;
                    if idx < nf {
                        out.push(idx);
                    } else if idx >= 1 && idx - 1 < nf {
                        out.push(idx - 1);
                    }
                }
                _ => {}
            }
        }
        out.sort_unstable();
        out.dedup();
        return out;
    }
    if nf == 6 {
        let idx = match iface_name {
            "x min" | "hex 1-2-3-4" => Some(0),
            "x max" | "hex 5-6-7-8" => Some(1),
            "y min" | "hex 1-2-6-5" => Some(2),
            "y max" | "hex 2-3-7-6" => Some(3),
            "z min" | "hex 3-4-8-7" => Some(4),
            "z max" | "hex 4-1-5-8" => Some(5),
            _ => None,
        };
        if let Some(i) = idx {
            return vec![i];
        }
    }
    Vec::new()
}

fn match_tri_against_iface(
    iface_name: &str,
    asset: &GeometryAsset,
    verts: &[[f64; 3]],
    tri: [u32; 3],
    face_id: u32,
    nearest_fid: Option<u32>,
) -> bool {
    let Some(idef) = asset.interfaces.iter().find(|i| i.name == iface_name) else {
        return false;
    };
    let a = verts[tri[0] as usize];
    let b = verts[tri[1] as usize];
    let c = verts[tri[2] as usize];
    let cen = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0];
    for sel in &idef.selectors {
        let hit = match sel {
            GeomSelector::All => true,
            GeomSelector::Box { min, max } => (0..3).all(|k| cen[k] >= min[k] && cen[k] <= max[k]),
            GeomSelector::Sphere { center, radius } => {
                ((cen[0] - center[0]).powi(2) + (cen[1] - center[1]).powi(2) + (cen[2] - center[2]).powi(2)).sqrt()
                    <= *radius
            }
            GeomSelector::Plane { point, normal, tol } => {
                let nl = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
                if nl < 1e-12 {
                    false
                } else {
                    let nrm = [normal[0] / nl, normal[1] / nl, normal[2] / nl];
                    [a, b, c].iter().all(|v| {
                        ((v[0] - point[0]) * nrm[0] + (v[1] - point[1]) * nrm[1] + (v[2] - point[2]) * nrm[2]).abs()
                            <= *tol
                    })
                }
            }
            GeomSelector::CadFace { face, .. } => face_id == *face,
            GeomSelector::Nearest { .. } => nearest_fid == Some(face_id),
            _ => false,
        };
        if hit {
            return true;
        }
    }
    false
}

/// Everything the builders of one model share.
struct Env<'a> {
    project: &'a Project,
    case: usize,
    ex: Excite<'a>,
    /// characteristic impedance ρc of the fluid
    zc: f64,
    dim3: bool,
    geom_env: ParamEnv,
}

/// Axis-aligned bounding box center, size, and rotation `[deg]` of a single box/rect feature.
type BoxRectSpec = ([f64; 3], [f64; 3], [f64; 3]);
/// Extracted 3D cavity box specs, polyhedral subdomains, and `(lo, hi)` bounds.
type Cavity3DResult = (Vec<BoxSpec>, Vec<Subdomain>, [f64; 3], [f64; 3]);

impl<'a> Env<'a> {
    fn q(&self, c: &'a Component) -> P<'a> {
        pq(c, self.project, self.case)
    }

    fn asset_of(&self, c: &'a Component) -> Result<&'a GeometryAsset, String> {
        let gr = c.geom.as_ref().ok_or_else(|| format!("{}: bind a Geometry Asset", c.name))?;
        self.project
            .geometry(gr.asset_id)
            .ok_or_else(|| format!("{}: Geometry Asset #{} not found", c.name, gr.asset_id))
    }

    /// Boundary condition of an obstacle or wall component.
    fn bc(&self, c: &'a Component) -> Result<Bc, String> {
        let q = self.q(c);
        Ok(match q.choice("bc").as_str() {
            "Sound-soft (p = 0)" => Bc::Pressure { p: C64::new(0.0, 0.0) },
            "Impedance" => Bc::Impedance { z: C64::new(q.num("z_rel")? * self.zc, q.num("z_im")? * self.zc) },
            "Normal velocity (vibrating)" => Bc::Velocity { vn: (self.ex)(c, "vn")? },
            "Absorbing (ρc)" => Bc::Absorbing,
            _ => Bc::Rigid,
        })
    }

    /// Optional 3D translational velocity vector `V = vn · (vn_dir / |vn_dir|)` for `PatchBc::vel`
    /// on hybrid FE–WB vibrating obstacles/walls.
    fn bc_vel(&self, c: &'a Component, bc: &Bc) -> Result<Option<[C64; 3]>, String> {
        let Bc::Velocity { vn } = *bc else {
            return Ok(None);
        };
        let d = self.q(c).vec3("vn_dir").unwrap_or([0.0; 3]);
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if l > 1e-12 {
            Ok(Some([vn * (d[0] / l), vn * (d[1] / l), vn * (d[2] / l)]))
        } else {
            Ok(None)
        }
    }

    /// The Acoustic Walls wired to `parent` (on any interface), returning `(wall_comp, parent_iface)`.
    fn wired_walls(&self, parent: &Component) -> Vec<(&'a Component, String)> {
        let mut out: Vec<(&'a Component, String)> = Vec::new();
        for c in &self.project.connections {
            let (other_id, other_iface, parent_iface) = if c.a.comp == parent.id {
                (c.b.comp, c.b.interface.as_str(), c.a.interface.as_str())
            } else if c.b.comp == parent.id {
                (c.a.comp, c.a.interface.as_str(), c.b.interface.as_str())
            } else {
                continue;
            };
            if other_iface == "domain"
                && let Some(w) = self.project.comp(other_id).filter(|w| w.kind == "ac_wall")
            {
                out.push((w, parent_iface.to_string()));
            }
        }
        out.sort_by_key(|(w, _)| w.id);
        out.dedup_by_key(|(w, _)| w.id);
        out
    }

    /// The Acoustic Walls wired specifically to `interface` of `parent` (e.g. baffle `"walls"`).
    fn walls(&self, parent: &Component, interface: &str) -> Vec<&'a Component> {
        self.wired_walls(parent).into_iter().filter(|(_, iface)| iface == interface).map(|(w, _)| w).collect()
    }

    /// Single-circle / single-sphere primitive if `asset` is one enabled Circle/Sphere with no walls.
    fn single_circle_or_sphere(&self, o: &'a Component) -> Result<Option<([f64; 3], f64)>, String> {
        if !self.wired_walls(o).is_empty() {
            return Ok(None);
        }
        let asset = self.asset_of(o)?;
        match asset.single_primitive(&self.geom_env)? {
            Some(EvaluatedPrimitive::Circle { center, radius }) if !self.dim3 => {
                Ok(Some(([center[0], center[1], 0.0], radius)))
            }
            Some(EvaluatedPrimitive::Sphere { center, radius }) if self.dim3 => Ok(Some((center, radius))),
            _ => Ok(None),
        }
    }

    /// Single axis-aligned 2D Rect or 3D Box from an obstacle/block asset if applicable.
    fn single_box(&self, c: &'a Component) -> Result<Option<BoxRectSpec>, String> {
        let asset = self.asset_of(c)?;
        match asset.single_primitive(&self.geom_env)? {
            Some(EvaluatedPrimitive::Box { center, size, rot_deg }) => Ok(Some((center, size, rot_deg))),
            Some(EvaluatedPrimitive::Rect { center, size, angle_deg }) => {
                Ok(Some(([center[0], center[1], 0.0], [size[0], size[1], 0.0], [0.0, 0.0, angle_deg])))
            }
            _ => Ok(None),
        }
    }

    /// Extracts 2D polygon rings (one per region/island) from `c`'s GeometryAsset, applying any
    /// Acoustic Walls wired to `c`'s interfaces.
    fn polygons_2d(&self, c: &'a Component, base: &Bc) -> Result<Vec<Poly2>, String> {
        let asset = self.asset_of(c)?;
        if asset.dim != GeomDim::D2 {
            return Err(format!("{}: 2D model requires a 2D Geometry Asset", c.name));
        }
        let enabled: Vec<_> = asset.features.iter().filter(|f| f.enabled).collect();
        let walls = self.wired_walls(c);
        let build_poly = |pts: Vec<[f64; 2]>| -> Result<Poly2, String> {
            if pts.len() < 3 {
                return Err(format!("{}: 2D polygon needs at least three vertices", c.name));
            }
            if walls.is_empty() {
                return Ok(Poly2::uniform(pts, base.clone()));
            }
            let mut bcs = vec![base.clone(); pts.len()];
            for (w, iface) in &walls {
                let matched = match_2d_edge_iface(iface, asset, &pts);
                if matched.is_empty() {
                    return Err(format!("{}: interface '{iface}' matched no edge on {}", w.name, c.name));
                }
                let wbc = self.bc(w)?;
                for ei in matched {
                    bcs[ei] = wbc.clone();
                }
            }
            Ok(Poly2 { pts, bcs })
        };

        if enabled.len() == 1 && enabled[0].op == BoolOpOrMod::Union {
            match &enabled[0].shape {
                GeomOp::Rect { center, size, angle_deg } => {
                    let ctr = eval_v2(center, &self.geom_env, "m")?;
                    let sz = eval_v2(size, &self.geom_env, "m")?;
                    let ang = angle_deg.eval_unit(&self.geom_env, "deg")?.to_radians();
                    let pts = if ang.abs() < 1e-12 {
                        rect(ctr[0] - 0.5 * sz[0], ctr[1] - 0.5 * sz[1], ctr[0] + 0.5 * sz[0], ctr[1] + 0.5 * sz[1])
                    } else {
                        let (s, co) = ang.sin_cos();
                        [
                            [-0.5 * sz[0], -0.5 * sz[1]],
                            [0.5 * sz[0], -0.5 * sz[1]],
                            [0.5 * sz[0], 0.5 * sz[1]],
                            [-0.5 * sz[0], 0.5 * sz[1]],
                        ]
                        .into_iter()
                        .map(|[x, y]| [ctr[0] + co * x - s * y, ctr[1] + s * x + co * y])
                        .collect()
                    };
                    return Ok(vec![build_poly(pts)?]);
                }
                GeomOp::RegularPolygon { center, radius, sides, angle_deg } => {
                    let ctr = eval_v2(center, &self.geom_env, "m")?;
                    let r = radius.eval_unit(&self.geom_env, "m")?;
                    let ang = angle_deg.eval_unit(&self.geom_env, "deg")?.to_radians();
                    let pts = regular_polygon(ctr, r, (*sides).max(3), ang);
                    return Ok(vec![build_poly(pts)?]);
                }
                GeomOp::Polygon { pts } => {
                    let v: Vec<[f64; 2]> =
                        pts.iter().map(|p| eval_v2(p, &self.geom_env, "m")).collect::<Result<_, _>>()?;
                    return Ok(vec![build_poly(v)?]);
                }
                GeomOp::Circle { center, radius } => {
                    let ctr = eval_v2(center, &self.geom_env, "m")?;
                    let r = radius.eval_unit(&self.geom_env, "m")?;
                    let pts = regular_polygon(ctr, r, 16, 0.0);
                    return Ok(vec![build_poly(pts)?]);
                }
                _ => {}
            }
        }

        let outcome = eval_asset_cached(asset, &self.geom_env, Some(&self.project.geometries))?;
        let g2 = outcome.geom2d.as_ref().ok_or_else(|| format!("{}: failed to evaluate 2D geometry", c.name))?;
        let tol = g2.auto_tol();
        let rings = g2.region(tol);
        if rings.is_empty() {
            return Err(format!("{}: 2D geometry produced no closed region", c.name));
        }
        let mut polys = Vec::new();
        for r in rings {
            if wbm::build2d::signed_area(&r) > 0.0 {
                polys.push(build_poly(r)?);
            }
        }
        if polys.is_empty() {
            return Err(format!("{}: 2D geometry produced no outer boundary ring", c.name));
        }
        Ok(polys)
    }

    fn polygon(&self, o: &'a Component) -> Result<Poly2, String> {
        let base = self.bc(o)?;
        let mut polys = self.polygons_2d(o, &base)?;
        Ok(polys.remove(0))
    }

    /// World-space center and bounding radius around that center in a single evaluation.
    fn center_and_extent(&self, o: &'a Component) -> Result<([f64; 3], f64), String> {
        if let Some((c, r)) = self.single_circle_or_sphere(o)? {
            return Ok((c, r));
        }
        if let Some((c, s, _)) = self.single_box(o)? {
            let r = 0.5 * (s[0] * s[0] + s[1] * s[1] + if self.dim3 { s[2] * s[2] } else { 0.0 }).sqrt();
            return Ok((c, r));
        }
        let asset = self.asset_of(o)?;
        let preview = eval_preview(asset, &self.geom_env, Some(&self.project.geometries))?;
        let (lo, hi) = preview_aabb(&preview).ok_or_else(|| format!("{}: empty geometry", o.name))?;
        let ctr = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), if self.dim3 { 0.5 * (lo[2] + hi[2]) } else { 0.0 }];
        let pts = if !preview.verts.is_empty() { &preview.verts } else { &preview.edge_pts };
        let mut r = 0.0f64;
        for p in pts {
            let d = ((p[0] - ctr[0]).powi(2)
                + (p[1] - ctr[1]).powi(2)
                + if self.dim3 { (p[2] - ctr[2]).powi(2) } else { 0.0 })
            .sqrt();
            r = r.max(d);
        }
        Ok((ctr, r))
    }

    /// Domain center for unbounded / FE modes: explicit `center` param if set or `c.geom` bbox center.
    fn domain_center(&self, d: &'a Component) -> Result<[f64; 3], String> {
        let dp = self.q(d);
        if d.params.contains_key("center") {
            return dp.vec3("center");
        }
        if d.geom.is_some()
            && let Ok(asset) = self.asset_of(d)
        {
            match asset.single_primitive(&self.geom_env) {
                Ok(Some(
                    EvaluatedPrimitive::Box { center, .. }
                    | EvaluatedPrimitive::Sphere { center, .. }
                    | EvaluatedPrimitive::Ellipsoid { center, .. },
                )) => {
                    return Ok([center[0], center[1], if self.dim3 { center[2] } else { 0.0 }]);
                }
                Ok(Some(EvaluatedPrimitive::Cylinder { a, b, .. })) => {
                    return Ok([
                        0.5 * (a[0] + b[0]),
                        0.5 * (a[1] + b[1]),
                        if self.dim3 { 0.5 * (a[2] + b[2]) } else { 0.0 },
                    ]);
                }
                Ok(Some(EvaluatedPrimitive::Rect { center, .. } | EvaluatedPrimitive::Circle { center, .. })) => {
                    let w = if asset.plane == crate::fe::Plane::default() {
                        [center[0], center[1], 0.0]
                    } else {
                        asset.plane.to_world(center)
                    };
                    return Ok([w[0], w[1], if self.dim3 { w[2] } else { 0.0 }]);
                }
                _ => {}
            }
            if let Ok(preview) = eval_preview(asset, &self.geom_env, Some(&self.project.geometries))
                && let Some((lo, hi)) = preview_aabb(&preview)
            {
                return Ok([
                    0.5 * (lo[0] + hi[0]),
                    0.5 * (lo[1] + hi[1]),
                    if self.dim3 { 0.5 * (lo[2] + hi[2]) } else { 0.0 },
                ]);
            }
        }
        dp.vec3("center")
    }

    /// Truncation radius of an unbounded domain: explicit `radius`, else 1.2 × max obstacle reach.
    fn truncation(
        &self,
        d: &'a Component,
        obstacles: &[&'a Component],
        center: [f64; 3],
    ) -> Result<(f64, f64), String> {
        let mut reach: f64 = 0.0;
        for o in obstacles {
            let (c, ext) = self.center_and_extent(o)?;
            let dist = ((c[0] - center[0]).powi(2)
                + (c[1] - center[1]).powi(2)
                + if self.dim3 { (c[2] - center[2]).powi(2) } else { 0.0 })
            .sqrt();
            reach = reach.max(dist + ext);
        }
        let given = self.q(d).num("radius")?;
        if given > 0.0 {
            return Ok((given, reach));
        }
        // If no explicit radius is given and a single Sphere/Circle asset is bound to the domain (without
        // being a dummy 1.0 circle from migration, i.e., when radius param wasn't explicitly 0), still
        // auto-enclose obstacles with 20 % margin.
        Ok(((reach * 1.2).max(0.2), reach))
    }
}

/// Builds the WBM model of the acoustic components wired to `comp`'s "model" interface with the
/// complex excitation amplitudes given by `ex(component, attribute)` ("vn" of vibrating obstacles
/// and walls, "strength" of sources, "amp" of plane waves); returns the model and the microphone
/// positions.
pub fn build_model_with(
    project: &Project,
    case: usize,
    comp: &Component,
    ex: Excite<'_>,
) -> Result<(Model, Vec<[f64; 3]>), String> {
    build_model_with_sources(project, case, comp, ex, &[])
}

/// [`build_model_with`] plus point sources that do not come from components: the equivalent sources of a
/// CFD rotor at one blade passing harmonic ([`crate::cfd::acoustic::RotorSource::equivalent_sources`]).
pub fn build_model_with_sources(
    project: &Project,
    case: usize,
    comp: &Component,
    ex: Excite<'_>,
    extra: &[Source],
) -> Result<(Model, Vec<[f64; 3]>), String> {
    // deterministic order (component ids, i.e. creation order)
    let comps: Vec<&Component> = acoustic_comps(project, comp);
    let d = match of(&comps, "ac_domain").as_slice() {
        [d] => *d,
        [] => return Err("wire an Acoustic Fluid Domain to the model interface".into()),
        _ => return Err("only one Acoustic Fluid Domain per model".into()),
    };
    let dp = pq(d, project, case);
    let dpar = AcDomainParams::try_read(&dp)?;
    let dim3 = dpar.adim == "3D";
    let c_snd = dpar.c;
    let rho_f = dpar.rho;
    if !(c_snd > 0.0 && c_snd.is_finite()) {
        return Err(format!("{}: acoustic speed of sound c must be > 0 (got {c_snd})", d.name));
    }
    if !(rho_f > 0.0 && rho_f.is_finite()) {
        return Err(format!("{}: acoustic fluid density rho must be > 0 (got {rho_f})", d.name));
    }
    let fluid = Fluid { c: c_snd, rho: rho_f, eta: dpar.eta };
    let env = Env { project, case, ex, zc: fluid.c * fluid.rho, dim3, geom_env: case_env(&project.cases, case) };
    let mut m = Model {
        name: d.name.clone(),
        description: String::new(),
        dim: if dim3 { WDim::Three } else { WDim::Two },
        fluid,
        subdomains: vec![],
        exterior: None,
        exteriors: vec![],
        baffle: None,
        fe: None,
        sources: vec![],
        incident: None,
        probes: vec![],
        analytic: None,
        defaults: Defaults::default(),
    };
    let (obstacles, blocks, baffles, levels) =
        (of(&comps, "ac_obstacle"), of(&comps, "ac_block"), of(&comps, "ac_baffle"), of(&comps, "ac_level"));
    let region = dpar.region.as_str();
    if baffles.len() > 1 {
        return Err("only one Acoustic Baffle per model".into());
    }
    if region != REGION_CAVITY && !blocks.is_empty() {
        return Err(
            "Acoustic Blocks are the cells of a bounded cavity: set the domain region to 'Bounded (cavity)'".into()
        );
    }
    if region == REGION_CAVITY && (!baffles.is_empty() || !levels.is_empty()) {
        return Err("a baffle and transparent levels belong to an unbounded domain".into());
    }
    let plane = comps.iter().find(|c| c.kind == "ac_plane_wave").copied();
    if region == REGION_FE {
        env.fe_region(&mut m, d, &obstacles, &baffles, &levels)?;
    } else if region == REGION_CAVITY {
        env.cavity(&mut m, d, &obstacles, &blocks)?;
    } else if let Some(b) = baffles.first() {
        let dir = match plane {
            Some(c) => Some(pq(c, project, case).vec3("dir")?),
            None => None,
        };
        env.baffled(&mut m, d, b, &obstacles, &levels, dir)?;
    } else {
        env.unbounded(&mut m, d, &obstacles, &levels)?;
    }
    for c in comps.iter().filter(|c| c.kind == "ac_source") {
        let q = pq(c, project, case);
        let kind =
            if q.choice("skind").starts_with("Volume") { SourceKind::VolumeVelocity } else { SourceKind::Amplitude };
        m.sources.push(Source { pos: q.vec3("pos")?, strength: (env.ex)(c, "strength")?, kind });
    }
    m.sources.extend(extra.iter().cloned());
    if let Some(c) = plane {
        let q = pq(c, project, case);
        let dv = q.vec3("dir")?;
        let l = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt().max(1e-12);
        m.incident = Some(PlaneWave { dir: [dv[0] / l, dv[1] / l, dv[2] / l], amp: (env.ex)(c, "amp")? });
    }
    let mut mics: Vec<[f64; 3]> = vec![];
    for c in comps.iter().filter(|c| c.kind == "ac_mic") {
        mics.extend(mic_points(&pq(c, project, case))?);
    }
    m.probes = mics.clone();
    Ok((m, mics))
}

impl<'a> Env<'a> {
    /// Unbounded domain without baffle: outgoing waves outside the truncation circle / sphere,
    /// the obstacles inside it, each obstacle its own level in a multi-level model.
    fn unbounded(
        &self,
        m: &mut Model,
        d: &'a Component,
        obstacles: &[&'a Component],
        levels: &[&'a Component],
    ) -> Result<(), String> {
        let dp = AcDomainParams::try_read(&self.q(d))?;
        let center = self.domain_center(d)?;
        let (r, reach) = self.truncation(d, obstacles, center)?;
        let multi = dp.levels == LEVELS_MULTI || !levels.is_empty();
        let mut circles: Vec<(&'a Component, [f64; 3], f64)> = Vec::new();
        for &o in obstacles {
            if let Some((c, a)) = self.single_circle_or_sphere(o)? {
                circles.push((o, c, a));
            }
        }
        if self.dim3 {
            if !levels.is_empty() {
                return Err("a Transparent Level is a 2D element".into());
            }
            if !obstacles.is_empty() && circles.len() == obstacles.len() {
                // spheres: each its own unbounded subdomain (multi-level WBM), exact on the surface
                let mut exts = vec![];
                for (o, c, a) in circles {
                    exts.push(
                        Exterior::new(c, a)
                            .with_faces(vec![Face { geom: FaceGeom::Sphere { c, r: a }, bc: self.bc(o)? }]),
                    );
                }
                m.exterior = Some(exts.remove(0));
                m.exteriors = exts;
            } else if obstacles.len() == 1 {
                let o = obstacles[0];
                let obs = self.convex_obstacle_3d(o, center)?;
                m.subdomains = build3d::sector_partition(&obs, center, r)?;
                m.exterior = Some(Exterior::new(center, r));
            } else {
                return Err("3D unbounded acoustic models take spheres or one convex obstacle".into());
            }
            let v = 2.5 * r.max(reach);
            m.defaults.view =
                vec![center[0] - v, center[1] - v, center[2] - v, center[0] + v, center[1] + v, center[2] + v];
            return Ok(());
        }
        if multi {
            // one level per obstacle: exact outgoing expansion on a circle, sectors around other shapes
            let span = (dp.span.max(1.0)) / 180.0 * PI;
            let (mut subs, mut exts) = (vec![], vec![]);
            for o in obstacles {
                if let Some((_, c, a)) = circles.iter().find(|x| x.0.id == o.id) {
                    exts.push(Exterior::new([c[0], c[1], 0.0], *a).with_faces(vec![Face {
                        geom: FaceGeom::Arc { c: [c[0], c[1]], r: *a, t0: 0.0, t1: 2.0 * PI },
                        bc: self.bc(o)?,
                    }]));
                } else {
                    let q = self.q(o);
                    let (c, ext) = self.center_and_extent(o)?;
                    let given = q.num("truncation")?;
                    let rt = if given > 0.0 { given } else { 1.5 * ext };
                    subs.extend(
                        build2d::sector_partition(&self.polygon(o)?, [c[0], c[1]], rt, span)
                            .map_err(|e| format!("{}: {e}", o.name))?,
                    );
                    exts.push(Exterior::new([c[0], c[1], 0.0], rt));
                }
            }
            for l in levels {
                let lp = AcLevelParams::try_read(&self.q(l))?;
                let (c, a) = (lp.center, lp.radius);
                subs.push(Subdomain {
                    faces: vec![Face {
                        geom: FaceGeom::Arc { c: [c[0], c[1]], r: a, t0: 0.0, t1: 2.0 * PI },
                        bc: Bc::Interface,
                    }],
                });
                exts.push(Exterior::new([c[0], c[1], 0.0], a));
            }
            if exts.is_empty() {
                return Err("a multi-level model needs obstacles or Transparent Levels".into());
            }
            let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
            for e in &exts {
                for k in 0..2 {
                    lo[k] = lo[k].min(e.center[k] - e.radius);
                    hi[k] = hi[k].max(e.center[k] + e.radius);
                }
            }
            let pad = 0.5 * (hi[0] - lo[0]).max(hi[1] - lo[1]);
            m.defaults.view = vec![lo[0] - pad, lo[1] - 0.8 * pad, hi[0] + pad, hi[1] + 0.8 * pad];
            m.subdomains = subs;
            m.exterior = Some(exts.remove(0));
            m.exteriors = exts;
            return Ok(());
        }
        if obstacles.len() == 1
            && circles.len() == 1
            && (circles[0].1[0] - center[0]).abs() < 1e-12
            && (circles[0].1[1] - center[1]).abs() < 1e-12
        {
            // a single centered circle: outgoing Hankel waves directly on its surface (exact)
            let a = circles[0].2;
            m.exterior = Some(Exterior::new(center, a).with_faces(vec![Face {
                geom: FaceGeom::Arc { c: [center[0], center[1]], r: a, t0: 0.0, t1: 2.0 * PI },
                bc: self.bc(circles[0].0)?,
            }]));
        } else if dp.partition == PARTITION_SECTORS {
            if obstacles.len() != 1 {
                return Err("the sector partition takes one convex obstacle around the center".into());
            }
            let span = dp.span.max(1.0) / 180.0 * PI;
            m.subdomains = build2d::sector_partition(&self.polygon(obstacles[0])?, [center[0], center[1]], r, span)
                .map_err(|e| format!("{}: {e}", obstacles[0].name))?;
            m.exterior = Some(Exterior::new(center, r));
        } else {
            let mut holes = vec![];
            for o in obstacles {
                let base = self.bc(o)?;
                holes.extend(self.polygons_2d(o, &base)?);
            }
            let segs = dp.segments.max(8) as usize;
            m.subdomains = build2d::auto_partition(&Region2 {
                outer: None,
                holes,
                circle: Some(([center[0], center[1]], r, segs)),
            })?;
            m.exterior = Some(Exterior::new(center, r));
        }
        let v = 2.5 * r.max(reach);
        m.defaults.view = vec![center[0] - v, center[1] - v * 0.8, center[0] + v, center[1] + v * 0.8];
        Ok(())
    }

    fn convex_obstacle_3d(&self, o: &'a Component, domain_center: [f64; 3]) -> Result<ConvexObstacle, String> {
        let asset = self.asset_of(o)?;
        let base = self.bc(o)?;
        let walls = self.wired_walls(o);
        if let Some((c, s, rot)) = self.single_box(o)? {
            // Check domain center lies strictly inside the box in box-local frame
            let rmat = crate::fe::geom::rot_matrix(rot);
            let rel = [domain_center[0] - c[0], domain_center[1] - c[1], domain_center[2] - c[2]];
            let loc = crate::fe::geom::mat_t_vec(rmat, rel);
            if (0..3).any(|k| loc[k].abs() >= 0.5 * s[k]) {
                return Err(format!(
                    "{}: the center of the Acoustic Fluid Domain ({}, {}, {}) must lie inside the box obstacle (set it to the box center {}, {}, {})",
                    o.name, domain_center[0], domain_center[1], domain_center[2], c[0], c[1], c[2]
                ));
            }
            let loops = box_face_loops(c, s, rot);
            let mut bcs: Vec<Bc> = vec![base; 6];
            for (w, iface) in &walls {
                let wbc = self.bc(w)?;
                for fi in match_3d_face_iface(iface, asset, &loops) {
                    bcs[fi] = wbc.clone();
                }
            }
            return Ok(ConvexObstacle { faces: loops.into_iter().zip(bcs).collect() });
        }
        let preview = eval_preview(asset, &self.geom_env, Some(&self.project.geometries))?;
        let loops = extract_face_loops_from_preview(&preview);
        if loops.is_empty() {
            return Err("3D unbounded acoustic models take spheres or one convex polyhedral obstacle".into());
        }
        let mut bcs = vec![base; loops.len()];
        for (w, iface) in &walls {
            let wbc = self.bc(w)?;
            for fi in match_3d_face_iface(iface, asset, &loops) {
                bcs[fi] = wbc.clone();
            }
        }
        Ok(ConvexObstacle { faces: loops.into_iter().zip(bcs).collect() })
    }

    /// Semi-unbounded domain above a rigid baffle (`y = offset`, 2D; `z = offset`, 3D): the half
    /// space outside the truncation circle / sphere uses baffle-symmetric wave functions.
    fn baffled(
        &self,
        m: &mut Model,
        d: &'a Component,
        baffle: &'a Component,
        obstacles: &[&'a Component],
        levels: &[&'a Component],
        dir: Option<[f64; 3]>,
    ) -> Result<(), String> {
        if !levels.is_empty() {
            return Err("Transparent Levels cannot be combined with a baffle".into());
        }
        let dp = AcDomainParams::try_read(&self.q(d))?;
        let bp = AcBaffleParams::try_read(&self.q(baffle))?;
        let (off, opening) = (bp.offset, bp.opening);
        let center = self.domain_center(d)?;
        let ax = if self.dim3 { 2 } else { 1 };
        if (center[ax] - off).abs() > 1e-9 {
            return Err(format!(
                "the center of the Acoustic Fluid Domain must lie on the baffle ({} = {off})",
                if self.dim3 { "z" } else { "y" }
            ));
        }
        let strips = self.walls(baffle, "walls");
        m.baffle = Some(Baffle { offset: off });
        if self.dim3 {
            if !strips.is_empty() || opening > 0.0 {
                return Err("baffle strips and slits are 2D elements".into());
            }
            let sphere = if obstacles.len() == 1 { self.single_circle_or_sphere(obstacles[0])? } else { None };
            let Some((c, a)) = sphere.filter(|(c, _)| (c[2] - off).abs() < 1e-9) else {
                return Err("a 3D baffle model takes one sphere centered on the baffle (a hemisphere)".into());
            };
            let mut ext = Exterior::new(c, a).with_faces(vec![Face {
                geom: FaceGeom::HalfSphere { c, r: a, sign: 1.0 },
                bc: self.bc(obstacles[0])?,
            }]);
            ext.half = Some(1.0);
            m.exterior = Some(ext);
            let v = 2.5 * a;
            m.defaults.view = vec![c[0] - v, c[1] - v, off, c[0] + v, c[1] + v, off + v];
            return Ok(());
        }
        let cx = center[0];
        if opening > 0.0 {
            // slit: two half spaces coupled through the bounded disc filling the opening
            if !obstacles.is_empty() || !strips.is_empty() {
                return Err("a baffle with a slit takes no obstacles or strips".into());
            }
            let r = opening / 2.0;
            m.subdomains = vec![Subdomain {
                faces: vec![
                    Face { geom: FaceGeom::Arc { c: [cx, off], r, t0: 0.0, t1: PI }, bc: Bc::Interface },
                    Face { geom: FaceGeom::Arc { c: [cx, off], r, t0: PI, t1: 2.0 * PI }, bc: Bc::Interface },
                ],
            }];
            let from_above = dir.map(|v| v[1] < 0.0).unwrap_or(true);
            let mut up = Exterior::new(center, r);
            up.half = Some(1.0);
            up.incident = from_above;
            let mut down = Exterior::new(center, r);
            down.half = Some(-1.0);
            down.group = 1;
            down.incident = !from_above;
            m.exterior = Some(up);
            m.exteriors = vec![down];
            let v = (6.5 * r).max(0.5);
            m.defaults.view = vec![cx - v, off - 0.8 * v, cx + v, off + 0.6 * v];
            return Ok(());
        }
        let mut strip_list: Vec<(f64, f64, Bc)> = vec![];
        for w in &strips {
            let q = self.q(w);
            strip_list.push((q.num("s0")?, q.num("s1")?, self.bc(w)?));
        }
        strip_list.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut reach: f64 = 0.0;
        for s in &strip_list {
            reach = reach.max((s.0 - cx).abs()).max((s.1 - cx).abs());
        }
        let given = dp.radius;
        let seg = |a: [f64; 2], b: [f64; 2], bc: Bc| Face { geom: FaceGeom::Segment { a, b }, bc };
        let mut ext;
        let r;
        if let Some(o) = obstacles.first() {
            // a rectangle standing on the baffle: subdomains in front of, above and behind it
            if obstacles.len() != 1 || !strip_list.is_empty() {
                return Err("a 2D baffle model takes one box standing on the baffle, or strips of the baffle".into());
            }
            let Some((c, s, rot)) = self.single_box(o)? else {
                return Err(
                    "a 2D baffle model takes one rectangular box standing on the baffle, or strips of the baffle"
                        .into(),
                );
            };
            if rot[2].abs() > 1e-9 {
                return Err(format!("{}: the box on the baffle must be axis-aligned", o.name));
            }
            let (xl, xr, y1) = (c[0] - s[0] / 2.0, c[0] + s[0] / 2.0, c[1] + s[1] / 2.0);
            if (c[1] - s[1] / 2.0 - off).abs() > 1e-9 {
                return Err(format!("{}: the box must stand on the baffle (its lower side at y = {off})", o.name));
            }
            let h = y1 - off;
            r = if given > 0.0 { given } else { 1.6 * ((xl - cx).abs().max((xr - cx).abs()).powi(2) + h * h).sqrt() };
            let yl2 = r * r - (xl - cx) * (xl - cx);
            let yr2 = r * r - (xr - cx) * (xr - cx);
            if yl2 <= h * h || yr2 <= h * h {
                return Err(format!("{}: the box reaches beyond the truncation circle (radius {r})", o.name));
            }
            let (ytl, ytr) = (off + yl2.sqrt(), off + yr2.sqrt());
            let ang = |x: f64, y: f64| (y - off).atan2(x - cx);
            let rg = Bc::Rigid;
            let arc = |t0: f64, t1: f64| Face { geom: FaceGeom::Arc { c: [cx, off], r, t0, t1 }, bc: Bc::Interface };
            let poly = self.polygon(o)?;
            // rect edges: 0 bottom (y min), 1 right (x max), 2 top (y max), 3 left (x min)
            let (bc_l, bc_t, bc_r) = (poly.bc(3), poly.bc(2), poly.bc(1));
            m.subdomains = vec![
                Subdomain {
                    faces: vec![
                        seg([cx - r, off], [xl, off], rg.clone()),
                        seg([xl, off], [xl, off + h], bc_l.clone()),
                        seg([xl, off + h], [xl, ytl], Bc::Interface),
                        arc(ang(xl, ytl), PI),
                    ],
                },
                Subdomain {
                    faces: vec![
                        seg([xl, off + h], [xr, off + h], bc_t),
                        seg([xr, off + h], [xr, ytr], Bc::Interface),
                        arc(ang(xr, ytr), ang(xl, ytl)),
                        seg([xl, ytl], [xl, off + h], Bc::Interface),
                    ],
                },
                Subdomain {
                    faces: vec![
                        seg([xr, off], [cx + r, off], rg),
                        arc(0.0, ang(xr, ytr)),
                        seg([xr, ytr], [xr, off + h], Bc::Interface),
                        seg([xr, off + h], [xr, off], bc_r),
                    ],
                },
            ];
            ext = Exterior::new(center, r);
        } else {
            // strips of the baffle (pistons, absorbing panels) in one bounded half disc
            r = if given > 0.0 { given } else { (reach * 1.2).max(0.2) };
            let mut faces = vec![];
            let mut x = cx - r;
            for (s0, s1, bc) in strip_list {
                if s0 < x - 1e-12 || s1 <= s0 || s1 > cx + r + 1e-12 {
                    return Err(format!(
                        "baffle strips must not overlap and must lie within the truncation circle (x from {} to {})",
                        cx - r,
                        cx + r
                    ));
                }
                if s0 > x + 1e-12 {
                    faces.push(seg([x, off], [s0, off], Bc::Rigid));
                }
                faces.push(seg([s0, off], [s1, off], bc));
                x = s1;
            }
            if x < cx + r - 1e-12 {
                faces.push(seg([x, off], [cx + r, off], Bc::Rigid));
            }
            if !faces.is_empty() {
                faces.push(Face { geom: FaceGeom::Arc { c: [cx, off], r, t0: 0.0, t1: PI }, bc: Bc::Interface });
                m.subdomains = vec![Subdomain { faces }];
            }
            ext = Exterior::new(center, r);
        }
        ext.half = Some(1.0);
        m.exterior = Some(ext);
        let v = 2.5 * r;
        m.defaults.view = vec![cx - v, off - 0.05, cx + v, off + 0.8 * v];
        Ok(())
    }

    /// Hybrid FE–WB domain: obstacle `GeometryAsset`s are meshed with finite elements inside a
    /// core box around the center, coupled to outgoing waves on the truncation sphere.
    fn fe_region(
        &self,
        m: &mut Model,
        d: &'a Component,
        obstacles: &[&'a Component],
        baffles: &[&'a Component],
        levels: &[&'a Component],
    ) -> Result<(), String> {
        use wbm::fe::{FeSpec, MeshSource, Part, PatchBc, Primitive};
        if !self.dim3 {
            return Err("the FE near field is a 3D model: set the dimension of the domain to 3D".into());
        }
        if !baffles.is_empty() || !levels.is_empty() {
            return Err("a hybrid FE–WB domain takes no baffle or Transparent Levels".into());
        }
        let dp = AcDomainParams::try_read(&self.q(d))?;
        let center = self.domain_center(d)?;
        let core = dp.fe_core;

        // Try exact CSG Primitive conversion for each obstacle (Union* followed by Subtract*, no walls,
        // axis-aligned Box / Sphere / Cylinder). This yields an exact analytic Solid in wbm::fe (matching
        // the cat's eye scatterer of Bergen 2010, sec. 4.3.4, identically with zero surface discretization error).
        let to_prim = |shape: &GeomOp| -> Result<Option<Primitive>, String> {
            match shape {
                GeomOp::Sphere { center: c, radius } => Ok(Some(Primitive::Sphere {
                    c: eval_v3(c, &self.geom_env, "m")?,
                    r: radius.eval_unit(&self.geom_env, "m")?,
                })),
                GeomOp::Box { center: c, size: s, rot_deg } => {
                    let rot = eval_v3(rot_deg, &self.geom_env, "deg")?;
                    if rot.iter().any(|a| a.abs() > 1e-9) {
                        return Ok(None);
                    }
                    let ctr = eval_v3(c, &self.geom_env, "m")?;
                    let sz = eval_v3(s, &self.geom_env, "m")?;
                    Ok(Some(Primitive::Box {
                        min: [ctr[0] - 0.5 * sz[0], ctr[1] - 0.5 * sz[1], ctr[2] - 0.5 * sz[2]],
                        max: [ctr[0] + 0.5 * sz[0], ctr[1] + 0.5 * sz[1], ctr[2] + 0.5 * sz[2]],
                    }))
                }
                GeomOp::Cylinder { a, b, radius } => Ok(Some(Primitive::Cylinder {
                    a: eval_v3(a, &self.geom_env, "m")?,
                    b: eval_v3(b, &self.geom_env, "m")?,
                    r: radius.eval_unit(&self.geom_env, "m")?,
                })),
                _ => Ok(None),
            }
        };

        let mut can_exact_csg = true;
        let mut exact_parts: Vec<Part> = Vec::new();
        let mut exact_cuts: Vec<Primitive> = Vec::new();
        let mut patches: Vec<PatchBc> = Vec::new();

        for &o in obstacles {
            if !self.wired_walls(o).is_empty() {
                can_exact_csg = false;
                break;
            }
            let asset = self.asset_of(o)?;
            if asset.dim != GeomDim::D3 {
                return Err(format!("{}: 3D hybrid FE–WB requires a 3D Geometry Asset", o.name));
            }
            let mut seen_cut = false;
            let mut obs_parts = Vec::new();
            let mut obs_cuts = Vec::new();
            for feat in asset.features.iter().filter(|f| f.enabled) {
                let Some(prim) = to_prim(&feat.shape)? else {
                    can_exact_csg = false;
                    break;
                };
                match feat.op {
                    BoolOpOrMod::Union if !seen_cut => {
                        obs_parts.push(Part { shape: prim, patch: o.name.clone() });
                    }
                    BoolOpOrMod::Subtract => {
                        seen_cut = true;
                        obs_cuts.push(prim);
                    }
                    _ => {
                        can_exact_csg = false;
                        break;
                    }
                }
            }
            if !can_exact_csg || obs_parts.is_empty() {
                can_exact_csg = false;
                break;
            }
            // Note: wbm::fe::Solid applies `cuts` globally across all `parts`. If there are multiple
            // obstacles and any cut overlaps another obstacle's bounding box, fall back to mesh CSG.
            if obstacles.len() > 1 && !obs_cuts.is_empty() {
                can_exact_csg = false;
                break;
            }
            exact_parts.extend(obs_parts);
            exact_cuts.extend(obs_cuts);
            let bc = self.bc(o)?;
            if bc != Bc::Rigid {
                let vel = self.bc_vel(o, &bc)?;
                patches.push(PatchBc { name: o.name.clone(), bc, vel });
            }
        }

        let mesh = if can_exact_csg {
            None
        } else {
            exact_parts.clear();
            exact_cuts.clear();
            patches.clear();
            use std::fmt::Write;
            let mut obj = String::new();
            let mut v_off = 0usize;
            for (oi, &o) in obstacles.iter().enumerate() {
                let asset = self.asset_of(o)?;
                let preview = eval_preview(asset, &self.geom_env, Some(&self.project.geometries))?;
                if preview.tris.is_empty() {
                    return Err(format!("{}: Geometry Asset produced no closed surface mesh", o.name));
                }
                let base_bc = self.bc(o)?;
                let base_patch = format!("obs_{oi}");
                if base_bc != Bc::Rigid {
                    let vel = self.bc_vel(o, &base_bc)?;
                    patches.push(PatchBc { name: base_patch.clone(), bc: base_bc, vel });
                }
                let walls = self.wired_walls(o);
                let mut wall_info: Vec<(String, String, Bc, Option<u32>)> = Vec::with_capacity(walls.len());
                for (wi, (w, iface)) in walls.iter().enumerate() {
                    let pname = format!("obs_{oi}_wall_{wi}");
                    let wbc = self.bc(w)?;
                    if wbc != Bc::Rigid {
                        let vel = self.bc_vel(w, &wbc)?;
                        patches.push(PatchBc { name: pname.clone(), bc: wbc.clone(), vel });
                    }
                    let nearest_fid = asset.interfaces.iter().find(|i| i.name == *iface).and_then(|idef| {
                        idef.selectors.iter().find_map(|s| {
                            if let GeomSelector::Nearest { point } = s {
                                preview
                                    .tris
                                    .iter()
                                    .enumerate()
                                    .map(|(ti, t)| {
                                        let a = preview.verts[t[0] as usize];
                                        let b = preview.verts[t[1] as usize];
                                        let c = preview.verts[t[2] as usize];
                                        let cen = [
                                            (a[0] + b[0] + c[0]) / 3.0,
                                            (a[1] + b[1] + c[1]) / 3.0,
                                            (a[2] + b[2] + c[2]) / 3.0,
                                        ];
                                        let d2 = (cen[0] - point[0]).powi(2)
                                            + (cen[1] - point[1]).powi(2)
                                            + (cen[2] - point[2]).powi(2);
                                        (preview.face_ids.get(ti).copied().unwrap_or(0), d2)
                                    })
                                    .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                                    .map(|(fid, _)| fid)
                            } else {
                                None
                            }
                        })
                    });
                    wall_info.push((iface.clone(), pname, wbc, nearest_fid));
                }
                for v in &preview.verts {
                    let _ = writeln!(&mut obj, "v {:.15e} {:.15e} {:.15e}", v[0], v[1], v[2]);
                }
                let _ = writeln!(&mut obj, "o obs_{oi}");
                let mut cur_patch = String::new();
                for (ti, t) in preview.tris.iter().enumerate() {
                    let fid = preview.face_ids.get(ti).copied().unwrap_or(0);
                    let mut p = base_patch.as_str();
                    for (iface, pname, _, nearest_fid) in &wall_info {
                        if match_tri_against_iface(iface, asset, &preview.verts, *t, fid, *nearest_fid) {
                            p = pname.as_str();
                        }
                    }
                    if p != cur_patch {
                        cur_patch = p.to_string();
                        let _ = writeln!(&mut obj, "g {cur_patch}");
                    }
                    let _ = writeln!(
                        &mut obj,
                        "f {} {} {}",
                        v_off + t[0] as usize + 1,
                        v_off + t[1] as usize + 1,
                        v_off + t[2] as usize + 1
                    );
                }
                v_off += preview.verts.len();
            }
            if obj.is_empty() { None } else { Some(MeshSource::Inline { obj }) }
        };

        let given = dp.radius;
        let r =
            if given > 0.0 { given } else { 1.05 * (core[0] * core[0] + core[1] * core[1] + core[2] * core[2]).sqrt() };
        m.fe = Some(FeSpec {
            parts: exact_parts,
            cuts: exact_cuts,
            mesh,
            mesh_scale: 1.0,
            mesh_offset: [0.0; 3],
            patches,
            core_half: core,
            h: dp.fe_h,
            layers: dp.fe_layers.max(1) as usize,
        });
        m.exterior = Some(Exterior::new(center, r));
        let v = 2.5 * r;
        m.defaults.view =
            vec![center[0] - v, center[1] - v, center[2] - v, center[0] + v, center[1] + v, center[2] + v];
        Ok(())
    }

    /// Extracts 3D box specs or convex polyhedral subdomains from a cavity block or domain component.
    fn cavity_subdomains_3d(&self, c: &'a Component) -> Result<Cavity3DResult, String> {
        let asset = self.asset_of(c)?;
        let walls = self.wired_walls(c);
        let enabled: Vec<_> = asset.features.iter().filter(|f| f.enabled).collect();
        let all_axis_boxes = !enabled.is_empty()
            && enabled.iter().all(|f| {
                matches!(f.op, BoolOpOrMod::Union | BoolOpOrMod::Partition)
                    && match &f.shape {
                        GeomOp::Box { rot_deg, .. } => eval_v3(rot_deg, &self.geom_env, "deg")
                            .map(|r| r.iter().all(|a| a.abs() <= 1e-9))
                            .unwrap_or(false),
                        _ => false,
                    }
            });
        if all_axis_boxes {
            let mut specs = Vec::with_capacity(enabled.len());
            let mut l = [f64::INFINITY; 3];
            let mut h = [f64::NEG_INFINITY; 3];
            for feat in enabled {
                if let GeomOp::Box { center, size, .. } = &feat.shape {
                    let ctr = eval_v3(center, &self.geom_env, "m")?;
                    let sz = eval_v3(size, &self.geom_env, "m")?;
                    let min = [ctr[0] - 0.5 * sz[0], ctr[1] - 0.5 * sz[1], ctr[2] - 0.5 * sz[2]];
                    let max = [ctr[0] + 0.5 * sz[0], ctr[1] + 0.5 * sz[1], ctr[2] + 0.5 * sz[2]];
                    for k in 0..3 {
                        l[k] = l[k].min(min[k]);
                        h[k] = h[k].max(max[k]);
                    }
                    let loops = box_face_loops(ctr, sz, [0.0; 3]);
                    let mut bcs: [Bc; 6] = std::array::from_fn(|_| Bc::Rigid);
                    for (w, iface) in &walls {
                        let wbc = self.bc(w)?;
                        for fi in match_3d_face_iface(iface, asset, &loops) {
                            bcs[fi] = wbc.clone();
                        }
                    }
                    specs.push(BoxSpec { min, max, bcs });
                }
            }
            return Ok((specs, Vec::new(), l, h));
        }

        // General polyhedron / hexahedron (e.g. SurfaceImport from hex_obj_bytes or multi-face mesh)
        let preview = eval_preview(asset, &self.geom_env, Some(&self.project.geometries))?;
        let loops = extract_face_loops_from_preview(&preview);
        if loops.is_empty() {
            return Err(format!("{}: 3D cavity block Geometry Asset produced no planar faces", c.name));
        }
        let mut l = [f64::INFINITY; 3];
        let mut h = [f64::NEG_INFINITY; 3];
        for lp in &loops {
            for p in lp {
                for k in 0..3 {
                    l[k] = l[k].min(p[k]);
                    h[k] = h[k].max(p[k]);
                }
            }
        }
        let mut bcs = vec![Bc::Rigid; loops.len()];
        for (w, iface) in &walls {
            let wbc = self.bc(w)?;
            for fi in match_3d_face_iface(iface, asset, &loops) {
                bcs[fi] = wbc.clone();
            }
        }
        let faces =
            loops.into_iter().zip(bcs).map(|(verts, bc)| Face { geom: FaceGeom::Polygon { verts }, bc }).collect();
        Ok((Vec::new(), vec![Subdomain { faces }], l, h))
    }

    /// Bounded cavity: the geometry of the domain (walls wired to the domain), or the wired blocks
    /// (boxes, hexahedra, polygons or multi-region partitions) with obstacles inside (2D).
    fn cavity(
        &self,
        m: &mut Model,
        d: &'a Component,
        obstacles: &[&'a Component],
        blocks: &[&'a Component],
    ) -> Result<(), String> {
        if !blocks.is_empty() && !self.wired_walls(d).is_empty() {
            return Err("with Acoustic Blocks, wire the walls to the blocks, not to the domain".into());
        }
        if self.dim3 {
            if !obstacles.is_empty() {
                return Err("3D cavities do not take obstacles in the map builder".into());
            }
            let sources: &[&Component] = if blocks.is_empty() { &[d] } else { blocks };
            let mut all_boxes = Vec::new();
            let mut all_subs = Vec::new();
            let mut l = [f64::INFINITY; 3];
            let mut h = [f64::NEG_INFINITY; 3];
            for &src in sources {
                let (boxes, subs, blo, bhi) = self.cavity_subdomains_3d(src)?;
                for k in 0..3 {
                    l[k] = l[k].min(blo[k]);
                    h[k] = h[k].max(bhi[k]);
                }
                all_boxes.extend(boxes);
                all_subs.extend(subs);
            }
            if all_subs.is_empty() {
                m.subdomains = build3d::boxes(&all_boxes);
            } else {
                if !all_boxes.is_empty() {
                    all_subs.extend(build3d::boxes(&all_boxes));
                }
                mark_interfaces(&mut all_subs);
                m.subdomains = all_subs;
            }
            m.defaults.view = vec![l[0], l[1], l[2], h[0], h[1], h[2]];
            return Ok(());
        }

        // 2D cavity: one or more blocks (or the domain's own GeometryAsset) + optional 2D obstacles
        let sources: &[&Component] = if blocks.is_empty() { &[d] } else { blocks };
        let mut regions: Vec<Poly2> = Vec::new();
        for &src in sources {
            regions.extend(self.polygons_2d(src, &Bc::Rigid)?);
        }
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for reg in &regions {
            for p in &reg.pts {
                for k in 0..2 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
        }
        let mut holes = vec![];
        for o in obstacles {
            let base = self.bc(o)?;
            holes.extend(self.polygons_2d(o, &base)?);
        }
        if regions.len() == 1 {
            let outer = regions.remove(0);
            let is_simple_rect = blocks.is_empty() && obstacles.is_empty() && outer.pts.len() == 4;
            if is_simple_rect {
                m.subdomains = vec![build2d::convex_polygon(&outer)];
            } else {
                m.subdomains = build2d::auto_partition(&Region2 { outer: Some(outer), holes, circle: None })?;
            }
        } else {
            if !holes.is_empty() {
                return Err("multi-region 2D cavities with separate obstacles are not supported; subtract obstacles inside the cavity Geometry Asset".into());
            }
            let mut subs = Vec::new();
            for reg in regions {
                subs.extend(build2d::auto_partition(&Region2 { outer: Some(reg), holes: vec![], circle: None })?);
            }
            mark_2d_interfaces(&mut subs);
            m.subdomains = subs;
        }
        let pad = 0.05 * (hi[0] - lo[0]).max(hi[1] - lo[1]);
        m.defaults.view = vec![lo[0] - pad, lo[1] - pad, hi[0] + pad, hi[1] + pad];
        Ok(())
    }
}
